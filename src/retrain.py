"""
Offline Retraining Engine & Model Promotion Workflow (Aligned with v2g)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Key Operational Rules:
1. Candidate Isolation:
   - Saves ONLY to models/model_candidate_v2g.pkl.
   - NEVER overwrites or modifies models/model_v2g.pkl, legacy models/model_candidate.pkl,
     or legacy models/model_final.pkl (promotion is strictly manual).
2. Demo Seed, Archive & Conflict Exclusion:
   - Excludes any rows where source == 'demo_seed' or status == 'archived'.
   - Merges only deduplicated approved rows (conflicts excluded with warning) at fixed weight 20.
3. Exact v2g Recipe (`src/features_v3.py`, threshold 0.50):
   - Training mix: PhreshPhish fit + PhiUSIIL balanced sample (<=100k/class) + format augmentation
     (weight 1) + capped benign query URLs (weight 20) + approved feedback rows (weight 20).
   - Early stopping strictly on PhreshPhish time-ordered validation (10% of train by date).
4. Side-by-Side Comparison (No Locked Files):
   - Compares `v2g` vs `candidate_v2g` on the dev set (phishing recall, homepage / deep-path /
     query FPR) and PhreshPhish validation & domain-disjoint F1.
"""

from __future__ import annotations

import datetime
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import DB_PATH, get_approved_for_training, resolve_db_path
from src.features_v3 import FEATURE_NAMES_V3, extract_features_v3_safe
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor
from src.phase7_v2a import (
    FRESH_HEADLINE_CSV,
    PHIUSIIL_CSV,
    PHRESHPHISH_TEST_PARQUET,
    PHRESHPHISH_TRAIN_PARQUET,
    THRESHOLD,
    compute_binary_metrics,
    evaluate_fresh_subset,
    map_phreshphish_labels,
)
from src.phase7_variants import generate_format_augmentations
from src.phase7_variants2 import (
    LEGIT_QUERY_DEV_CSV,
    LEGIT_QUERY_TRAIN_CSV,
    MAX_QUERY_URLS_PER_DOMAIN,
    QUERY_SAMPLE_WEIGHT,
    UNWEIGHTED_SAMPLE_WEIGHT,
    _extract_unique_cached_version,
    _train_xgb_weighted,
    cap_query_urls_by_domain,
    evaluate_query_dev,
)

MODELS_DIR = BASE_DIR / "models"
MODEL_V2G_FILE = MODELS_DIR / "model_v2g.pkl"
MODEL_CANDIDATE_V2G_FILE = MODELS_DIR / "model_candidate_v2g.pkl"
MODEL_FINAL_FILE = MODELS_DIR / "model_final.pkl"
MODEL_CANDIDATE_FILE = MODELS_DIR / "model_candidate.pkl"

APPROVED_FEEDBACK_WEIGHT = 20.0


def get_models_dir() -> Path:
    """Return active models directory (PHISHING_MODELS_DIR env var or default models/)."""
    override = os.environ.get("PHISHING_MODELS_DIR")
    return Path(override) if override else MODELS_DIR


def deduplicate_approved_rows(
    approved_rows: List[Dict],
) -> Tuple[List[Dict], int, List[str]]:
    """
    Deduplicate approved rows by exact URL, keeping the latest reviewer_label.
    Ignores archived rows. If the same URL has conflicting reviewer labels,
    prints a warning and excludes it.
    Returns (deduped_rows, duplicates_removed, conflicting_urls).
    """
    grouped: Dict[str, List[Dict]] = {}
    for row in approved_rows:
        if row.get("status") == "archived":
            continue
        grouped.setdefault(row["url"], []).append(row)

    deduped_rows: List[Dict] = []
    duplicates_removed = 0
    conflicting_urls: List[str] = []

    for url, rows in grouped.items():
        labels = {int(r["reviewer_label"]) for r in rows}
        if len(labels) > 1:
            print(
                f"  [WARNING] Conflicting reviewer labels {sorted(labels)} for URL '{url}'; excluding from training."
            )
            conflicting_urls.append(url)
            continue

        latest_row = max(rows, key=lambda r: (r.get("reviewed_at") or "", int(r.get("id") or 0)))
        deduped_rows.append(latest_row)
        duplicates_removed += len(rows) - 1

    return deduped_rows, duplicates_removed, conflicting_urls


def _evaluate_v3_suite(
    pipe,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test_disjoint: pd.DataFrame,
    y_test_disjoint: np.ndarray,
    df_dev: pd.DataFrame,
    X_dev: pd.DataFrame,
    df_q_dev_raw: pd.DataFrame,
    df_q_dev_cap: pd.DataFrame,
    extractor,
) -> Dict[str, Any]:
    val_m = compute_binary_metrics(y_val, pipe.predict_proba(X_val)[:, 1], threshold=THRESHOLD)
    disj_m = (
        compute_binary_metrics(
            y_test_disjoint, pipe.predict_proba(X_test_disjoint)[:, 1], threshold=THRESHOLD
        )
        if len(y_test_disjoint) > 0
        else {"f1_score": None, "count": 0}
    )
    dev_m = evaluate_fresh_subset(df_dev, X_dev, pipe, threshold=THRESHOLD)
    q_m = evaluate_query_dev(
        df_q_dev_raw, df_q_dev_cap, "v3", pipe, extractor=extractor, threshold=THRESHOLD
    )
    return {
        "phreshphish_val_f1": val_m["f1_score"],
        "phreshphish_disjoint_f1": disj_m["f1_score"],
        "phreshphish_disjoint_count": int(len(y_test_disjoint)),
        "dev_phishing_recall": dev_m["phishing_recall"],
        "dev_homepage_fpr": dev_m["homepage_fpr"],
        "dev_deep_path_fpr": dev_m["deep_path_fpr"],
        "dev_query_fpr_all": q_m["all_urls"]["fpr"],
        "dev_query_fpr_capped_2": q_m["capped_2_per_domain"]["fpr"],
    }


def _snapshot_protected(paths: List[Path]) -> Dict[Path, Tuple[int, int]]:
    out: Dict[Path, Tuple[int, int]] = {}
    for p in paths:
        if p.exists():
            st = p.stat()
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


def run_retraining(
    db_path: Optional[Path] = None,
    train_parquet: Path = PHRESHPHISH_TRAIN_PARQUET,
    test_parquet: Path = PHRESHPHISH_TEST_PARQUET,
    phiusiil_csv: Path = PHIUSIIL_CSV,
    dev_csv: Path = FRESH_HEADLINE_CSV,
    query_train_csv: Path = LEGIT_QUERY_TRAIN_CSV,
    query_dev_csv: Path = LEGIT_QUERY_DEV_CSV,
    enforce_phiusiil_counts: bool = True,
) -> Dict[str, Any]:
    print("=" * 100)
    print("OFFLINE RETRAINING ENGINE (v2g CANDIDATE: features_v3 + APPROVED FEEDBACK AT W=20)")
    print("=" * 100)

    target_db = resolve_db_path(db_path)
    active_models_dir = get_models_dir()
    active_models_dir.mkdir(parents=True, exist_ok=True)

    v2g_model_file = active_models_dir / "model_v2g.pkl"
    candidate_model_file = active_models_dir / "model_candidate_v2g.pkl"
    protected_files = [
        v2g_model_file,
        active_models_dir / "model_candidate.pkl",
        active_models_dir / "model_final.pkl",
        active_models_dir / "model.pkl",
    ]

    assert v2g_model_file.exists(), f"Base model {v2g_model_file.name} not found in {active_models_dir}!"
    protected_before = _snapshot_protected(protected_files)
    pipe_v2g = joblib.load(v2g_model_file)["pipeline"]

    # 1. Query approved review queue rows (excluding demo_seed and archived rows)
    approved_rows_raw = get_approved_for_training(db_path=target_db)
    approved_rows, duplicates_removed, conflicting_urls = deduplicate_approved_rows(approved_rows_raw)
    print(f"\nReview Queue Status ({target_db.name}):")
    print(f"  - Approved rows eligible for training (source != 'demo_seed'): {len(approved_rows_raw)}")
    print(f"  - Duplicate approved rows removed: {duplicates_removed}")
    if conflicting_urls:
        print(f"  - Conflicting approved URLs excluded: {len(conflicting_urls)}")
    print(f"  - Unique approved URLs to merge: {len(approved_rows)}")

    extractor = get_tld_extractor()

    # 2. Load dev sets (fresh_headline_balanced + legit_query_urls_dev; NO locked files)
    df_dev_raw = pd.read_csv(dev_csv)
    df_q_dev_raw = pd.read_csv(query_dev_csv)
    df_q_dev_raw["url"] = df_q_dev_raw["url"].fillna("").astype(str).str.strip()
    df_q_dev_raw = df_q_dev_raw[df_q_dev_raw["url"] != ""].reset_index(drop=True)
    df_q_dev_raw["label"] = "benign"
    df_q_dev_raw["y"] = 0
    df_q_dev_raw["registered_domain"] = [
        extract_registered_domain(u, extractor) for u in df_q_dev_raw["url"]
    ]
    df_q_dev_cap, _ = cap_query_urls_by_domain(
        df_q_dev_raw, max_per_domain=MAX_QUERY_URLS_PER_DOMAIN, exclude_domains=None, extractor=extractor
    )
    dev_dom_set: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_dev_raw["url"].fillna("").astype(str)
    } | {d for d in df_q_dev_raw["registered_domain"] if d}
    dev_dom_set.discard("")

    # 3. Capped benign query URLs for training (same <=2/domain SHA-256 cap as v2g)
    df_q_train_raw = pd.read_csv(query_train_csv)
    df_q_train_capped, q_train_cap_stats = cap_query_urls_by_domain(
        df_q_train_raw,
        max_per_domain=MAX_QUERY_URLS_PER_DOMAIN,
        exclude_domains=dev_dom_set,
        extractor=extractor,
    )

    # 4. PhreshPhish time-ordered fit/val split & test split
    df_ph_train_raw = pd.read_parquet(train_parquet, columns=["url", "label", "target", "date"])
    df_ph_test_raw = pd.read_parquet(test_parquet, columns=["url", "label", "target", "date"])
    df_ph_train_raw["y"] = map_phreshphish_labels(df_ph_train_raw["label"])
    df_ph_test_raw["y"] = map_phreshphish_labels(df_ph_test_raw["label"])

    sort_idx = np.argsort(df_ph_train_raw["date"].fillna("").astype(str).values, kind="mergesort")
    df_ph_train_sorted = df_ph_train_raw.iloc[sort_idx].reset_index(drop=True)
    n_val_raw = max(1, int(round(0.10 * len(df_ph_train_sorted))))
    n_fit_raw = len(df_ph_train_sorted) - n_val_raw
    df_ph_fit_raw = df_ph_train_sorted.iloc[:n_fit_raw].reset_index(drop=True)
    df_ph_val_raw = df_ph_train_sorted.iloc[n_fit_raw:].reset_index(drop=True)

    # 5. PhiUSIIL balanced sample (<= 100k/class, seed 42) + fit-side format augmentation
    df_phi_raw = pd.read_csv(phiusiil_csv, usecols=["URL", "label"])
    if enforce_phiusiil_counts:
        n_phi_benign = int((df_phi_raw["label"] == 1).sum())
        n_phi_phish = int((df_phi_raw["label"] == 0).sum())
        assert n_phi_benign == 134850, f"Expected 134,850 PhiUSIIL benign, got {n_phi_benign}"
        assert n_phi_phish == 100945, f"Expected 100,945 PhiUSIIL phishing, got {n_phi_phish}"

    df_phi = pd.DataFrame(
        {
            "url": df_phi_raw["URL"].fillna("").astype(str),
            "label": np.where(df_phi_raw["label"] == 0, "phish", "benign"),
            "y": (df_phi_raw["label"] == 0).astype(int),
        }
    )
    phi_ben = df_phi[df_phi["y"] == 0]
    phi_ph = df_phi[df_phi["y"] == 1]
    phi_ben_sample = phi_ben.sample(n=min(100_000, len(phi_ben)), random_state=42)
    phi_ph_sample = phi_ph.sample(n=min(100_000, len(phi_ph)), random_state=42)
    df_phi_sampled = pd.concat([phi_ben_sample, phi_ph_sample], ignore_index=True)

    df_mix_base = pd.concat(
        [df_ph_fit_raw[["url", "label", "y"]], df_phi_sampled[["url", "label", "y"]]],
        ignore_index=True,
    )
    df_mix_aug, aug_stats = generate_format_augmentations(df_mix_base)

    # 6. Extract features_v3 across mix, query train, PhreshPhish val/test, dev, and approved feedback
    df_mix_v3, X_mix_v3, _ = _extract_unique_cached_version(df_mix_aug, "v3")
    df_q_tr_v3, X_q_tr_v3, _ = _extract_unique_cached_version(df_q_train_capped, "v3")
    df_ph_val_v3, X_ph_val_v3, _ = _extract_unique_cached_version(df_ph_val_raw, "v3")
    df_ph_test_v3, X_ph_test_v3, _ = _extract_unique_cached_version(df_ph_test_raw, "v3")
    df_dev_v3, X_dev_v3, _ = _extract_unique_cached_version(df_dev_raw, "v3")

    X_parts = [X_mix_v3]
    y_parts = [df_mix_v3["y"].values]
    w_parts = [np.full(len(df_mix_v3), UNWEIGHTED_SAMPLE_WEIGHT, dtype=float)]

    if len(X_q_tr_v3) > 0:
        X_parts.append(X_q_tr_v3)
        y_parts.append(df_q_tr_v3["y"].values)
        w_parts.append(np.full(len(X_q_tr_v3), QUERY_SAMPLE_WEIGHT, dtype=float))

    fb_kept_count = 0
    if approved_rows:
        df_fb_raw = pd.DataFrame(
            [
                {
                    "url": r["url"],
                    "label": "phish" if int(r["reviewer_label"]) == 1 else "benign",
                    "y": int(r["reviewer_label"]),
                }
                for r in approved_rows
            ]
        )
        df_fb_v3, X_fb_v3, fb_drops = _extract_unique_cached_version(df_fb_raw, "v3")
        fb_kept_count = len(df_fb_v3)
        if fb_drops["dropped_total"] > 0:
            print(f"  - Dropped {fb_drops['dropped_total']} unparseable feedback URL(s) in features_v3.")
        if fb_kept_count > 0:
            X_parts.append(X_fb_v3)
            y_parts.append(df_fb_v3["y"].values)
            w_parts.append(np.full(fb_kept_count, APPROVED_FEEDBACK_WEIGHT, dtype=float))
            print(f"  - Merged {fb_kept_count} approved feedback URL(s) at fixed weight {APPROVED_FEEDBACK_WEIGHT:.0f}.")

    X_train_full = pd.concat(X_parts, ignore_index=True)[FEATURE_NAMES_V3]
    y_train_full = np.concatenate(y_parts)
    sw_train_full = np.concatenate(w_parts)

    # 7. Train candidate with v2g XGBoost settings & PhreshPhish validation early stopping
    print(f"\nTraining v2g Candidate on {len(y_train_full):,} total rows (total weight={sw_train_full.sum():,.0f})...")
    t0 = time.perf_counter()
    cand_metadata = {
        "base_variant": "v2g",
        "extractor": "features_v3.py",
        "mix_rows": int(len(df_mix_v3)),
        "query_rows": int(len(X_q_tr_v3)),
        "approved_feedback_count": int(fb_kept_count),
        "sample_weights": {
            "mix": UNWEIGHTED_SAMPLE_WEIGHT,
            "capped_query_urls": QUERY_SAMPLE_WEIGHT,
            "approved_feedback": APPROVED_FEEDBACK_WEIGHT,
        },
        "augmentation": aug_stats,
        "query_capping_train": q_train_cap_stats,
    }
    candidate_pipeline, _ = _train_xgb_weighted(
        X_fit=X_train_full,
        y_fit=y_train_full,
        sample_weight=sw_train_full,
        X_val=X_ph_val_v3,
        y_val=df_ph_val_v3["y"].values,
        model_name="XGBoost_Candidate_v2g_Retrained",
        save_path=candidate_model_file,
        metadata=cand_metadata,
    )
    t_train = time.perf_counter() - t0
    print(f"Candidate model trained in {t_train:.2f}s -> saved to {candidate_model_file.name}")

    # 8. Evaluate v2g vs candidate_v2g (dev + PhreshPhish val & domain-disjoint; NO locked data)
    ph_train_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_ph_train_raw["url"].astype(str)
    }
    test_doms = [extract_registered_domain(u, extractor) for u in df_ph_test_v3["url"].astype(str)]
    disj_mask = np.array([d not in ph_train_domains for d in test_doms], dtype=bool)
    X_test_disj = X_ph_test_v3[disj_mask].reset_index(drop=True)
    y_test_disj = df_ph_test_v3["y"].values[disj_mask]

    v2g_metrics = _evaluate_v3_suite(
        pipe_v2g,
        X_ph_val_v3,
        df_ph_val_v3["y"].values,
        X_test_disj,
        y_test_disj,
        df_dev_v3,
        X_dev_v3,
        df_q_dev_raw,
        df_q_dev_cap,
        extractor,
    )
    cand_metrics = _evaluate_v3_suite(
        candidate_pipeline,
        X_ph_val_v3,
        df_ph_val_v3["y"].values,
        X_test_disj,
        y_test_disj,
        df_dev_v3,
        X_dev_v3,
        df_q_dev_raw,
        df_q_dev_cap,
        extractor,
    )

    print("\n" + "=" * 98)
    print("SIDE-BY-SIDE COMPARISON: v2g VS CANDIDATE (DEV SET + PHRESHPHISH VAL & DISJOINT — NO LOCKED DATA)")
    print("=" * 98)
    print(f"{'Evaluation Metric':38s} | {'v2g (model_v2g.pkl)':22s} | {'Candidate (candidate_v2g)':25s} | {'Delta':8s}")
    print("-" * 102)
    rows_to_print = [
        ("Dev Phishing Recall", "dev_phishing_recall"),
        ("Dev Homepage FPR", "dev_homepage_fpr"),
        ("Dev Deep-Path FPR", "dev_deep_path_fpr"),
        ("Dev Query FPR (All URLs)", "dev_query_fpr_all"),
        ("Dev Query FPR (Capped <=2/dom)", "dev_query_fpr_capped_2"),
        ("PhreshPhish Validation F1", "phreshphish_val_f1"),
        (f"PhreshPhish Disjoint F1 (N={len(y_test_disj):,})", "phreshphish_disjoint_f1"),
    ]
    for label_txt, key in rows_to_print:
        v0 = v2g_metrics[key]
        v1 = cand_metrics[key]
        s0 = f"{v0 * 100:6.2f}%" if v0 is not None else "   N/A"
        s1 = f"{v1 * 100:6.2f}%" if v1 is not None else "   N/A"
        d_str = f"{(v1 - v0) * 100:+6.2f}%" if (v0 is not None and v1 is not None) else "   N/A"
        print(f"{label_txt:38s} | {s0:22s} | {s1:25s} | {d_str:8s}")
    print("-" * 102)

    # 9. Verify protected existing model files remained untouched
    for p, before_stat in protected_before.items():
        after_stat = (p.stat().st_mtime_ns, p.stat().st_size)
        assert after_stat == before_stat, f"CRITICAL VIOLATION: protected model {p.name} was modified!"
    print("[VERIFIED] models/model_v2g.pkl, legacy model_candidate.pkl, and model_final.pkl remain untouched.")

    return {
        "approved_count": int(fb_kept_count),
        "candidate_file": str(candidate_model_file),
        "v2g_metrics": v2g_metrics,
        "candidate_metrics": cand_metrics,
        "metadata": cand_metadata,
    }


def main() -> int:
    run_retraining()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
