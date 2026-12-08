"""
Phase 7 Step 3: Variant Experiments (v2b, v2c, v2d) Chosen on Dev Data Only
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Roles:
  - Dev set: data/fresh_feeds/fresh_headline_balanced.csv (600 URLs)
  - Early stopping / secondary check: PhreshPhish time-ordered validation (last 10% of train by date)
  - Locked test files (data/fresh_feeds/*locked_test*) are NEVER read in this script.

Variants trained (same XGBoost hyperparameters as v2a):
  - v2b: features.py on PhreshPhish fit + PhiUSIIL (<=100k/class, seed 42) + fit-side format augmentation
  - v2c: features_v2.py on PhreshPhish fit only
  - v2d: features_v2.py on the v2b training mix (with the same fit-side augmentation)

Pre-registered selection rule:
  Choose variant with lowest worst-case FPR across the 4 dev homepage formats,
  subject to:
    - dev phishing recall >= 90.00%
    - PhreshPhish domain-disjoint F1 within 5.00 percentage points of v2a
  If no variant passes, report no winner and do NOT relax the rule.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import urllib.parse
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import FEATURE_NAMES, extract_url_lexical_features
from src.features_v2 import FEATURE_NAMES_V2, extract_features_v2_safe, extract_url_lexical_features_v2
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor, safe_parse_parts
from src.phase7_v2a import (
    ANECDOTE_URLS,
    FRESH_HEADLINE_CSV,
    PHIUSIIL_CSV,
    PHRESHPHISH_TEST_PARQUET,
    PHRESHPHISH_TRAIN_PARQUET,
    THRESHOLD,
    compute_base_rate_precisions,
    compute_binary_metrics,
    evaluate_fresh_subset,
    extract_features_safe,
    get_models_dir,
    map_phreshphish_labels,
    top_features_by_gain,
)

RESULTS_VARIANTS_JSON = BASE_DIR / "reports" / "phase7_variants_results.json"


def generate_format_augmentations(df_fit: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    For each URL in df_fit whose path is empty or '/', add variants toggling
    'www.' on host and trailing '/' on path (labels unchanged, augmented rows flagged).
    Expected columns on df_fit: ['url', 'label', 'y'].
    """
    aug_rows: List[Dict[str, Any]] = []
    eligible_count = 0

    for u_raw, lbl, y_val in zip(
        df_fit["url"].fillna("").astype(str),
        df_fit["label"].fillna("").astype(str),
        df_fit["y"].values,
    ):
        u = u_raw.strip()
        scheme, host, path, query, used_fallback = safe_parse_parts(u)
        if not scheme or not host or path not in ("", "/"):
            continue

        eligible_count += 1
        if "@" in host:
            userinfo, host_part = host.rsplit("@", 1)
            toggled_host_part = host_part[4:] if host_part.startswith("www.") else f"www.{host_part}"
            toggled_host = f"{userinfo}@{toggled_host_part}"
        else:
            toggled_host = host[4:] if host.startswith("www.") else f"www.{host}"

        toggled_path = "" if path == "/" else "/"
        frag = ""
        if not used_fallback:
            try:
                frag = urllib.parse.urlparse(u).fragment
            except ValueError:
                frag = ""

        def _build(h: str, p: str) -> str:
            s = f"{scheme}://{h}{p}"
            if query:
                s += f"?{query}"
            if frag:
                s += f"#{frag}"
            return s

        for cand_url in (_build(toggled_host, path), _build(host, toggled_path), _build(toggled_host, toggled_path)):
            aug_rows.append({"url": cand_url, "label": lbl, "y": int(y_val), "is_augmented": True})

    df_orig = df_fit[["url", "label", "y"]].copy()
    df_orig["is_augmented"] = False

    if aug_rows:
        df_aug = pd.DataFrame(aug_rows)
        df_out = pd.concat([df_orig, df_aug], ignore_index=True)
    else:
        df_out = df_orig

    aug_stats = {
        "original_fit_rows": int(len(df_orig)),
        "eligible_bare_or_root_rows": int(eligible_count),
        "augmented_rows_added": int(len(aug_rows)),
        "total_augmented_fit_rows": int(len(df_out)),
    }
    return df_out, aug_stats


def _extract_unique_cached(
    df: pd.DataFrame,
    use_v2: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Extract 17 features using a per-unique-URL cache so augmented/duplicate URLs
    produce identical feature vectors much faster while preserving row alignment & drop counts.
    """
    extractor_fn = extract_url_lexical_features_v2 if use_v2 else extract_url_lexical_features
    urls = df["url"].fillna("").astype(str).tolist()
    labels = df["label"].fillna("").astype(str).tolist()

    cache: Dict[str, Optional[Dict[str, Any]]] = {}
    err_cache: Dict[str, Tuple[str, str]] = {}

    kept_indices: List[int] = []
    records: List[Dict[str, Any]] = []
    dropped_by_label: Dict[str, int] = {lbl: 0 for lbl in sorted(set(labels))}
    dropped_total = 0
    examples: List[Dict[str, str]] = []

    for idx, (u, lbl) in enumerate(zip(urls, labels)):
        if u not in cache:
            try:
                cache[u] = extractor_fn(u)
            except Exception as exc:
                cache[u] = None
                err_cache[u] = (type(exc).__name__, str(exc))

        res = cache[u]
        if res is not None:
            kept_indices.append(idx)
            records.append(res)
        else:
            dropped_total += 1
            dropped_by_label[lbl] = dropped_by_label.get(lbl, 0) + 1
            if len(examples) < 5:
                et, em = err_cache[u]
                examples.append({"url": u, "label": lbl, "error_type": et, "error": em})

    df_valid = df.iloc[kept_indices].reset_index(drop=True)
    cols = FEATURE_NAMES_V2 if use_v2 else FEATURE_NAMES
    X_valid = pd.DataFrame(records, columns=cols)
    return df_valid, X_valid, {
        "dropped_total": int(dropped_total),
        "dropped_by_label": dropped_by_label,
        "examples": examples,
    }


def _train_xgb_variant(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    model_name: str,
    save_path: Path,
    metadata: Dict[str, Any],
) -> Tuple[Pipeline, Dict[str, Any]]:
    clf = XGBClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=20,
    )
    clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    pipe = Pipeline([("clf", clf)])

    val_probs = pipe.predict_proba(X_val)[:, 1]
    val_metrics = compute_binary_metrics(y_val, val_probs, threshold=THRESHOLD)
    best_iter = getattr(clf, "best_iteration", None)

    artifact = {
        "pipeline": pipe,
        "model_name": model_name,
        "feature_names": list(X_fit.columns),
        "positive_class": 1,
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "val_metrics": val_metrics,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "training_metadata": metadata,
    }
    joblib.dump(artifact, save_path)
    return pipe, val_metrics


def evaluate_format_grid_variant(
    home_domains: List[str],
    pipeline: Pipeline,
    use_v2: bool,
    threshold: float = THRESHOLD,
) -> Dict[str, Any]:
    variants = [
        ("https://d/", lambda d: f"https://{d}/", False),
        ("https://d", lambda d: f"https://{d}", False),
        ("https://www.d/", lambda d: f"https://www.{d}/", True),
        ("https://www.d", lambda d: f"https://www.{d}", True),
    ]
    out: Dict[str, Any] = {}
    for var_name, builder, is_www in variants:
        urls = [builder(str(d).strip()) for d in home_domains]
        df_tmp = pd.DataFrame({"url": urls, "label": ["benign"] * len(urls)})
        _, X_var, _ = _extract_unique_cached(df_tmp, use_v2=use_v2)
        probs = pipeline.predict_proba(X_var)[:, 1]
        fpr = float(np.mean(probs >= threshold)) if len(probs) > 0 else 0.0
        mean_p = float(np.mean(probs)) if len(probs) > 0 else 0.0
        out[var_name] = {
            "is_constructed_www": is_www,
            "string_note": "constructed string, not a verified URL" if is_www else "non-www string",
            "count": int(len(probs)),
            "fpr_at_050": round(fpr, 6),
            "mean_p_phish": round(mean_p, 6),
        }
    return out


def apply_selection_rule(
    phresh_disjoint_eval: Dict[str, Dict[str, Any]],
    dev_eval: Dict[str, Dict[str, Any]],
    format_grid_eval: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Pre-registered selection rule:
      Choose the variant with lowest worst-case FPR across the 4 dev homepage formats,
      subject to:
        - dev phishing recall >= 90%
        - PhreshPhish domain-disjoint F1 within 5 points of v2a
      Never relaxes the rule if none pass.
    """
    v2a_disjoint_f1 = phresh_disjoint_eval["v2a"]["f1_score"]
    min_disjoint_f1 = v2a_disjoint_f1 - 0.05

    candidates = []
    for name in ("v2a", "v2b", "v2c", "v2d"):
        worst_fmt_fpr = max(v["fpr_at_050"] for v in format_grid_eval[name].values())
        dev_recall = dev_eval[name]["full_set"]["phishing_recall"]
        disj_f1 = phresh_disjoint_eval[name]["f1_score"]
        passes_recall = (dev_recall is not None) and (dev_recall >= 0.90)
        passes_disjoint = (disj_f1 is not None) and (disj_f1 >= min_disjoint_f1)
        passes = passes_recall and passes_disjoint
        candidates.append(
            {
                "variant": name,
                "worst_case_format_fpr": round(float(worst_fmt_fpr), 6),
                "dev_phishing_recall": dev_recall,
                "phreshphish_domain_disjoint_f1": disj_f1,
                "passes_dev_recall_ge_90": bool(passes_recall),
                "passes_disjoint_f1_within_5pts_of_v2a": bool(passes_disjoint),
                "passes_rule": bool(passes),
            }
        )

    passing = [c for c in candidates if c["passes_rule"]]
    if not passing:
        return {
            "rule_description": (
                "Lowest worst-case FPR across the 4 dev homepage formats, subject to "
                "dev phishing recall >= 90% and PhreshPhish domain-disjoint F1 within 5 points of v2a."
            ),
            "v2a_domain_disjoint_f1": v2a_disjoint_f1,
            "min_allowed_domain_disjoint_f1": round(float(min_disjoint_f1), 6),
            "candidates": candidates,
            "selected_variant": None,
            "status": "NO_VARIANT_PASSED",
            "message": "No variant passed the pre-registered selection rule; rule was NOT relaxed.",
        }

    passing.sort(
        key=lambda c: (
            c["worst_case_format_fpr"],
            -(c["phreshphish_domain_disjoint_f1"] or 0.0),
        )
    )
    winner = passing[0]
    return {
        "rule_description": (
            "Lowest worst-case FPR across the 4 dev homepage formats, subject to "
            "dev phishing recall >= 90% and PhreshPhish domain-disjoint F1 within 5 points of v2a."
        ),
        "v2a_domain_disjoint_f1": v2a_disjoint_f1,
        "min_allowed_domain_disjoint_f1": round(float(min_disjoint_f1), 6),
        "candidates": candidates,
        "selected_variant": winner["variant"],
        "status": "SELECTED",
        "message": (
            f"Selected {winner['variant']} with worst-case format FPR "
            f"{winner['worst_case_format_fpr']*100:.2f}% "
            f"(dev recall {winner['dev_phishing_recall']*100:.2f}%, "
            f"PhreshPhish domain-disjoint F1 {winner['phreshphish_domain_disjoint_f1']*100:.2f}%)."
        ),
    }


def run_phase7_variants(
    train_parquet: Path = PHRESHPHISH_TRAIN_PARQUET,
    test_parquet: Path = PHRESHPHISH_TEST_PARQUET,
    phiusiil_csv: Path = PHIUSIIL_CSV,
    dev_csv: Path = FRESH_HEADLINE_CSV,
    output_json: Path = RESULTS_VARIANTS_JSON,
    enforce_phiusiil_counts: bool = True,
) -> Dict[str, Any]:
    print("=" * 105)
    print("PHASE 7 STEP 3: EXPERIMENT v2 VARIANTS (v2a, v2b, v2c, v2d) — DEV SET EVALUATION")
    print("=" * 105)

    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)

    v2a_path = models_dir / "model_v2a.pkl"
    assert v2a_path.exists(), f"Required baseline {v2a_path} not found! Run src/phase7_v2a.py first."
    v2a_stat_before = (v2a_path.stat().st_mtime_ns, v2a_path.stat().st_size)

    art_v2a = joblib.load(v2a_path)
    pipe_v2a = art_v2a["pipeline"]
    pipe_final = joblib.load(models_dir / "model_final.pkl")["pipeline"]

    # 1. Load PhreshPhish train & test
    df_ph_train_raw = pd.read_parquet(train_parquet, columns=["url", "label", "target", "date"])
    df_ph_test_raw = pd.read_parquet(test_parquet, columns=["url", "label", "target", "date"])
    df_ph_train_raw["y"] = map_phreshphish_labels(df_ph_train_raw["label"])
    df_ph_test_raw["y"] = map_phreshphish_labels(df_ph_test_raw["label"])

    # Time-ordered sort of PhreshPhish train -> 90% fit / 10% val (by date)
    sort_idx = np.argsort(df_ph_train_raw["date"].fillna("").astype(str).values, kind="mergesort")
    df_ph_train_sorted = df_ph_train_raw.iloc[sort_idx].reset_index(drop=True)
    n_val_raw = max(1, int(round(0.10 * len(df_ph_train_sorted))))
    n_fit_raw = len(df_ph_train_sorted) - n_val_raw

    df_ph_fit_raw = df_ph_train_sorted.iloc[:n_fit_raw].reset_index(drop=True)
    df_ph_val_raw = df_ph_train_sorted.iloc[n_fit_raw:].reset_index(drop=True)

    # Extract raw (v1) and canonical (v2) features on PhreshPhish fit, val, test
    df_ph_fit_v1, X_ph_fit_v1, drop_fit_v1 = _extract_unique_cached(df_ph_fit_raw, use_v2=False)
    df_ph_val_v1, X_ph_val_v1, drop_val_v1 = _extract_unique_cached(df_ph_val_raw, use_v2=False)
    df_ph_test_v1, X_ph_test_v1, drop_test_v1 = _extract_unique_cached(df_ph_test_raw, use_v2=False)

    df_ph_fit_v2, X_ph_fit_v2, drop_fit_v2 = _extract_unique_cached(df_ph_fit_raw, use_v2=True)
    df_ph_val_v2, X_ph_val_v2, drop_val_v2 = _extract_unique_cached(df_ph_val_raw, use_v2=True)
    df_ph_test_v2, X_ph_test_v2, drop_test_v2 = _extract_unique_cached(df_ph_test_raw, use_v2=True)

    print(
        f"PhreshPhish drops (v1): fit={drop_fit_v1['dropped_total']}, val={drop_val_v1['dropped_total']}, test={drop_test_v1['dropped_total']} | "
        f"(v2): fit={drop_fit_v2['dropped_total']}, val={drop_val_v2['dropped_total']}, test={drop_test_v2['dropped_total']}"
    )

    # 2. Load PhiUSIIL raw CSV; sample at most 100,000 rows per class (seed 42)
    df_phi_raw = pd.read_csv(phiusiil_csv, usecols=["URL", "label"])
    n_phi_benign = int((df_phi_raw["label"] == 1).sum())
    n_phi_phish = int((df_phi_raw["label"] == 0).sum())
    if enforce_phiusiil_counts:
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
    sampled_idx = set(phi_ben_sample.index) | set(phi_ph_sample.index)
    unsampled_mask = ~df_phi.index.isin(sampled_idx)

    df_phi_sampled = pd.concat([phi_ben_sample, phi_ph_sample], ignore_index=True)
    df_phi_unsampled = df_phi[unsampled_mask].reset_index(drop=True)

    # Build v2b/v2d training mix: PhreshPhish fit + sampled PhiUSIIL + fit-side format augmentation
    df_mix_base = pd.concat(
        [df_ph_fit_raw[["url", "label", "y"]], df_phi_sampled[["url", "label", "y"]]],
        ignore_index=True,
    )
    df_mix_aug, aug_stats = generate_format_augmentations(df_mix_base)
    print(
        f"Format augmentation on fit mix: original={aug_stats['original_fit_rows']:,}, "
        f"eligible_bare_or_root={aug_stats['eligible_bare_or_root_rows']:,}, "
        f"augmented_added={aug_stats['augmented_rows_added']:,}, total={aug_stats['total_augmented_fit_rows']:,}"
    )

    df_mix_v1, X_mix_v1, drop_mix_v1 = _extract_unique_cached(df_mix_aug, use_v2=False)
    df_mix_v2, X_mix_v2, drop_mix_v2 = _extract_unique_cached(df_mix_aug, use_v2=True)

    # 3. Train v2b, v2c, v2d (early stopping on PhreshPhish validation ONLY)
    pipe_v2b, val_v2b = _train_xgb_variant(
        X_mix_v1,
        df_mix_v1["y"].values,
        X_ph_val_v1,
        df_ph_val_v1["y"].values,
        model_name="XGBoost_v2b_Raw_Mix_Aug",
        save_path=models_dir / "model_v2b.pkl",
        metadata={"extractor": "features.py", "augmentation": aug_stats, "dropped_fit": drop_mix_v1},
    )
    pipe_v2c, val_v2c = _train_xgb_variant(
        X_ph_fit_v2,
        df_ph_fit_v2["y"].values,
        X_ph_val_v2,
        df_ph_val_v2["y"].values,
        model_name="XGBoost_v2c_CanonV2_PhreshFit",
        save_path=models_dir / "model_v2c.pkl",
        metadata={"extractor": "features_v2.py", "fit_rows": len(df_ph_fit_v2), "dropped_fit": drop_fit_v2},
    )
    pipe_v2d, val_v2d = _train_xgb_variant(
        X_mix_v2,
        df_mix_v2["y"].values,
        X_ph_val_v2,
        df_ph_val_v2["y"].values,
        model_name="XGBoost_v2d_CanonV2_Mix_Aug",
        save_path=models_dir / "model_v2d.pkl",
        metadata={"extractor": "features_v2.py", "augmentation": aug_stats, "dropped_fit": drop_mix_v2},
    )

    # Verify model_v2a.pkl was never modified
    assert (v2a_path.stat().st_mtime_ns, v2a_path.stat().st_size) == v2a_stat_before

    # Compute validation F1 for v2a as well (direct evaluation on df_ph_val_v1)
    val_v2a = compute_binary_metrics(
        df_ph_val_v1["y"].values, pipe_v2a.predict_proba(X_ph_val_v1)[:, 1], threshold=THRESHOLD
    )

    # 4. Registered-domain sets for domain-disjoint evaluations
    extractor = get_tld_extractor()
    ph_train_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_ph_train_raw["url"].astype(str)
    }
    phi_sampled_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_phi_sampled["url"].astype(str)
    }

    test_doms_v1 = [extract_registered_domain(u, extractor) for u in df_ph_test_v1["url"].astype(str)]
    test_doms_v2 = [extract_registered_domain(u, extractor) for u in df_ph_test_v2["url"].astype(str)]
    disjoint_test_mask_v1 = np.array([d not in ph_train_domains for d in test_doms_v1], dtype=bool)
    disjoint_test_mask_v2 = np.array([d not in ph_train_domains for d in test_doms_v2], dtype=bool)

    # Load dev set (fresh_headline_balanced.csv) and PhiUSIIL features
    df_dev = pd.read_csv(dev_csv)
    df_dev_v1, X_dev_v1, _ = _extract_unique_cached(df_dev, use_v2=False)
    df_dev_v2, X_dev_v2, _ = _extract_unique_cached(df_dev, use_v2=True)
    dev_doms_v1 = [extract_registered_domain(u, extractor) for u in df_dev_v1["url"].astype(str)]
    dev_doms_v2 = [extract_registered_domain(u, extractor) for u in df_dev_v2["url"].astype(str)]

    df_phi_all_v1, X_phi_all_v1, _ = _extract_unique_cached(df_phi, use_v2=False)
    df_phi_all_v2, X_phi_all_v2, _ = _extract_unique_cached(df_phi, use_v2=True)
    df_phi_unsamp_v1, X_phi_unsamp_v1, _ = _extract_unique_cached(df_phi_unsampled, use_v2=False)
    df_phi_unsamp_v2, X_phi_unsamp_v2, _ = _extract_unique_cached(df_phi_unsampled, use_v2=True)

    home_domains = df_dev[df_dev["sub_type"] == "legit_homepage"]["domain"].tolist()

    variant_specs = [
        ("v2a", pipe_v2a, False, ph_train_domains, val_v2a),
        ("v2b", pipe_v2b, False, ph_train_domains | phi_sampled_domains, val_v2b),
        ("v2c", pipe_v2c, True, ph_train_domains, val_v2c),
        ("v2d", pipe_v2d, True, ph_train_domains | phi_sampled_domains, val_v2d),
    ]

    phresh_all_eval: Dict[str, Any] = {}
    phresh_disj_eval: Dict[str, Any] = {}
    phiusiil_eval: Dict[str, Any] = {}
    dev_eval: Dict[str, Any] = {}
    format_grid_eval: Dict[str, Any] = {}
    val_f1s: Dict[str, Any] = {}
    base_rate_calcs: Dict[str, Any] = {}

    for v_name, pipe, use_v2, train_dom_set, val_m in variant_specs:
        X_t = X_ph_test_v2 if use_v2 else X_ph_test_v1
        y_t = (df_ph_test_v2 if use_v2 else df_ph_test_v1)["y"].values
        d_mask = disjoint_test_mask_v2 if use_v2 else disjoint_test_mask_v1

        probs_t = pipe.predict_proba(X_t)[:, 1]
        m_all = compute_binary_metrics(y_t, probs_t, threshold=THRESHOLD)
        m_disj = compute_binary_metrics(y_t[d_mask], probs_t[d_mask], threshold=THRESHOLD)
        phresh_all_eval[v_name] = m_all
        phresh_disj_eval[v_name] = m_disj
        val_f1s[v_name] = val_m["f1_score"]
        base_rate_calcs[v_name] = compute_base_rate_precisions(m_all["recall"], m_all["fpr"])

        # PhiUSIIL: use unsampled holdout rows for v2b & v2d; all rows (+ unsampled reference) for v2a & v2c
        uses_phi = v_name in ("v2b", "v2d")
        if uses_phi and len(df_phi_unsamp_v1) > 0:
            df_p = df_phi_unsamp_v2 if use_v2 else df_phi_unsamp_v1
            X_p = X_phi_unsamp_v2 if use_v2 else X_phi_unsamp_v1
            phi_scope = "unsampled_holdout_not_in_training_sample"
        else:
            df_p = df_phi_all_v2 if use_v2 else df_phi_all_v1
            X_p = X_phi_all_v2 if use_v2 else X_phi_all_v1
            phi_scope = "all_phiusiil_rows (model not trained on PhiUSIIL)"

        p_probs = pipe.predict_proba(X_p)[:, 1]
        p_m = compute_binary_metrics(df_p["y"].values, p_probs, threshold=THRESHOLD)
        phiusiil_eval[v_name] = {
            "evaluation_scope": phi_scope,
            "benign_count": p_m["benign_count"],
            "phishing_count": p_m["phishing_count"],
            "benign_fpr": p_m["fpr"],
            "phishing_recall": p_m["recall"],
        }

        # Dev set (full and unseen domains not in any training data for this variant)
        df_d = df_dev_v2 if use_v2 else df_dev_v1
        X_d = X_dev_v2 if use_v2 else X_dev_v1
        d_doms = dev_doms_v2 if use_v2 else dev_doms_v1
        unseen_dev_mask = np.array([d not in train_dom_set for d in d_doms], dtype=bool)
        dev_eval[v_name] = {
            "full_set": evaluate_fresh_subset(df_d, X_d, pipe, threshold=THRESHOLD),
            "unseen_domains_not_in_any_training_data": evaluate_fresh_subset(
                df_d[unseen_dev_mask].reset_index(drop=True),
                X_d[unseen_dev_mask].reset_index(drop=True),
                pipe,
                threshold=THRESHOLD,
            ),
        }

        format_grid_eval[v_name] = evaluate_format_grid_variant(home_domains, pipe, use_v2=use_v2, threshold=THRESHOLD)

    selection = apply_selection_rule(phresh_disj_eval, dev_eval, format_grid_eval)

    # Anecdotes across all 4 variants + model_final
    anecdotes = []
    for u in ANECDOTE_URLS:
        f1_df = pd.DataFrame([extract_url_lexical_features(u)])[FEATURE_NAMES]
        f2_df = pd.DataFrame([extract_url_lexical_features_v2(u)])[FEATURE_NAMES_V2]
        anecdotes.append(
            {
                "url": u,
                "p_v2a": round(float(pipe_v2a.predict_proba(f1_df)[0, 1]), 6),
                "p_v2b": round(float(pipe_v2b.predict_proba(f1_df)[0, 1]), 6),
                "p_v2c": round(float(pipe_v2c.predict_proba(f2_df)[0, 1]), 6),
                "p_v2d": round(float(pipe_v2d.predict_proba(f2_df)[0, 1]), 6),
                "p_model_final": round(float(pipe_final.predict_proba(f1_df)[0, 1]), 6),
                "label_note": "anecdote (not a rate)",
            }
        )

    results = {
        "provenance": {
            "source_script": "src/phase7_variants.py",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "threshold": THRESHOLD,
            "dev_set_path": "data/fresh_feeds/fresh_headline_balanced.csv",
            "locked_test_read": False,
            "notes": [
                "Dev set (600 URLs) was used solely for variant evaluation and selection.",
                "Final claims will come only from the locked test set.",
                "No query-string benign URLs exist in any training data (PhreshPhish benign: 0.02%, PhiUSIIL benign: 0%).",
            ],
        },
        "training_mix_and_drops": {
            "phreshphish_fit_raw": int(n_fit_raw),
            "phreshphish_val_raw": int(n_val_raw),
            "phiusiil_sampled_for_v2b_v2d": {
                "benign": int(len(phi_ben_sample)),
                "phishing": int(len(phi_ph_sample)),
                "unsampled_benign": int((df_phi_unsampled["y"] == 0).sum()),
                "unsampled_phishing": int((df_phi_unsampled["y"] == 1).sum()),
            },
            "augmentation": aug_stats,
            "drops": {
                "phreshphish_fit_v1": drop_fit_v1,
                "phreshphish_val_v1": drop_val_v1,
                "phreshphish_test_v1": drop_test_v1,
                "phreshphish_fit_v2": drop_fit_v2,
                "phreshphish_val_v2": drop_val_v2,
                "phreshphish_test_v2": drop_test_v2,
                "mix_v1": drop_mix_v1,
                "mix_v2": drop_mix_v2,
            },
        },
        "phreshphish_val_f1": val_f1s,
        "phreshphish_test_all": phresh_all_eval,
        "phreshphish_test_domain_disjoint": phresh_disj_eval,
        "phiusiil_eval": phiusiil_eval,
        "dev_set_eval": dev_eval,
        "format_grid_eval": format_grid_eval,
        "base_rate_precision_calculations": base_rate_calcs,
        "selection_rule_result": selection,
        "anecdote_urls": anecdotes,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_variants_summary(results)
    print(f"\n[SUCCESS] Saved Phase 7 variants results to: {output_json}")
    return results


def print_variants_summary(r: Dict[str, Any]) -> None:
    def _pct(v: Optional[float]) -> str:
        return f"{v*100:6.2f}%" if v is not None else "   N/A"

    def _auc(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "   N/A"

    print("\n--- PhreshPhish Validation F1 & PhreshPhish Test (All vs Domain-Disjoint) ---")
    for name in ("v2a", "v2b", "v2c", "v2d"):
        ma = r["phreshphish_test_all"][name]
        md = r["phreshphish_test_domain_disjoint"][name]
        print(
            f"  {name}: Val F1={_pct(r['phreshphish_val_f1'][name])} | "
            f"Test All (N={ma['count']:,}) F1={_pct(ma['f1_score'])} Acc={_pct(ma['accuracy'])} "
            f"Rec={_pct(ma['recall'])} FPR={_pct(ma['fpr'])} AUC={_auc(ma['roc_auc'])} | "
            f"Test Disjoint (N={md['count']:,}) F1={_pct(md['f1_score'])} Rec={_pct(md['recall'])} FPR={_pct(md['fpr'])}"
        )

    print("\n--- PhiUSIIL Evaluation (Benign FPR & Phishing Recall) ---")
    for name in ("v2a", "v2b", "v2c", "v2d"):
        pm = r["phiusiil_eval"][name]
        print(
            f"  {name} [{pm['evaluation_scope']}]: benign(N={pm['benign_count']:,}) FPR={_pct(pm['benign_fpr'])} | "
            f"phishing(N={pm['phishing_count']:,}) Recall={_pct(pm['phishing_recall'])}"
        )

    print("\n--- Dev Set (600 URLs) Full vs Unseen Training Domains ---")
    for name in ("v2a", "v2b", "v2c", "v2d"):
        for sk in ("full_set", "unseen_domains_not_in_any_training_data"):
            sd = r["dev_set_eval"][name][sk]
            sz = sd["sizes"]
            ov = sd["overall"]
            print(
                f"  {name} [{sk}] N={sz['total']} (phish={sz['phishing']}, home={sz['legit_homepage']}, deep={sz['legit_deep_path']}): "
                f"F1={_pct(ov['f1_score'])} | PhishRec={_pct(sd['phishing_recall'])} | "
                f"HomeFPR={_pct(sd['homepage_fpr'])} | DeepFPR={_pct(sd['deep_path_fpr'])}"
            )

    print("\n--- Dev Homepage Format Grid (www. variants are constructed strings) ---")
    for name in ("v2a", "v2b", "v2c", "v2d"):
        fg = r["format_grid_eval"][name]
        parts = " | ".join(f"{k}: {_pct(v['fpr_at_050'])}" for k, v in fg.items())
        print(f"  {name}: {parts}")

    print("\n--- Assumed Base-Rate Precision Calculations (Calculation, Not Measurement) ---")
    for name in ("v2a", "v2b", "v2c", "v2d"):
        parts = " | ".join(f"{b['base_rate_pct']}={_pct(b['calculated_precision'])}" for b in r["base_rate_precision_calculations"][name])
        print(f"  {name}: {parts}")

    print("\n--- Pre-Registered Selection Rule ---")
    sel = r["selection_rule_result"]
    print(f"  {sel['message']}")
    for c in sel["candidates"]:
        print(
            f"    {c['variant']}: worst_fmt_FPR={_pct(c['worst_case_format_fpr'])}, "
            f"dev_recall={_pct(c['dev_phishing_recall'])}, "
            f"disjoint_F1={_pct(c['phreshphish_domain_disjoint_f1'])}, passes={c['passes_rule']}"
        )

    print("\n--- Public URL Anecdotes (Anecdotes Only) ---")
    for an in r["anecdote_urls"]:
        print(
            f"  {an['url']:50s} | v2a={_pct(an['p_v2a'])} | v2b={_pct(an['p_v2b'])} | "
            f"v2c={_pct(an['p_v2c'])} | v2d={_pct(an['p_v2d'])} | final={_pct(an['p_model_final'])}"
        )


def main() -> int:
    run_phase7_variants()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
