"""
Phase 7 Step 5, Part A (+ Addendum): Experiment v2 Variants 2 Chosen on Dev Data
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Variants evaluated (threshold 0.50, never tuned; early stopping on PhreshPhish val only):
  - v2d  : (existing saved model) features_v2 on v2d mix (no query URLs)
  - v2e  : features_v3 on v2d mix (no query URLs)
  - v2f  : features_v2 on v2d mix + capped benign query URLs (query sample weight 20)
  - v2f1 : features_v2 on v2d mix + capped benign query URLs (query sample weight 1)
  - v2g  : features_v3 on v2d mix + capped benign query URLs (query sample weight 20)
  - v2g1 : features_v3 on v2d mix + capped benign query URLs (query sample weight 1)

Benign query URLs for training come from `data/fresh_feeds/legit_query_urls_train.csv`,
excluding any registered domain appearing in the dev set (`fresh_headline_balanced.csv`
and `legit_query_urls_dev.csv`), capped deterministically to at most 2 URLs per
registered domain (`tldextract`, `include_psl_private_domains=True`) by SHA-256 hash.

Pre-registered selection rule (applied to all six variants v2d, v2e, v2f, v2f1, v2g, v2g1):
  Lowest mean of (dev homepage FPR, dev deep-path FPR, dev query FPR),
  subject to:
    - dev phishing recall >= 88%
    - PhreshPhish domain-disjoint F1 within 6 points of v2a
  Never relaxes the rule if no variant passes.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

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
from src.features_v2 import FEATURE_NAMES_V2, extract_url_lexical_features_v2
from src.features_v3 import FEATURE_NAMES_V3, extract_url_lexical_features_v3
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor
from src.phase7_v2a import (
    ANECDOTE_URLS,
    FRESH_HEADLINE_CSV,
    PHIUSIIL_CSV,
    PHRESHPHISH_TEST_PARQUET,
    PHRESHPHISH_TRAIN_PARQUET,
    THRESHOLD,
    compute_binary_metrics,
    evaluate_fresh_subset,
    get_models_dir,
    map_phreshphish_labels,
)
from src.phase7_variants import generate_format_augmentations

LEGIT_QUERY_TRAIN_CSV = BASE_DIR / "data" / "fresh_feeds" / "legit_query_urls_train.csv"
LEGIT_QUERY_DEV_CSV = BASE_DIR / "data" / "fresh_feeds" / "legit_query_urls_dev.csv"
RESULTS_VARIANTS2_JSON = BASE_DIR / "reports" / "phase7_variants2_results.json"

QUERY_SAMPLE_WEIGHT = 20.0
UNWEIGHTED_SAMPLE_WEIGHT = 1.0
MAX_QUERY_URLS_PER_DOMAIN = 2
VARIANTS_ORDER = ("v2d", "v2e", "v2f", "v2f1", "v2g", "v2g1")

_EXTRACTOR_MAP = {
    "v1": (extract_url_lexical_features, FEATURE_NAMES),
    "v2": (extract_url_lexical_features_v2, FEATURE_NAMES_V2),
    "v3": (extract_url_lexical_features_v3, FEATURE_NAMES_V3),
}


def _url_hash_key(url: str) -> Tuple[str, str]:
    return (hashlib.sha256(url.encode("utf-8")).hexdigest(), url)


def cap_query_urls_by_domain(
    df_query: pd.DataFrame,
    max_per_domain: int = MAX_QUERY_URLS_PER_DOMAIN,
    exclude_domains: Optional[Set[str]] = None,
    extractor=None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Deduplicate query URLs, optionally exclude registered domains present in
    `exclude_domains`, and deterministically keep at most `max_per_domain` URLs
    per registered domain (`tldextract`, `include_psl_private_domains=True`)
    ordered by SHA-256 hash of the URL.
    """
    ext = extractor or get_tld_extractor()
    excl = exclude_domains or set()

    raw_urls = df_query["url"].fillna("").astype(str).str.strip().tolist()
    raw_urls = [u for u in raw_urls if u]
    raw_rows = len(raw_urls)

    raw_dom_map: List[Tuple[str, str]] = []
    for u in raw_urls:
        dom = extract_registered_domain(u, ext)
        raw_dom_map.append((u, dom))
    raw_domains = len({d for _, d in raw_dom_map if d})

    # Deduplicate exact URL strings while tracking dev exclusions cleanly
    seen_urls: Set[str] = set()
    deduped: List[Tuple[str, str]] = []
    for u, dom in raw_dom_map:
        if u in seen_urls:
            continue
        seen_urls.add(u)
        if dom:
            deduped.append((u, dom))

    eligible_by_dom: Dict[str, List[str]] = {}
    excluded_dev_rows = 0
    for u, dom in deduped:
        if dom in excl:
            excluded_dev_rows += 1
            continue
        eligible_by_dom.setdefault(dom, []).append(u)

    before_cap_rows = sum(len(v) for v in eligible_by_dom.values())
    before_cap_domains = len(eligible_by_dom)

    capped_records: List[Dict[str, Any]] = []
    for dom in sorted(eligible_by_dom.keys()):
        chosen = sorted(eligible_by_dom[dom], key=_url_hash_key)[:max_per_domain]
        for u in chosen:
            capped_records.append(
                {
                    "url": u,
                    "label": "benign",
                    "y": 0,
                    "registered_domain": dom,
                }
            )

    df_out = pd.DataFrame(
        capped_records,
        columns=["url", "label", "y", "registered_domain"],
    )
    stats = {
        "raw_rows": int(raw_rows),
        "raw_domains": int(raw_domains),
        "unique_valid_url_rows": int(len(deduped)),
        "excluded_dev_domain_rows": int(excluded_dev_rows),
        "before_cap_rows": int(before_cap_rows),
        "before_cap_domains": int(before_cap_domains),
        "after_cap_rows": int(len(df_out)),
        "after_cap_domains": int(df_out["registered_domain"].nunique()) if len(df_out) > 0 else 0,
        "max_per_domain": int(max_per_domain),
    }
    return df_out, stats


def _extract_unique_cached_version(
    df: pd.DataFrame,
    extractor_version: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Extract 17 features using 'v1', 'v2', or 'v3' with a per-URL cache."""
    if extractor_version not in _EXTRACTOR_MAP:
        raise ValueError(f"Unknown extractor_version {extractor_version!r}")
    extractor_fn, cols = _EXTRACTOR_MAP[extractor_version]

    urls = df["url"].fillna("").astype(str).tolist()
    labels = (
        df["label"].fillna("").astype(str).tolist()
        if "label" in df.columns
        else ["benign"] * len(urls)
    )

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
    X_valid = pd.DataFrame(records, columns=cols)
    return df_valid, X_valid, {
        "dropped_total": int(dropped_total),
        "dropped_by_label": dropped_by_label,
        "examples": examples,
    }


def compute_weight_stats(
    mix_rows: int,
    query_rows: int,
    query_weight: float,
    query_domains: int,
    extractor_version: str,
) -> Dict[str, Any]:
    """Compute exact training weight breakdown for a variant."""
    base_weight_sum = float(mix_rows) * UNWEIGHTED_SAMPLE_WEIGHT
    query_weight_sum = float(query_rows) * float(query_weight)
    total_weight = base_weight_sum + query_weight_sum
    share = (query_weight_sum / total_weight) if total_weight > 0 else 0.0
    return {
        "extractor": f"features_{extractor_version}.py",
        "mix_rows": int(mix_rows),
        "query_rows": int(query_rows),
        "query_weight": float(query_weight) if query_rows > 0 else 0.0,
        "other_rows_weight": float(UNWEIGHTED_SAMPLE_WEIGHT),
        "query_domains": int(query_domains),
        "base_weight_sum": round(base_weight_sum, 4),
        "query_weight_sum": round(query_weight_sum, 4),
        "total_training_weight": round(total_weight, 4),
        "effective_query_weight_share": round(float(share), 8),
    }


def _train_xgb_weighted(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    sample_weight: Optional[np.ndarray],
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
    fit_kwargs: Dict[str, Any] = {"eval_set": [(X_val, y_val)], "verbose": False}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight
    clf.fit(X_fit, y_fit, **fit_kwargs)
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


def evaluate_query_dev(
    df_q_all: pd.DataFrame,
    df_q_cap: pd.DataFrame,
    extractor_version: str,
    pipeline: Pipeline,
    extractor,
    threshold: float = THRESHOLD,
) -> Dict[str, Any]:
    """Evaluate a pipeline on benign dev query URLs (both all URLs and <=2/domain capped)."""
    out: Dict[str, Any] = {}
    for scope_name, df_sub in (("all_urls", df_q_all), ("capped_2_per_domain", df_q_cap)):
        df_valid, X_valid, drops = _extract_unique_cached_version(df_sub, extractor_version)
        if len(df_valid) == 0:
            out[scope_name] = {
                "size": 0,
                "num_domains": 0,
                "fpr": None,
                "fp": 0,
                "tn": 0,
                "mean_p_phish": None,
                "dropped": drops["dropped_total"],
            }
            continue
        probs = pipeline.predict_proba(X_valid)[:, 1]
        preds = (probs >= threshold).astype(int)
        fp = int(np.sum(preds == 1))
        size = int(len(preds))
        if "registered_domain" in df_valid.columns:
            num_doms = int(df_valid["registered_domain"].nunique())
        else:
            num_doms = len({extract_registered_domain(u, extractor) for u in df_valid["url"].astype(str)})
        out[scope_name] = {
            "size": size,
            "num_domains": int(num_doms),
            "fpr": round(float(fp / size), 6),
            "fp": fp,
            "tn": int(size - fp),
            "mean_p_phish": round(float(np.mean(probs)), 6),
            "dropped": int(drops["dropped_total"]),
        }
    return out


def evaluate_format_grid_version(
    home_domains: List[str],
    pipeline: Pipeline,
    extractor_version: str,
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
        _, X_var, _ = _extract_unique_cached_version(df_tmp, extractor_version)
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


def apply_selection_rule_v2(
    phresh_disjoint_eval: Dict[str, Dict[str, Any]],
    dev_eval: Dict[str, Dict[str, Any]],
    dev_query_eval: Dict[str, Dict[str, Any]],
    variant_names: Iterable[str] = VARIANTS_ORDER,
    query_scope: str = "all_urls",
) -> Dict[str, Any]:
    """
    Pre-registered selection rule applied to all six variants:
      Lowest mean of (dev homepage FPR, dev deep-path FPR, dev query FPR),
      subject to:
        - dev phishing recall >= 88%
        - PhreshPhish domain-disjoint F1 within 6 points of v2a
      Never relaxes the rule if no variant passes.
    """
    if query_scope not in ("all_urls", "capped_2_per_domain"):
        raise ValueError(f"Unsupported query_scope: {query_scope!r}")

    v2a_disjoint_f1 = phresh_disjoint_eval["v2a"]["f1_score"]
    min_disjoint_f1 = round(float(v2a_disjoint_f1) - 0.06, 9)
    min_dev_recall = 0.88

    candidates: List[Dict[str, Any]] = []
    for name in variant_names:
        full_dev = dev_eval[name]["full_set"]
        home_fpr = full_dev["homepage_fpr"]
        deep_fpr = full_dev["deep_path_fpr"]
        q_all_fpr = dev_query_eval[name]["all_urls"]["fpr"]
        q_cap_fpr = dev_query_eval[name]["capped_2_per_domain"]["fpr"]

        mean_all = (
            round(float((home_fpr + deep_fpr + q_all_fpr) / 3.0), 6)
            if None not in (home_fpr, deep_fpr, q_all_fpr)
            else None
        )
        mean_cap = (
            round(float((home_fpr + deep_fpr + q_cap_fpr) / 3.0), 6)
            if None not in (home_fpr, deep_fpr, q_cap_fpr)
            else None
        )
        mean_primary = mean_all if query_scope == "all_urls" else mean_cap

        dev_recall = full_dev["phishing_recall"]
        disj_f1 = phresh_disjoint_eval[name]["f1_score"]
        passes_recall = (dev_recall is not None) and (dev_recall + 1e-12 >= min_dev_recall)
        passes_disjoint = (disj_f1 is not None) and (disj_f1 + 1e-12 >= min_disjoint_f1)
        passes = passes_recall and passes_disjoint and (mean_primary is not None)

        candidates.append(
            {
                "variant": name,
                "homepage_fpr": home_fpr,
                "deep_path_fpr": deep_fpr,
                "query_fpr_all": q_all_fpr,
                "query_fpr_capped_2": q_cap_fpr,
                "mean_3_fpr": mean_primary,
                "mean_3_fpr_all": mean_all,
                "mean_3_fpr_capped_2": mean_cap,
                "dev_phishing_recall": dev_recall,
                "phreshphish_domain_disjoint_f1": disj_f1,
                "disjoint_f1_delta_vs_v2a": round(float(disj_f1 - v2a_disjoint_f1), 6) if disj_f1 is not None else None,
                "passes_dev_recall_ge_88": bool(passes_recall),
                "passes_disjoint_f1_within_6pts_of_v2a": bool(passes_disjoint),
                "passes_rule": bool(passes),
            }
        )

    passing = [c for c in candidates if c["passes_rule"]]
    rule_desc = (
        f"Lowest mean of (homepage FPR, deep-path FPR, query FPR [{query_scope}]) on dev, "
        "subject to dev phishing recall >= 88% and PhreshPhish domain-disjoint F1 within 6 points of v2a."
    )
    if not passing:
        return {
            "rule_description": rule_desc,
            "query_scope_for_mean": query_scope,
            "v2a_domain_disjoint_f1": v2a_disjoint_f1,
            "min_allowed_domain_disjoint_f1": round(float(min_disjoint_f1), 6),
            "min_allowed_dev_recall": min_dev_recall,
            "candidates": candidates,
            "selected_variant": None,
            "status": "NO_VARIANT_PASSED",
            "message": "No variant passed the pre-registered selection rule; rule was NOT relaxed.",
        }

    passing.sort(
        key=lambda c: (
            c["mean_3_fpr"],
            -(c["phreshphish_domain_disjoint_f1"] or 0.0),
        )
    )
    winner = passing[0]
    return {
        "rule_description": rule_desc,
        "query_scope_for_mean": query_scope,
        "v2a_domain_disjoint_f1": v2a_disjoint_f1,
        "min_allowed_domain_disjoint_f1": round(float(min_disjoint_f1), 6),
        "min_allowed_dev_recall": min_dev_recall,
        "candidates": candidates,
        "selected_variant": winner["variant"],
        "status": "SELECTED",
        "message": (
            f"Selected {winner['variant']} with mean 3-subtype dev FPR "
            f"{winner['mean_3_fpr']*100:.2f}% "
            f"(home={winner['homepage_fpr']*100:.2f}%, deep={winner['deep_path_fpr']*100:.2f}%, "
            f"query[{query_scope}]={winner['query_fpr_all' if query_scope == 'all_urls' else 'query_fpr_capped_2']*100:.2f}%; "
            f"dev recall {winner['dev_phishing_recall']*100:.2f}%, "
            f"PhreshPhish domain-disjoint F1 {winner['phreshphish_domain_disjoint_f1']*100:.2f}%)."
        ),
    }


def _snapshot_protected_models(models_dir: Path) -> Dict[Path, Tuple[int, int]]:
    snaps: Dict[Path, Tuple[int, int]] = {}
    for fname in (
        "model.pkl",
        "model_final.pkl",
        "model_candidate.pkl",
        "model_v2a.pkl",
        "model_v2b.pkl",
        "model_v2c.pkl",
        "model_v2d.pkl",
    ):
        p = models_dir / fname
        if p.exists():
            st = p.stat()
            snaps[p] = (st.st_mtime_ns, st.st_size)
    return snaps


def run_phase7_variants2(
    train_parquet: Path = PHRESHPHISH_TRAIN_PARQUET,
    test_parquet: Path = PHRESHPHISH_TEST_PARQUET,
    phiusiil_csv: Path = PHIUSIIL_CSV,
    dev_csv: Path = FRESH_HEADLINE_CSV,
    query_train_csv: Path = LEGIT_QUERY_TRAIN_CSV,
    query_dev_csv: Path = LEGIT_QUERY_DEV_CSV,
    output_json: Path = RESULTS_VARIANTS2_JSON,
    enforce_phiusiil_counts: bool = True,
) -> Dict[str, Any]:
    print("=" * 112)
    print("PHASE 7 STEP 5 PART A (+ ADDENDUM): EXPERIMENT v2 VARIANTS 2 (v2d..v2g1) — DEV EVALUATION")
    print("=" * 112)

    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    protected_snaps = _snapshot_protected_models(models_dir)

    for req_name in ("model_v2a.pkl", "model_v2d.pkl"):
        req_path = models_dir / req_name
        assert req_path.exists(), f"Required existing baseline {req_path} not found!"

    pipe_v2a = joblib.load(models_dir / "model_v2a.pkl")["pipeline"]
    pipe_v2d = joblib.load(models_dir / "model_v2d.pkl")["pipeline"]
    final_path = models_dir / "model_final.pkl"
    pipe_final = joblib.load(final_path)["pipeline"] if final_path.exists() else None

    extractor = get_tld_extractor()

    # 1. Load dev sets (fresh_headline_balanced + legit_query_urls_dev) & compute dev registered domains
    df_dev = pd.read_csv(dev_csv)
    df_q_dev_raw = pd.read_csv(query_dev_csv)
    df_q_dev_raw["url"] = df_q_dev_raw["url"].fillna("").astype(str).str.strip()
    df_q_dev_raw = df_q_dev_raw[df_q_dev_raw["url"] != ""].reset_index(drop=True)
    df_q_dev_raw["label"] = "benign"
    df_q_dev_raw["y"] = 0
    df_q_dev_raw["registered_domain"] = [
        extract_registered_domain(u, extractor) for u in df_q_dev_raw["url"]
    ]
    df_q_dev_cap, q_dev_cap_stats = cap_query_urls_by_domain(
        df_q_dev_raw, max_per_domain=MAX_QUERY_URLS_PER_DOMAIN, exclude_domains=None, extractor=extractor
    )

    dev_dom_set: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_dev["url"].fillna("").astype(str)
    } | {d for d in df_q_dev_raw["registered_domain"] if d}
    dev_dom_set.discard("")

    # 2. Load and deterministically cap legit_query_urls_train.csv (excluding all dev registered domains)
    df_q_train_raw = pd.read_csv(query_train_csv)
    df_q_train_capped, q_train_cap_stats = cap_query_urls_by_domain(
        df_q_train_raw,
        max_per_domain=MAX_QUERY_URLS_PER_DOMAIN,
        exclude_domains=dev_dom_set,
        extractor=extractor,
    )
    print(
        f"Training query URLs ({query_train_csv.name}): "
        f"raw={q_train_cap_stats['raw_rows']} rows ({q_train_cap_stats['raw_domains']} domains) | "
        f"excluded_dev={q_train_cap_stats['excluded_dev_domain_rows']} | "
        f"before_cap={q_train_cap_stats['before_cap_rows']} rows ({q_train_cap_stats['before_cap_domains']} domains) | "
        f"after_cap={q_train_cap_stats['after_cap_rows']} rows ({q_train_cap_stats['after_cap_domains']} domains)"
    )

    # 3. Load PhreshPhish train/test and time-ordered 90% fit / 10% val split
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

    # 4. Load PhiUSIIL raw CSV; sample at most 100,000 rows per class (seed 42)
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
    df_phi_sampled = pd.concat([phi_ben_sample, phi_ph_sample], ignore_index=True)
    df_phi_unsampled = df_phi[~df_phi.index.isin(sampled_idx)].reset_index(drop=True)

    # Base fit mix = v2d mix (PhreshPhish fit + PhiUSIIL <=100k/class + format augmentation on fit side)
    df_mix_base = pd.concat(
        [df_ph_fit_raw[["url", "label", "y"]], df_phi_sampled[["url", "label", "y"]]],
        ignore_index=True,
    )
    df_mix_aug, aug_stats = generate_format_augmentations(df_mix_base)

    # 5. Extract features (v2 & v3 on mix/val/test/query, v1 on test for v2a disjoint reference)
    df_ph_val_v2, X_ph_val_v2, drop_val_v2 = _extract_unique_cached_version(df_ph_val_raw, "v2")
    df_ph_val_v3, X_ph_val_v3, drop_val_v3 = _extract_unique_cached_version(df_ph_val_raw, "v3")

    df_ph_test_v1, X_ph_test_v1, drop_test_v1 = _extract_unique_cached_version(df_ph_test_raw, "v1")
    df_ph_test_v2, X_ph_test_v2, drop_test_v2 = _extract_unique_cached_version(df_ph_test_raw, "v2")
    df_ph_test_v3, X_ph_test_v3, drop_test_v3 = _extract_unique_cached_version(df_ph_test_raw, "v3")

    df_mix_v2, X_mix_v2, drop_mix_v2 = _extract_unique_cached_version(df_mix_aug, "v2")
    df_mix_v3, X_mix_v3, drop_mix_v3 = _extract_unique_cached_version(df_mix_aug, "v3")

    df_q_tr_v2, X_q_tr_v2, drop_q_tr_v2 = _extract_unique_cached_version(df_q_train_capped, "v2")
    df_q_tr_v3, X_q_tr_v3, drop_q_tr_v3 = _extract_unique_cached_version(df_q_train_capped, "v3")

    # 6. Train v2e, v2f, v2g, v2f1, v2g1 and compute per-variant sample weight breakdown
    val_v2d = compute_binary_metrics(
        df_ph_val_v2["y"].values, pipe_v2d.predict_proba(X_ph_val_v2)[:, 1], threshold=THRESHOLD
    )

    weight_stats: Dict[str, Any] = {
        "v2d": compute_weight_stats(
            mix_rows=len(df_mix_v2), query_rows=0, query_weight=0.0, query_domains=0, extractor_version="v2"
        )
    }

    # Build augmented+query matrices
    X_mixq_v2 = pd.concat([X_mix_v2, X_q_tr_v2], ignore_index=True) if len(X_q_tr_v2) > 0 else X_mix_v2
    y_mixq_v2 = np.concatenate([df_mix_v2["y"].values, df_q_tr_v2["y"].values]) if len(df_q_tr_v2) > 0 else df_mix_v2["y"].values

    X_mixq_v3 = pd.concat([X_mix_v3, X_q_tr_v3], ignore_index=True) if len(X_q_tr_v3) > 0 else X_mix_v3
    y_mixq_v3 = np.concatenate([df_mix_v3["y"].values, df_q_tr_v3["y"].values]) if len(df_q_tr_v3) > 0 else df_mix_v3["y"].values

    q_doms_v2 = int(df_q_tr_v2["registered_domain"].nunique()) if len(df_q_tr_v2) > 0 else 0
    q_doms_v3 = int(df_q_tr_v3["registered_domain"].nunique()) if len(df_q_tr_v3) > 0 else 0

    train_jobs = [
        (
            "v2e",
            "v3",
            X_mix_v3,
            df_mix_v3["y"].values,
            0,
            0.0,
            0,
            X_ph_val_v3,
            df_ph_val_v3["y"].values,
            "XGBoost_v2e_CanonV3_Mix_Aug_NoQuery",
            models_dir / "model_v2e.pkl",
        ),
        (
            "v2f",
            "v2",
            X_mixq_v2,
            y_mixq_v2,
            len(df_q_tr_v2),
            QUERY_SAMPLE_WEIGHT,
            q_doms_v2,
            X_ph_val_v2,
            df_ph_val_v2["y"].values,
            "XGBoost_v2f_CanonV2_Mix_Aug_QueryW20",
            models_dir / "model_v2f.pkl",
        ),
        (
            "v2f1",
            "v2",
            X_mixq_v2,
            y_mixq_v2,
            len(df_q_tr_v2),
            UNWEIGHTED_SAMPLE_WEIGHT,
            q_doms_v2,
            X_ph_val_v2,
            df_ph_val_v2["y"].values,
            "XGBoost_v2f1_CanonV2_Mix_Aug_QueryW1",
            models_dir / "model_v2f1.pkl",
        ),
        (
            "v2g",
            "v3",
            X_mixq_v3,
            y_mixq_v3,
            len(df_q_tr_v3),
            QUERY_SAMPLE_WEIGHT,
            q_doms_v3,
            X_ph_val_v3,
            df_ph_val_v3["y"].values,
            "XGBoost_v2g_CanonV3_Mix_Aug_QueryW20",
            models_dir / "model_v2g.pkl",
        ),
        (
            "v2g1",
            "v3",
            X_mixq_v3,
            y_mixq_v3,
            len(df_q_tr_v3),
            UNWEIGHTED_SAMPLE_WEIGHT,
            q_doms_v3,
            X_ph_val_v3,
            df_ph_val_v3["y"].values,
            "XGBoost_v2g1_CanonV3_Mix_Aug_QueryW1",
            models_dir / "model_v2g1.pkl",
        ),
    ]

    trained_pipes: Dict[str, Pipeline] = {"v2d": pipe_v2d}
    val_metrics_map: Dict[str, Dict[str, Any]] = {"v2d": val_v2d}

    print("\n--- Training Variants & Sample Weight Breakdown ---")
    for v_name, ext_ver, X_f, y_f, n_q, q_w, q_d, X_v, y_v, m_name, save_path in train_jobs:
        n_base = len(X_f) - n_q
        w_stat = compute_weight_stats(n_base, n_q, q_w, q_d, ext_ver)
        weight_stats[v_name] = w_stat
        sw = None
        if n_q > 0:
            sw = np.concatenate(
                [
                    np.full(n_base, UNWEIGHTED_SAMPLE_WEIGHT, dtype=float),
                    np.full(n_q, float(q_w), dtype=float),
                ]
            )
        print(
            f"  {v_name} ({w_stat['extractor']}): mix_rows={w_stat['mix_rows']:,}, "
            f"query_rows={w_stat['query_rows']:,}, query_weight={w_stat['query_weight']:.0f}, "
            f"query_domains={w_stat['query_domains']}, "
            f"effective_query_weight_share={w_stat['effective_query_weight_share']*100:.2f}%"
        )
        pipe, val_m = _train_xgb_weighted(
            X_fit=X_f,
            y_fit=y_f,
            sample_weight=sw,
            X_val=X_v,
            y_val=y_v,
            model_name=m_name,
            save_path=save_path,
            metadata={"weight_stats": w_stat, "query_capping": q_train_cap_stats},
        )
        trained_pipes[v_name] = pipe
        val_metrics_map[v_name] = val_m

    # Verify protected existing models remained untouched
    for p, before_stat in protected_snaps.items():
        after_stat = (p.stat().st_mtime_ns, p.stat().st_size)
        assert after_stat == before_stat, f"Protected model {p} was unexpectedly modified!"

    # 7. Registered-domain sets & shared evaluation datasets
    ph_train_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_ph_train_raw["url"].astype(str)
    }
    phi_sampled_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_phi_sampled["url"].astype(str)
    }
    q_train_domains: Set[str] = set(df_q_train_capped["registered_domain"].tolist())

    test_doms_v1 = [extract_registered_domain(u, extractor) for u in df_ph_test_v1["url"].astype(str)]
    test_doms_v2 = [extract_registered_domain(u, extractor) for u in df_ph_test_v2["url"].astype(str)]
    test_doms_v3 = [extract_registered_domain(u, extractor) for u in df_ph_test_v3["url"].astype(str)]
    disj_mask_v1 = np.array([d not in ph_train_domains for d in test_doms_v1], dtype=bool)
    disj_mask_v2 = np.array([d not in ph_train_domains for d in test_doms_v2], dtype=bool)
    disj_mask_v3 = np.array([d not in ph_train_domains for d in test_doms_v3], dtype=bool)

    df_dev_v2, X_dev_v2, _ = _extract_unique_cached_version(df_dev, "v2")
    df_dev_v3, X_dev_v3, _ = _extract_unique_cached_version(df_dev, "v3")
    dev_doms_v2 = [extract_registered_domain(u, extractor) for u in df_dev_v2["url"].astype(str)]
    dev_doms_v3 = [extract_registered_domain(u, extractor) for u in df_dev_v3["url"].astype(str)]

    df_phi_eval_base = df_phi_unsampled if len(df_phi_unsampled) > 0 else df_phi
    phi_scope = "unsampled_holdout_not_in_training_sample" if len(df_phi_unsampled) > 0 else "all_phiusiil_rows"
    df_phi_v2, X_phi_v2, _ = _extract_unique_cached_version(df_phi_eval_base, "v2")
    df_phi_v3, X_phi_v3, _ = _extract_unique_cached_version(df_phi_eval_base, "v3")

    home_domains = df_dev[df_dev["sub_type"] == "legit_homepage"]["domain"].tolist()

    # v2a PhreshPhish test reference (all & domain-disjoint) for the 6-point comparison
    probs_v2a_test = pipe_v2a.predict_proba(X_ph_test_v1)[:, 1]
    phresh_all_eval: Dict[str, Any] = {
        "v2a": compute_binary_metrics(df_ph_test_v1["y"].values, probs_v2a_test, threshold=THRESHOLD)
    }
    phresh_disj_eval: Dict[str, Any] = {
        "v2a": compute_binary_metrics(
            df_ph_test_v1["y"].values[disj_mask_v1], probs_v2a_test[disj_mask_v1], threshold=THRESHOLD
        )
    }

    phiusiil_eval: Dict[str, Any] = {}
    dev_eval: Dict[str, Any] = {}
    dev_query_eval: Dict[str, Any] = {}
    format_grid_eval: Dict[str, Any] = {}
    val_f1s: Dict[str, Any] = {}

    variant_eval_specs = [
        ("v2d", "v2", ph_train_domains | phi_sampled_domains),
        ("v2e", "v3", ph_train_domains | phi_sampled_domains),
        ("v2f", "v2", ph_train_domains | phi_sampled_domains | q_train_domains),
        ("v2f1", "v2", ph_train_domains | phi_sampled_domains | q_train_domains),
        ("v2g", "v3", ph_train_domains | phi_sampled_domains | q_train_domains),
        ("v2g1", "v3", ph_train_domains | phi_sampled_domains | q_train_domains),
    ]

    for v_name, ext_ver, train_dom_set in variant_eval_specs:
        pipe = trained_pipes[v_name]
        val_f1s[v_name] = val_metrics_map[v_name]["f1_score"]

        # PhreshPhish test
        X_t = X_ph_test_v3 if ext_ver == "v3" else X_ph_test_v2
        y_t = (df_ph_test_v3 if ext_ver == "v3" else df_ph_test_v2)["y"].values
        d_mask = disj_mask_v3 if ext_ver == "v3" else disj_mask_v2
        probs_t = pipe.predict_proba(X_t)[:, 1]
        phresh_all_eval[v_name] = compute_binary_metrics(y_t, probs_t, threshold=THRESHOLD)
        phresh_disj_eval[v_name] = compute_binary_metrics(y_t[d_mask], probs_t[d_mask], threshold=THRESHOLD)

        # PhiUSIIL holdout
        df_p = df_phi_v3 if ext_ver == "v3" else df_phi_v2
        X_p = X_phi_v3 if ext_ver == "v3" else X_phi_v2
        p_probs = pipe.predict_proba(X_p)[:, 1]
        p_m = compute_binary_metrics(df_p["y"].values, p_probs, threshold=THRESHOLD)
        phiusiil_eval[v_name] = {
            "evaluation_scope": phi_scope,
            "benign_count": p_m["benign_count"],
            "phishing_count": p_m["phishing_count"],
            "benign_fpr": p_m["fpr"],
            "phishing_recall": p_m["recall"],
        }

        # Dev 600 set
        df_d = df_dev_v3 if ext_ver == "v3" else df_dev_v2
        X_d = X_dev_v3 if ext_ver == "v3" else X_dev_v2
        d_doms = dev_doms_v3 if ext_ver == "v3" else dev_doms_v2
        unseen_mask = np.array([d not in train_dom_set for d in d_doms], dtype=bool)
        dev_eval[v_name] = {
            "full_set": evaluate_fresh_subset(df_d, X_d, pipe, threshold=THRESHOLD),
            "unseen_domains_not_in_any_training_data": evaluate_fresh_subset(
                df_d[unseen_mask].reset_index(drop=True),
                X_d[unseen_mask].reset_index(drop=True),
                pipe,
                threshold=THRESHOLD,
            ),
        }

        # Dev query subtype (all URLs & capped <=2 per domain)
        dev_query_eval[v_name] = evaluate_query_dev(
            df_q_dev_raw, df_q_dev_cap, ext_ver, pipe, extractor=extractor, threshold=THRESHOLD
        )

        # 4-format grid on dev homepage domains
        format_grid_eval[v_name] = evaluate_format_grid_version(
            home_domains, pipe, extractor_version=ext_ver, threshold=THRESHOLD
        )

    # 8. Pre-registered selection rule across all six variants
    selection = apply_selection_rule_v2(phresh_disj_eval, dev_eval, dev_query_eval, variant_names=VARIANTS_ORDER)

    # 9. Public URL anecdotes (labelled explicitly as anecdotes)
    anecdotes: List[Dict[str, Any]] = []
    for u in ANECDOTE_URLS:
        f1_df = pd.DataFrame([extract_url_lexical_features(u)])[FEATURE_NAMES]
        f2_df = pd.DataFrame([extract_url_lexical_features_v2(u)])[FEATURE_NAMES_V2]
        f3_df = pd.DataFrame([extract_url_lexical_features_v3(u)])[FEATURE_NAMES_V3]
        row: Dict[str, Any] = {
            "url": u,
            "p_v2d": round(float(trained_pipes["v2d"].predict_proba(f2_df)[0, 1]), 6),
            "p_v2e": round(float(trained_pipes["v2e"].predict_proba(f3_df)[0, 1]), 6),
            "p_v2f": round(float(trained_pipes["v2f"].predict_proba(f2_df)[0, 1]), 6),
            "p_v2f1": round(float(trained_pipes["v2f1"].predict_proba(f2_df)[0, 1]), 6),
            "p_v2g": round(float(trained_pipes["v2g"].predict_proba(f3_df)[0, 1]), 6),
            "p_v2g1": round(float(trained_pipes["v2g1"].predict_proba(f3_df)[0, 1]), 6),
            "p_model_final": round(float(pipe_final.predict_proba(f1_df)[0, 1]), 6) if pipe_final is not None else None,
            "label_note": "anecdote (not a rate)",
        }
        anecdotes.append(row)

    results: Dict[str, Any] = {
        "provenance": {
            "source_script": "src/phase7_variants2.py",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "threshold": THRESHOLD,
            "dev_set_path": "data/fresh_feeds/fresh_headline_balanced.csv",
            "dev_query_path": "data/fresh_feeds/legit_query_urls_dev.csv",
            "train_query_path": "data/fresh_feeds/legit_query_urls_train.csv",
            "locked_test_read": False,
            "fixed_query_weights": {"v2f": QUERY_SAMPLE_WEIGHT, "v2g": QUERY_SAMPLE_WEIGHT, "v2f1": UNWEIGHTED_SAMPLE_WEIGHT, "v2g1": UNWEIGHTED_SAMPLE_WEIGHT},
            "notes": [
                "Dev set (fresh_headline_balanced.csv + legit_query_urls_dev.csv) was used solely for variant evaluation and selection.",
                "Query sample weights 20 and 1 were fixed in advance and never tuned.",
                "Final claims will come only from the locked test set.",
            ],
        },
        "training_mix_and_capping": {
            "phreshphish_fit_raw": int(n_fit_raw),
            "phreshphish_val_raw": int(n_val_raw),
            "phiusiil_sampled": {
                "benign": int(len(phi_ben_sample)),
                "phishing": int(len(phi_ph_sample)),
                "unsampled_benign": int((df_phi_unsampled["y"] == 0).sum()),
                "unsampled_phishing": int((df_phi_unsampled["y"] == 1).sum()),
            },
            "augmentation": aug_stats,
            "query_capping_train": q_train_cap_stats,
            "query_capping_dev": q_dev_cap_stats,
            "variant_training_weights": weight_stats,
            "drops": {
                "phreshphish_val_v2": drop_val_v2,
                "phreshphish_val_v3": drop_val_v3,
                "phreshphish_test_v1": drop_test_v1,
                "phreshphish_test_v2": drop_test_v2,
                "phreshphish_test_v3": drop_test_v3,
                "mix_v2": drop_mix_v2,
                "mix_v3": drop_mix_v3,
                "query_train_v2": drop_q_tr_v2,
                "query_train_v3": drop_q_tr_v3,
            },
        },
        "chosen_variant": selection["selected_variant"],
        "phreshphish_val_f1": val_f1s,
        "phreshphish_test_all": phresh_all_eval,
        "phreshphish_test_domain_disjoint": phresh_disj_eval,
        "phiusiil_eval": phiusiil_eval,
        "dev_set_eval": dev_eval,
        "dev_query_eval": dev_query_eval,
        "format_grid_eval": format_grid_eval,
        "selection_rule_result": selection,
        "anecdote_urls": anecdotes,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_variants2_summary(results)
    print(f"\n[SUCCESS] Saved Phase 7 variants 2 results to: {output_json}")
    return results


def print_variants2_summary(r: Dict[str, Any]) -> None:
    def _pct(v: Optional[float]) -> str:
        return f"{v*100:6.2f}%" if v is not None else "   N/A"

    def _auc(v: Optional[float]) -> str:
        return f"{v:.4f}" if v is not None else "   N/A"

    print("\n--- Dev Table & Pre-Registered Selection Rule (All 6 Variants) ---")
    sel = r["selection_rule_result"]
    print(f"  Rule: {sel['rule_description']}")
    print(f"  Outcome: {sel['message']} | chosen_variant={sel['selected_variant']}")
    print(
        "  Variant | Extractor | QWeight | HomeFPR | DeepFPR | Q_AllFPR | Q_CapFPR | Mean3FPR | "
        "PhishRec (>=88%) | DisjF1 (vs v2a -6pt) | Overall"
    )
    weights = r["training_mix_and_capping"]["variant_training_weights"]
    for c in sel["candidates"]:
        v = c["variant"]
        ws = weights[v]
        rec_flag = "PASS" if c["passes_dev_recall_ge_88"] else "FAIL"
        disj_flag = "PASS" if c["passes_disjoint_f1_within_6pts_of_v2a"] else "FAIL"
        ov_flag = "PASS" if c["passes_rule"] else "FAIL"
        print(
            f"  {v:7s} | {ws['extractor']:14s} | {ws['query_weight']:7.0f} | "
            f"{_pct(c['homepage_fpr'])} | {_pct(c['deep_path_fpr'])} | "
            f"{_pct(c['query_fpr_all'])} | {_pct(c['query_fpr_capped_2'])} | "
            f"{_pct(c['mean_3_fpr'])} | {_pct(c['dev_phishing_recall'])} ({rec_flag}) | "
            f"{_pct(c['phreshphish_domain_disjoint_f1'])} ({disj_flag}) | {ov_flag}"
        )

    print("\n--- Dev Query Subtype Details (all_urls vs capped_2_per_domain) ---")
    for v in VARIANTS_ORDER:
        qa = r["dev_query_eval"][v]["all_urls"]
        qc = r["dev_query_eval"][v]["capped_2_per_domain"]
        print(
            f"  {v:5s}: all(N={qa['size']}, doms={qa['num_domains']}) FPR={_pct(qa['fpr'])} | "
            f"capped2(N={qc['size']}, doms={qc['num_domains']}) FPR={_pct(qc['fpr'])}"
        )

    print("\n--- Dev Homepage 4-Format Grid (www. variants are constructed strings) ---")
    for v in VARIANTS_ORDER:
        fg = r["format_grid_eval"][v]
        parts = " | ".join(f"{k}: {_pct(val['fpr_at_050'])}" for k, val in fg.items())
        print(f"  {v:5s}: {parts}")

    print("\n--- PhreshPhish Validation F1 & PhreshPhish Test (All vs Domain-Disjoint) ---")
    for v in ("v2a",) + VARIANTS_ORDER:
        ma = r["phreshphish_test_all"][v]
        md = r["phreshphish_test_domain_disjoint"][v]
        vf1 = _pct(r["phreshphish_val_f1"].get(v)) if v != "v2a" else "  (ref)"
        print(
            f"  {v:5s}: Val F1={vf1} | "
            f"Test All (N={ma['count']:,}) F1={_pct(ma['f1_score'])} AUC={_auc(ma['roc_auc'])} FPR={_pct(ma['fpr'])} | "
            f"Disjoint (N={md['count']:,}) F1={_pct(md['f1_score'])} Rec={_pct(md['recall'])} FPR={_pct(md['fpr'])}"
        )

    print("\n--- PhiUSIIL Holdout Evaluation ---")
    for v in VARIANTS_ORDER:
        pm = r["phiusiil_eval"][v]
        print(
            f"  {v:5s} [{pm['evaluation_scope']}]: benign(N={pm['benign_count']:,}) FPR={_pct(pm['benign_fpr'])} | "
            f"phishing(N={pm['phishing_count']:,}) Recall={_pct(pm['phishing_recall'])}"
        )

    print("\n--- Public URL Anecdotes (Anecdotes Only) ---")
    for an in r["anecdote_urls"]:
        print(
            f"  {an['url']:48s} | v2d={_pct(an['p_v2d'])} | v2e={_pct(an['p_v2e'])} | "
            f"v2f={_pct(an['p_v2f'])} | v2f1={_pct(an['p_v2f1'])} | "
            f"v2g={_pct(an['p_v2g'])} | v2g1={_pct(an['p_v2g1'])}"
        )


def main() -> int:
    run_phase7_variants2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
