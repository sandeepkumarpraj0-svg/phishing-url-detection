"""
Phase 7 Step 5, Part B: Single-Run Locked Test Set Evaluation
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Strictly runs ONCE against `reports/phase7_locked_eval.json`:
  - Refuses to run if `reports/phase7_locked_eval.json` already exists.
  - Even with `--force`, NEVER overwrites an existing file; writes only to a
    differently named rerun file with a loud warning.
  - Verifies SHA-256 of `data/locked/locked_test_urls.csv` matches `data/locked/MANIFEST.json`.
  - Asserts zero registered-domain overlap (`tldextract`, `include_psl_private_domains=True`)
    with PhreshPhish train/test, PhiUSIIL, dev set, or `data/fresh_feeds/legit_query_urls_*.csv`.
  - Evaluates ONLY `chosen_variant` from `reports/phase7_variants2_results.json` (no CLI model flag)
    alongside labelled references (`v2d`, `v2e`, `v2a`, `model_final.pkl`).
  - Threshold 0.50 (never tuned). Reports point estimates, sample sizes, domain counts,
    and 2,000-resample 95% bootstrap intervals (seed 42; domains resampled for legit subtypes,
    URLs resampled for phishing), plus overall legit FPR and base-rate precision calculations.
  - Pre-registered criteria (written to JSON before model evaluation):
      phishing recall >= 85%, homepage FPR <= 10%, deep-path FPR <= 25%, query FPR <= 30%.
    Subtypes with < 40 domains are flagged "indicative only".
    If any criterion fails, `model_final.pkl` stays in the app and the result is reported as-is.
  - Never prints individual rows, URLs, or domains from the locked test file.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import FEATURE_NAMES, extract_url_lexical_features
from src.features_v2 import FEATURE_NAMES_V2, extract_url_lexical_features_v2
from src.features_v3 import FEATURE_NAMES_V3, extract_url_lexical_features_v3
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor
from src.phase7_v2a import (
    FRESH_HEADLINE_CSV,
    PHIUSIIL_CSV,
    PHRESHPHISH_TEST_PARQUET,
    PHRESHPHISH_TRAIN_PARQUET,
    THRESHOLD,
    compute_base_rate_precisions,
    compute_binary_metrics,
    get_models_dir,
)

LOCKED_DIR = BASE_DIR / "data" / "locked"
FRESH_DIR = BASE_DIR / "data" / "fresh_feeds"
REPORTS_DIR = BASE_DIR / "reports"

DEFAULT_LOCKED_CSV = LOCKED_DIR / "locked_test_urls.csv"
DEFAULT_MANIFEST_JSON = LOCKED_DIR / "MANIFEST.json"
DEFAULT_VARIANTS2_JSON = REPORTS_DIR / "phase7_variants2_results.json"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase7_locked_eval.json"

MIN_DOMAINS_ADEQUATE = 40
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42

PRE_REGISTERED_CRITERIA: Dict[str, Any] = {
    "threshold": THRESHOLD,
    "judged_on": "point_estimates_of_chosen_variant",
    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "min_domains_adequate_per_subtype": MIN_DOMAINS_ADEQUATE,
    "rules": {
        "phishing_recall_min": 0.85,
        "homepage_fpr_max": 0.10,
        "deep_path_fpr_max": 0.25,
        "query_fpr_max": 0.30,
    },
    "failure_policy": (
        "If any criterion fails, models/model_final.pkl stays in the app and the result "
        "is reported as it is without tuning thresholds or relaxing criteria."
    ),
}

VARIANT_SPEC: Dict[str, Tuple[str, str]] = {
    "v2a": ("model_v2a.pkl", "v1"),
    "v2d": ("model_v2d.pkl", "v2"),
    "v2e": ("model_v2e.pkl", "v3"),
    "v2f": ("model_v2f.pkl", "v2"),
    "v2f1": ("model_v2f1.pkl", "v2"),
    "v2g": ("model_v2g.pkl", "v3"),
    "v2g1": ("model_v2g1.pkl", "v3"),
    "model_final": ("model_final.pkl", "v1"),
}

REFERENCE_MODELS = ("v2d", "v2e", "v2a", "model_final")

_EXTRACTORS = {
    "v1": (extract_url_lexical_features, FEATURE_NAMES, "features.py"),
    "v2": (extract_url_lexical_features_v2, FEATURE_NAMES_V2, "features_v2.py"),
    "v3": (extract_url_lexical_features_v3, FEATURE_NAMES_V3, "features_v3.py"),
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_output_path(output_json: Path, force: bool = False) -> Tuple[Path, bool]:
    """
    Enforce single-run guard:
      - If `output_json` does not exist: return `(output_json, False)`.
      - If `output_json` exists and `not force`: raise FileExistsError.
      - If `output_json` exists and `force`: NEVER overwrite `output_json`; pick a
        differently named rerun file in the same directory and print a loud warning.
    """
    if not output_json.exists():
        return output_json, False

    if not force:
        raise FileExistsError(
            f"Refusing to run: {output_json} already exists. "
            "Locked evaluation runs exactly once and will never overwrite this file."
        )

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = output_json.with_name(f"{output_json.stem}_force_{ts}{output_json.suffix}")
    counter = 1
    while candidate.exists():
        candidate = output_json.with_name(f"{output_json.stem}_force_{ts}_{counter}{output_json.suffix}")
        counter += 1

    print("!" * 96)
    print(f"LOUD WARNING: {output_json} ALREADY EXISTS! `--force` WILL NEVER OVERWRITE IT.")
    print(f"LOUD WARNING: Writing non-canonical rerun output to DIFFERENT file: {candidate}")
    print("!" * 96)
    return candidate, True


def verify_locked_manifest_sha(locked_csv: Path, manifest_json: Path) -> str:
    if not locked_csv.exists():
        raise FileNotFoundError(f"Missing locked CSV: {locked_csv}")
    if not manifest_json.exists():
        raise FileNotFoundError(f"Missing locked MANIFEST.json: {manifest_json}")

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    expected_sha = manifest.get("csv_sha256")
    if not expected_sha:
        raise ValueError(f"MANIFEST.json missing 'csv_sha256': {manifest_json}")

    actual_sha = _sha256_file(locked_csv)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {locked_csv}! "
            f"Expected {expected_sha} (from {manifest_json}), got {actual_sha}. Stopping."
        )
    return actual_sha


def assert_no_domain_overlap(
    locked_urls: List[str],
    phresh_train_pq: Path,
    phresh_test_pq: Path,
    phiusiil_csv: Path,
    dev_csv: Path,
    fresh_dir: Path,
    extractor,
) -> Dict[str, int]:
    """
    Assert that NO registered domain of `locked_urls` appears in PhreshPhish train/test,
    PhiUSIIL, dev set (fresh_headline_balanced + earlier non-locked OpenPhish snapshots),
    or data/fresh_feeds/legit_query_urls_*.csv. Never prints locked URLs or domains.
    """
    locked_domains = {extract_registered_domain(u, extractor) for u in locked_urls}
    locked_domains.discard("")

    ph_tr = pd.read_parquet(phresh_train_pq, columns=["url"])["url"].fillna("").astype(str)
    ph_te = pd.read_parquet(phresh_test_pq, columns=["url"])["url"].fillna("").astype(str)
    ph_domains = {extract_registered_domain(u, extractor) for u in ph_tr} | {
        extract_registered_domain(u, extractor) for u in ph_te
    }

    phi_u = pd.read_csv(phiusiil_csv, usecols=["URL"])["URL"].fillna("").astype(str)
    phi_domains = {extract_registered_domain(u, extractor) for u in phi_u}

    df_dev = pd.read_csv(dev_csv)
    dev_domains = {extract_registered_domain(u, extractor) for u in df_dev["url"].fillna("").astype(str)}
    for p in sorted(fresh_dir.glob("openphish_*.txt")):
        if "locked_test" in p.name.lower():
            continue
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            u = raw.strip()
            if u.lower().startswith(("http://", "https://")):
                dev_domains.add(extract_registered_domain(u, extractor))

    query_domains: Set[str] = set()
    for qp in sorted(fresh_dir.glob("legit_query_urls_*.csv")):
        df_q = pd.read_csv(qp)
        if "url" in df_q.columns:
            for u in df_q["url"].dropna().astype(str):
                query_domains.add(extract_registered_domain(u, extractor))

    for s in (ph_domains, phi_domains, dev_domains, query_domains):
        s.discard("")

    overlaps = {
        "phreshphish_train_or_test": len(locked_domains & ph_domains),
        "phiusiil": len(locked_domains & phi_domains),
        "dev_set": len(locked_domains & dev_domains),
        "fresh_legit_query_urls": len(locked_domains & query_domains),
    }
    bad = {k: v for k, v in overlaps.items() if v > 0}
    if bad:
        raise AssertionError(
            f"Zero-overlap guard failed: locked set registered domains overlap reference datasets: {bad}"
        )
    return overlaps


def bootstrap_rate_ci(
    indicators: np.ndarray,
    cluster_ids: Optional[List[str]] = None,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """
    Compute 95% percentile bootstrap CI (2,000 resamples, seed 42).
      - When `cluster_ids` is provided (legit subtypes / overall legit): resamples
        registered domains WITH replacement, keeping all URLs of each sampled domain.
      - When `cluster_ids` is None (phishing): resamples individual URLs with replacement.
    """
    ind = np.asarray(indicators, dtype=float)
    n_obs = len(ind)
    if n_obs == 0:
        return {"point_estimate": None, "ci_95_low": None, "ci_95_high": None}

    point = float(np.mean(ind))
    rng = np.random.default_rng(seed)

    if cluster_ids is None:
        n_groups = n_obs
        counts = np.ones(n_groups, dtype=float)
        positives = ind
    else:
        group_totals: Dict[str, int] = {}
        group_pos: Dict[str, float] = {}
        for cid, val in zip(cluster_ids, ind):
            group_totals[cid] = group_totals.get(cid, 0) + 1
            group_pos[cid] = group_pos.get(cid, 0.0) + float(val)
        keys = sorted(group_totals.keys())
        n_groups = len(keys)
        counts = np.array([group_totals[k] for k in keys], dtype=float)
        positives = np.array([group_pos[k] for k in keys], dtype=float)

    if n_groups == 0:
        return {"point_estimate": round(point, 6), "ci_95_low": round(point, 6), "ci_95_high": round(point, 6)}

    boot_rates = np.empty(n_resamples, dtype=float)
    batch_size = min(n_resamples, 500)
    for start in range(0, n_resamples, batch_size):
        bs = min(batch_size, n_resamples - start)
        idx = rng.integers(0, n_groups, size=(bs, n_groups))
        sum_pos = positives[idx].sum(axis=1)
        sum_cnt = counts[idx].sum(axis=1)
        boot_rates[start : start + bs] = sum_pos / sum_cnt

    low = float(np.percentile(boot_rates, 2.5))
    high = float(np.percentile(boot_rates, 97.5))
    return {
        "point_estimate": round(point, 6),
        "ci_95_low": round(low, 6),
        "ci_95_high": round(high, 6),
    }


def _extract_features_for_locked(
    df_locked: pd.DataFrame,
    extractor_version: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    fn, cols, _ = _EXTRACTORS[extractor_version]
    urls = df_locked["url"].fillna("").astype(str).tolist()
    labels = df_locked["label"].tolist()
    kept_idx: List[int] = []
    recs: List[Dict[str, Any]] = []
    dropped_total = 0
    dropped_by_subtype: Dict[str, int] = {}
    subtypes = df_locked["subtype"].astype(str).tolist()

    for idx, (u, st) in enumerate(zip(urls, subtypes)):
        try:
            recs.append(fn(u))
            kept_idx.append(idx)
        except Exception:
            dropped_total += 1
            dropped_by_subtype[st] = dropped_by_subtype.get(st, 0) + 1

    df_valid = df_locked.iloc[kept_idx].reset_index(drop=True)
    X_valid = pd.DataFrame(recs, columns=cols)
    return df_valid, X_valid, {
        "dropped_total": int(dropped_total),
        "dropped_by_subtype": dropped_by_subtype,
    }


def _evaluate_single_model_on_locked(
    model_key: str,
    role: str,
    pipeline,
    extractor_version: str,
    df_valid: pd.DataFrame,
    X_valid: pd.DataFrame,
    drops: Dict[str, Any],
    threshold: float = THRESHOLD,
) -> Dict[str, Any]:
    _, _, extractor_file = _EXTRACTORS[extractor_version]
    probs = pipeline.predict_proba(X_valid)[:, 1]
    preds = (probs >= threshold).astype(int)
    y_all = df_valid["label"].values.astype(int)
    subtypes = df_valid["subtype"].astype(str).values
    reg_doms = df_valid["reg_dom_checked"].astype(str).tolist()

    # Subtype evaluations
    sub_out: Dict[str, Any] = {}
    for st, metric_name, target_label, cluster_by_dom in (
        ("phishing", "recall", 1, False),
        ("homepage", "fpr", 1, True),
        ("deep_path", "fpr", 1, True),
        ("query", "fpr", 1, True),
    ):
        mask = subtypes == st
        size = int(mask.sum())
        st_doms = [d for d, m in zip(reg_doms, mask) if m]
        num_domains = len(set(st_doms))
        indicative = num_domains < MIN_DOMAINS_ADEQUATE

        if size == 0:
            sub_out[st] = {
                "metric": metric_name,
                "size": 0,
                "num_domains": 0,
                "indicative_only": True,
                "adequacy_note": "indicative only (< 40 domains)",
                "point_estimate": None,
                "ci_95_low": None,
                "ci_95_high": None,
                "positives_predicted": 0,
            }
            continue

        indicators = (preds[mask] == target_label).astype(float)
        boot = bootstrap_rate_ci(
            indicators,
            cluster_ids=st_doms if cluster_by_dom else None,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        sub_out[st] = {
            "metric": metric_name,
            "size": size,
            "num_domains": int(num_domains),
            "indicative_only": bool(indicative),
            "adequacy_note": "indicative only (< 40 domains)" if indicative else "adequate domains (>= 40 domains)",
            "point_estimate": boot["point_estimate"],
            "ci_95_low": boot["ci_95_low"],
            "ci_95_high": boot["ci_95_high"],
            "positives_predicted": int(np.sum(preds[mask] == 1)),
        }

    # Overall legit FPR (cluster-bootstrapped by domain across all benign rows)
    legit_mask = y_all == 0
    legit_size = int(legit_mask.sum())
    legit_doms = [d for d, m in zip(reg_doms, legit_mask) if m]
    legit_num_doms = len(set(legit_doms))
    legit_indicative = legit_num_doms < MIN_DOMAINS_ADEQUATE
    if legit_size > 0:
        legit_boot = bootstrap_rate_ci(
            (preds[legit_mask] == 1).astype(float),
            cluster_ids=legit_doms,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
    else:
        legit_boot = {"point_estimate": None, "ci_95_low": None, "ci_95_high": None}

    overall_legit = {
        "size": legit_size,
        "num_domains": int(legit_num_doms),
        "indicative_only": bool(legit_indicative),
        "adequacy_note": "indicative only (< 40 domains)" if legit_indicative else "adequate domains (>= 40 domains)",
        "fpr": legit_boot["point_estimate"],
        "ci_95_low": legit_boot["ci_95_low"],
        "ci_95_high": legit_boot["ci_95_high"],
        "fp": int(np.sum(preds[legit_mask] == 1)) if legit_size > 0 else 0,
    }

    # Base-rate precision calculations (labelled clearly as calculations)
    ph_recall = sub_out["phishing"]["point_estimate"]
    legit_fpr = overall_legit["fpr"]
    if ph_recall is not None and legit_fpr is not None:
        base_calcs = compute_base_rate_precisions(ph_recall, legit_fpr)
        for row in base_calcs:
            row["note"] = "calculation from locked TPR and overall legit FPR, not a direct measurement"
    else:
        base_calcs = []

    overall_binary = compute_binary_metrics(y_all, probs, threshold=threshold) if len(y_all) > 0 else {}

    return {
        "model_key": model_key,
        "role": role,
        "extractor": extractor_file,
        "drops": drops,
        "subtypes": sub_out,
        "overall_legit": overall_legit,
        "overall_binary_metrics": overall_binary,
        "base_rate_precision_calculations": base_calcs,
    }


def judge_pre_registered_criteria(eval_result: Dict[str, Any]) -> Dict[str, Any]:
    rules = PRE_REGISTERED_CRITERIA["rules"]
    subs = eval_result["subtypes"]

    ph_val = subs["phishing"]["point_estimate"]
    hm_val = subs["homepage"]["point_estimate"]
    dp_val = subs["deep_path"]["point_estimate"]
    q_val = subs["query"]["point_estimate"]

    checks = [
        {
            "criterion": "phishing_recall >= 85%",
            "measured": ph_val,
            "ci_95": [subs["phishing"]["ci_95_low"], subs["phishing"]["ci_95_high"]],
            "indicative_only": subs["phishing"]["indicative_only"],
            "limit": rules["phishing_recall_min"],
            "passed": bool((ph_val is not None) and (ph_val + 1e-12 >= rules["phishing_recall_min"])),
        },
        {
            "criterion": "homepage_fpr <= 10%",
            "measured": hm_val,
            "ci_95": [subs["homepage"]["ci_95_low"], subs["homepage"]["ci_95_high"]],
            "indicative_only": subs["homepage"]["indicative_only"],
            "limit": rules["homepage_fpr_max"],
            "passed": bool((hm_val is not None) and (hm_val - 1e-12 <= rules["homepage_fpr_max"])),
        },
        {
            "criterion": "deep_path_fpr <= 25%",
            "measured": dp_val,
            "ci_95": [subs["deep_path"]["ci_95_low"], subs["deep_path"]["ci_95_high"]],
            "indicative_only": subs["deep_path"]["indicative_only"],
            "limit": rules["deep_path_fpr_max"],
            "passed": bool((dp_val is not None) and (dp_val - 1e-12 <= rules["deep_path_fpr_max"])),
        },
        {
            "criterion": "query_fpr <= 30%",
            "measured": q_val,
            "ci_95": [subs["query"]["ci_95_low"], subs["query"]["ci_95_high"]],
            "indicative_only": subs["query"]["indicative_only"],
            "limit": rules["query_fpr_max"],
            "passed": bool((q_val is not None) and (q_val - 1e-12 <= rules["query_fpr_max"])),
        },
    ]

    all_passed = all(c["passed"] for c in checks)
    return {
        "all_criteria_passed": bool(all_passed),
        "checks": checks,
        "deployment_outcome": (
            "ALL_CRITERIA_PASSED"
            if all_passed
            else "CRITERIA_FAILED_KEEP_MODEL_FINAL_IN_APP"
        ),
        "governance_statement": (
            "All pre-registered locked-test criteria passed on point estimates."
            if all_passed
            else "At least one pre-registered criterion failed: model_final.pkl stays in the app and the result is reported as it is."
        ),
    }


def run_phase7_locked_eval(
    locked_csv: Path = DEFAULT_LOCKED_CSV,
    manifest_json: Path = DEFAULT_MANIFEST_JSON,
    variants2_json: Path = DEFAULT_VARIANTS2_JSON,
    phresh_train_pq: Path = PHRESHPHISH_TRAIN_PARQUET,
    phresh_test_pq: Path = PHRESHPHISH_TEST_PARQUET,
    phiusiil_csv: Path = PHIUSIIL_CSV,
    dev_csv: Path = FRESH_HEADLINE_CSV,
    fresh_dir: Path = FRESH_DIR,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    force: bool = False,
) -> Dict[str, Any]:
    # 1. Rerun guard (checked before touching anything)
    actual_out_json, used_force_redirect = resolve_output_path(output_json, force=force)

    # 2. Verify locked CSV SHA-256 against MANIFEST.json
    locked_sha256 = verify_locked_manifest_sha(locked_csv, manifest_json)

    # 3. Verify variants2 JSON & read chosen_variant strictly from file
    if not variants2_json.exists():
        raise FileNotFoundError(
            f"Missing dev results file {variants2_json}. Run `python src/phase7_variants2.py` first."
        )
    variants2_data = json.loads(variants2_json.read_text(encoding="utf-8"))
    if "chosen_variant" not in variants2_data:
        raise KeyError(f"{variants2_json} does not contain 'chosen_variant'.")
    chosen_variant = variants2_data["chosen_variant"]
    if chosen_variant is not None and chosen_variant not in VARIANT_SPEC:
        raise ValueError(f"Unsupported chosen_variant {chosen_variant!r} in {variants2_json}.")

    # 4. Assert zero registered-domain overlap between locked CSV and all reference datasets
    df_locked = pd.read_csv(locked_csv)
    extractor = get_tld_extractor()
    locked_urls = df_locked["url"].fillna("").astype(str).tolist()
    overlap_checks = assert_no_domain_overlap(
        locked_urls=locked_urls,
        phresh_train_pq=phresh_train_pq,
        phresh_test_pq=phresh_test_pq,
        phiusiil_csv=phiusiil_csv,
        dev_csv=dev_csv,
        fresh_dir=fresh_dir,
        extractor=extractor,
    )
    df_locked["reg_dom_checked"] = [extract_registered_domain(u, extractor) for u in locked_urls]

    # Check required model files exist BEFORE writing pre-evaluation criteria header
    models_dir = get_models_dir()
    models_to_load: List[Tuple[str, str]] = []
    if chosen_variant is not None:
        models_to_load.append((chosen_variant, "chosen"))
    for ref_key in REFERENCE_MODELS:
        models_to_load.append((ref_key, "reference (not chosen)"))

    loaded_pipes: Dict[str, Any] = {}
    for m_key, _ in models_to_load:
        fname, _ = VARIANT_SPEC[m_key]
        m_path = models_dir / fname
        if not m_path.exists():
            raise FileNotFoundError(f"Required model file not found: {m_path}")
        if m_key not in loaded_pipes:
            loaded_pipes[m_key] = joblib.load(m_path)["pipeline"]

    # 5. Write fixed pre-registered criteria to output JSON BEFORE evaluating any model
    pre_eval_record: Dict[str, Any] = {
        "provenance": {
            "source_script": "src/phase7_locked_eval.py",
            "status": "PRE_EVALUATION_CRITERIA_REGISTERED",
            "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "is_canonical_single_run": not used_force_redirect,
            "requested_output": str(output_json.name),
            "actual_output": str(actual_out_json.name),
            "locked_csv_sha256": locked_sha256,
            "chosen_variant_from_variants2_json": chosen_variant,
            "domain_overlap_checks": overlap_checks,
            "locked_total_rows": int(len(df_locked)),
        },
        "criteria_fixed_in_advance": PRE_REGISTERED_CRITERIA,
    }
    actual_out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(actual_out_json, "w", encoding="utf-8") as f:
        json.dump(pre_eval_record, f, indent=2)

    # 6. Cache extracted features per version (v1, v2, v3) and evaluate chosen + references
    needed_versions = {VARIANT_SPEC[m_key][1] for m_key, _ in models_to_load}
    extracted_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]] = {}
    for ver in sorted(needed_versions):
        extracted_cache[ver] = _extract_features_for_locked(df_locked, ver)

    chosen_eval: Optional[Dict[str, Any]] = None
    criteria_verdict: Dict[str, Any]
    if chosen_variant is not None:
        _, ext_ver = VARIANT_SPEC[chosen_variant]
        df_v, X_v, drops = extracted_cache[ext_ver]
        chosen_eval = _evaluate_single_model_on_locked(
            model_key=chosen_variant,
            role="chosen",
            pipeline=loaded_pipes[chosen_variant],
            extractor_version=ext_ver,
            df_valid=df_v,
            X_valid=X_v,
            drops=drops,
            threshold=THRESHOLD,
        )
        criteria_verdict = judge_pre_registered_criteria(chosen_eval)
    else:
        criteria_verdict = {
            "all_criteria_passed": False,
            "checks": [],
            "deployment_outcome": "NO_CHOSEN_VARIANT_KEEP_MODEL_FINAL_IN_APP",
            "governance_statement": (
                "No chosen_variant passed dev selection (chosen_variant is null); "
                "model_final.pkl stays in the app and the result is reported as it is."
            ),
        }

    reference_evals: Dict[str, Any] = {}
    for ref_key in REFERENCE_MODELS:
        _, ext_ver = VARIANT_SPEC[ref_key]
        df_v, X_v, drops = extracted_cache[ext_ver]
        reference_evals[ref_key] = _evaluate_single_model_on_locked(
            model_key=ref_key,
            role="reference (not chosen)",
            pipeline=loaded_pipes[ref_key],
            extractor_version=ext_ver,
            df_valid=df_v,
            X_valid=X_v,
            drops=drops,
            threshold=THRESHOLD,
        )

    final_record: Dict[str, Any] = {
        "provenance": {
            "source_script": "src/phase7_locked_eval.py",
            "status": "COMPLETED",
            "started_at_utc": pre_eval_record["provenance"]["started_at_utc"],
            "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "is_canonical_single_run": not used_force_redirect,
            "requested_output": str(output_json.name),
            "actual_output": str(actual_out_json.name),
            "locked_csv_sha256": locked_sha256,
            "chosen_variant_from_variants2_json": chosen_variant,
            "domain_overlap_checks": overlap_checks,
            "locked_total_rows": int(len(df_locked)),
            "threshold": THRESHOLD,
            "locked_rows_printed": False,
        },
        "criteria_fixed_in_advance": PRE_REGISTERED_CRITERIA,
        "chosen_variant": chosen_variant,
        "chosen_model_evaluation": chosen_eval,
        "criteria_verdict": criteria_verdict,
        "reference_evaluations": reference_evals,
    }

    with open(actual_out_json, "w", encoding="utf-8") as f:
        json.dump(final_record, f, indent=2)

    print_locked_eval_summary(final_record)
    print(f"\n[SAVED] {actual_out_json}")
    return final_record


def print_locked_eval_summary(r: Dict[str, Any]) -> None:
    def _pct(v: Optional[float]) -> str:
        return f"{v*100:6.2f}%" if v is not None else "   N/A"

    def _ci(d: Dict[str, Any]) -> str:
        if d.get("ci_95_low") is None:
            return "[   N/A,    N/A]"
        return f"[{d['ci_95_low']*100:6.2f}%, {d['ci_95_high']*100:6.2f}%]"

    prov = r["provenance"]
    print("=" * 102)
    print("LOCKED TEST SET EVALUATION SUMMARY (AGGREGATES ONLY — ZERO ROWS PRINTED)")
    print("=" * 102)
    print(
        f"Locked CSV SHA-256: {prov['locked_csv_sha256']} | Total rows: {prov['locked_total_rows']:,} | "
        f"Domain overlaps: {prov['domain_overlap_checks']}"
    )
    print(f"Chosen variant (from variants2 JSON): {r['chosen_variant']}")

    models_to_print: List[Dict[str, Any]] = []
    if r["chosen_model_evaluation"] is not None:
        models_to_print.append(r["chosen_model_evaluation"])
    for ref_key in REFERENCE_MODELS:
        models_to_print.append(r["reference_evaluations"][ref_key])

    for ev in models_to_print:
        print(f"\n--- {ev['model_key']} [{ev['role']}] (extractor: {ev['extractor']}) ---")
        for st in ("phishing", "homepage", "deep_path", "query"):
            sd = ev["subtypes"][st]
            ind_tag = " [INDICATIVE ONLY: <40 domains]" if sd["indicative_only"] else ""
            print(
                f"  {st:9s} ({sd['metric']:6s}): {_pct(sd['point_estimate'])} 95% CI {_ci(sd)} | "
                f"N={sd['size']}, domains={sd['num_domains']}{ind_tag}"
            )
        ol = ev["overall_legit"]
        ol_tag = " [INDICATIVE ONLY: <40 domains]" if ol["indicative_only"] else ""
        print(
            f"  overall_legit FPR  : {_pct(ol['fpr'])} 95% CI {_ci(ol)} | "
            f"N={ol['size']}, domains={ol['num_domains']}{ol_tag}"
        )
        if ev["base_rate_precision_calculations"]:
            br_str = " | ".join(
                f"{b['base_rate_pct']}={_pct(b['calculated_precision'])}"
                for b in ev["base_rate_precision_calculations"]
            )
            print(f"  Base-rate precision (calculation only): {br_str}")

    verdict = r["criteria_verdict"]
    print("\n--- Pre-Registered Evaluation Criteria Verdict ---")
    for c in verdict["checks"]:
        ind_tag = " [indicative only]" if c["indicative_only"] else ""
        status = "PASS" if c["passed"] else "FAIL"
        print(
            f"  [{status}] {c['criterion']:22s} | measured={_pct(c['measured'])} "
            f"95% CI [{c['ci_95'][0]*100 if c['ci_95'][0] is not None else 0:6.2f}%, "
            f"{c['ci_95'][1]*100 if c['ci_95'][1] is not None else 0:6.2f}%]{ind_tag}"
        )
    print(f"  Outcome: {verdict['deployment_outcome']}")
    print(f"  Governance: {verdict['governance_statement']}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-run locked test set evaluation using chosen_variant from reports/phase7_variants2_results.json."
    )
    parser.add_argument("--locked-csv", type=Path, default=DEFAULT_LOCKED_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_JSON)
    parser.add_argument("--variants2-json", type=Path, default=DEFAULT_VARIANTS2_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Write to a differently named rerun file with a loud warning (never overwrites existing output).",
    )
    args = parser.parse_args(argv)

    try:
        run_phase7_locked_eval(
            locked_csv=args.locked_csv,
            manifest_json=args.manifest,
            variants2_json=args.variants2_json,
            output_json=args.out,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, ValueError, KeyError, AssertionError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
