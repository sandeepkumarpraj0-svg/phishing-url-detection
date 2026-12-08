"""
Phase 7 Step 2: Exploratory Training & Evaluation of model_v2a on PhreshPhish
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Trains `model_v2a` (17 URL-only lexical features, XGBoost matching MODEL_CARD.md
hyperparameters with early stopping on the most recent 10% of PhreshPhish train
by date) and evaluates at fixed threshold 0.50 on:
  (a) PhreshPhish test split for model_v2a, models/model.pkl, models/model_final.pkl
  (b) All PhiUSIIL raw CSV rows for model_v2a (asserting 134,850 benign / 100,945 phishing)
  (c) 600 fresh URLs for model_v2a (full set & registered-domain-disjoint subset vs PhreshPhish train)
  (d) Format grid (https://d/, https://d, https://www.d/, https://www.d) over 150 fresh homepages
  - Assumed base-rate precision calculations (0.05%, 1%, 5%) from PhreshPhish test TPR & FPR
  - Top 8 features by gain for model_v2a
  - 6-URL public anecdote comparison table (model_v2a vs model_final.pkl)

Strictly does NOT modify src/features.py, models/model.pkl, models/model_final.pkl,
models/model_candidate.pkl, or any Phase 1-6 reports. Saves:
  - models/model_v2a.pkl (or $PHISHING_MODELS_DIR/model_v2a.pkl)
  - reports/phase7_v2a_results.json
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import FEATURE_NAMES, extract_url_lexical_features
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor

PHRESHPHISH_TRAIN_PARQUET = BASE_DIR / "data" / "phreshphish" / "train_urls.parquet"
PHRESHPHISH_TEST_PARQUET = BASE_DIR / "data" / "phreshphish" / "test_urls.parquet"
PHIUSIIL_CSV = BASE_DIR / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
FRESH_HEADLINE_CSV = BASE_DIR / "data" / "fresh_feeds" / "fresh_headline_balanced.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESULTS_V2A_JSON = REPORTS_DIR / "phase7_v2a_results.json"

THRESHOLD = 0.50
ASSUMED_BASE_RATES = [0.0005, 0.01, 0.05]
ANECDOTE_URLS = [
    "https://www.google.com/search?q=machine+learning",
    "https://google.com/search?q=machine+learning",
    "https://web.whatsapp.com/",
    "https://www.youtube.com",
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://github.com/scikit-learn/scikit-learn",
]


def get_models_dir() -> Path:
    override = os.environ.get("PHISHING_MODELS_DIR")
    return Path(override) if override else MODELS_DIR


def map_phreshphish_labels(labels: pd.Series) -> np.ndarray:
    """Map 'benign' -> 0 and 'phish'/'phishing' -> 1."""
    low = labels.fillna("").astype(str).str.strip().str.lower()
    mapped = []
    for v in low:
        if v in {"benign", "legitimate", "legit", "0"}:
            mapped.append(0)
        elif "phish" in v or v == "1":
            mapped.append(1)
        else:
            raise ValueError(f"Unexpected PhreshPhish label string: {v!r}")
    return np.array(mapped, dtype=int)


def extract_features_safe(
    df: pd.DataFrame,
    url_col: str = "url",
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Run existing extract_url_lexical_features over every row inside try/except.
    Drops rows that raise an exception and returns (df_valid, X_valid, dropped_info).
    """
    urls = df[url_col].fillna("").astype(str).tolist()
    labels = df[label_col].fillna("").astype(str).tolist()

    kept_indices: List[int] = []
    records: List[Dict[str, Any]] = []
    dropped_by_label: Dict[str, int] = {lbl: 0 for lbl in sorted(set(labels))}
    dropped_total = 0
    examples: List[Dict[str, str]] = []

    for idx, (u, lbl) in enumerate(zip(urls, labels)):
        try:
            feats = extract_url_lexical_features(u)
            kept_indices.append(idx)
            records.append(feats)
        except Exception as exc:
            dropped_total += 1
            dropped_by_label[lbl] = dropped_by_label.get(lbl, 0) + 1
            if len(examples) < 5:
                examples.append(
                    {
                        "url": u,
                        "label": lbl,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    df_valid = df.iloc[kept_indices].reset_index(drop=True)
    X_valid = pd.DataFrame(records, columns=FEATURE_NAMES)
    dropped_info = {
        "dropped_total": int(dropped_total),
        "dropped_by_label": dropped_by_label,
        "examples": examples,
    }
    return df_valid, X_valid, dropped_info


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = THRESHOLD,
) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and FPR at fixed threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    preds = (p_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    try:
        auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else None
    except ValueError:
        auc = None

    return {
        "count": int(len(y_arr)),
        "benign_count": int(tn + fp),
        "phishing_count": int(tp + fn),
        "accuracy": round(float(accuracy_score(y_arr, preds)), 6),
        "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_arr, preds, zero_division=0)), 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_base_rate_precisions(tpr: float, fpr: float, base_rates: List[float] = ASSUMED_BASE_RATES) -> List[Dict[str, Any]]:
    """Calculate assumed-base-rate precision: TPR*b / (TPR*b + FPR*(1-b))."""
    rows = []
    for b in base_rates:
        denom = tpr * b + fpr * (1.0 - b)
        prec = (tpr * b / denom) if denom > 0 else 0.0
        rows.append(
            {
                "base_rate": b,
                "base_rate_pct": f"{b * 100:.2f}%",
                "calculated_precision": round(float(prec), 6),
                "note": "calculation from measured TPR and FPR on PhreshPhish test, not a direct measurement",
            }
        )
    return rows


def evaluate_fresh_subset(
    df_sub: pd.DataFrame,
    X_sub: pd.DataFrame,
    pipeline: Pipeline,
    threshold: float = THRESHOLD,
) -> Dict[str, Any]:
    probs = pipeline.predict_proba(X_sub)[:, 1]
    y_sub = df_sub["label"].values.astype(int)
    sub_types = df_sub["sub_type"].values

    overall = compute_binary_metrics(y_sub, probs, threshold=threshold)
    preds = (probs >= threshold).astype(int)

    mask_phish = y_sub == 1
    mask_home = sub_types == "legit_homepage"
    mask_deep = sub_types == "legit_deep_path"

    phish_recall = float(np.mean(preds[mask_phish] == 1)) if mask_phish.sum() > 0 else None
    home_fpr = float(np.mean(preds[mask_home] == 1)) if mask_home.sum() > 0 else None
    deep_fpr = float(np.mean(preds[mask_deep] == 1)) if mask_deep.sum() > 0 else None

    return {
        "sizes": {
            "total": int(len(df_sub)),
            "phishing": int(mask_phish.sum()),
            "legit_homepage": int(mask_home.sum()),
            "legit_deep_path": int(mask_deep.sum()),
        },
        "overall": overall,
        "phishing_recall": round(phish_recall, 6) if phish_recall is not None else None,
        "homepage_fpr": round(home_fpr, 6) if home_fpr is not None else None,
        "deep_path_fpr": round(deep_fpr, 6) if deep_fpr is not None else None,
    }


def evaluate_format_grid(
    home_domains: List[str],
    pipeline: Pipeline,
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
        _, X_var, _ = extract_features_safe(df_tmp)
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


def top_features_by_gain(clf: XGBClassifier, feature_names: List[str], top_k: int = 8) -> List[Dict[str, Any]]:
    raw_gain = clf.get_booster().get_score(importance_type="gain")
    gains: List[Tuple[str, float]] = []
    for k, v in raw_gain.items():
        if k in feature_names:
            fname = k
        elif k.startswith("f") and k[1:].isdigit() and int(k[1:]) < len(feature_names):
            fname = feature_names[int(k[1:])]
        else:
            fname = k
        gains.append((fname, float(v)))
    gains.sort(key=lambda x: x[1], reverse=True)
    return [{"rank": idx, "feature": fname, "gain": round(val, 4)} for idx, (fname, val) in enumerate(gains[:top_k], 1)]


def run_phase7_v2a(
    train_parquet: Path = PHRESHPHISH_TRAIN_PARQUET,
    test_parquet: Path = PHRESHPHISH_TEST_PARQUET,
    phiusiil_csv: Path = PHIUSIIL_CSV,
    fresh_csv: Path = FRESH_HEADLINE_CSV,
    output_json: Path = RESULTS_V2A_JSON,
    enforce_phiusiil_counts: bool = True,
) -> Dict[str, Any]:
    print("=" * 100)
    print("PHASE 7 STEP 2: EXPERIMENT v2a (EXPLORATORY) — PHRESHPHISH TRAIN -> EVALUATE")
    print("=" * 100)

    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    model_v2a_path = models_dir / "model_v2a.pkl"
    model_base_path = models_dir / "model.pkl"
    model_final_path = models_dir / "model_final.pkl"

    # 1. Load PhreshPhish train & test and extract 17 features safely
    df_train_raw = pd.read_parquet(train_parquet, columns=["url", "label", "target", "date"])
    df_test_raw = pd.read_parquet(test_parquet, columns=["url", "label", "target", "date"])

    df_train_clean, X_train_all, dropped_train = extract_features_safe(df_train_raw)
    df_test_clean, X_test, dropped_test = extract_features_safe(df_test_raw)

    print(f"PhreshPhish train dropped URLs: {dropped_train['dropped_total']} | by_label={dropped_train['dropped_by_label']}")
    print(f"PhreshPhish test dropped URLs:  {dropped_test['dropped_total']} | by_label={dropped_test['dropped_by_label']}")

    df_train_clean["y"] = map_phreshphish_labels(df_train_clean["label"])
    y_test = map_phreshphish_labels(df_test_clean["label"])

    # Sort train stably by date ascending; hold out most recent 10% as validation
    sort_order = np.argsort(df_train_clean["date"].fillna("").astype(str).values, kind="mergesort")
    df_train_sorted = df_train_clean.iloc[sort_order].reset_index(drop=True)
    X_train_sorted = X_train_all.iloc[sort_order].reset_index(drop=True)
    y_train_sorted = df_train_sorted["y"].values

    n_total_train = len(df_train_sorted)
    n_val = max(1, int(round(0.10 * n_total_train)))
    n_fit = n_total_train - n_val
    assert n_fit > 0, "Train fit split must be non-empty."

    X_fit, y_fit = X_train_sorted.iloc[:n_fit], y_train_sorted[:n_fit]
    X_val, y_val = X_train_sorted.iloc[n_fit:], y_train_sorted[n_fit:]
    val_dates = df_train_sorted.iloc[n_fit:]["date"].astype(str)
    fit_dates = df_train_sorted.iloc[:n_fit]["date"].astype(str)

    print(
        f"Time-ordered split of PhreshPhish train: fit={n_fit:,} [{fit_dates.min()} .. {fit_dates.max()}] | "
        f"val(10%)={n_val:,} [{val_dates.min()} .. {val_dates.max()}]"
    )

    # 2. Train model_v2a (same hyperparameters as MODEL_CARD.md + early stopping on val)
    clf_v2a = XGBClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=20,
    )
    clf_v2a.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    pipeline_v2a = Pipeline([("clf", clf_v2a)])

    val_probs = pipeline_v2a.predict_proba(X_val)[:, 1]
    val_metrics = compute_binary_metrics(y_val, val_probs, threshold=THRESHOLD)
    best_iter = getattr(clf_v2a, "best_iteration", None)

    artifact_v2a = {
        "pipeline": pipeline_v2a,
        "model_name": "XGBoost_v2a_PhreshPhish_Exploratory",
        "feature_names": FEATURE_NAMES,
        "positive_class": 1,
        "best_iteration": int(best_iter) if best_iter is not None else None,
        "val_metrics": val_metrics,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "training_metadata": {
            "dataset": "phreshphish/phreshphish (train split only)",
            "fit_count": int(n_fit),
            "val_count": int(n_val),
            "dropped_train_urls": dropped_train["dropped_total"],
            "hyperparameters": {
                "n_estimators": 150,
                "max_depth": 8,
                "learning_rate": 0.1,
                "eval_metric": "logloss",
                "early_stopping_rounds": 20,
                "random_state": 42,
            },
        },
    }
    joblib.dump(artifact_v2a, model_v2a_path)
    print(f"[SAVED] {model_v2a_path} (best_iteration={best_iter}, val F1={val_metrics['f1_score']*100:.2f}%)")

    # 3. (a) PhreshPhish test evaluation for model_v2a, model.pkl, model_final.pkl
    art_base = joblib.load(model_base_path)
    art_final = joblib.load(model_final_path)
    pipe_base = art_base["pipeline"]
    pipe_final = art_final["pipeline"]

    phresh_test_eval = {}
    for name, pipe in [("model_v2a", pipeline_v2a), ("model.pkl", pipe_base), ("model_final.pkl", pipe_final)]:
        probs = pipe.predict_proba(X_test)[:, 1]
        phresh_test_eval[name] = compute_binary_metrics(y_test, probs, threshold=THRESHOLD)

    # 4. (b) All PhiUSIIL raw CSV rows for model_v2a
    df_phi_raw = pd.read_csv(phiusiil_csv, usecols=["URL", "label"])
    n_phi_benign = int((df_phi_raw["label"] == 1).sum())
    n_phi_phish = int((df_phi_raw["label"] == 0).sum())
    if enforce_phiusiil_counts:
        assert n_phi_benign == 134850, f"Expected 134,850 PhiUSIIL benign, got {n_phi_benign}"
        assert n_phi_phish == 100945, f"Expected 100,945 PhiUSIIL phishing, got {n_phi_phish}"

    df_phi_for_ext = pd.DataFrame(
        {
            "url": df_phi_raw["URL"],
            "label": np.where(df_phi_raw["label"] == 0, "phish", "benign"),
            "y": (df_phi_raw["label"] == 0).astype(int),
        }
    )
    df_phi_clean, X_phi, dropped_phi = extract_features_safe(df_phi_for_ext)
    phi_probs = pipeline_v2a.predict_proba(X_phi)[:, 1]
    phiusiil_eval = compute_binary_metrics(df_phi_clean["y"].values, phi_probs, threshold=THRESHOLD)
    phiusiil_eval["dropped_urls"] = dropped_phi["dropped_total"]

    # 5. (c) 600 fresh URLs (full set and domain-disjoint subset vs PhreshPhish train)
    df_fresh = pd.read_csv(fresh_csv)
    df_fresh_clean, X_fresh, dropped_fresh = extract_features_safe(df_fresh)
    extractor = get_tld_extractor()
    train_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in df_train_clean["url"].astype(str)
    }
    fresh_domains = [extract_registered_domain(u, extractor) for u in df_fresh_clean["url"].astype(str)]
    unseen_mask = np.array([d not in train_domains for d in fresh_domains], dtype=bool)

    fresh_full_eval = evaluate_fresh_subset(df_fresh_clean, X_fresh, pipeline_v2a, threshold=THRESHOLD)
    fresh_unseen_eval = evaluate_fresh_subset(
        df_fresh_clean[unseen_mask].reset_index(drop=True),
        X_fresh[unseen_mask].reset_index(drop=True),
        pipeline_v2a,
        threshold=THRESHOLD,
    )

    # 6. (d) Format grid over 150 fresh homepage domains for model_v2a
    home_domains = df_fresh_clean[df_fresh_clean["sub_type"] == "legit_homepage"]["domain"].tolist()
    format_grid_v2a = evaluate_format_grid(home_domains, pipeline_v2a, threshold=THRESHOLD)

    # 7. Assumed base-rate precision calculations on PhreshPhish test
    v2a_test_m = phresh_test_eval["model_v2a"]
    base_rate_calcs = compute_base_rate_precisions(v2a_test_m["recall"], v2a_test_m["fpr"])

    # 8. Top 8 features by gain & 6-URL anecdote table
    top8_gain = top_features_by_gain(clf_v2a, FEATURE_NAMES, top_k=8)
    anecdotes = []
    for u in ANECDOTE_URLS:
        feats = extract_url_lexical_features(u)
        df_one = pd.DataFrame([feats])[FEATURE_NAMES]
        p_v2a = float(pipeline_v2a.predict_proba(df_one)[0, 1])
        p_final = float(pipe_final.predict_proba(df_one)[0, 1])
        anecdotes.append(
            {
                "url": u,
                "p_phish_model_v2a": round(p_v2a, 6),
                "p_phish_model_final": round(p_final, 6),
                "label_note": "anecdote (not a rate)",
            }
        )

    results: Dict[str, Any] = {
        "provenance": {
            "source_script": "src/phase7_v2a.py",
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "threshold": THRESHOLD,
            "governance_notes": [
                "The 600 fresh set was NOT used for any choice of model_v2a.",
                "Further variants must be chosen on the PhreshPhish validation split only.",
                "The decisive evaluation will be a locked test set.",
            ],
        },
        "data_summary": {
            "phreshphish_train_raw": int(len(df_train_raw)),
            "phreshphish_train_kept": int(len(df_train_clean)),
            "phreshphish_train_fit": int(n_fit),
            "phreshphish_train_val": int(n_val),
            "phreshphish_train_dropped": dropped_train,
            "phreshphish_test_raw": int(len(df_test_raw)),
            "phreshphish_test_kept": int(len(df_test_clean)),
            "phreshphish_test_dropped": dropped_test,
            "phiusiil_benign": n_phi_benign,
            "phiusiil_phishing": n_phi_phish,
            "fresh_dropped": dropped_fresh,
        },
        "validation_metrics_v2a": val_metrics,
        "phreshphish_test_comparison": phresh_test_eval,
        "phiusiil_all_v2a": phiusiil_eval,
        "fresh_600_v2a": {
            "full_set": fresh_full_eval,
            "unseen_domain_subset_not_in_phreshphish_train": fresh_unseen_eval,
        },
        "format_grid_v2a": format_grid_v2a,
        "base_rate_precision_calculations_v2a": base_rate_calcs,
        "top_8_features_by_gain_v2a": top8_gain,
        "anecdote_urls": anecdotes,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print_v2a_report(results)
    print(f"\n[SUCCESS] Saved Phase 7 v2a results to: {output_json}")
    return results


def print_v2a_report(r: Dict[str, Any]) -> None:
    print("\n--- (a) PhreshPhish Test Set @ Threshold 0.50 ---")
    print(f"{'Model':18s} | {'Acc':7s} | {'Prec':7s} | {'Rec':7s} | {'F1':7s} | {'AUC':7s} | {'FPR':7s}")
    print("-" * 76)
    for m_name, m in r["phreshphish_test_comparison"].items():
        auc_s = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        fpr_s = f"{m['fpr']*100:6.2f}%" if m["fpr"] is not None else "N/A"
        print(
            f"{m_name:18s} | {m['accuracy']*100:6.2f}% | {m['precision']*100:6.2f}% | "
            f"{m['recall']*100:6.2f}% | {m['f1_score']*100:6.2f}% | {auc_s:7s} | {fpr_s}"
        )

    def _pct(val: Optional[float]) -> str:
        return f"{val * 100:6.2f}%" if val is not None else "   N/A"

    def _auc(val: Optional[float]) -> str:
        return f"{val:.4f}" if val is not None else "   N/A"

    p = r["phiusiil_all_v2a"]
    print(
        f"\n--- (b) All PhiUSIIL Rows (N={p['count']:,}) for model_v2a ---\n"
        f"Acc={_pct(p['accuracy'])} | Prec={_pct(p['precision'])} | "
        f"Rec={_pct(p['recall'])} | F1={_pct(p['f1_score'])} | "
        f"AUC={_auc(p['roc_auc'])} | FPR={_pct(p['fpr'])}"
    )

    print("\n--- (c) 600 Fresh URLs for model_v2a (Full vs Unseen Registered Domain Subset) ---")
    for label_k, sub_d in r["fresh_600_v2a"].items():
        sz = sub_d["sizes"]
        ov = sub_d["overall"]
        print(
            f"  {label_k} (total={sz['total']}, phish={sz['phishing']}, home={sz['legit_homepage']}, deep={sz['legit_deep_path']}):\n"
            f"    Overall Acc={_pct(ov['accuracy'])} | Prec={_pct(ov['precision'])} | Rec={_pct(ov['recall'])} | "
            f"F1={_pct(ov['f1_score'])} | AUC={_auc(ov['roc_auc'])} | Overall FPR={_pct(ov['fpr'])}\n"
            f"    Phish Recall={_pct(sub_d['phishing_recall'])} | Homepage FPR={_pct(sub_d['homepage_fpr'])} | "
            f"Deep-Path FPR={_pct(sub_d['deep_path_fpr'])}"
        )

    print("\n--- (d) Format Grid over 150 Fresh Homepage Domains (model_v2a) ---")
    for v_name, vd in r["format_grid_v2a"].items():
        print(
            f"  {v_name:16s} ({vd['string_note']:38s}): FPR={vd['fpr_at_050']*100:6.2f}% | Mean P(phish)={vd['mean_p_phish']:.4f}"
        )

    print("\n--- Precision at Assumed Base Rates (Calculation from PhreshPhish Test TPR & FPR, NOT Measurement) ---")
    for br in r["base_rate_precision_calculations_v2a"]:
        print(f"  Base rate {br['base_rate_pct']:6s} -> Calculated Precision = {br['calculated_precision']*100:6.2f}%")

    print("\n--- Top 8 Features by Gain (model_v2a) ---")
    for fg in r["top_8_features_by_gain_v2a"]:
        print(f"  {fg['rank']}. {fg['feature']:24s} gain={fg['gain']:.4f}")

    print("\n--- Anecdote URLs (Anecdotes Only, Not Population Rates) ---")
    for an in r["anecdote_urls"]:
        print(f"  {an['url']:52s} | v2a={an['p_phish_model_v2a']*100:6.2f}% | model_final={an['p_phish_model_final']*100:6.2f}%")


def main() -> int:
    run_phase7_v2a()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
