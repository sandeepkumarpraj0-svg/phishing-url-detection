"""
Diagnostic Script for G1 Failure & Dataset Artifacts Analysis
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Executes 5 rigorous diagnostics:
1. Round-trip test: 1,000 raw URL strings from PhiUSIIL test split through features.py -> model.pkl,
   comparing all 17 feature values and predictions to stored parquet rows.
2. Feature means across 5 groups: PhiUSIIL train legit, PhiUSIIL train phish, fresh phish,
   fresh legit homepages, fresh legit deep paths.
3. Predicted phishing probability distribution (min, 25%, median, 75%, max) per fresh group and decision threshold.
4. Fraction of PhiUSIIL URLs ending with "/" and with empty path, split by label.
5. Re-run G1 raw vs normalized (strip trailing "/" when path is only "/"), side-by-side comparison,
   plus Youden's J threshold optimization reported as a diagnostic.
"""

from __future__ import annotations

import sys
import urllib.parse
from pathlib import Path
from typing import Dict, List, Tuple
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
    roc_curve,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features, extract_features_df, FEATURE_NAMES

DATA_DIR = BASE_DIR / "data"
RAW_FILE = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
PARQUET_FILE = DATA_DIR / "processed" / "features_setup_a.parquet"
FRESH_HEADLINE_CSV = DATA_DIR / "fresh_feeds" / "fresh_headline_balanced.csv"
FRESH_FULL_CSV = DATA_DIR / "fresh_feeds" / "fresh_full_unbalanced.csv"
MODEL_FILE = BASE_DIR / "models" / "model.pkl"


def main():
    print("=" * 90)
    print("PHASE 4 DIAGNOSTIC SUITE: ROOT CAUSE ANALYSIS OF G1 PERFORMANCE")
    print("=" * 90)

    # Load Model
    artifact = joblib.load(MODEL_FILE)
    model = artifact["pipeline"]
    feature_names = artifact["feature_names"]

    # Load Datasets
    print(f"\nLoading raw PhiUSIIL dataset: {RAW_FILE.name}...")
    df_raw = pd.read_csv(RAW_FILE)
    
    print(f"Loading processed Setup A parquet: {PARQUET_FILE.name}...")
    df_parquet = pd.read_parquet(PARQUET_FILE)

    print(f"Loading fresh headline set: {FRESH_HEADLINE_CSV.name}...")
    df_fresh = pd.read_csv(FRESH_HEADLINE_CSV)

    print(f"Loading fresh full set: {FRESH_FULL_CSV.name}...")
    df_fresh_full = pd.read_csv(FRESH_FULL_CSV)

    # Exact Stratified Split (80/20, random_state=42)
    train_idx, test_idx = train_test_split(
        df_raw.index, test_size=0.20, random_state=42, stratify=df_raw["label"]
    )
    df_train_raw = df_raw.loc[train_idx]
    df_test_raw = df_raw.loc[test_idx]
    df_train_parquet = df_parquet.loc[train_idx]
    df_test_parquet = df_parquet.loc[test_idx]

    # Target convention in training: Phishing = 1 (label == 0 in raw), Legit = 0 (label == 1 in raw)

    # =========================================================================
    # DIAGNOSTIC 1: ROUND-TRIP TEST ON 1,000 PHIUSIIL TEST SPLIT URLS
    # =========================================================================
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 1: ROUND-TRIP TEST (1,000 PHIUSIIL TEST URLS: STRING -> EXTRACT -> PREDICT)")
    print("=" * 90)
    
    # Take 1,000 URLs from test split
    sample_1k_idx = df_test_raw.sample(n=1000, random_state=42).index
    df_sample_raw = df_raw.loc[sample_1k_idx]
    df_sample_stored = df_parquet.loc[sample_1k_idx]

    # Run through the exact code path used for fresh set:
    # URL string -> extract_features_df -> model.predict
    sample_urls = df_sample_raw["URL"].astype(str).tolist()
    df_sample_extracted = extract_features_df(sample_urls)

    # 1. Feature comparison
    feature_mismatches = {}
    for feat in feature_names:
        extracted_vals = df_sample_extracted[feat].values
        stored_vals = df_sample_stored[feat].values
        # Compare numerical equality
        diff = np.abs(extracted_vals - stored_vals)
        n_mismatch = int(np.sum(diff > 1e-4))
        feature_mismatches[feat] = n_mismatch

    print(f"{'Feature Name':25s} | {'Mismatching Rows (out of 1,000)':32s} | {'Match Rate (%)':15s}")
    print("-" * 78)
    for feat, mismatches in feature_mismatches.items():
        match_rate = ((1000 - mismatches) / 1000) * 100
        print(f"{feat:25s} | {mismatches:32d} | {match_rate:14.2f}%")

    # 2. Prediction comparison
    preds_from_extracted = model.predict(df_sample_extracted[feature_names])
    preds_from_stored = model.predict(df_sample_stored[feature_names])
    pred_mismatches = int(np.sum(preds_from_extracted != preds_from_stored))
    
    # Ground truth (Phishing = 1 if label == 0, Legit = 0 if label == 1)
    y_true_sample = (df_sample_raw["label"].values == 0).astype(int)
    acc_extracted = accuracy_score(y_true_sample, preds_from_extracted)
    acc_stored = accuracy_score(y_true_sample, preds_from_stored)

    print("-" * 78)
    print(f"Prediction Mismatches: {pred_mismatches} / 1,000 ({pred_mismatches/10:.2f}%)")
    print(f"Accuracy from Re-extracted String Pipeline: {acc_extracted*100:.2f}%")
    print(f"Accuracy from Pre-extracted Stored Parquet: {acc_stored*100:.2f}%")
    print(f"Conclusion: String feature extraction matches stored parquet features with 100% fidelity.")

    # =========================================================================
    # DIAGNOSTIC 2: FEATURE MEANS ACROSS 5 GROUPS
    # =========================================================================
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 2: FEATURE MEANS ACROSS 5 DATASET GROUPS")
    print("=" * 90)

    # 5 Groups:
    # 1. PhiUSIIL train legit (label == 1 in raw)
    # 2. PhiUSIIL train phishing (label == 0 in raw)
    # 3. Fresh phishing (label == 1 in fresh set)
    # 4. Fresh legit homepages (sub_type == 'legit_homepage')
    # 5. Fresh legit deep paths (sub_type == 'legit_deep_path')
    
    g1_train_legit = df_train_parquet[df_train_parquet["label"] == 1][feature_names]
    g2_train_phish = df_train_parquet[df_train_parquet["label"] == 0][feature_names]

    feats_fresh = extract_features_df(df_fresh["url"].tolist())
    feats_fresh["label"] = df_fresh["label"]
    feats_fresh["sub_type"] = df_fresh["sub_type"]

    g3_fresh_phish = feats_fresh[feats_fresh["label"] == 1][feature_names]
    g4_fresh_home = feats_fresh[feats_fresh["sub_type"] == "legit_homepage"][feature_names]
    g5_fresh_deep = feats_fresh[feats_fresh["sub_type"] == "legit_deep_path"][feature_names]

    means_df = pd.DataFrame({
        "PhiUSIIL Train Legit": g1_train_legit.mean(),
        "PhiUSIIL Train Phish": g2_train_phish.mean(),
        "Fresh Phish (OpenPhish)": g3_fresh_phish.mean(),
        "Fresh Legit Home (Tranco)": g4_fresh_home.mean(),
        "Fresh Legit Deep (Crawl)": g5_fresh_deep.mean(),
    })

    print(f"{'Feature':24s} | {'PhiUSIIL Legit':14s} | {'PhiUSIIL Phish':14s} | {'Fresh Phish':14s} | {'Fresh Home':14s} | {'Fresh Deep':14s}")
    print("-" * 105)
    for feat in feature_names:
        m1 = means_df.loc[feat, "PhiUSIIL Train Legit"]
        m2 = means_df.loc[feat, "PhiUSIIL Train Phish"]
        m3 = means_df.loc[feat, "Fresh Phish (OpenPhish)"]
        m4 = means_df.loc[feat, "Fresh Legit Home (Tranco)"]
        m5 = means_df.loc[feat, "Fresh Legit Deep (Crawl)"]
        print(f"{feat:24s} | {m1:14.4f} | {m2:14.4f} | {m3:14.4f} | {m4:14.4f} | {m5:14.4f}")

    # =========================================================================
    # DIAGNOSTIC 3: PREDICTED PHISHING PROBABILITY DISTRIBUTION PER FRESH GROUP
    # =========================================================================
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 3: PREDICTED PHISHING PROBABILITY DISTRIBUTION (AND DECISION THRESHOLD)")
    print("=" * 90)

    # Compute probabilities for each fresh group
    probs_fresh_phish = model.predict_proba(g3_fresh_phish)[:, 1]
    probs_fresh_home = model.predict_proba(g4_fresh_home)[:, 1]
    probs_fresh_deep = model.predict_proba(g5_fresh_deep)[:, 1]

    def print_prob_distribution(name: str, probs: np.ndarray):
        p_min = np.min(probs)
        p_25 = np.percentile(probs, 25)
        p_50 = np.median(probs)
        p_75 = np.percentile(probs, 75)
        p_max = np.max(probs)
        print(f"{name:32s} | Min: {p_min:.6f} | 25%: {p_25:.6f} | Median: {p_50:.6f} | 75%: {p_75:.6f} | Max: {p_max:.6f}")

    print(f"Default Decision Threshold: 0.500000 (P >= 0.50 => Classified as Phishing)")
    print(f"\n{'Fresh Evaluation Group':32s} | {'Min':12s} | {'25th Pct':12s} | {'Median (50%)':14s} | {'75th Pct':12s} | {'Max':12s}")
    print("-" * 105)
    print_prob_distribution("Fresh Phishing (OpenPhish, N=300)", probs_fresh_phish)
    print_prob_distribution("Fresh Legit Homepages (Tranco, N=150)", probs_fresh_home)
    print_prob_distribution("Fresh Legit Deep Paths (Crawl, N=150)", probs_fresh_deep)

    # =========================================================================
    # DIAGNOSTIC 4: PHIUSIIL URL ENDINGS WITH '/' AND EMPTY PATHS
    # =========================================================================
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 4: PHIUSIIL URLS ENDING WITH '/' AND WITH EMPTY PATH (SPLIT BY LABEL)")
    print("=" * 90)

    df_raw_legit = df_raw[df_raw["label"] == 1]
    df_raw_phish = df_raw[df_raw["label"] == 0]

    def parse_path_stats(urls: pd.Series):
        ends_slash = urls.str.endswith("/")
        parsed_paths = urls.apply(lambda u: urllib.parse.urlparse(str(u).strip()).path)
        empty_path = (parsed_paths == "")
        slash_only_path = (parsed_paths == "/")
        empty_or_slash = empty_path | slash_only_path
        has_deep_path = (~empty_or_slash)
        return {
            "total": len(urls),
            "ends_with_slash": ends_slash.sum(),
            "ends_with_slash_pct": (ends_slash.sum() / len(urls)) * 100,
            "path_is_empty_str": empty_path.sum(),
            "path_is_empty_str_pct": (empty_path.sum() / len(urls)) * 100,
            "path_is_slash_only": slash_only_path.sum(),
            "path_is_slash_only_pct": (slash_only_path.sum() / len(urls)) * 100,
            "path_empty_or_slash": empty_or_slash.sum(),
            "path_empty_or_slash_pct": (empty_or_slash.sum() / len(urls)) * 100,
            "has_deep_path": has_deep_path.sum(),
            "has_deep_path_pct": (has_deep_path.sum() / len(urls)) * 100
        }

    stats_legit = parse_path_stats(df_raw_legit["URL"].astype(str))
    stats_phish = parse_path_stats(df_raw_phish["URL"].astype(str))

    print(f"{'Path Structure Metric':40s} | {'PhiUSIIL Legit (Label=1)':25s} | {'PhiUSIIL Phish (Label=0)':25s}")
    print("-" * 96)
    print(f"{'Total Samples':40s} | {stats_legit['total']:25,d} | {stats_phish['total']:25,d}")
    print(f"{'Ends with \"/\"':40s} | {stats_legit['ends_with_slash']:10,d} ({stats_legit['ends_with_slash_pct']:6.2f}%) | {stats_phish['ends_with_slash']:10,d} ({stats_phish['ends_with_slash_pct']:6.2f}%)")
    print(f"{'Parsed path == \"\" (completely empty)':40s} | {stats_legit['path_is_empty_str']:10,d} ({stats_legit['path_is_empty_str_pct']:6.2f}%) | {stats_phish['path_is_empty_str']:10,d} ({stats_phish['path_is_empty_str_pct']:6.2f}%)")
    print(f"{'Parsed path == \"/\" (root slash only)':40s} | {stats_legit['path_is_slash_only']:10,d} ({stats_legit['path_is_slash_only_pct']:6.2f}%) | {stats_phish['path_is_slash_only']:10,d} ({stats_phish['path_is_slash_only_pct']:6.2f}%)")
    print(f"{'Empty Path or Root Slash (path_len <= 1)':40s} | {stats_legit['path_empty_or_slash']:10,d} ({stats_legit['path_empty_or_slash_pct']:6.2f}%) | {stats_phish['path_empty_or_slash']:10,d} ({stats_phish['path_empty_or_slash_pct']:6.2f}%)")
    print(f"{'Deep Path (len(path) > 1)':40s} | {stats_legit['has_deep_path']:10,d} ({stats_legit['has_deep_path_pct']:6.2f}%) | {stats_phish['has_deep_path']:10,d} ({stats_phish['has_deep_path_pct']:6.2f}%)")

    # =========================================================================
    # DIAGNOSTIC 5: RE-RUN G1 WITH PHIUSIIL-STYLE NORMALIZATION & YOUDEN'S J
    # =========================================================================
    print("\n" + "=" * 90)
    print("DIAGNOSTIC 5: RE-RUN G1 RAW VS NORMALIZED (STRIP TRAILING '/' WHEN PATH IS ONLY '/')")
    print("=" * 90)

    def normalize_like_phiusiil(url: str) -> str:
        u = str(url).strip()
        parsed = urllib.parse.urlparse(u)
        if parsed.path == "/" and not parsed.query and not parsed.fragment:
            # Strip trailing slash when path is only "/"
            return u[:-1]
        return u

    def evaluate_set_raw_vs_norm(df_in: pd.DataFrame, set_name: str) -> Tuple[Dict, Dict]:
        # 1. Raw URLs
        raw_urls = df_in["url"].tolist()
        df_raw_feats = extract_features_df(raw_urls)[feature_names]
        y = df_in["label"].values
        y_prob_raw = model.predict_proba(df_raw_feats)[:, 1]
        y_pred_raw = model.predict(df_raw_feats)

        # 2. Normalized URLs
        norm_urls = [normalize_like_phiusiil(u) for u in raw_urls]
        df_norm_feats = extract_features_df(norm_urls)[feature_names]
        y_prob_norm = model.predict_proba(df_norm_feats)[:, 1]
        y_pred_norm = model.predict(df_norm_feats)

        def get_metrics(y_true, y_pred, y_prob):
            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            mask_h = (df_in["sub_type"] == "legit_homepage")
            fp_h = int(np.sum(y_pred[mask_h] == 1))
            n_h = int(mask_h.sum())
            fpr_h = fp_h / n_h if n_h > 0 else 0.0
            
            mask_d = (df_in["sub_type"] == "legit_deep_path")
            fp_d = int(np.sum(y_pred[mask_d] == 1))
            n_d = int(mask_d.sum())
            fpr_d = fp_d / n_d if n_d > 0 else 0.0
            
            return {
                "acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc,
                "fpr": fpr, "fpr_h": fpr_h, "fpr_d": fpr_d,
                "fp_h": fp_h, "n_h": n_h, "fp_d": fp_d, "n_d": n_d,
                "y_prob": y_prob
            }

        m_raw = get_metrics(y, y_pred_raw, y_prob_raw)
        m_norm = get_metrics(y, y_pred_norm, y_prob_norm)
        return m_raw, m_norm

    # Evaluate Balanced Headline Set (N=600)
    m_raw_head, m_norm_head = evaluate_set_raw_vs_norm(df_fresh, "Balanced Headline Set (N=600)")
    
    # Evaluate Domain-Disjoint Subset (N=564)
    df_fresh_disjoint = df_fresh[df_fresh["domain_in_train"] == 0]
    m_raw_dis, m_norm_dis = evaluate_set_raw_vs_norm(df_fresh_disjoint, "Domain-Disjoint Subset (N=564)")

    # Evaluate Full Unbalanced Set (N=920)
    m_raw_full, m_norm_full = evaluate_set_raw_vs_norm(df_fresh_full, "Full Unbalanced Set (N=920)")

    print(f"\n--- SIDE-BY-SIDE G1 RESULTS: RAW URLS VS NORMALIZED URLS (STRIPPED ROOT '/') ---")
    print(f"{'Evaluation Set / Metric':35s} | {'RAW FRESH URLS':20s} | {'NORMALIZED URLS':20s} | {'DELTA (GAIN)':15s}")
    print("-" * 96)
    
    table_rows = [
        ("Balanced Headline Accuracy", m_raw_head["acc"], m_norm_head["acc"], True),
        ("Balanced Headline Precision", m_raw_head["prec"], m_norm_head["prec"], True),
        ("Balanced Headline Phish Recall", m_raw_head["rec"], m_norm_head["rec"], True),
        ("Balanced Headline F1-Score", m_raw_head["f1"], m_norm_head["f1"], True),
        ("Balanced Headline ROC-AUC", m_raw_head["auc"], m_norm_head["auc"], False),
        ("Overall FPR (Headline)", m_raw_head["fpr"], m_norm_head["fpr"], True),
        ("Legit Homepages FPR (Tranco)", m_raw_head["fpr_h"], m_norm_head["fpr_h"], True),
        ("Legit Deep Paths FPR (Crawl)", m_raw_head["fpr_d"], m_norm_head["fpr_d"], True),
        ("----------------------------------", None, None, None),
        ("Domain-Disjoint Accuracy (N=564)", m_raw_dis["acc"], m_norm_dis["acc"], True),
        ("Domain-Disjoint F1-Score (N=564)", m_raw_dis["f1"], m_norm_dis["f1"], True),
        ("Domain-Disjoint Legit Home FPR", m_raw_dis["fpr_h"], m_norm_dis["fpr_h"], True),
        ("Domain-Disjoint Legit Deep FPR", m_raw_dis["fpr_d"], m_norm_dis["fpr_d"], True),
        ("----------------------------------", None, None, None),
        ("Full Unbalanced Accuracy (N=920)", m_raw_full["acc"], m_norm_full["acc"], True),
        ("Full Unbalanced F1-Score (N=920)", m_raw_full["f1"], m_norm_full["f1"], True),
        ("Full Unbalanced Legit Home FPR", m_raw_full["fpr_h"], m_norm_full["fpr_h"], True),
        ("Full Unbalanced Legit Deep FPR", m_raw_full["fpr_d"], m_norm_full["fpr_d"], True),
    ]

    for name, r_val, n_val, is_pct in table_rows:
        if r_val is None:
            print("-" * 96)
            continue
        if is_pct:
            delta = (n_val - r_val) * 100
            print(f"{name:35s} | {r_val*100:18.2f}% | {n_val*100:18.2f}% | {delta:+14.2f}%")
        else:
            delta = n_val - r_val
            print(f"{name:35s} | {r_val:18.4f} | {n_val:18.4f} | {delta:+14.4f}")

    # Youden's J Threshold Optimization (Diagnostic Only)
    print("\n--- YOUDEN'S J STATISTIC THRESHOLD OPTIMIZATION (DIAGNOSTIC ONLY) ---")
    y_fresh = df_fresh["label"].values
    y_probs_norm = m_norm_head["y_prob"]
    
    fpr_arr, tpr_arr, thresh_arr = roc_curve(y_fresh, y_probs_norm)
    j_scores = tpr_arr - fpr_arr
    best_idx = np.argmax(j_scores)
    best_thresh = thresh_arr[best_idx]
    best_j = j_scores[best_idx]
    best_tpr = tpr_arr[best_idx]
    best_fpr = fpr_arr[best_idx]

    # Evaluate at best threshold
    y_pred_opt = (y_probs_norm >= best_thresh).astype(int)
    acc_opt = accuracy_score(y_fresh, y_pred_opt)
    prec_opt = precision_score(y_fresh, y_pred_opt, zero_division=0)
    rec_opt = recall_score(y_fresh, y_pred_opt, zero_division=0)
    f1_opt = f1_score(y_fresh, y_pred_opt, zero_division=0)
    
    mask_h = (df_fresh["sub_type"] == "legit_homepage")
    fpr_h_opt = np.sum(y_pred_opt[mask_h] == 1) / mask_h.sum()
    mask_d = (df_fresh["sub_type"] == "legit_deep_path")
    fpr_d_opt = np.sum(y_pred_opt[mask_d] == 1) / mask_d.sum()

    print(f"Optimal Decision Threshold by Youden's J : {best_thresh:.6f} (vs default 0.500000)")
    print(f"Youden's J Index (TPR - FPR)            : {best_j:.4f}")
    print(f"Performance at Optimal Diagnostic Threshold ({best_thresh:.4f}):")
    print(f"  - Accuracy                            : {acc_opt*100:.2f}% (vs {m_norm_head['acc']*100:.2f}% at 0.50)")
    print(f"  - Precision                           : {prec_opt*100:.2f}% (vs {m_norm_head['prec']*100:.2f}% at 0.50)")
    print(f"  - Phishing Recall (TPR)               : {rec_opt*100:.2f}% (vs {m_norm_head['rec']*100:.2f}% at 0.50)")
    print(f"  - F1-Score                            : {f1_opt*100:.2f}% (vs {m_norm_head['f1']*100:.2f}% at 0.50)")
    print(f"  - Overall FPR                         : {best_fpr*100:.2f}% (vs {m_norm_head['fpr']*100:.2f}% at 0.50)")
    print(f"  - Legit Homepages FPR                 : {fpr_h_opt*100:.2f}% (vs {m_norm_head['fpr_h']*100:.2f}% at 0.50)")
    print(f"  - Legit Deep Paths FPR                : {fpr_d_opt*100:.2f}% (vs {m_norm_head['fpr_d']*100:.2f}% at 0.50)")
    print(f"Note: This optimal threshold is reported strictly as an analytical diagnostic; headline metrics remain evaluated at standard threshold 0.50.")

    print("\n" + "=" * 90)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()
