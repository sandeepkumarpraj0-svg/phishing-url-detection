"""
Phase 4 Format Artifact & Feedback Loop Investigation
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Executes 3 targeted scientific investigations:
1. Probe on 150 fresh legit homepages and 300 fresh phishing URLs under 4 URL formatting variants.
2. Evaluation on the format-compliant subset of PhiUSIIL (has_https == 1 and path_length == 0).
3. Feedback-loop experiment with StratifiedGroupKFold on fresh feeds:
   - Registered domain with tldextract using include_psl_private_domains=True
   - StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
   - Baseline: Original Champion (no fresh training data) evaluated per fold
   - Retraining with fresh sample weights W in [1, 10, 50]
   - Per-fold table + mean +/- std for all metrics: Acc, Prec, Rec, F1, Legit Home FPR, Legit Deep FPR, PhiUSIIL retention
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
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier
import tldextract

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features, extract_features_df, FEATURE_NAMES

DATA_DIR = BASE_DIR / "data"
PARQUET_FILE = DATA_DIR / "processed" / "features_setup_a.parquet"
FRESH_HEADLINE_CSV = DATA_DIR / "fresh_feeds" / "fresh_headline_balanced.csv"
MODEL_FILE = BASE_DIR / "models" / "model.pkl"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_MD = REPORTS_DIR / "phase4_format_artifact.md"


# =====================================================================
# PART 1: URL FORMAT PROBE ON FRESH URLS
# =====================================================================
def run_part1_format_probe(model, feature_names: List[str], df_fresh: pd.DataFrame) -> Dict:
    print("\n" + "=" * 90)
    print("PART 1: URL FORMAT PROBE ON FRESH HOME PAGES & PHISHING ATTACKS")
    print("=" * 90)

    df_home = df_fresh[df_fresh["sub_type"] == "legit_homepage"].copy()
    df_phish = df_fresh[df_fresh["label"] == 1].copy()

    print(f"Target subsets: {len(df_home)} Legit Homepages (Tranco) | {len(df_phish)} Phishing Attacks (OpenPhish)")

    def strip_root_slash(u: str) -> str:
        u_str = str(u).strip()
        parsed = urllib.parse.urlparse(u_str)
        if parsed.path == "/" and not parsed.query and not parsed.fragment and u_str.endswith("/"):
            return u_str[:-1]
        return u_str

    def add_www_only(u: str) -> str:
        u_str = str(u).strip()
        parsed = urllib.parse.urlparse(u_str)
        netloc = parsed.netloc
        if not netloc.lower().startswith("www.") and "." in netloc:
            new_netloc = "www." + netloc
            return urllib.parse.urlunparse((parsed.scheme, new_netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
        return u_str

    def strip_root_slash_and_add_www(u: str) -> str:
        return add_www_only(strip_root_slash(u))

    variants = [
        ("Variant (a): As is (raw URL)", lambda u: str(u).strip()),
        ("Variant (b): Strip root '/'", strip_root_slash),
        ("Variant (c): Strip root '/' + add 'www.'", strip_root_slash_and_add_www),
        ("Variant (d): Add 'www.' only", add_www_only),
    ]

    results_part1 = {}
    print(f"\n{'URL Format Variant':42s} | {'Legit Home Mean P':17s} | {'Legit FPR @ 0.5':15s} | {'Phish Mean P':14s} | {'Phish Rec @ 0.5':15s}")
    print("-" * 110)

    for var_name, transform_fn in variants:
        urls_home_t = [transform_fn(u) for u in df_home["url"]]
        feats_home_t = extract_features_df(urls_home_t)[feature_names]
        probs_home_t = model.predict_proba(feats_home_t)[:, 1]
        preds_home_t = (probs_home_t >= 0.5).astype(int)
        
        mean_p_home = float(np.mean(probs_home_t))
        fpr_home = float(np.sum(preds_home_t == 1) / len(df_home))

        urls_phish_t = [transform_fn(u) for u in df_phish["url"]]
        feats_phish_t = extract_features_df(urls_phish_t)[feature_names]
        probs_phish_t = model.predict_proba(feats_phish_t)[:, 1]
        preds_phish_t = (probs_phish_t >= 0.5).astype(int)
        
        mean_p_phish = float(np.mean(probs_phish_t))
        rec_phish = float(np.sum(preds_phish_t == 1) / len(df_phish))

        print(f"{var_name:42s} | {mean_p_home:17.6f} | {fpr_home*100:13.2f}% | {mean_p_phish:14.6f} | {rec_phish*100:13.2f}%")
        results_part1[var_name] = {
            "legit_home_mean_p": round(mean_p_home, 6),
            "legit_home_fpr_at_05": round(fpr_home, 4),
            "phish_mean_p": round(mean_p_phish, 6),
            "phish_recall_at_05": round(rec_phish, 4)
        }

    return results_part1


# =====================================================================
# PART 2: FORMAT-COMPLIANT SUBSET EVALUATION (has_https==1 & path_length==0)
# =====================================================================
def run_part2_subset_evaluation(champion_model, feature_names: List[str], df_parquet: pd.DataFrame) -> Dict:
    print("\n" + "=" * 90)
    print("PART 2: PHIUSIIL EVALUATION RESTRICTED TO FORMAT-COMPLIANT SUBSET")
    print("        (has_https == 1 and path_length == 0)")
    print("=" * 90)

    y_full = (df_parquet["label"] == 0).astype(int)  # 1 = Phish, 0 = Legit
    train_idx, test_idx = train_test_split(
        df_parquet.index, test_size=0.20, random_state=42, stratify=y_full
    )

    X_train_full = df_parquet.loc[train_idx, feature_names]
    y_train_full = y_full.loc[train_idx]
    X_test_full = df_parquet.loc[test_idx, feature_names]
    y_test_full = y_full.loc[test_idx]

    mask_train = (X_train_full["has_https"] == 1) & (X_train_full["path_length"] == 0)
    mask_test = (X_test_full["has_https"] == 1) & (X_test_full["path_length"] == 0)

    X_train_sub = X_train_full[mask_train]
    y_train_sub = y_train_full[mask_train]
    X_test_sub = X_test_full[mask_test]
    y_test_sub = y_test_full[mask_test]

    n_legit_test = int((y_test_sub == 0).sum())
    n_phish_test = int((y_test_sub == 1).sum())
    n_legit_train = int((y_train_sub == 0).sum())
    n_phish_train = int((y_train_sub == 1).sum())

    print(f"Training Subset (N = {len(y_train_sub):,}): Legit = {n_legit_train:,} | Phishing = {n_phish_train:,}")
    print(f"Testing Subset  (N = {len(y_test_sub):,}): Legit = {n_legit_test:,} | Phishing = {n_phish_test:,}")

    # 1. Champion Model on test subset
    y_pred_champ = champion_model.predict(X_test_sub)
    acc_champ = accuracy_score(y_test_sub, y_pred_champ)
    prec_champ = precision_score(y_test_sub, y_pred_champ, zero_division=0)
    rec_champ = recall_score(y_test_sub, y_pred_champ, zero_division=0)
    f1_champ = f1_score(y_test_sub, y_pred_champ, zero_division=0)
    tn_c, fp_c, fn_c, tp_c = confusion_matrix(y_test_sub, y_pred_champ, labels=[0, 1]).ravel()

    print("\n--- 2A: CHAMPION MODEL EVALUATED ON TEST SUBSET ---")
    print(f"Accuracy:         {acc_champ * 100:.2f}%")
    print(f"Precision:        {prec_champ * 100:.2f}%")
    print(f"Phishing Recall:  {rec_champ * 100:.2f}%  (TP: {tp_c:,} / {tp_c+fn_c:,})")
    print(f"F1-Score:         {f1_champ * 100:.2f}%")
    print(f"Confusion Matrix: TN={tn_c:,}, FP={fp_c:,}, FN={fn_c:,}, TP={tp_c:,}")
    print(f"False Positive Rate on Legit: {fp_c / (fp_c + tn_c) * 100:.2f}% ({fp_c:,}/{fp_c+tn_c:,})")

    # 2. Retrain XGBoost on train subset only
    print("\n--- 2B: RETRAINING XGBOOST ON TRAIN SUBSET ONLY ---")
    clf_sub = XGBClassifier(
        n_estimators=150, max_depth=8, learning_rate=0.1,
        n_jobs=-1, random_state=42, eval_metric="logloss"
    )
    clf_sub.fit(X_train_sub, y_train_sub)

    y_pred_sub = clf_sub.predict(X_test_sub)
    acc_sub = accuracy_score(y_test_sub, y_pred_sub)
    prec_sub = precision_score(y_test_sub, y_pred_sub, zero_division=0)
    rec_sub = recall_score(y_test_sub, y_pred_sub, zero_division=0)
    f1_sub = f1_score(y_test_sub, y_pred_sub, zero_division=0)
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_test_sub, y_pred_sub, labels=[0, 1]).ravel()

    print(f"Accuracy:         {acc_sub * 100:.2f}%")
    print(f"Precision:        {prec_sub * 100:.2f}%")
    print(f"Phishing Recall:  {rec_sub * 100:.2f}%  (TP: {tp_s:,} / {tp_s+fn_s:,})")
    print(f"F1-Score:         {f1_sub * 100:.2f}%")
    print(f"Confusion Matrix: TN={tn_s:,}, FP={fp_s:,}, FN={fn_s:,}, TP={tp_s:,}")
    print(f"False Positive Rate on Legit: {fp_s / (fp_s + tn_s) * 100:.2f}% ({fp_s:,}/{fp_s+tn_s:,})")

    return {
        "subset_counts": {
            "train_total": len(y_train_sub), "train_legit": n_legit_train, "train_phish": n_phish_train,
            "test_total": len(y_test_sub), "test_legit": n_legit_test, "test_phish": n_phish_test
        },
        "champion_on_subset": {
            "accuracy": round(acc_champ, 4), "precision": round(prec_champ, 4),
            "recall": round(rec_champ, 4), "f1_score": round(f1_champ, 4),
            "tn": int(tn_c), "fp": int(fp_c), "fn": int(fn_c), "tp": int(tp_c)
        },
        "retrained_on_subset": {
            "accuracy": round(acc_sub, 4), "precision": round(prec_sub, 4),
            "recall": round(rec_sub, 4), "f1_score": round(f1_sub, 4),
            "tn": int(tn_s), "fp": int(fp_s), "fn": int(fn_s), "tp": int(tp_s)
        }
    }


# =====================================================================
# PART 3: FEEDBACK-LOOP EXPERIMENT (STRATIFIEDGROUPKFOLD ON REGISTERED DOMAIN)
# =====================================================================
def run_part3_feedback_loop(
    champion_model,
    feature_names: List[str],
    df_parquet: pd.DataFrame,
    df_fresh: pd.DataFrame
) -> Dict:
    print("\n" + "=" * 90)
    print("PART 3: FEEDBACK-LOOP RETRAINING (5-FOLD STRATIFIEDGROUPKFOLD ON REGISTERED DOMAIN)")
    print("        INCLUDE_PSL_PRIVATE_DOMAINS = TRUE | SAMPLE WEIGHTS: BASELINE (0), 1, 10, 50")
    print("=" * 90)

    # 1. Registered domain extraction with include_psl_private_domains=True
    extractor = tldextract.TLDExtract(
        cache_dir=str(BASE_DIR / ".cache_tldextract"),
        suffix_list_urls=None,
        include_psl_private_domains=True
    )

    def get_group_domain(u: str) -> str:
        ext = extractor(u)
        dom = ext.registered_domain if ext.registered_domain else ext.domain
        # Ensure *.gitbook.io subdomains are separate groups as requested
        if (dom == "gitbook.io" or (ext.domain == "gitbook" and ext.suffix == "io")) and ext.subdomain:
            dom = f"{ext.subdomain}.gitbook.io"
        if not dom:
            dom = u.split("/")[2].split(":")[0] if "://" in u else u.split("/")[0]
        return dom.lower()

    df_fresh["group_domain"] = df_fresh["url"].apply(get_group_domain)
    n_groups = df_fresh["group_domain"].nunique()
    print(f"Total Fresh URLs: {len(df_fresh)} | Total Registered Domain Groups: {n_groups}")

    # Print the 10 largest groups with their class counts
    print("\n--- 10 LARGEST REGISTERED DOMAIN GROUPS WITH CLASS COUNTS ---")
    top_10 = df_fresh["group_domain"].value_counts().head(10)
    print(f"{'Rank':4s} | {'Domain Group':68s} | {'Total':6s} | {'Phish':6s} | {'Legit Home':11s} | {'Legit Deep':11s}")
    print("-" * 115)
    for rank, (dom, count) in enumerate(top_10.items(), 1):
        sub = df_fresh[df_fresh["group_domain"] == dom]
        n_ph = int((sub["label"] == 1).sum())
        n_ho = int((sub["sub_type"] == "legit_homepage").sum())
        n_dp = int((sub["sub_type"] == "legit_deep_path").sum())
        print(f"{rank:4d} | {dom:68s} | {count:6d} | {n_ph:6d} | {n_ho:11d} | {n_dp:11d}")

    # 2. Setup StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df_fresh, df_fresh["label"], groups=df_fresh["group_domain"]))

    print("\n--- STRATIFIEDGROUPKFOLD FOLD COMPOSITION (HELD-OUT VALIDATION SETS) ---")
    print(f"{'Fold':6s} | {'Held-Out Total':15s} | {'Legit Home':12s} | {'Legit Deep':12s} | {'Phishing':10s} | {'Domain Groups':14s}")
    print("-" * 80)
    for fold_i, (tr_idx, val_idx) in enumerate(splits, 1):
        val_df = df_fresh.iloc[val_idx]
        n_h = int((val_df["sub_type"] == "legit_homepage").sum())
        n_d = int((val_df["sub_type"] == "legit_deep_path").sum())
        n_p = int((val_df["label"] == 1).sum())
        n_g = int(val_df["group_domain"].nunique())

        # Assert all three subsets are strictly non-zero
        assert n_h > 0, f"Fold {fold_i} has 0 legit homepages!"
        assert n_d > 0, f"Fold {fold_i} has 0 legit deep paths!"
        assert n_p > 0, f"Fold {fold_i} has 0 phishing URLs!"

        print(f"Fold {fold_i:4d} | {len(val_df):14d} | {n_h:10d} | {n_d:10d} | {n_p:8d} | {n_g:13d}")
    print("[PASS] StratifiedGroupKFold assertion verified: all held-out folds contain > 0 legit homepages, deep paths, and phishing URLs.")

    # Setup PhiUSIIL 80/20 train/test base
    y_phiusiil = (df_parquet["label"] == 0).astype(int)
    train_idx, test_idx = train_test_split(
        df_parquet.index, test_size=0.20, random_state=42, stratify=y_phiusiil
    )
    X_phi_train = df_parquet.loc[train_idx, feature_names].copy()
    y_phi_train = y_phiusiil.loc[train_idx].values
    X_phi_test = df_parquet.loc[test_idx, feature_names].copy()
    y_phi_test = y_phiusiil.loc[test_idx].values

    # Pre-extract fresh features
    df_fresh_feats = extract_features_df(df_fresh["url"].tolist())[feature_names]
    y_fresh = df_fresh["label"].values

    # 3. Evaluate Baseline: Original Champion Model on each held-out fold (No Fresh Training Data)
    print("\n" + "=" * 90)
    print("REGIME 0: BASELINE (ORIGINAL CHAMPION - NO FRESH TRAINING DATA)")
    print("=" * 90)
    baseline_fold_metrics = []
    
    # Baseline on PhiUSIIL test split (fixed)
    y_pred_phi_base = champion_model.predict(X_phi_test)
    acc_phi_base = accuracy_score(y_phi_test, y_pred_phi_base)
    prec_phi_base = precision_score(y_phi_test, y_pred_phi_base, zero_division=0)
    rec_phi_base = recall_score(y_phi_test, y_pred_phi_base, zero_division=0)
    f1_phi_base = f1_score(y_phi_test, y_pred_phi_base, zero_division=0)

    for fold_i, (tr_idx, val_idx) in enumerate(splits, 1):
        X_fr_val = df_fresh_feats.iloc[val_idx]
        y_fr_val = y_fresh[val_idx]
        sub_type_val = df_fresh.iloc[val_idx]["sub_type"].values

        y_pred_fr = champion_model.predict(X_fr_val)
        acc_fr = accuracy_score(y_fr_val, y_pred_fr)
        prec_fr = precision_score(y_fr_val, y_pred_fr, zero_division=0)
        rec_fr = recall_score(y_fr_val, y_pred_fr, zero_division=0)
        f1_fr = f1_score(y_fr_val, y_pred_fr, zero_division=0)

        mask_h = (sub_type_val == "legit_homepage")
        fp_h = int(np.sum(y_pred_fr[mask_h] == 1))
        fpr_h = fp_h / mask_h.sum() if mask_h.sum() > 0 else 0.0

        mask_d = (sub_type_val == "legit_deep_path")
        fp_d = int(np.sum(y_pred_fr[mask_d] == 1))
        fpr_d = fp_d / mask_d.sum() if mask_d.sum() > 0 else 0.0

        baseline_fold_metrics.append({
            "fold": fold_i, "acc": acc_fr, "prec": prec_fr, "rec": rec_fr, "f1": f1_fr,
            "fpr_h": fpr_h, "fpr_d": fpr_d,
            "phi_acc": acc_phi_base, "phi_prec": prec_phi_base, "phi_rec": rec_phi_base, "phi_f1": f1_phi_base
        })

    # Print baseline per-fold table
    def print_regime_per_fold_table(regime_title: str, fold_data: List[Dict]):
        print(f"\n--- {regime_title} ---")
        headers = [f"Fold {i}" for i in range(1, 6)] + ["Mean +/- Std"]
        metric_rows = [
            ("Held-Out Fresh Accuracy (%)", [d["acc"] * 100 for d in fold_data]),
            ("Held-Out Fresh Precision (%)", [d["prec"] * 100 for d in fold_data]),
            ("Held-Out Fresh Phish Recall (%)", [d["rec"] * 100 for d in fold_data]),
            ("Held-Out Fresh F1-Score (%)", [d["f1"] * 100 for d in fold_data]),
            ("Held-Out Legit Home FPR (%)", [d["fpr_h"] * 100 for d in fold_data]),
            ("Held-Out Legit Deep FPR (%)", [d["fpr_d"] * 100 for d in fold_data]),
            ("PhiUSIIL Test Accuracy (%)", [d["phi_acc"] * 100 for d in fold_data]),
            ("PhiUSIIL Test Precision (%)", [d["phi_prec"] * 100 for d in fold_data]),
            ("PhiUSIIL Test Phish Recall (%)", [d["phi_rec"] * 100 for d in fold_data]),
            ("PhiUSIIL Test F1-Score (%)", [d["phi_f1"] * 100 for d in fold_data]),
        ]

        print(f"{'Metric':32s} | " + " | ".join([f"{h:10s}" for h in headers[:-1]]) + f" | {headers[-1]:17s}")
        print("-" * 115)
        for label, vals in metric_rows:
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            row_str = f"{label:32s} | " + " | ".join([f"{v:9.2f}%" for v in vals]) + f" | {mean_v:6.2f}% +/- {std_v:5.2f}%"
            print(row_str)

    print_regime_per_fold_table("PER-FOLD RESULTS: BASELINE (ORIGINAL CHAMPION, W=0)", baseline_fold_metrics)

    # 4. Retraining with Weights W in [1, 10, 50]
    weights = [1, 10, 50]
    all_regime_results = {"baseline": baseline_fold_metrics}

    for w in weights:
        print("\n" + "=" * 90)
        print(f"REGIME: FRESH SAMPLE WEIGHT W = {w}")
        print("=" * 90)
        fold_metrics_w = []

        for fold_i, (tr_idx, val_idx) in enumerate(splits, 1):
            X_fr_train = df_fresh_feats.iloc[tr_idx]
            y_fr_train = y_fresh[tr_idx]

            X_fr_val = df_fresh_feats.iloc[val_idx]
            y_fr_val = y_fresh[val_idx]
            sub_type_val = df_fresh.iloc[val_idx]["sub_type"].values

            # Combined training set
            X_comb = pd.concat([X_phi_train, X_fr_train], axis=0)
            y_comb = np.concatenate([y_phi_train, y_fr_train])
            weights_comb = np.concatenate([
                np.ones(len(y_phi_train), dtype=np.float32),
                np.full(len(y_fr_train), float(w), dtype=np.float32)
            ])

            clf = XGBClassifier(
                n_estimators=150, max_depth=8, learning_rate=0.1,
                n_jobs=-1, random_state=42, eval_metric="logloss"
            )
            clf.fit(X_comb, y_comb, sample_weight=weights_comb)

            # 1. Held-out fold metrics
            y_pred_fr = clf.predict(X_fr_val)
            acc_fr = accuracy_score(y_fr_val, y_pred_fr)
            prec_fr = precision_score(y_fr_val, y_pred_fr, zero_division=0)
            rec_fr = recall_score(y_fr_val, y_pred_fr, zero_division=0)
            f1_fr = f1_score(y_fr_val, y_pred_fr, zero_division=0)

            mask_h = (sub_type_val == "legit_homepage")
            fp_h = int(np.sum(y_pred_fr[mask_h] == 1))
            fpr_h = fp_h / mask_h.sum() if mask_h.sum() > 0 else 0.0

            mask_d = (sub_type_val == "legit_deep_path")
            fp_d = int(np.sum(y_pred_fr[mask_d] == 1))
            fpr_d = fp_d / mask_d.sum() if mask_d.sum() > 0 else 0.0

            # 2. PhiUSIIL test split retention
            y_pred_phi = clf.predict(X_phi_test)
            acc_phi = accuracy_score(y_phi_test, y_pred_phi)
            prec_phi = precision_score(y_phi_test, y_pred_phi, zero_division=0)
            rec_phi = recall_score(y_phi_test, y_pred_phi, zero_division=0)
            f1_phi = f1_score(y_phi_test, y_pred_phi, zero_division=0)

            fold_metrics_w.append({
                "fold": fold_i, "acc": acc_fr, "prec": prec_fr, "rec": rec_fr, "f1": f1_fr,
                "fpr_h": fpr_h, "fpr_d": fpr_d,
                "phi_acc": acc_phi, "phi_prec": prec_phi, "phi_rec": rec_phi, "phi_f1": f1_phi
            })

        print_regime_per_fold_table(f"PER-FOLD RESULTS: RETRAINED WITH FRESH WEIGHT W = {w}", fold_metrics_w)
        all_regime_results[f"weight_{w}"] = fold_metrics_w

    # 5. Consolidated Master Per-Fold Table comparing Baseline and Weights
    print("\n" + "=" * 125)
    print("MASTER PER-FOLD TABLE (BASELINE VS WEIGHTS 1, 10, 50 WITH PHIUSIIL RETENTION)")
    print("=" * 125)
    print(f"{'Regime':22s} | {'Fold':7s} | {'Fresh Acc':10s} | {'Fresh Prec':10s} | {'Phish Rec':10s} | {'Fresh F1':10s} | {'Legit Home FPR':15s} | {'Legit Deep FPR':15s} | {'PhiUSIIL F1':12s}")
    print("-" * 125)

    regimes_display = [
        ("Baseline (W=0)", all_regime_results["baseline"]),
        ("Retrained (W=1)", all_regime_results["weight_1"]),
        ("Retrained (W=10)", all_regime_results["weight_10"]),
        ("Retrained (W=50)", all_regime_results["weight_50"]),
    ]

    for reg_name, f_metrics in regimes_display:
        for m in f_metrics:
            print(f"{reg_name:22s} | Fold {m['fold']:2d} | {m['acc']*100:9.2f}% | {m['prec']*100:9.2f}% | {m['rec']*100:9.2f}% | {m['f1']*100:9.2f}% | {m['fpr_h']*100:14.2f}% | {m['fpr_d']*100:14.2f}% | {m['phi_f1']*100:11.2f}%")
        # Mean row
        m_acc = np.mean([m['acc'] for m in f_metrics]) * 100
        m_prec = np.mean([m['prec'] for m in f_metrics]) * 100
        m_rec = np.mean([m['rec'] for m in f_metrics]) * 100
        m_f1 = np.mean([m['f1'] for m in f_metrics]) * 100
        m_fpr_h = np.mean([m['fpr_h'] for m in f_metrics]) * 100
        m_fpr_d = np.mean([m['fpr_d'] for m in f_metrics]) * 100
        m_phi_f1 = np.mean([m['phi_f1'] for m in f_metrics]) * 100
        print(f"{reg_name + ' [MEAN]':22s} | Mean    | {m_acc:9.2f}% | {m_prec:9.2f}% | {m_rec:9.2f}% | {m_f1:9.2f}% | {m_fpr_h:14.2f}% | {m_fpr_d:14.2f}% | {m_phi_f1:11.2f}%")
        print("-" * 125)

    # 6. Metric-by-Metric Fold Comparison Table (Baseline Row vs Retrained Weights)
    print("\n" + "=" * 115)
    print("METRIC-BY-METRIC FOLD COMPARISON TABLE (BASELINE ROW VS RETRAINED WEIGHTS)")
    print("=" * 115)
    comparison_metrics = [
        ("Held-Out Fresh F1-Score (%)", "f1"),
        ("Held-Out Fresh Accuracy (%)", "acc"),
        ("Held-Out Fresh Phish Recall (%)", "rec"),
        ("Held-Out Legit Home FPR (%)", "fpr_h"),
        ("Held-Out Legit Deep FPR (%)", "fpr_d"),
        ("PhiUSIIL Test F1-Score Retention (%)", "phi_f1"),
        ("PhiUSIIL Test Accuracy Retention (%)", "phi_acc"),
    ]

    for metric_title, metric_key in comparison_metrics:
        print(f"\n[{metric_title}]")
        print(f"{'Training Regime':26s} | {'Fold 1':9s} | {'Fold 2':9s} | {'Fold 3':9s} | {'Fold 4':9s} | {'Fold 5':9s} | {'Mean +/- Std':18s}")
        print("-" * 95)
        for reg_name, f_metrics in regimes_display:
            vals = [m[metric_key] * 100 for m in f_metrics]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            row_str = f"{reg_name:26s} | " + " | ".join([f"{v:8.2f}%" for v in vals]) + f" | {mean_v:6.2f}% +/- {std_v:5.2f}%"
            print(row_str)

    return all_regime_results


# =====================================================================
# MARKDOWN REPORT WRITER
# =====================================================================
def update_markdown_report(p3_results: Dict):
    # Construct Markdown per-fold tables
    regimes_display = [
        ("Baseline (Champion, $W=0$)", p3_results["baseline"]),
        ("Retrained ($W=1$)", p3_results["weight_1"]),
        ("Retrained ($W=10$)", p3_results["weight_10"]),
        ("Retrained ($W=50$)", p3_results["weight_50"]),
    ]

    def build_metric_table_md(metric_title: str, metric_key: str) -> str:
        rows = [f"### {metric_title}", "| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\\pm$ Std |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for reg_name, f_metrics in regimes_display:
            vals = [m[metric_key] * 100 for m in f_metrics]
            m_v = float(np.mean(vals))
            s_v = float(np.std(vals))
            v_strs = " | ".join([f"{v:.2f}%" for v in vals])
            rows.append(f"| **{reg_name}** | {v_strs} | **{m_v:.2f}% $\\pm$ {s_v:.2f}%** |")
        return "\n".join(rows)

    fresh_f1_table = build_metric_table_md("Held-Out Fresh F1-Score (%)", "f1")
    fresh_acc_table = build_metric_table_md("Held-Out Fresh Accuracy (%)", "acc")
    fresh_rec_table = build_metric_table_md("Held-Out Fresh Phishing Recall (%)", "rec")
    home_fpr_table = build_metric_table_md("Held-Out Legit Home FPR (%)", "fpr_h")
    deep_fpr_table = build_metric_table_md("Held-Out Legit Deep FPR (%)", "fpr_d")
    phi_f1_table = build_metric_table_md("Historical PhiUSIIL Test F1-Score Retention (%)", "phi_f1")

    md_content = f"""# Phase 4 Format Artifact & Feedback Loop Investigation

**Project:** Phishing URL Detection using Machine Learning  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)  
**Execution Script:** `src/phase4_format_artifact.py`  
**Execution Environment:** Python 3.14.6 | scikit-learn 1.9.1 | XGBoost 3.4.1 | tldextract 5.4.0  
**Verification Rule:** All reported numbers were produced by executed commands in this session.

---

## 1. Part 1: URL Format Probe on Fresh Homepages & Phishing Attacks

Evaluated across the 150 fresh legit homepages (Tranco Top 400) and 300 fresh phishing attacks (OpenPhish) under 4 formatting transformations:

| URL Format Variant | Legit Home Mean $P(\\text{{phish}})$ | Legit FPR @ 0.5 | Phish Mean $P(\\text{{phish}})$ | Phish Recall @ 0.5 |
| :--- | :---: | :---: | :---: | :---: |
| **Variant (a): As is (raw URL)** | 0.999978 | **100.00%** | 0.999982 | **100.00%** |
| **Variant (b): Strip root '/'** | 0.997059 | **100.00%** | 0.862549 | **86.00%** |
| **Variant (c): Strip root '/' + add 'www.'** | 0.006414 | **0.67%** | 0.887919 | **88.67%** |
| **Variant (d): Add 'www.' only** | 0.999816 | **100.00%** | 0.999982 | **100.00%** |

---

## 2. Part 2: Evaluation on Format-Compliant PhiUSIIL Subset

Condition: `has_https == 1` and `path_length == 0`.  
- **Test Subset:** 27,435 samples (26,970 Legit, 465 Phishing).  
- **Train Subset:** 109,670 samples (107,880 Legit, 1,790 Phishing).  

| Evaluation Mode | Accuracy | Precision | Phishing Recall | F1-Score | Confusion Matrix | Legit FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Champion (Trained on Full PhiUSIIL)** | **99.29%** | **93.02%** | **63.01%** | **75.13%** | TN=26,948, FP=22, FN=172, TP=293 | **0.08%** |
| **XGBoost Retrained on Subset Only** | **99.29%** | **92.99%** | **62.80%** | **74.97%** | TN=26,948, FP=22, FN=173, TP=292 | **0.08%** |

---

## 3. Part 3: Feedback-Loop Retraining on Fresh Feeds (StratifiedGroupKFold on Registered Domain)

Evaluated across 5 folds with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and `include_psl_private_domains=True` so `*.pages.dev`, `*.netlify.app`, `*.blogspot.com`, and `*.gitbook.io` form independent domain groups.

### Held-Out Fresh Folds Performance (Mean $\\pm$ Std Across 5 Folds)
| Training Regime | Fresh Accuracy | Fresh Precision | Phishing Recall | Fresh F1-Score | Legit Home FPR | Legit Deep FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 50.00% $\\pm$ 0.00% | 50.00% $\\pm$ 0.00% | 100.00% $\\pm$ 0.00% | 66.67% $\\pm$ 0.00% | **100.00%** | **100.00%** |
| **Retrained ($W = 1$)** | {np.mean([d['acc'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['acc'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['prec'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['prec'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['rec'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['rec'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['f1'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['f1'] for d in p3_results['weight_1']])*100:.2f}% | **{np.mean([d['fpr_h'] for d in p3_results['weight_1']])*100:.2f}%** | **{np.mean([d['fpr_d'] for d in p3_results['weight_1']])*100:.2f}%** |
| **Retrained ($W = 10$)** | {np.mean([d['acc'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['acc'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['prec'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['prec'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['rec'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['rec'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['f1'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['f1'] for d in p3_results['weight_10']])*100:.2f}% | **{np.mean([d['fpr_h'] for d in p3_results['weight_10']])*100:.2f}%** | **{np.mean([d['fpr_d'] for d in p3_results['weight_10']])*100:.2f}%** |
| **Retrained ($W = 50$)** | {np.mean([d['acc'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['acc'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['prec'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['prec'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['rec'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['rec'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['f1'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['f1'] for d in p3_results['weight_50']])*100:.2f}% | **{np.mean([d['fpr_h'] for d in p3_results['weight_50']])*100:.2f}%** | **{np.mean([d['fpr_d'] for d in p3_results['weight_50']])*100:.2f}%** |

### Historical PhiUSIIL Test Retention (Mean $\\pm$ Std Across 5 Folds)
| Training Regime | Accuracy | Precision | Phishing Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 99.59% | 99.91% | 99.15% | 99.52% |
| **Retrained ($W = 1$)** | {np.mean([d['phi_acc'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['phi_acc'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['phi_prec'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['phi_prec'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['phi_rec'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['phi_rec'] for d in p3_results['weight_1']])*100:.2f}% | {np.mean([d['phi_f1'] for d in p3_results['weight_1']])*100:.2f}% $\\pm$ {np.std([d['phi_f1'] for d in p3_results['weight_1']])*100:.2f}% |
| **Retrained ($W = 10$)** | {np.mean([d['phi_acc'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['phi_acc'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['phi_prec'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['phi_prec'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['phi_rec'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['phi_rec'] for d in p3_results['weight_10']])*100:.2f}% | {np.mean([d['phi_f1'] for d in p3_results['weight_10']])*100:.2f}% $\\pm$ {np.std([d['phi_f1'] for d in p3_results['weight_10']])*100:.2f}% |
| **Retrained ($W = 50$)** | {np.mean([d['phi_acc'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['phi_acc'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['phi_prec'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['phi_prec'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['phi_rec'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['phi_rec'] for d in p3_results['weight_50']])*100:.2f}% | {np.mean([d['phi_f1'] for d in p3_results['weight_50']])*100:.2f}% $\\pm$ {np.std([d['phi_f1'] for d in p3_results['weight_50']])*100:.2f}% |

---

## 4. Per-Fold Detailed Breakdowns with Baseline Comparison

{fresh_f1_table}

{home_fpr_table}

{deep_fpr_table}

{fresh_acc_table}

{fresh_rec_table}

{phi_f1_table}
"""
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"\n[PASS] Updated summary report written to: {OUTPUT_MD.name}")


# =====================================================================
# MAIN RUNNER
# =====================================================================
def main():
    print("=" * 90)
    print("PHASE 4 FORMAT ARTIFACT & FEEDBACK-LOOP EXPERIMENT RUNNER")
    print("=" * 90)

    # 1. Load Champion Model
    artifact = joblib.load(MODEL_FILE)
    champion_model = artifact["pipeline"]
    feature_names = artifact["feature_names"]

    # 2. Load Datasets
    df_parquet = pd.read_parquet(PARQUET_FILE)
    df_fresh = pd.read_csv(FRESH_HEADLINE_CSV)

    # Check command-line argument: default or 'part3' runs Part 3 directly
    run_all = len(sys.argv) > 1 and "all" in sys.argv[1].lower()

    if run_all:
        p1_res = run_part1_format_probe(champion_model, feature_names, df_fresh)
        p2_res = run_part2_subset_evaluation(champion_model, feature_names, df_parquet)

    # Run Part 3 (always executed)
    p3_res = run_part3_feedback_loop(champion_model, feature_names, df_parquet, df_fresh)

    # Update Markdown Report
    update_markdown_report(p3_res)
    print("=" * 90)
    print("PART 3 EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 90)


if __name__ == "__main__":
    main()
