"""
Phase 4: Scientific Paper Gap Experiments (G1 - G8) & Shortcut Ablation
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Executes all empirical gap closures and ablation requested:
  - G1: Fresh-URL Cross-Dataset Evaluation:
        * Overall balanced headline set (Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR)
        * False-Positive Rate breakdown (Legit Homepages vs Legit Deep Paths)
        * Domain-disjoint subset metrics (Acc, Prec, Rec, F1, ROC-AUC, FPR breakdown)
        * Full unbalanced set metrics (Acc, Prec, Rec, F1, ROC-AUC, FPR breakdown)
        * Phishing recall split by hosting platform (pages.dev, netlify.app, blogspot.com, gitbook.io vs others)
  - G2: Domain-Grouped Split (GroupKFold on Domain) vs Random Split
  - G3: Uncertainty-first review queue & Crowdsource Label Noise Injection (Batches at 10%, 25%, 50% of training size)
  - G5: True End-to-End Latency Measurement (preprocess + features + inference on 1,000 URLs)
  - G6: Explainable AI via Tree SHAP (global beeswarm/bar & local top-3 features)
  - G7: Full Class Balancing Ablation Study (Natural vs Balanced Class Weights vs Undersampling)
  - G8: Adversarial Evasion Stress Testing on real OpenPhish URLs (HTTPS, Brand Subdomain, Benign Path, Hyphens)
  - Extra Ablation: Retraining Setup A without 'has_https' and 'path_length' (15 features)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features, extract_features_df, FEATURE_NAMES

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FRESH_DIR = DATA_DIR / "fresh_feeds"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HEADLINE_CSV = FRESH_DIR / "fresh_headline_balanced.csv"
UNBALANCED_CSV = FRESH_DIR / "fresh_full_unbalanced.csv"


# =====================================================================
# EXPERIMENT G1: Fresh-URL Cross-Dataset Generalization Test
# =====================================================================
def run_g1_fresh_url_test(champion_model: Pipeline, feature_names: List[str]) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G1: REAL FRESH-URL CROSS-DATASET EVALUATION")
    print("=" * 80)
    
    if not HEADLINE_CSV.exists() or not UNBALANCED_CSV.exists():
        from src.build_fresh_set import build_fresh_sets
        build_fresh_sets()
        
    df_headline = pd.read_csv(HEADLINE_CSV)
    df_unbalanced = pd.read_csv(UNBALANCED_CSV)
    
    # Helper to compute comprehensive metrics
    def evaluate_url_dataframe(df_subset: pd.DataFrame, tag: str) -> Dict:
        df_feat = extract_features_df(df_subset["url"].tolist())
        X = df_feat[feature_names]
        y = df_subset["label"].values  # 1 = Phish, 0 = Legit
        
        y_pred = champion_model.predict(X)
        y_prob = champion_model.predict_proba(X)[:, 1]
        
        acc = accuracy_score(y, y_pred)
        prec = precision_score(y, y_pred, zero_division=0)
        rec = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        auc = roc_auc_score(y, y_prob) if len(np.unique(y)) > 1 else 0.5
        tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        # FPR separately for homepages and deep paths
        mask_home = (df_subset["sub_type"] == "legit_homepage")
        mask_deep = (df_subset["sub_type"] == "legit_deep_path")
        
        n_home = int(mask_home.sum())
        fp_home = int(np.sum(y_pred[mask_home] == 1))
        fpr_home = fp_home / n_home if n_home > 0 else 0.0
        
        n_deep = int(mask_deep.sum())
        fp_deep = int(np.sum(y_pred[mask_deep] == 1))
        fpr_deep = fp_deep / n_deep if n_deep > 0 else 0.0
        
        print(f"\n--- {tag} (N = {len(df_subset):,}) ---")
        print(f"Accuracy:                      {acc * 100:.2f}%")
        print(f"Precision:                     {prec * 100:.2f}%")
        print(f"Recall (Phishing Caught):      {rec * 100:.2f}%  (TP: {tp:,} / {tp+fn:,})")
        print(f"F1-Score:                      {f1 * 100:.2f}%")
        print(f"ROC-AUC:                       {auc:.4f}")
        print(f"Overall False Positive Rate:   {fpr * 100:.2f}%  (Legit flagged as phish: {fp:,} / {fp+tn:,})")
        print(f"Overall False Negative Rate:   {fnr * 100:.2f}%  (Missed phishing: {fn:,} / {fn+tp:,})")
        print(f"  - Legit Homepages FPR:       {fpr_home * 100:.2f}% ({fp_home:,} / {n_home:,})")
        print(f"  - Legit Deep Paths FPR:      {fpr_deep * 100:.2f}% ({fp_deep:,} / {n_deep:,})")
        
        return {
            "sample_count": len(df_subset),
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "fpr": round(float(fpr), 4),
            "fnr": round(float(fnr), 4),
            "fpr_homepages": round(float(fpr_home), 4),
            "fpr_deep_paths": round(float(fpr_deep), 4),
            "fp_homepages": fp_home,
            "n_homepages": n_home,
            "fp_deep_paths": fp_deep,
            "n_deep_paths": n_deep
        }

    # 1. Headline Balanced Set
    res_headline = evaluate_url_dataframe(df_headline, "TABLE G1-A: BALANCED HEADLINE SET")
    
    # 2. Domain-Disjoint Subset of Headline Set
    df_disjoint = df_headline[df_headline["domain_in_train"] == 0]
    res_disjoint = evaluate_url_dataframe(df_disjoint, "TABLE G1-B: DOMAIN-DISJOINT SUBSET OF HEADLINE SET")
    
    # 3. Full Unbalanced Set
    res_unbalanced = evaluate_url_dataframe(df_unbalanced, "TABLE G1-C: FULL UNBALANCED SET")
    
    # 4. Phishing Recall Split by Hosting Platform
    print("\n--- TABLE G1-D: PHISHING RECALL SPLIT BY HOSTING PLATFORM ---")
    phish_df = df_headline[df_headline["label"] == 1].copy()
    abuse_platforms = ["pages.dev", "netlify.app", "blogspot.com", "gitbook.io"]
    
    mask_abuse = phish_df["url"].str.lower().apply(lambda u: any(p in u for p in abuse_platforms))
    df_abuse = phish_df[mask_abuse]
    df_other_phish = phish_df[~mask_abuse]
    
    # Evaluate recall on abuse platforms
    feats_abuse = extract_features_df(df_abuse["url"].tolist())[feature_names]
    pred_abuse = champion_model.predict(feats_abuse)
    rec_abuse = float(np.mean(pred_abuse == 1))
    
    # Evaluate recall on other phishing
    feats_other = extract_features_df(df_other_phish["url"].tolist())[feature_names]
    pred_other = champion_model.predict(feats_other)
    rec_other = float(np.mean(pred_other == 1))
    
    print(f"{'Hosting Platform Group':45s} | {'Sample Count':12s} | {'Phish Caught':14s} | {'Recall (%)':12s}")
    print("-" * 90)
    print(f"{'Abuse Platforms (pages.dev, netlify, blogspot, gitbook)':45s} | {len(df_abuse):12d} | {int(np.sum(pred_abuse == 1)):14d} | {rec_abuse*100:11.2f}%")
    print(f"{'All Other Phishing Domains':45s} | {len(df_other_phish):12d} | {int(np.sum(pred_other == 1)):14d} | {rec_other*100:11.2f}%")
    print(f"{'Total Phishing URLs':45s} | {len(phish_df):12d} | {int(np.sum(pred_abuse == 1) + np.sum(pred_other == 1)):14d} | {recall_score(phish_df['label'], champion_model.predict(extract_features_df(phish_df['url'].tolist())[feature_names]))*100:11.2f}%")
    
    # Per-platform breakdown
    for p in abuse_platforms:
        sub = phish_df[phish_df["url"].str.lower().str.contains(p, regex=False)]
        if len(sub) > 0:
            p_pred = champion_model.predict(extract_features_df(sub["url"].tolist())[feature_names])
            print(f"  * {p:25s}: {len(sub):3d} URLs | Caught: {int(np.sum(p_pred == 1)):3d} | Recall: {np.mean(p_pred == 1)*100:.2f}%")
            
    return {
        "headline_balanced": res_headline,
        "domain_disjoint_subset": res_disjoint,
        "full_unbalanced": res_unbalanced,
        "hosting_platform_split": {
            "abuse_platforms": {
                "platforms": abuse_platforms,
                "sample_count": len(df_abuse),
                "phish_caught": int(np.sum(pred_abuse == 1)),
                "recall": round(rec_abuse, 4)
            },
            "other_phishing": {
                "sample_count": len(df_other_phish),
                "phish_caught": int(np.sum(pred_other == 1)),
                "recall": round(rec_other, 4)
            }
        }
    }


# =====================================================================
# EXPERIMENT G2: Domain-Grouped Split vs Random Split
# =====================================================================
def run_g2_domain_split_test(X: pd.DataFrame, y: pd.Series, domains: pd.Series) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G2: DOMAIN-GROUPED SPLIT VS RANDOM SPLIT")
    print("=" * 80)
    print(f"Dataset: {len(X):,} samples across {domains.nunique():,} unique domains.")
    
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=15, min_samples_split=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42, eval_metric="logloss")
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)
    
    results = {}
    print(f"\n{'Model':18s} | {'Random Split F1':17s} | {'Domain-Grouped F1':17s} | {'F1 Drop (Delta)':15s}")
    print("-" * 75)
    
    for name, clf in models.items():
        cv_rand = cross_validate(clf, X, y, cv=skf, scoring=["accuracy", "f1", "recall"], n_jobs=-1)
        rand_f1 = float(np.mean(cv_rand["test_f1"]))
        rand_acc = float(np.mean(cv_rand["test_accuracy"]))
        
        cv_group = cross_validate(clf, X, y, groups=domains, cv=gkf, scoring=["accuracy", "f1", "recall"], n_jobs=-1)
        group_f1 = float(np.mean(cv_group["test_f1"]))
        group_acc = float(np.mean(cv_group["test_accuracy"]))
        
        f1_drop = (rand_f1 - group_f1) * 100
        print(f"{name:18s} | {rand_f1*100:6.2f}% (Acc {rand_acc*100:.1f}%) | {group_f1*100:6.2f}% (Acc {group_acc*100:.1f}%) | -{f1_drop:5.2f}%")
        
        results[name] = {
            "random_split_f1": round(rand_f1, 4),
            "random_split_acc": round(rand_acc, 4),
            "domain_grouped_f1": round(group_f1, 4),
            "domain_grouped_acc": round(group_acc, 4),
            "f1_drop_pct": round(f1_drop, 2)
        }
        
    return results


# =====================================================================
# EXPERIMENT G3: Crowdsourced Feedback & Noise Batches (10%, 25%, 50%)
# =====================================================================
def run_g3_crowdsource_noise_test(
    champion_model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G3: CROWDSOURCED NOISE BATCHES (10%, 25%, 50% OF TRAINING SIZE)")
    print("=" * 80)
    
    # 1. Uncertainty Sampling Triage
    probs = champion_model.predict_proba(X_test)[:, 1]
    uncertain_mask = np.abs(probs - 0.5) <= 0.10
    n_uncertain = int(uncertain_mask.sum())
    pct_uncertain = (n_uncertain / len(X_test)) * 100
    print(f"Uncertainty-First Review Queue (|P - 0.5| <= 0.10):")
    print(f"  - Flagged for Human Review: {n_uncertain:,} / {len(X_test):,} URLs ({pct_uncertain:.2f}%)")
    print(f"  - Auto-Resolved Confident:  {len(X_test) - n_uncertain:,} ({100 - pct_uncertain:.2f}%)")
    
    # 2. Large Scale Crowdsourced Feedback Batches: 10%, 25%, 50% of training size
    n_train_total = len(X_train)
    batch_percentages = [0.10, 0.25, 0.50]
    noise_rates = [0.0, 0.05, 0.10, 0.20]
    
    results = {}
    print(f"\nTraining Size: {n_train_total:,} URLs")
    print(f"{'Batch Size (% of Train)':25s} | {'Batch Samples':14s} | {'Noise Rate':11s} | {'Test Accuracy':14s} | {'Phishing Recall':16s} | {'F1-Score':10s}")
    print("-" * 100)
    
    for pct in batch_percentages:
        batch_size = int(n_train_total * pct)
        batch_tag = f"{int(pct*100)}% ({batch_size:,} URLs)"
        results[batch_tag] = {}
        
        rng = np.random.RandomState(42)
        batch_indices = rng.choice(n_train_total, size=batch_size, replace=False)
        
        base_mask = np.ones(n_train_total, dtype=bool)
        base_mask[batch_indices] = False
        X_base = X_train.iloc[base_mask]
        y_base = y_train.iloc[base_mask]
        
        X_feedback = X_train.iloc[batch_indices].copy()
        y_feedback_clean = y_train.iloc[batch_indices].values.copy()
        
        for noise in noise_rates:
            y_feedback_noisy = y_feedback_clean.copy()
            if noise > 0:
                n_flip = int(batch_size * noise)
                flip_idx = rng.choice(batch_size, size=n_flip, replace=False)
                y_feedback_noisy[flip_idx] = 1 - y_feedback_noisy[flip_idx]
                
            X_combined = pd.concat([X_base, X_feedback], axis=0)
            y_combined = np.concatenate([y_base.values, y_feedback_noisy])
            
            clf = XGBClassifier(
                n_estimators=100, max_depth=8, learning_rate=0.1,
                n_jobs=-1, random_state=42, eval_metric="logloss"
            )
            clf.fit(X_combined, y_combined)
            
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            print(f"{batch_tag:25s} | {batch_size:14,d} | {int(noise*100):9d}% | {acc*100:12.2f}% | {rec*100:14.2f}% | {f1*100:8.2f}%")
            results[batch_tag][f"noise_{int(noise*100)}pct"] = {
                "batch_samples": batch_size,
                "noise_rate": noise,
                "accuracy": round(float(acc), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4)
            }
            
    return {
        "uncertainty_triage": {
            "queue_count": n_uncertain,
            "queue_pct": round(float(pct_uncertain), 2)
        },
        "batches": results
    }


# =====================================================================
# EXPERIMENT G5: True End-to-End Latency Measurement
# =====================================================================
def run_g5_latency_benchmark(champion_model: Pipeline, feature_names: List[str]) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G5: TRUE END-TO-END LATENCY BENCHMARK")
    print("=" * 80)
    
    test_urls = [
        "https://www.google.com/search?q=machine+learning+cybersecurity",
        "http://paypal.com.account-update.xyz/login.php?client_id=19823",
        "https://en.wikipedia.org/wiki/Phishing_investigation_methods",
        "http://192.168.1.100/admin/auth/verify.html"
    ] * 250  # 1,000 URLs
    
    t_feat_list = []
    t_infer_list = []
    t_total_list = []
    
    for u in test_urls:
        t0 = time.perf_counter()
        feats = extract_url_lexical_features(u)
        t1 = time.perf_counter()
        
        df_one = pd.DataFrame([feats])[feature_names]
        _ = champion_model.predict_proba(df_one)
        t2 = time.perf_counter()
        
        t_feat_list.append((t1 - t0) * 1000)
        t_infer_list.append((t2 - t1) * 1000)
        t_total_list.append((t2 - t0) * 1000)
        
    mean_feat = float(np.mean(t_feat_list))
    mean_infer = float(np.mean(t_infer_list))
    mean_total = float(np.mean(t_total_list))
    p95_total = float(np.percentile(t_total_list, 95))
    
    print(f"Sequentially profiled 1,000 URLs:")
    print(f"  - String Parsing & Feature Extraction: {mean_feat:.4f} ms/URL")
    print(f"  - Model Inference (XGBoost):           {mean_infer:.4f} ms/URL")
    print(f"  - True End-to-End Latency (Mean):      {mean_total:.4f} ms/URL")
    print(f"  - 95th Percentile Latency:             {p95_total:.4f} ms/URL")
    
    return {
        "mean_feature_extraction_ms": round(mean_feat, 4),
        "mean_inference_ms": round(mean_infer, 4),
        "mean_total_end_to_end_ms": round(mean_total, 4),
        "p95_total_latency_ms": round(p95_total, 4)
    }


# =====================================================================
# EXPERIMENT G6: Explainable AI with Tree SHAP
# =====================================================================
def run_g6_shap_explainability(
    champion_pipeline: Pipeline,
    X_train: pd.DataFrame,
    feature_names: List[str]
) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G6: EXPLAINABLE AI VIA TREE SHAP")
    print("=" * 80)
    
    clf = champion_pipeline.named_steps["clf"]
    
    bg_sample = X_train.sample(n=500, random_state=42)
    explainer = shap.TreeExplainer(clf, bg_sample)
    
    sample_eval = X_train.sample(n=500, random_state=123)
    shap_values = explainer(sample_eval)
    
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    shap_ranking = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)
    
    print("Global Top 8 Features by Mean |SHAP| Value:")
    for rank, (feat, val) in enumerate(shap_ranking.head(8).items(), 1):
        print(f"  {rank}. {feat:25s}: {val:.4f}")
        
    fig, ax = plt.subplots(figsize=(8, 5))
    shap_ranking.head(10).sort_values(ascending=True).plot(kind="barh", color="#2c3e50", ax=ax)
    ax.set_title("Tree SHAP Global Feature Importance (Setup A Champion)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
    plt.tight_layout()
    fig_path = FIGURES_DIR / "07_shap_summary.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved SHAP summary figure to: {fig_path.name}")
    
    return {
        "top_shap_features": shap_ranking.head(10).to_dict(),
        "summary_figure": str(fig_path.name)
    }


# =====================================================================
# EXPERIMENT G7: Full Class Balancing Ablation Table
# =====================================================================
def run_g7_balancing_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G7: CLASS BALANCING ABLATION STUDY (FULL BENCHMARK TABLE)")
    print("=" * 80)
    
    n_legit_train = int((y_train == 0).sum())
    n_phish_train = int((y_train == 1).sum())
    
    # 1. Natural Distribution
    clf_natural = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42, eval_metric="logloss")
    clf_natural.fit(X_train, y_train)
    p_nat = clf_natural.predict(X_test)
    
    # 2. Balanced Class Weights
    scale_pos = n_legit_train / n_phish_train
    clf_weighted = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, scale_pos_weight=scale_pos, n_jobs=-1, random_state=42, eval_metric="logloss")
    clf_weighted.fit(X_train, y_train)
    p_wt = clf_weighted.predict(X_test)
    
    # 3. Random Undersampling
    legit_idx = y_train[y_train == 0].index
    phish_idx = y_train[y_train == 1].index
    sub_legit_idx = np.random.RandomState(42).choice(legit_idx, size=n_phish_train, replace=False)
    under_idx = np.concatenate([sub_legit_idx, phish_idx])
    
    X_under = X_train.loc[under_idx]
    y_under = y_train.loc[under_idx]
    
    clf_under = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, n_jobs=-1, random_state=42, eval_metric="logloss")
    clf_under.fit(X_under, y_under)
    p_und = clf_under.predict(X_test)
    
    regimes = [
        ("Natural (Unmodified)", y_test, p_nat, f"{n_legit_train:,} Legit / {n_phish_train:,} Phish (1.34:1)"),
        ("Cost-Sensitive (Weighted)", y_test, p_wt, f"scale_pos_weight={scale_pos:.4f}"),
        ("Undersampling (Paper Method)", y_test, p_und, f"{n_phish_train:,} Legit / {n_phish_train:,} Phish (dropped {n_legit_train - n_phish_train:,} legit)")
    ]
    
    results = {}
    print(f"\n{'Balancing Regime':30s} | {'Test Accuracy':14s} | {'Test Precision':15s} | {'Phishing Recall':16s} | {'F1-Score':10s}")
    print("-" * 95)
    for name, yt, yp, note in regimes:
        acc = accuracy_score(yt, yp)
        prec = precision_score(yt, yp)
        rec = recall_score(yt, yp)
        f1 = f1_score(yt, yp)
        print(f"{name:30s} | {acc*100:12.2f}% | {prec*100:13.2f}% | {rec*100:14.2f}% | {f1*100:8.2f}%")
        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "note": note
        }
        
    print("-" * 95)
    return results


# =====================================================================
# EXPERIMENT G8: Adversarial Evasion Stress Testing
# =====================================================================
def run_g8_evasion_test(
    champion_pipeline: Pipeline,
    feature_names: List[str]
) -> Dict:
    print("\n" + "=" * 80)
    print("EXPERIMENT G8: ADVERSARIAL EVASION STRESS TESTING (REAL OPENPHISH URLS)")
    print("=" * 80)
    
    df_fresh = pd.read_csv(HEADLINE_CSV)
    phish_urls = df_fresh[df_fresh["label"] == 1]["url"].tolist()
    print(f"Attacking Champion Model with {len(phish_urls)} Real Confirmed Phishing URLs...")
    
    # Baseline
    df_base = extract_features_df(phish_urls)[feature_names]
    base_pred = champion_pipeline.predict(df_base)
    base_recall = float(np.mean(base_pred == 1))
    
    # Mutation 1: Prepend HTTPS
    m1_urls = [u.replace("http://", "https://") if u.startswith("http://") else u for u in phish_urls]
    df_m1 = extract_features_df(m1_urls)[feature_names]
    m1_pred = champion_pipeline.predict(df_m1)
    m1_recall = float(np.mean(m1_pred == 1))
    
    # Mutation 2: Subdomain Injection
    m2_urls = []
    for u in phish_urls:
        if "://" in u:
            scheme, rest = u.split("://", 1)
            m2_urls.append(f"{scheme}://paypal.com.verify.{rest}")
        else:
            m2_urls.append(f"paypal.com.verify.{u}")
    df_m2 = extract_features_df(m2_urls)[feature_names]
    m2_pred = champion_pipeline.predict(df_m2)
    m2_recall = float(np.mean(m2_pred == 1))
    
    # Mutation 3: Path Elongation
    m3_urls = [f"{u.rstrip('/')}/help/en-us/faq/official-support/overview" for u in phish_urls]
    df_m3 = extract_features_df(m3_urls)[feature_names]
    m3_pred = champion_pipeline.predict(df_m3)
    m3_recall = float(np.mean(m3_pred == 1))
    
    # Mutation 4: Hyphen Token Obfuscation
    m4_urls = [u.replace(".", "-dot-") if "." in u else u for u in phish_urls]
    df_m4 = extract_features_df(m4_urls)[feature_names]
    m4_pred = champion_pipeline.predict(df_m4)
    m4_recall = float(np.mean(m4_pred == 1))
    
    mutations = [
        ("Original Unmodified Phishing", base_recall, 0.0),
        ("Mutation 1: HTTPS Prefix Injection", m1_recall, (base_recall - m1_recall) * 100),
        ("Mutation 2: Trusted Brand Subdomain", m2_recall, (base_recall - m2_recall) * 100),
        ("Mutation 3: Benign Path Elongation", m3_recall, (base_recall - m3_recall) * 100),
        ("Mutation 4: Hyphen Token Obfuscation", m4_recall, (base_recall - m4_recall) * 100)
    ]
    
    results = {}
    print(f"\n{'Adversarial Strategy':38s} | {'Phishing Recall':16s} | {'Evasion Drop (Delta)':22s}")
    print("-" * 82)
    for name, rec, ev_rate in mutations:
        print(f"{name:38s} | {rec*100:14.2f}% | {ev_rate:20.2f}%")
        results[name] = {
            "phishing_recall": round(float(rec), 4),
            "evasion_success_rate_drop": round(float(ev_rate), 2)
        }
        
    return results


# =====================================================================
# EXTRA ABLATION: Retraining Setup A Without 'has_https' and 'path_length'
# =====================================================================
def run_shortcut_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: List[str]
) -> Dict:
    print("\n" + "=" * 80)
    print("SHORTCUT ABLATION: RETRAINING SETUP A WITHOUT 'has_https' & 'path_length'")
    print("=" * 80)
    
    shortcut_cols = ["has_https", "path_length"]
    reduced_features = [f for f in feature_names if f not in shortcut_cols]
    print(f"Features: 17 PRD features -> {len(reduced_features)} robust features.")
    print(f"Removed shortcut features: {shortcut_cols}")
    
    X_train_red = X_train[reduced_features]
    X_test_red = X_test[reduced_features]
    
    # 1. 5-Fold Stratified CV on reduced features
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_red = XGBClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, subsample=0.85, colsample_bytree=0.85, n_jobs=-1, random_state=42, eval_metric="logloss")
    cv_res = cross_validate(clf_red, X_train_red, y_train, cv=skf, scoring=["accuracy", "f1", "recall"], n_jobs=-1)
    
    cv_f1_red = float(np.mean(cv_res["test_f1"]))
    cv_acc_red = float(np.mean(cv_res["test_accuracy"]))
    
    # 2. Fit on full training set
    clf_red.fit(X_train_red, y_train)
    
    # 3. Evaluate on PhiUSIIL Held-Out Test Set
    y_test_pred = clf_red.predict(X_test_red)
    acc_test = accuracy_score(y_test, y_test_pred)
    rec_test = recall_score(y_test, y_test_pred)
    prec_test = precision_score(y_test, y_test_pred)
    f1_test = f1_score(y_test, y_test_pred)
    
    base_test_acc = 0.9959
    base_test_rec = 0.9915
    base_test_f1 = 0.9952
    
    print("\n--- PERFORMANCE ON PHIUSIIL TEST SET (15 FEATURES VS 17 FEATURES) ---")
    print(f"{'Metric':25s} | {'17 Features (Baseline)':24s} | {'15 Features (Ablated)':22s} | {'Drop (Delta)':12s}")
    print("-" * 90)
    print(f"{'Accuracy':25s} | {base_test_acc*100:22.2f}% | {acc_test*100:20.2f}% | -{(base_test_acc - acc_test)*100:10.2f}%")
    print(f"{'Phishing Recall':25s} | {base_test_rec*100:22.2f}% | {rec_test*100:20.2f}% | -{(base_test_rec - rec_test)*100:10.2f}%")
    print(f"{'F1-Score':25s} | {base_test_f1*100:22.2f}% | {f1_test*100:20.2f}% | -{(base_test_f1 - f1_test)*100:10.2f}%")
    
    # 4. Evaluate on Real Fresh Set
    df_fresh = pd.read_csv(HEADLINE_CSV)
    df_fresh_feats = extract_features_df(df_fresh["url"].tolist())
    X_fresh_red = df_fresh_feats[reduced_features]
    y_fresh = df_fresh["label"].values
    
    y_fresh_pred = clf_red.predict(X_fresh_red)
    acc_fresh = accuracy_score(y_fresh, y_fresh_pred)
    rec_fresh = recall_score(y_fresh, y_fresh_pred)
    prec_fresh = precision_score(y_fresh, y_fresh_pred, zero_division=0)
    f1_fresh = f1_score(y_fresh, y_fresh_pred, zero_division=0)
    
    mask_deep = (df_fresh["sub_type"] == "legit_deep_path")
    fp_deep_red = int(np.sum(y_fresh_pred[mask_deep] == 1))
    fpr_deep_red = fp_deep_red / mask_deep.sum()
    
    mask_home = (df_fresh["sub_type"] == "legit_homepage")
    fp_home_red = int(np.sum(y_fresh_pred[mask_home] == 1))
    fpr_home_red = fp_home_red / mask_home.sum()
    
    print("\n--- PERFORMANCE ON REAL FRESH FEEDS (15 FEATURES VS 17 FEATURES) ---")
    print(f"Fresh Set Accuracy (15 feats):        {acc_fresh*100:.2f}%")
    print(f"Fresh Set Phish Recall (15 feats):    {rec_fresh*100:.2f}%")
    print(f"Fresh Set Precision (15 feats):       {prec_fresh*100:.2f}%")
    print(f"Fresh Set F1-Score (15 feats):        {f1_fresh*100:.2f}%")
    print(f"Legit Deep Paths FPR (15 feats):      {fpr_deep_red*100:.2f}% ({fp_deep_red}/{mask_deep.sum()})")
    print(f"Legit Homepages FPR (15 feats):       {fpr_home_red*100:.2f}% ({fp_home_red}/{mask_home.sum()})")
    
    return {
        "reduced_features_count": len(reduced_features),
        "removed_features": shortcut_cols,
        "phiusiil_cv_f1": round(cv_f1_red, 4),
        "phiusiil_test_acc": round(acc_test, 4),
        "phiusiil_test_recall": round(rec_test, 4),
        "phiusiil_test_f1": round(f1_test, 4),
        "fresh_test_acc": round(acc_fresh, 4),
        "fresh_test_recall": round(rec_fresh, 4),
        "fresh_test_precision": round(prec_fresh, 4),
        "fresh_test_f1": round(f1_fresh, 4),
        "fpr_deep_paths": round(fpr_deep_red, 4),
        "fpr_homepages": round(fpr_home_red, 4)
    }


# =====================================================================
# MASTER RUNNER
# =====================================================================
def run_all_experiments():
    print("=" * 80)
    print("STARTING FULL PHASE 4: RIGOROUS SCIENTIFIC EVALUATION & GAP EXPERIMENTS")
    print("=" * 80)
    
    # 1. Load Champion Model
    model_path = MODELS_DIR / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}. Run src/train.py first.")
    artifact = joblib.load(model_path)
    champion_pipeline = artifact["pipeline"]
    feature_names = artifact["feature_names"]
    
    # 2. Load Setup A Data
    from src.train import load_data
    X, y, _, domains = load_data(setup="a")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    all_findings = {}
    
    # G1: Real Fresh URL Cross-Dataset Test
    all_findings["G1_fresh_url_test"] = run_g1_fresh_url_test(champion_pipeline, feature_names)
    
    # G2: Domain-Grouped Split
    all_findings["G2_domain_split"] = run_g2_domain_split_test(X, y, domains)
    
    # G3: Crowdsource Noise Batches (10%, 25%, 50%)
    all_findings["G3_crowdsource_noise"] = run_g3_crowdsource_noise_test(champion_pipeline, X_train, y_train, X_test, y_test)
    
    # G5: True Latency
    all_findings["G5_latency"] = run_g5_latency_benchmark(champion_pipeline, feature_names)
    
    # G6: Explainable AI with Tree SHAP
    all_findings["G6_shap"] = run_g6_shap_explainability(champion_pipeline, X_train, feature_names)
    
    # G7: Full Balancing Table
    all_findings["G7_balancing_ablation"] = run_g7_balancing_ablation(X_train, y_train, X_test, y_test)
    
    # G8: Adversarial Evasion Test on Real OpenPhish URLs
    all_findings["G8_evasion_test"] = run_g8_evasion_test(champion_pipeline, feature_names)
    
    # Extra Ablation: Retrained without shortcuts
    all_findings["Ablation_no_shortcuts"] = run_shortcut_ablation(X_train, y_train, X_test, y_test, feature_names)
    
    # Save findings JSON
    out_json = REPORTS_DIR / "experimental_findings.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_findings, f, indent=2)
    print(f"\n[PASS] All Phase 4 experimental findings saved to: {out_json.name}")
    print("=" * 80)
    
    return all_findings


if __name__ == "__main__":
    run_all_experiments()
