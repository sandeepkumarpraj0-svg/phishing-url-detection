"""
Phase 3: Core Model Training, Tuning & Benchmark Engine
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Trains and evaluates 4 classical ML models on Setup A (17 URL-only lexical features):
  1. Logistic Regression (with StandardScaler)
  2. Decision Tree
  3. Random Forest Classifier
  4. XGBoost Classifier

Protocol:
  - Unified Stratified 80/20 train/test split (random_state=42)
  - 5-Fold Stratified Cross-Validation on training set
  - Evaluation on held-out test set: Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - Evaluates Setup B (URL + Content baseline) for literature comparison
  - Saves best Setup A model as models/model.pkl
  - Exports benchmark metrics JSON, Markdown table, and ROC/PR plots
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
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Check for XGBoost availability
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Map target so that Phishing = 1 (Positive Class), Legitimate = 0 (Negative Class)
# In raw PhiUSIIL: 1 is Legitimate, 0 is Phishing.
# For threat detection, Recall of Phishing (catching malicious URLs) is the key metric.
PHISHING_POSITIVE = True


def load_data(setup: str = "a") -> Tuple[pd.DataFrame, pd.Series, List[str], pd.Series]:
    """Loads processed dataset and returns features X, target y, feature_names, and domain groups."""
    file_path = DATA_DIR / f"features_setup_{setup.lower()}.parquet"
    if not file_path.exists():
        raise FileNotFoundError(f"Processed file not found: {file_path}. Run src/build_features.py first.")
        
    df = pd.read_parquet(file_path)
    
    # Target conversion: 1 = Phishing, 0 = Legitimate
    if PHISHING_POSITIVE:
        y = (df["label"] == 0).astype(int)
    else:
        y = df["label"].astype(int)
        
    domains = df["Domain"] if "Domain" in df.columns else pd.Series([""] * len(df))
    
    # Exclude metadata and target columns from features
    exclude_cols = {"label", "Domain", "URL", "FILENAME"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].copy()
    
    return X, y, feature_cols, domains


def get_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Initializes the 4 classical models with calibrated hyperparameters."""
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
                solver="lbfgs"
            ))
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(
                max_depth=15,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=random_state
            ))
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state
            ))
        ]),
    }
    
    if HAS_XGB:
        models["XGBoost"] = Pipeline([
            ("clf", XGBClassifier(
                n_estimators=150,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=random_state,
                eval_metric="logloss"
            ))
        ])
    return models


def evaluate_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int = 5
) -> Dict:
    """Performs 5-fold cross validation on train set and evaluates on held-out test set."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # 1. 5-Fold Cross Validation
    cv_scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    start_cv = time.perf_counter()
    cv_results = cross_validate(model, X_train, y_train, cv=skf, scoring=cv_scoring, n_jobs=-1)
    cv_duration = time.perf_counter() - start_cv
    
    # 2. Fit on full training set
    start_fit = time.perf_counter()
    model.fit(X_train, y_train)
    fit_duration = time.perf_counter() - start_fit
    
    # 3. Predict on held-out test set
    start_infer = time.perf_counter()
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred
    infer_duration = time.perf_counter() - start_infer
    
    # Test Metrics
    test_acc = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred, zero_division=0)
    test_rec = recall_score(y_test, y_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    return {
        "cv_metrics": {
            "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_results["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_results["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_results["test_f1"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_results["test_recall"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_results["test_roc_auc"])), 4),
            "cv_duration_sec": round(cv_duration, 2)
        },
        "test_metrics": {
            "accuracy": round(float(test_acc), 4),
            "precision": round(float(test_prec), 4),
            "recall": round(float(test_rec), 4),
            "f1_score": round(float(test_f1), 4),
            "roc_auc": round(float(test_auc), 4),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp)
            },
            "fit_duration_sec": round(fit_duration, 2),
            "infer_latency_ms_per_sample": round((infer_duration / len(X_test)) * 1000, 4)
        },
        "y_prob": y_prob
    }


def run_benchmark():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 65)
    print("PHASE 3: CORE MODEL TRAINING & 4-MODEL BENCHMARK (SETUP A)")
    print("=" * 65)
    
    # 1. Load Setup A (URL-Only)
    X, y, feature_names, domains = load_data(setup="a")
    print(f"Loaded Setup A: {X.shape[0]:,} samples, {X.shape[1]} features.")
    print(f"Target Distribution: Legitimate={int((y==0).sum()):,}, Phishing={int((y==1).sum()):,}")
    
    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train set: {len(X_train):,} samples | Test set: {len(X_test):,} samples\n")
    
    models = get_models(random_state=42)
    benchmark_results = {}
    roc_curves = {}
    
    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None
    
    for name, pipeline in models.items():
        print(f"--- Training & Evaluating: {name} ---")
        res = evaluate_model(pipeline, X_train, y_train, X_test, y_test, cv_folds=5)
        
        cv_f1 = res["cv_metrics"]["cv_f1_mean"]
        test_acc = res["test_metrics"]["accuracy"]
        test_f1 = res["test_metrics"]["f1_score"]
        test_rec = res["test_metrics"]["recall"]
        test_prec = res["test_metrics"]["precision"]
        test_auc = res["test_metrics"]["roc_auc"]
        
        print(f"  5-Fold CV F1: {cv_f1*100:.2f}% (std: {res['cv_metrics']['cv_f1_std']:.3f})")
        print(f"  Held-out Test -> Acc: {test_acc*100:.2f}% | Prec: {test_prec*100:.2f}% | Rec: {test_rec*100:.2f}% | F1: {test_f1*100:.2f}% | AUC: {test_auc:.4f}")
        print(f"  Fit Time: {res['test_metrics']['fit_duration_sec']}s | Latency: {res['test_metrics']['infer_latency_ms_per_sample']:.4f} ms/URL\n")
        
        benchmark_results[name] = {
            "cv_metrics": res["cv_metrics"],
            "test_metrics": res["test_metrics"]
        }
        
        # Save ROC curve data
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        roc_curves[name] = {"fpr": fpr, "tpr": tpr, "auc": test_auc}
        
        if test_f1 > best_f1:
            best_f1 = test_f1
            best_model_name = name
            best_pipeline = pipeline

    # 2. Save Champion Model as model.pkl
    champion_path = MODELS_DIR / "model.pkl"
    joblib.dump({
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "feature_names": feature_names,
        "positive_class": "Phishing",
        "test_f1": best_f1,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }, champion_path)
    print(f"★ Saved Champion Model ({best_model_name}, F1: {best_f1*100:.2f}%) to: {champion_path}")
    
    # 3. Train Best Model on Setup B for Comparison
    print("\n" + "=" * 65)
    print("TRAINING COMPARISON SETUP B (URL + WEBPAGE CONTENT FEATURES)")
    print("=" * 65)
    X_b, y_b, feat_names_b, _ = load_data(setup="b")
    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_b, y_b, test_size=0.20, random_state=42, stratify=y_b
    )
    print(f"Loaded Setup B: {X_b.shape[0]:,} samples, {X_b.shape[1]} features.")
    
    # Train champion architecture on Setup B
    b_models = get_models(random_state=42)
    b_pipeline = b_models[best_model_name]
    res_b = evaluate_model(b_pipeline, X_train_b, y_train_b, X_test_b, y_test_b, cv_folds=5)
    
    print(f"Setup B ({best_model_name}) -> Acc: {res_b['test_metrics']['accuracy']*100:.2f}% | F1: {res_b['test_metrics']['f1_score']*100:.2f}% | Rec: {res_b['test_metrics']['recall']*100:.2f}% | AUC: {res_b['test_metrics']['roc_auc']:.4f}")
    benchmark_results[f"Setup B ({best_model_name} with Content)"] = {
        "cv_metrics": res_b["cv_metrics"],
        "test_metrics": res_b["test_metrics"]
    }
    
    # Save Setup B model
    model_b_path = MODELS_DIR / "model_setup_b.pkl"
    joblib.dump({
        "pipeline": b_pipeline,
        "model_name": best_model_name,
        "feature_names": feat_names_b,
        "test_f1": res_b["test_metrics"]["f1_score"]
    }, model_b_path)
    print(f"Saved Setup B Model to: {model_b_path.name}")
    
    # 4. Generate Figures
    print("\nGenerating benchmark comparison plots in reports/figures/...")
    
    # Figure 5: Model Metrics Bar Chart Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    model_names_plot = [m for m in benchmark_results.keys() if "Setup B" not in m]
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall (Phishing)", "F1-Score"]
    
    x = np.arange(len(model_names_plot))
    width = 0.18
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    
    for i, m_key in enumerate(metrics_to_plot):
        vals = [benchmark_results[m]["test_metrics"][m_key] * 100 for m in model_names_plot]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=metric_labels[i], color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
                        
    ax.set_title("Setup A: 4-Model Performance Benchmark on Held-out Test Set (20%)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_plot, fontsize=10, fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_ylim(80, 105)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig5_path = FIGURES_DIR / "05_model_metrics_comparison.png"
    fig.savefig(fig5_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig5_path.name}")
    
    # Figure 6: ROC Curves Overlay
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, data in roc_curves.items():
        ax.plot(data["fpr"], data["tpr"], label=f"{name} (AUC = {data['auc']:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random Guess (AUC = 0.5000)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves - Setup A", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig6_path = FIGURES_DIR / "06_roc_curves.png"
    fig.savefig(fig6_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig6_path.name}")
    
    # 5. Export Benchmark Results to JSON and Markdown Table
    json_path = REPORTS_DIR / "model_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
        
    md_table_path = REPORTS_DIR / "model_benchmark_table.md"
    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write("# Model Performance Benchmark Summary\n\n")
        f.write("| Model Setup | 5-Fold CV F1 | Test Accuracy | Test Precision | Test Recall (Phishing) | Test F1-Score | Test ROC-AUC | Inference Latency |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for m_name, d in benchmark_results.items():
            cv_f1 = f"{d['cv_metrics']['cv_f1_mean']*100:.2f}% ± {d['cv_metrics']['cv_f1_std']:.3f}"
            t = d["test_metrics"]
            f.write(f"| **{m_name}** | {cv_f1} | {t['accuracy']*100:.2f}% | {t['precision']*100:.2f}% | {t['recall']*100:.2f}% | **{t['f1_score']*100:.2f}%** | {t['roc_auc']:.4f} | {t['infer_latency_ms_per_sample']:.4f} ms |\n")
            
    print(f"\nBenchmark completed! Results saved to:\n  - {json_path.name}\n  - {md_table_path.name}")
    return benchmark_results


if __name__ == "__main__":
    run_benchmark()
