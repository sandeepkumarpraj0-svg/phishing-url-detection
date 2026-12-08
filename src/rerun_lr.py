"""
Targeted re-evaluation for Logistic Regression Pipeline
Configuration:
  - StandardScaler()
  - LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42)
  - Identical Stratified 80/20 split and 5-fold CV
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

# 1. Load Setup A features
df = pd.read_parquet(DATA_DIR / "features_setup_a.parquet")
y = (df["label"] == 0).astype(int)  # 1 = Phishing, 0 = Legitimate
exclude = {"label", "Domain", "URL", "FILENAME"}
feat_cols = [c for c in df.columns if c not in exclude]
X = df[feat_cols]

# 2. Exact same 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Pipeline: StandardScaler + LogisticRegression(max_iter=2000, class_weight='balanced')
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
        solver="lbfgs"
    ))
])

# 4. 5-Fold Stratified CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_validate(
    lr_pipeline, X_train, y_train, cv=skf,
    scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    n_jobs=-1
)

cv_f1_mean = float(np.mean(cv_scores["test_f1"]))
cv_f1_std = float(np.std(cv_scores["test_f1"]))
cv_acc_mean = float(np.mean(cv_scores["test_accuracy"]))
cv_rec_mean = float(np.mean(cv_scores["test_recall"]))
cv_prec_mean = float(np.mean(cv_scores["test_precision"]))
cv_auc_mean = float(np.mean(cv_scores["test_roc_auc"]))

# 5. Fit on full training set
lr_pipeline.fit(X_train, y_train)

# 6. Evaluate on held-out test set
y_pred = lr_pipeline.predict(X_test)
y_prob = lr_pipeline.predict_proba(X_test)[:, 1]

test_acc = float(accuracy_score(y_test, y_pred))
test_prec = float(precision_score(y_test, y_pred))
test_rec = float(recall_score(y_test, y_pred))
test_f1 = float(f1_score(y_test, y_pred))
test_auc = float(roc_auc_score(y_test, y_prob))

print("=" * 60)
print("LOGISTIC REGRESSION BENCHMARK RESULTS")
print("Configuration: StandardScaler, max_iter=2000, class_weight='balanced'")
print("=" * 60)
print(f"5-Fold CV F1:     {cv_f1_mean * 100:.2f}% (std: {cv_f1_std:.4f})")
print(f"5-Fold CV Recall: {cv_rec_mean * 100:.2f}%")
print(f"5-Fold CV Acc:    {cv_acc_mean * 100:.2f}%")
print(f"5-Fold CV ROC-AUC:{cv_auc_mean:.4f}")
print("-" * 60)
print(f"Test Accuracy:    {test_acc * 100:.2f}%")
print(f"Test Precision:   {test_prec * 100:.2f}%")
print(f"Test Recall:      {test_rec * 100:.2f}%")
print(f"Test F1-Score:    {test_f1 * 100:.2f}%")
print(f"Test ROC-AUC:     {test_auc:.4f}")
print("=" * 60)

# Update reports/model_benchmark_results.json
json_path = REPORTS_DIR / "model_benchmark_results.json"
if json_path.exists():
    with open(json_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    
    bench["Logistic Regression"]["cv_metrics"]["cv_f1_mean"] = round(cv_f1_mean, 4)
    bench["Logistic Regression"]["cv_metrics"]["cv_f1_std"] = round(cv_f1_std, 4)
    bench["Logistic Regression"]["cv_metrics"]["cv_accuracy_mean"] = round(cv_acc_mean, 4)
    bench["Logistic Regression"]["cv_metrics"]["cv_recall_mean"] = round(cv_rec_mean, 4)
    bench["Logistic Regression"]["cv_metrics"]["cv_roc_auc_mean"] = round(cv_auc_mean, 4)
    bench["Logistic Regression"]["test_metrics"]["accuracy"] = round(test_acc, 4)
    bench["Logistic Regression"]["test_metrics"]["precision"] = round(test_prec, 4)
    bench["Logistic Regression"]["test_metrics"]["recall"] = round(test_rec, 4)
    bench["Logistic Regression"]["test_metrics"]["f1_score"] = round(test_f1, 4)
    bench["Logistic Regression"]["test_metrics"]["roc_auc"] = round(test_auc, 4)
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bench, f, indent=2)

# Update reports/model_benchmark_table.md
md_path = REPORTS_DIR / "model_benchmark_table.md"
if json_path.exists():
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Model Performance Benchmark Summary\n\n")
        f.write("| Model Setup | 5-Fold CV F1 | Test Accuracy | Test Precision | Test Recall (Phishing) | Test F1-Score | Test ROC-AUC | Inference Latency |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for m_name, d in bench.items():
            cv_f = f"{d['cv_metrics']['cv_f1_mean'] * 100:.2f}% ± {d['cv_metrics']['cv_f1_std']:.3f}"
            t = d["test_metrics"]
            f.write(f"| **{m_name}** | {cv_f} | {t['accuracy'] * 100:.2f}% | {t['precision'] * 100:.2f}% | {t['recall'] * 100:.2f}% | **{t['f1_score'] * 100:.2f}%** | {t['roc_auc']:.4f} | {t['infer_latency_ms_per_sample']:.4f} ms |\n")

print("Reports updated successfully.")
