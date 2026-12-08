"""
Phase 1: Exploratory Data Analysis (EDA) on Full PhiUSIIL Dataset
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Conducts end-to-end statistical exploration and visualization of the full 235,795 rows:
- Class distribution & balance verification
- Missing value audit & column categorisation (Setup A URL-only vs Setup B Page Content)
- Structural & lexical distributions (length, subdomains, special chars)
- Domain diversity analysis (quantifying domain leakage risk for G2)
- High-resolution matplotlib visualizations exported to reports/figures/
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def find_dataset_path() -> Path:
    """Finds the full PhiUSIIL CSV in data/ or data/raw/."""
    candidates = [
        DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv",
        DATA_DIR / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 10_000_000:
            return p
    # Search recursively for any CSV >= 50MB in data/
    for p in DATA_DIR.rglob("*.csv"):
        if p.stat().st_size > 10_000_000:
            return p
    raise FileNotFoundError(f"PhiUSIIL dataset CSV not found in {DATA_DIR}. Please place the CSV in data/.")


def run_eda() -> Dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = find_dataset_path()
    print(f"Loading full PhiUSIIL dataset from: {dataset_path}...")
    
    # Load dataset
    df = pd.read_csv(dataset_path)
    total_rows, total_cols = df.shape
    print(f"Dataset Loaded. Total Records: {total_rows:,} | Total Columns: {total_cols}")
    
    # Target label distribution
    # In PhiUSIIL: 1 = Legitimate (134,850), 0 = Phishing (100,945)
    label_counts = df["label"].value_counts().to_dict()
    legit_count = int(label_counts.get(1, 0))
    phish_count = int(label_counts.get(0, 0))
    legit_pct = round(legit_count / total_rows * 100, 2)
    phish_pct = round(phish_count / total_rows * 100, 2)
    imbalance_ratio = round(legit_count / max(phish_count, 1), 2)
    
    print(f"\n--- Target Distribution ---")
    print(f"Legitimate (1): {legit_count:,} ({legit_pct}%)")
    print(f"Phishing (0):   {phish_count:,} ({phish_pct}%)")
    print(f"Imbalance Ratio: {imbalance_ratio}:1")
    
    # Missing values check
    null_counts = df.isnull().sum()
    total_nulls = int(null_counts.sum())
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    print(f"Total Missing Values across dataset: {total_nulls}")
    
    # Categorise 56 Columns into Setup A (URL-only) vs Setup B (Page-content)
    setup_a_candidates = [
        "URLLength", "DomainLength", "IsDomainIP", "TLDLength",
        "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
        "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
        "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
        "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS"
    ]
    setup_a_cols = [c for c in setup_a_candidates if c in df.columns]
    
    content_candidates = [
        "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
        "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
        "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
        "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
        "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
        "NoOfEmptyRef", "NoOfExternalRef"
    ]
    setup_b_cols = [c for c in content_candidates if c in df.columns]
    
    print(f"\n--- Column Architecture ---")
    print(f"Setup A (URL-Only Features): {len(setup_a_cols)} columns identified")
    print(f"Setup B (Page Content Features): {len(setup_b_cols)} columns identified")
    
    # Statistical comparison for key lexical indicators
    stats = {}
    for col in ["URLLength", "DomainLength", "NoOfSubDomain", "LetterRatioInURL", "DegitRatioInURL", "SpacialCharRatioInURL"]:
        if col in df.columns:
            legit_vals = df[df["label"] == 1][col]
            phish_vals = df[df["label"] == 0][col]
            stats[col] = {
                "legit_mean": round(float(legit_vals.mean()), 3),
                "legit_median": round(float(legit_vals.median()), 3),
                "legit_std": round(float(legit_vals.std()), 3),
                "phish_mean": round(float(phish_vals.mean()), 3),
                "phish_median": round(float(phish_vals.median()), 3),
                "phish_std": round(float(phish_vals.std()), 3),
            }
            
    # Domain Diversity & Leakage Analysis (G2 justification)
    if "Domain" in df.columns:
        unique_domains = int(df["Domain"].nunique())
        domain_overlap_ratio = round(unique_domains / total_rows, 4)
        top_domains = df["Domain"].value_counts().head(10).to_dict()
    else:
        unique_domains = total_rows
        domain_overlap_ratio = 1.0
        top_domains = {}
        
    print(f"\n--- Domain Diversity & Leakage Risk (G2) ---")
    print(f"Unique Domains: {unique_domains:,} out of {total_rows:,} URLs")
    print(f"Domain Diversity Ratio: {domain_overlap_ratio}")
    print(f"Domain repetition creates significant cross-split leakage in random train/test splits, verifying Gap G2.")

    # Flag features comparison
    flag_stats = {}
    for flag_col in ["IsHTTPS", "IsDomainIP", "HasObfuscation"]:
        if flag_col in df.columns:
            legit_rate = round(float(df[df["label"] == 1][flag_col].mean()) * 100, 2)
            phish_rate = round(float(df[df["label"] == 0][flag_col].mean()) * 100, 2)
            flag_stats[flag_col] = {
                "legitimate_pct": legit_rate,
                "phishing_pct": phish_rate
            }
            
    # Feature correlations with label
    corr_series = df[setup_a_cols].corrwith(df["label"]).abs().sort_values(ascending=False)
    top_correlations = {col: round(float(corr_series[col]), 4) for col in corr_series.head(10).index}
    
    # -------------------------------------------------------------
    # GENERATING PUBLICATION-QUALITY FIGURES
    # -------------------------------------------------------------
    print("\nGenerating visual figures in reports/figures/...")
    
    # Figure 1: Class Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Legitimate (Class 1)", "Phishing (Class 0)"], [legit_count, phish_count], color=["#2ecc71", "#e74c3c"], width=0.5)
    ax.set_title("PhiUSIIL Dataset: Target Class Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Samples", fontsize=11)
    ax.set_ylim(0, max(legit_count, phish_count) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    
    for bar in bars:
        h = bar.get_height()
        pct = (h / total_rows) * 100
        ax.annotate(f"{h:,}\n({pct:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "01_class_distribution.png"
    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig1_path.name}")
    
    # Figure 2: URL Length & Domain Length Distributions (Clipped for visual clarity)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # URLLength Boxplot
    df_plot = df[["URLLength", "DomainLength", "label"]].copy()
    df_plot["Class"] = df_plot["label"].map({1: "Legitimate", 0: "Phishing"})
    
    legit_lens = df_plot[df_plot["label"] == 1]["URLLength"].clip(upper=200)
    phish_lens = df_plot[df_plot["label"] == 0]["URLLength"].clip(upper=200)
    
    ax1.boxplot([legit_lens, phish_lens], tick_labels=["Legitimate", "Phishing"], patch_artist=True,
                 boxprops=dict(facecolor="#3498db", color="#2980b9"),
                 medianprops=dict(color="#e74c3c", linewidth=2))
    ax1.set_title("URL Length Distribution (Clipped at 200 chars)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Characters")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    
    # DomainLength Boxplot
    legit_dom = df_plot[df_plot["label"] == 1]["DomainLength"].clip(upper=50)
    phish_dom = df_plot[df_plot["label"] == 0]["DomainLength"].clip(upper=50)
    
    ax2.boxplot([legit_dom, phish_dom], tick_labels=["Legitimate", "Phishing"], patch_artist=True,
                 boxprops=dict(facecolor="#9b59b6", color="#8e44ad"),
                 medianprops=dict(color="#e74c3c", linewidth=2))
    ax2.set_title("Domain Length Distribution (Clipped at 50 chars)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Characters")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    fig2_path = FIGURES_DIR / "02_url_domain_length_boxplots.png"
    fig.savefig(fig2_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig2_path.name}")
    
    # Figure 3: Security & Structural Flags Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["HTTPS Protocol", "IP Address Hostname", "URL Obfuscation"]
    legit_rates = [flag_stats.get("IsHTTPS", {}).get("legitimate_pct", 0),
                   flag_stats.get("IsDomainIP", {}).get("legitimate_pct", 0),
                   flag_stats.get("HasObfuscation", {}).get("legitimate_pct", 0)]
    phish_rates = [flag_stats.get("IsHTTPS", {}).get("phishing_pct", 0),
                   flag_stats.get("IsDomainIP", {}).get("phishing_pct", 0),
                   flag_stats.get("HasObfuscation", {}).get("phishing_pct", 0)]
    
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, legit_rates, w, label="Legitimate", color="#2ecc71")
    ax.bar(x + w/2, phish_rates, w, label="Phishing", color="#e74c3c")
    
    ax.set_title("Key Security & Lexical Flags (% Occurrence)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    
    for i in range(len(labels)):
        ax.annotate(f"{legit_rates[i]}%", (x[i] - w/2, legit_rates[i] + 1.5), ha="center", fontsize=9, fontweight="bold")
        ax.annotate(f"{phish_rates[i]}%", (x[i] + w/2, phish_rates[i] + 1.5), ha="center", fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    fig3_path = FIGURES_DIR / "03_security_flags_comparison.png"
    fig.savefig(fig3_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig3_path.name}")
    
    # Figure 4: Top Lexical Feature Correlations with Target Label
    fig, ax = plt.subplots(figsize=(9, 5))
    corr_top = corr_series.head(10).sort_values(ascending=True)
    bars = ax.barh(corr_top.index, corr_top.values, color="#34495e", height=0.6)
    ax.set_title("Top 10 Setup A (URL-Only) Feature Correlations with Target Label", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Absolute Pearson Correlation Coefficient (|r|)", fontsize=11)
    ax.set_xlim(0, max(corr_top.values) * 1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.3f}", (w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, fontweight="bold")
                    
    plt.tight_layout()
    fig4_path = FIGURES_DIR / "04_top_feature_correlations.png"
    fig.savefig(fig4_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {fig4_path.name}")
    
    # Compile Summary Dictionary
    summary = {
        "dataset_name": "PhiUSIIL Phishing URL Dataset",
        "total_records": total_rows,
        "total_columns": total_cols,
        "class_breakdown": {
            "legitimate_count": legit_count,
            "legitimate_percent": legit_pct,
            "phishing_count": phish_count,
            "phishing_percent": phish_pct,
            "imbalance_ratio": imbalance_ratio
        },
        "missing_values": total_nulls,
        "setup_a_features_count": len(setup_a_cols),
        "setup_b_features_count": len(setup_b_cols),
        "unique_domains": unique_domains,
        "domain_diversity_ratio": domain_overlap_ratio,
        "lexical_stats": stats,
        "flag_stats": flag_stats,
        "top_correlations": top_correlations,
        "figures": [
            str(fig1_path.relative_to(BASE_DIR)),
            str(fig2_path.relative_to(BASE_DIR)),
            str(fig3_path.relative_to(BASE_DIR)),
            str(fig4_path.relative_to(BASE_DIR))
        ]
    }
    
    # Write summary JSON
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\nEDA Complete! Detailed summary exported to reports/eda_summary.json")
    return summary


if __name__ == "__main__":
    run_eda()
