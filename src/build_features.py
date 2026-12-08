"""
Phase 2: Batch Feature Extraction Pipeline (Setup A & Setup B)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Extracts strict PRD lexical feature matrix across the full PhiUSIIL dataset (235,795 records).
Zero-network execution.
Generates:
  - data/processed/features_setup_a.parquet (URL-only lexical features + domain + label)
  - data/processed/features_setup_b.parquet (Setup A + page-content columns for paper baseline comparison)
  - data/processed/metadata.json (Schema definitions, class counts, column statistics)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features, FEATURE_NAMES
DATA_DIR = BASE_DIR / "data"
RAW_FILE = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"


def build_features() -> Dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_FILE.exists():
        raw_alt = DATA_DIR / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
        if raw_alt.exists():
            raw_path = raw_alt
        else:
            raise FileNotFoundError(f"PhiUSIIL raw dataset not found in {DATA_DIR}.")
    else:
        raw_path = RAW_FILE

    print(f"=== Starting Phase 2: Feature Engineering ===")
    print(f"Loading raw dataset from: {raw_path}...")
    start_load = time.perf_counter()
    df_raw = pd.read_csv(raw_path)
    load_time = time.perf_counter() - start_load
    print(f"Loaded {len(df_raw):,} records in {load_time:.2f}s.")

    # 1. Extract Setup A: URL-only lexical features
    print(f"\n[1/3] Extracting 17 strict PRD lexical features (Setup A)...")
    start_feat = time.perf_counter()
    
    # Process URLs in high-throughput vectorized loop
    urls = df_raw["URL"].astype(str).tolist()
    lexical_records = [extract_url_lexical_features(u) for u in urls]
    df_setup_a = pd.DataFrame(lexical_records)
    feat_time = time.perf_counter() - start_feat
    throughput = len(urls) / max(feat_time, 0.001)
    print(f"Extracted {len(df_setup_a):,} feature vectors in {feat_time:.2f}s ({throughput:,.1f} URLs/sec).")

    # Attach Domain (for GroupKFold domain-leakage ablation in G2) and Target label
    df_setup_a["Domain"] = df_raw["Domain"].astype(str)
    df_setup_a["label"] = df_raw["label"].astype(int)

    # 2. Data Integrity Verification
    print(f"\n[2/3] Verifying feature matrix integrity...")
    null_counts = df_setup_a.isnull().sum().sum()
    inf_counts = np.isinf(df_setup_a.select_dtypes(include=[np.number]).values).sum()
    print(f"Null values: {null_counts} | Infinite values: {inf_counts}")
    assert null_counts == 0, "Feature matrix contains null values!"
    assert inf_counts == 0, "Feature matrix contains infinite values!"

    # Save Setup A Parquet and CSV sample
    setup_a_path = PROCESSED_DIR / "features_setup_a.parquet"
    df_setup_a.to_parquet(setup_a_path, index=False, engine="pyarrow")
    print(f"Saved Setup A feature matrix to: {setup_a_path.name} ({setup_a_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # 3. Construct Setup B: Full Dataset (Setup A + Content Features for paper comparison)
    print(f"\n[3/3] Preparing Setup B baseline matrix (URL + Content columns)...")
    content_cols = [
        "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
        "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
        "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
        "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
        "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
        "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
        "NoOfEmptyRef", "NoOfExternalRef"
    ]
    available_content_cols = [c for c in content_cols if c in df_raw.columns]
    
    # Merge Setup A lexical features with available content features
    df_setup_b = pd.concat([df_setup_a.drop(columns=["label"]), df_raw[available_content_cols]], axis=1)
    df_setup_b["label"] = df_raw["label"].astype(int)
    
    setup_b_path = PROCESSED_DIR / "features_setup_b.parquet"
    df_setup_b.to_parquet(setup_b_path, index=False, engine="pyarrow")
    print(f"Saved Setup B feature matrix to: {setup_b_path.name} ({setup_b_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Save Metadata
    metadata = {
        "dataset_name": "PhiUSIIL Phishing URL Dataset (Processed)",
        "total_rows": len(df_setup_a),
        "setup_a": {
            "num_features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "target": "label",
            "group_column": "Domain",
            "parquet_file": str(setup_a_path.name),
            "file_size_mb": round(setup_a_path.stat().st_size / 1024 / 1024, 2)
        },
        "setup_b": {
            "num_features": len(FEATURE_NAMES) + len(available_content_cols),
            "content_columns": available_content_cols,
            "target": "label",
            "parquet_file": str(setup_b_path.name),
            "file_size_mb": round(setup_b_path.stat().st_size / 1024 / 1024, 2)
        },
        "performance": {
            "extraction_throughput_per_sec": round(throughput, 1),
            "extraction_time_seconds": round(feat_time, 2)
        },
        "class_counts": {
            "legitimate": int((df_setup_a["label"] == 1).sum()),
            "phishing": int((df_setup_a["label"] == 0).sum())
        }
    }
    
    metadata_path = PROCESSED_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata descriptor to: {metadata_path.name}")

    print(f"\n=== Phase 2 Execution Completed Successfully! ===")
    return metadata


if __name__ == "__main__":
    build_features()
