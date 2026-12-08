"""
Phase 2 Integration & Pipeline Tests

Verifies:
1. Batch feature extraction integrity on full 235k dataset.
2. Setup A and Setup B parquet file shapes, columns, and types.
3. Absence of nulls, infinities, and invalid values.
4. Retention of Domain column for GroupKFold domain-leakage ablation (Gap G2).
"""

import sys
from pathlib import Path
import json
import pytest
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def test_processed_files_exist():
    setup_a = PROCESSED_DIR / "features_setup_a.parquet"
    setup_b = PROCESSED_DIR / "features_setup_b.parquet"
    metadata = PROCESSED_DIR / "metadata.json"
    
    assert setup_a.exists(), "features_setup_a.parquet does not exist"
    assert setup_b.exists(), "features_setup_b.parquet does not exist"
    assert metadata.exists(), "metadata.json does not exist"


def test_setup_a_data_integrity():
    setup_a_path = PROCESSED_DIR / "features_setup_a.parquet"
    df = pd.read_parquet(setup_a_path)
    
    # Check dimensions
    assert len(df) == 235795, f"Expected 235,795 rows, got {len(df)}"
    # 17 PRD features + 'Domain' + 'label' = 19 columns
    assert df.shape[1] == 19, f"Expected 19 columns, got {df.shape[1]}"
    
    # Check required columns
    expected_cols = [
        "url_length", "domain_length", "path_length", "count_dots", "count_hyphens",
        "count_digits", "count_special_chars", "count_subdomains", "has_https",
        "has_ip_address", "is_shortened", "has_suspicious_keyword", "digit_ratio",
        "letter_ratio", "special_char_ratio", "tld_length", "is_common_tld",
        "Domain", "label"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column: {col}"
        
    # Check nulls and infs
    num_cols = df.select_dtypes(include=[np.number]).columns
    assert df[num_cols].isnull().sum().sum() == 0, "Found null values in Setup A"
    assert np.isinf(df[num_cols].values).sum() == 0, "Found infinite values in Setup A"
    
    # Check class balance matches PRD
    class_counts = df["label"].value_counts().to_dict()
    assert class_counts[1] == 134850, f"Expected 134,850 legitimate, got {class_counts.get(1)}"
    assert class_counts[0] == 100945, f"Expected 100,945 phishing, got {class_counts.get(0)}"
    
    # Verify domain diversity
    assert df["Domain"].nunique() > 200000, "Domain diversity unexpectedly low"


def test_setup_b_data_integrity():
    setup_b_path = PROCESSED_DIR / "features_setup_b.parquet"
    df = pd.read_parquet(setup_b_path)
    
    assert len(df) == 235795
    # Setup B should contain Setup A features plus content features
    assert df.shape[1] > 25, f"Setup B should have content columns, got {df.shape[1]}"
    assert "IsHTTPS" in df.columns or "has_https" in df.columns
    assert "label" in df.columns
    assert df["label"].isnull().sum() == 0


def test_metadata_consistency():
    meta_path = PROCESSED_DIR / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    assert meta["total_rows"] == 235795
    assert meta["setup_a"]["num_features"] == 17
    assert meta["class_counts"]["legitimate"] == 134850
    assert meta["class_counts"]["phishing"] == 100945
