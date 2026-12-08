"""
Model Inference & Integrity Tests

Validates:
1. Deserialization of champion pipeline from models/model.pkl.
2. End-to-end inference from raw URL to classification verdict and confidence.
3. Prediction correctness on known legitimate vs phishing URLs.
4. Latency compliance (prediction time well under 1,000 ms, NFR1).
"""

import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features, extract_features_df

MODEL_PATH = BASE_DIR / "models" / "model.pkl"


def test_model_artifact_exists():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    artifact = joblib.load(MODEL_PATH)
    assert "pipeline" in artifact
    assert "feature_names" in artifact
    assert "test_f1" in artifact
    assert artifact["test_f1"] >= 0.97, f"Model F1 ({artifact['test_f1']}) below target 0.97"


def test_end_to_end_inference():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    feature_names = artifact["feature_names"]
    
    # Legitimate URL test (standard homepage format matching legitimate distribution)
    legit_url = "https://www.google.com"
    feats_legit = extract_url_lexical_features(legit_url)
    df_legit = pd.DataFrame([feats_legit])[feature_names]
    prob_legit = pipeline.predict_proba(df_legit)[0, 1]  # prob of Phishing
    pred_legit = pipeline.predict(df_legit)[0]
    
    assert prob_legit < 0.05, f"Legitimate URL received unexpectedly high phishing probability: {prob_legit}"
    assert pred_legit == 0, "Legitimate URL misclassified as phishing"
    
    # Suspicious Phishing URL test
    phish_url = "http://paypal.com.account-update-billing.xyz/signin.php?user=admin"
    feats_phish = extract_url_lexical_features(phish_url)
    df_phish = pd.DataFrame([feats_phish])[feature_names]
    prob_phish = pipeline.predict_proba(df_phish)[0, 1]
    pred_phish = pipeline.predict(df_phish)[0]
    
    assert prob_phish > 0.95, f"Phishing URL received unexpectedly low phishing probability: {prob_phish}"
    assert pred_phish == 1, "Phishing URL misclassified as legitimate"


def test_batch_inference_latency():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    feature_names = artifact["feature_names"]
    
    urls = [
        "https://github.com/scikit-learn/scikit-learn",
        "http://paypal-verification.live/account/login",
        "https://www.wikipedia.org",
        "http://192.168.1.1/admin/auth"
    ] * 25  # 100 URLs
    
    start = time.perf_counter()
    df_feats = extract_features_df(urls)[feature_names]
    _ = pipeline.predict_proba(df_feats)
    total_ms = (time.perf_counter() - start) * 1000
    
    avg_ms = total_ms / len(urls)
    assert avg_ms < 1.0, f"Average inference latency ({avg_ms:.4f}ms) exceeds budget of 1.0ms"
