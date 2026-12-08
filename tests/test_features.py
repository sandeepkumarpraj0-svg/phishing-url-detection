"""
Unit tests for URL Lexical Feature Extractor (Setup A)
Strictly asserting the PRD feature groups: Length, Counts, Flags, Ratios, Domain/TLD.
"""

import time
import pytest
from src.features import (
    extract_url_lexical_features,
    extract_features_df,
    normalize_url,
    FEATURE_NAMES,
)


def test_feature_names_strict_prd_alignment():
    # Exactly 17 features corresponding to the 5 PRD feature groups
    assert len(FEATURE_NAMES) == 17
    
    # 1. Length
    assert "url_length" in FEATURE_NAMES
    assert "domain_length" in FEATURE_NAMES
    assert "path_length" in FEATURE_NAMES
    
    # 2. Counts
    assert "count_dots" in FEATURE_NAMES
    assert "count_hyphens" in FEATURE_NAMES
    assert "count_digits" in FEATURE_NAMES
    assert "count_special_chars" in FEATURE_NAMES
    assert "count_subdomains" in FEATURE_NAMES
    
    # 3. Flags
    assert "has_https" in FEATURE_NAMES
    assert "has_ip_address" in FEATURE_NAMES
    assert "is_shortened" in FEATURE_NAMES
    assert "has_suspicious_keyword" in FEATURE_NAMES
    
    # 4. Ratios
    assert "digit_ratio" in FEATURE_NAMES
    assert "letter_ratio" in FEATURE_NAMES
    assert "special_char_ratio" in FEATURE_NAMES
    
    # 5. Domain / TLD
    assert "tld_length" in FEATURE_NAMES
    assert "is_common_tld" in FEATURE_NAMES


def test_legitimate_url():
    url = "https://www.google.com/search?q=machine+learning"
    feats = extract_url_lexical_features(url)
    assert feats["has_https"] == 1
    assert feats["has_ip_address"] == 0
    assert feats["is_shortened"] == 0
    assert feats["is_common_tld"] == 1
    assert feats["has_suspicious_keyword"] == 0
    assert feats["url_length"] == len(url)


def test_phishing_url():
    url = "http://paypal.com.verify-login.xyz/update-banking?ref=admin"
    feats = extract_url_lexical_features(url)
    assert feats["has_https"] == 0
    assert feats["has_suspicious_keyword"] == 1
    assert feats["count_subdomains"] >= 2
    assert feats["is_common_tld"] == 0
    assert feats["count_hyphens"] >= 2


def test_ip_address_url():
    url = "http://192.168.1.1/secure/login"
    feats = extract_url_lexical_features(url)
    assert feats["has_ip_address"] == 1
    assert feats["has_https"] == 0
    assert feats["has_suspicious_keyword"] == 1


def test_url_shortener():
    url = "https://bit.ly/3xY8a9Q"
    feats = extract_url_lexical_features(url)
    assert feats["is_shortened"] == 1
    assert feats["has_https"] == 1


def test_empty_string():
    feats = extract_url_lexical_features("")
    assert feats["url_length"] == 0
    assert all(v == 0 or v == 0.0 for v in feats.values())


def test_batch_extraction():
    urls = [
        "https://www.wikipedia.org",
        "http://phishing-scam-bank.com/signin",
        "https://sub.domain.corp.com/path?id=123"
    ]
    df = extract_features_df(urls)
    assert df.shape == (3, 17)
    assert not df.isna().any().any()


def test_latency_performance():
    sample_urls = ["https://example.com/test", "http://10.0.0.1/login"] * 50  # 100 URLs
    start = time.perf_counter()
    _ = extract_features_df(sample_urls)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < 150  # well under 1.5ms per URL
