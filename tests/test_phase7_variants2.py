"""
Unit and synthetic integration tests for src/features_v3.py and src/phase7_variants2.py.
Uses tiny synthetic data in temporary PHISHING_MODELS_DIR / PHISHING_DB_PATH folders.
Does not modify real models, existing reports, docs numbers, or read locked test files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features_v3 import (
    FEATURE_NAMES_V3,
    canonicalize_url_v3,
    extract_features_v3_safe,
    extract_url_lexical_features_v3,
)
from src.fetch_phreshphish import get_tld_extractor
from src.phase7_variants2 import (
    apply_selection_rule_v2,
    cap_query_urls_by_domain,
    compute_weight_stats,
    run_phase7_variants2,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_features_v3_ignores_query_and_fragment():
    # 1. Homepage format variants + different query/fragment must yield identical features
    urls = [
        "https://google.com/",
        "https://google.com",
        "HTTPS://WWW.GOOGLE.COM/",
        "https://www.google.com/?utm_source=test&id=12345&login=verify#frag1",
        "https://google.com?q=machine+learning&page=99&bank=1%202#top",
    ]
    feats = [extract_url_lexical_features_v3(u) for u in urls]
    for f in feats[1:]:
        assert f == feats[0]
    assert feats[0]["has_https"] == 1
    assert feats[0]["path_length"] == 0
    assert feats[0]["count_special_chars"] == 0
    assert feats[0]["has_suspicious_keyword"] == 0

    # 2. Deeper path stays unchanged while query/fragment are stripped before EVERY feature
    u_deep_q = "HTTP://WWW.Example.COM/Search/Results/?q=login&bank=12345&a=1&b=2#sec"
    u_deep_no_q = "http://example.com/Search/Results/"
    canon_q, h_q, dom_q, path_q, _ = canonicalize_url_v3(u_deep_q)
    assert canon_q == u_deep_no_q
    assert h_q == 0
    assert dom_q == "example.com"
    assert path_q == "/Search/Results/"
    assert extract_url_lexical_features_v3(u_deep_q) == extract_url_lexical_features_v3(u_deep_no_q)

    # 3. Safe batch extractor drops empty/no-host URLs cleanly
    df_in = pd.DataFrame(
        [
            {"url": "https://www.ok.org/docs?v=1", "label": "benign"},
            {"url": "   ", "label": "phish"},
            {"url": "https:///only-path?x=1", "label": "phish"},
        ]
    )
    df_ok, X_ok, drop_stats = extract_features_v3_safe(df_in)
    assert len(df_ok) == 1
    assert list(X_ok.columns) == FEATURE_NAMES_V3
    assert drop_stats["dropped_total"] == 2
    assert drop_stats["dropped_by_label"] == {"benign": 0, "phish": 2}


def test_query_domain_exclusion_and_deterministic_cap():
    ext = get_tld_extractor()
    excl = {"devonly.com", "myblog.blogspot.com"}

    rows = [
        {"url": "https://devonly.com/search?q=1"},
        {"url": "https://sub.devonly.com/items?id=2"},
        {"url": "https://myblog.blogspot.com/?p=1"},
        {"url": "https://other.blogspot.com/?p=1"},
        {"url": "https://other.blogspot.com/?p=2"},
        {"url": "https://other.blogspot.com/?p=3"},
        {"url": "https://example.org/?a=1"},
        {"url": "https://www.example.org/?a=2"},
        {"url": "https://sub.example.org/p?a=3"},
        {"url": "https://example.org/?a=4"},
        {"url": "https://single.net/?x=1"},
        {"url": "https://single.net/?x=1"},  # exact duplicate
    ]
    df_q = pd.DataFrame(rows)
    df_cap1, stats1 = cap_query_urls_by_domain(df_q, max_per_domain=2, exclude_domains=excl, extractor=ext)
    df_cap2, _ = cap_query_urls_by_domain(df_q.iloc[::-1].reset_index(drop=True), max_per_domain=2, exclude_domains=excl, extractor=ext)

    assert stats1["raw_rows"] == 12
    assert stats1["excluded_dev_domain_rows"] == 3  # devonly.com (2) + myblog.blogspot.com (1)
    assert stats1["before_cap_rows"] == 8  # other.blogspot.com (3) + example.org (4) + single.net (1)
    assert stats1["before_cap_domains"] == 3
    assert stats1["after_cap_rows"] == 5  # 2 + 2 + 1
    assert stats1["after_cap_domains"] == 3

    # Reversing input row order produces the exact same selected URLs per domain
    assert set(df_cap1["url"]) == set(df_cap2["url"])
    counts = df_cap1["registered_domain"].value_counts().to_dict()
    assert counts == {"example.org": 2, "other.blogspot.com": 2, "single.net": 1}


def test_weight_calculation_and_selection_rule_v2():
    w20 = compute_weight_stats(mix_rows=1000, query_rows=50, query_weight=20.0, query_domains=25, extractor_version="v3")
    assert w20["query_rows"] == 50
    assert w20["query_weight"] == 20.0
    assert w20["query_domains"] == 25
    assert w20["total_training_weight"] == 2000.0
    assert w20["effective_query_weight_share"] == 0.5

    w1 = compute_weight_stats(mix_rows=1000, query_rows=50, query_weight=1.0, query_domains=25, extractor_version="v3")
    assert w1["query_weight"] == 1.0
    assert w1["total_training_weight"] == 1050.0
    assert w1["effective_query_weight_share"] == round(50 / 1050, 8)

    # Selection rule applied to all 6 variants: v2d, v2e, v2f, v2f1, v2g, v2g1
    disj = {
        "v2a": {"f1_score": 0.90},
        "v2d": {"f1_score": 0.88},
        "v2e": {"f1_score": 0.85},
        "v2f": {"f1_score": 0.83},  # fails disjoint F1 (< 0.84)
        "v2f1": {"f1_score": 0.86},
        "v2g": {"f1_score": 0.84},  # passes (>= 0.84)
        "v2g1": {"f1_score": 0.87},
    }
    dev = {
        "v2d": {"full_set": {"phishing_recall": 0.89, "homepage_fpr": 0.10, "deep_path_fpr": 0.30}},
        "v2e": {"full_set": {"phishing_recall": 0.87, "homepage_fpr": 0.05, "deep_path_fpr": 0.10}},  # fails recall < 0.88
        "v2f": {"full_set": {"phishing_recall": 0.91, "homepage_fpr": 0.01, "deep_path_fpr": 0.02}},  # fails disjoint
        "v2f1": {"full_set": {"phishing_recall": 0.90, "homepage_fpr": 0.08, "deep_path_fpr": 0.20}},
        "v2g": {"full_set": {"phishing_recall": 0.88, "homepage_fpr": 0.04, "deep_path_fpr": 0.08}},
        "v2g1": {"full_set": {"phishing_recall": 0.89, "homepage_fpr": 0.06, "deep_path_fpr": 0.12}},
    }
    dq = {
        "v2d": {"all_urls": {"fpr": 0.50}, "capped_2_per_domain": {"fpr": 0.50}},
        "v2e": {"all_urls": {"fpr": 0.05}, "capped_2_per_domain": {"fpr": 0.05}},
        "v2f": {"all_urls": {"fpr": 0.01}, "capped_2_per_domain": {"fpr": 0.01}},
        "v2f1": {"all_urls": {"fpr": 0.14}, "capped_2_per_domain": {"fpr": 0.14}},
        "v2g": {"all_urls": {"fpr": 0.06}, "capped_2_per_domain": {"fpr": 0.06}},
        "v2g1": {"all_urls": {"fpr": 0.10}, "capped_2_per_domain": {"fpr": 0.10}},
    }
    sel = apply_selection_rule_v2(disj, dev, dq)
    assert len(sel["candidates"]) == 6
    assert sel["status"] == "SELECTED"
    assert sel["selected_variant"] == "v2g"  # mean3 = (0.04+0.08+0.06)/3 = 0.06

    # When none pass, must NOT relax rule
    dev_all_fail = {
        k: {"full_set": {"phishing_recall": 0.80, "homepage_fpr": 0.01, "deep_path_fpr": 0.01}}
        for k in ("v2d", "v2e", "v2f", "v2f1", "v2g", "v2g1")
    }
    sel_none = apply_selection_rule_v2(disj, dev_all_fail, dq)
    assert sel_none["status"] == "NO_VARIANT_PASSED"
    assert sel_none["selected_variant"] is None


def test_phase7_variants2_synthetic_end_to_end_isolated(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    protected = [
        p
        for p in (
            BASE_DIR / "models" / "model.pkl",
            BASE_DIR / "models" / "model_final.pkl",
            BASE_DIR / "models" / "model_candidate.pkl",
            BASE_DIR / "models" / "model_v2a.pkl",
            BASE_DIR / "models" / "model_v2b.pkl",
            BASE_DIR / "models" / "model_v2c.pkl",
            BASE_DIR / "models" / "model_v2d.pkl",
            BASE_DIR / "data" / "feedback" / "review_queue.db",
            BASE_DIR / "reports" / "phase7_variants_results.json",
        )
        if p.exists()
    ]
    sha_before = {p: _sha256(p) for p in protected}

    shutil.copyfile(BASE_DIR / "models" / "model_final.pkl", models_dir / "model_final.pkl")
    for fname in ("model_v2a.pkl", "model_v2d.pkl"):
        src_p = BASE_DIR / "models" / fname
        if src_p.exists():
            shutil.copyfile(src_p, models_dir / fname)
        else:
            shutil.copyfile(BASE_DIR / "models" / "model_final.pkl", models_dir / fname)

    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_path / "review_queue.db"))

    train_rows = []
    for i in range(12):
        train_rows.append(
            {"url": f"https://www.good-site-{i}.com/p/{i}", "label": "benign", "target": "n", "date": f"2025-01-{i+1:02d}"}
        )
        train_rows.append(
            {"url": f"http://phish-site-{i}.xyz/login?id={i}", "label": "phish", "target": "b", "date": f"2025-01-{i+1:02d}"}
        )
    test_rows = [
        {"url": "https://www.test-good-1.org/news", "label": "benign", "target": "n", "date": "2025-02-01"},
        {"url": "https://www.good-site-0.com/other", "label": "benign", "target": "n", "date": "2025-02-02"},
        {"url": "http://test-phish-1.top/signin", "label": "phish", "target": "b", "date": "2025-02-03"},
        {"url": "http://test-phish-2.top/update", "label": "phish", "target": "b", "date": "2025-02-04"},
    ]
    train_pq = tmp_path / "train_urls.parquet"
    test_pq = tmp_path / "test_urls.parquet"
    pd.DataFrame(train_rows).to_parquet(train_pq, index=False)
    pd.DataFrame(test_rows).to_parquet(test_pq, index=False)

    phi_csv = tmp_path / "phiusiil.csv"
    phi_rows = [{"URL": f"https://www.phi-good-{i}.com", "label": 1} for i in range(6)] + [
        {"URL": f"http://phi-bad-{i}.xyz/", "label": 0} for i in range(6)
    ]
    pd.DataFrame(phi_rows).to_csv(phi_csv, index=False)

    dev_csv = tmp_path / "fresh_dev.csv"
    pd.DataFrame(
        [
            {"url": "https://good-site-0.com/", "label": 0, "sub_type": "legit_homepage", "domain": "good-site-0.com"},
            {"url": "https://unseen-dev.net/", "label": 0, "sub_type": "legit_homepage", "domain": "unseen-dev.net"},
            {"url": "https://unseen-deep.org/a/b", "label": 0, "sub_type": "legit_deep_path", "domain": "unseen-deep.org"},
            {"url": "http://unseen-phish.icu/login", "label": 1, "sub_type": "phishing", "domain": "unseen-phish.icu"},
        ]
    ).to_csv(dev_csv, index=False)

    q_train_csv = tmp_path / "legit_query_urls_train.csv"
    pd.DataFrame(
        [
            {"url": "https://q-site-a.com/search?q=1", "source_domain": "q-site-a.com", "rank": 10, "fetched_date": "2026-11-28"},
            {"url": "https://q-site-a.com/search?q=2", "source_domain": "q-site-a.com", "rank": 10, "fetched_date": "2026-11-28"},
            {"url": "https://q-site-a.com/search?q=3", "source_domain": "q-site-a.com", "rank": 10, "fetched_date": "2026-11-28"},
            {"url": "https://q-site-b.org/?lang=en", "source_domain": "q-site-b.org", "rank": 11, "fetched_date": "2026-11-28"},
            {"url": "https://unseen-dev.net/?overlap=1", "source_domain": "unseen-dev.net", "rank": 12, "fetched_date": "2026-11-28"},
            {"url": "https://dev-q-only.io/?overlap=1", "source_domain": "dev-q-only.io", "rank": 13, "fetched_date": "2026-11-28"},
        ]
    ).to_csv(q_train_csv, index=False)

    q_dev_csv = tmp_path / "legit_query_urls_dev.csv"
    pd.DataFrame(
        [
            {"url": "https://dev-q-only.io/list?p=1", "source_domain": "dev-q-only.io", "rank": 1001, "fetched_date": "2026-11-28"},
            {"url": "https://dev-q-only.io/list?p=2", "source_domain": "dev-q-only.io", "rank": 1001, "fetched_date": "2026-11-28"},
            {"url": "https://dev-q-only.io/list?p=3", "source_domain": "dev-q-only.io", "rank": 1001, "fetched_date": "2026-11-28"},
        ]
    ).to_csv(q_dev_csv, index=False)

    out_json = tmp_path / "phase7_variants2_results.json"
    run_phase7_variants2(
        train_parquet=train_pq,
        test_parquet=test_pq,
        phiusiil_csv=phi_csv,
        dev_csv=dev_csv,
        query_train_csv=q_train_csv,
        query_dev_csv=q_dev_csv,
        output_json=out_json,
        enforce_phiusiil_counts=False,
    )

    for mf in ("model_v2e.pkl", "model_v2f.pkl", "model_v2g.pkl", "model_v2f1.pkl", "model_v2g1.pkl"):
        assert (models_dir / mf).exists()
    assert out_json.exists()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["provenance"]["locked_test_read"] is False
    expected_variants = {"v2d", "v2e", "v2f", "v2f1", "v2g", "v2g1"}
    assert set(loaded["phreshphish_val_f1"].keys()) == expected_variants
    assert set(loaded["dev_set_eval"].keys()) == expected_variants
    assert set(loaded["dev_query_eval"].keys()) == expected_variants
    assert loaded["dev_query_eval"]["v2f"]["all_urls"]["size"] == 3
    assert loaded["dev_query_eval"]["v2f"]["capped_2_per_domain"]["size"] == 2
    assert loaded["training_mix_and_capping"]["query_capping_train"]["after_cap_rows"] == 3
    assert loaded["training_mix_and_capping"]["query_capping_train"]["after_cap_domains"] == 2

    ws = loaded["training_mix_and_capping"]["variant_training_weights"]
    assert ws["v2e"]["query_rows"] == 0
    assert ws["v2f"]["query_weight"] == 20.0
    assert ws["v2g"]["query_weight"] == 20.0
    assert ws["v2f1"]["query_weight"] == 1.0
    assert ws["v2g1"]["query_weight"] == 1.0
    assert ws["v2f"]["effective_query_weight_share"] > ws["v2f1"]["effective_query_weight_share"]

    assert loaded["selection_rule_result"]["status"] in ("SELECTED", "NO_VARIANT_PASSED")
    assert loaded["chosen_variant"] == loaded["selection_rule_result"]["selected_variant"]

    for p, h in sha_before.items():
        assert _sha256(p) == h
