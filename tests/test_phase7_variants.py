"""
Unit tests for src/features_v2.py and src/phase7_variants.py (tiny synthetic data
in temporary PHISHING_MODELS_DIR / PHISHING_DB_PATH folders).
Does not modify real models/, reports/, docs/RESULTS.md numbers, or read locked test files.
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

from src.features_v2 import (
    FEATURE_NAMES_V2,
    canonicalize_url_v2,
    extract_features_v2_safe,
    extract_url_lexical_features_v2,
)
from src.phase7_variants import (
    apply_selection_rule,
    generate_format_augmentations,
    run_phase7_variants,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_features_v2_canonicalization_and_format_invariance():
    # 1. All 4 homepage format variants map to identical canonical URL and features
    variants = [
        "https://google.com/",
        "https://google.com",
        "HTTPS://WWW.GOOGLE.COM/",
        "https://www.google.com",
    ]
    feats_list = [extract_url_lexical_features_v2(u) for u in variants]
    for f in feats_list[1:]:
        assert f == feats_list[0]
    assert feats_list[0]["has_https"] == 1
    assert feats_list[0]["path_length"] == 0

    # 2. Deeper paths and query strings are kept unchanged; has_https reflects raw scheme
    canon_http, h_http, dom_http, path_http, _ = canonicalize_url_v2(
        "HTTP://WWW.Example.COM/Search/Results/?q=Machine+Learning&page=2"
    )
    assert canon_http == "http://example.com/Search/Results/?q=Machine+Learning&page=2"
    assert h_http == 0
    assert dom_http == "example.com"
    assert path_http == "/Search/Results/"

    # 3. Malformed bracketed URL handled via safe_parse; truly invalid/empty URL raises and is dropped
    canon_mal, _, _, _, fb = canonicalize_url_v2("https://npaiaajvaxrjmmhagh.vi rpmoj .cn]/caonima=1/")
    assert fb is True
    assert "npaiaajvaxrjmmhagh" in canon_mal

    with pytest.raises(ValueError):
        extract_url_lexical_features_v2("   ")
    with pytest.raises(ValueError):
        extract_url_lexical_features_v2("https:///only-path")

    df_in = pd.DataFrame(
        [
            {"url": "https://www.ok.com/", "label": "benign"},
            {"url": "   ", "label": "phish"},
            {"url": "https:///no-host", "label": "phish"},
        ]
    )
    df_ok, X_ok, drop_stats = extract_features_v2_safe(df_in)
    assert len(df_ok) == 1
    assert list(X_ok.columns) == FEATURE_NAMES_V2
    assert drop_stats["dropped_total"] == 2
    assert drop_stats["dropped_by_label"] == {"benign": 0, "phish": 2}


def test_format_augmentation_and_selection_rule():
    df_fit = pd.DataFrame(
        [
            {"url": "https://www.good.com", "label": "benign", "y": 0},
            {"url": "http://bad.xyz/", "label": "phish", "y": 1},
            {"url": "https://keep-path.org/about", "label": "benign", "y": 0},
        ]
    )
    df_aug, aug_stats = generate_format_augmentations(df_fit)
    assert aug_stats["eligible_bare_or_root_rows"] == 2
    assert aug_stats["augmented_rows_added"] == 6
    assert len(df_aug) == 9
    assert set(df_aug[df_aug["is_augmented"]]["url"]) == {
        "https://good.com",
        "https://www.good.com/",
        "https://good.com/",
        "http://www.bad.xyz/",
        "http://bad.xyz",
        "http://www.bad.xyz",
    }

    # Test selection rule: passes vs no-variant-passes
    disj = {k: {"f1_score": v} for k, v in [("v2a", 0.90), ("v2b", 0.87), ("v2c", 0.84), ("v2d", 0.88)]}
    dev = {
        "v2a": {"full_set": {"phishing_recall": 0.92}},
        "v2b": {"full_set": {"phishing_recall": 0.91}},
        "v2c": {"full_set": {"phishing_recall": 0.95}},
        "v2d": {"full_set": {"phishing_recall": 0.88}},  # fails recall < 0.90
    }
    fg = {
        "v2a": {"https://d/": {"fpr_at_050": 0.10}, "https://d": {"fpr_at_050": 1.00}},
        "v2b": {"https://d/": {"fpr_at_050": 0.12}, "https://d": {"fpr_at_050": 0.15}},
        "v2c": {"https://d/": {"fpr_at_050": 0.05}, "https://d": {"fpr_at_050": 0.05}},  # fails disjoint F1 < 0.85
        "v2d": {"https://d/": {"fpr_at_050": 0.02}, "https://d": {"fpr_at_050": 0.02}},  # fails recall
    }
    sel = apply_selection_rule(disj, dev, fg)
    assert sel["status"] == "SELECTED"
    assert sel["selected_variant"] == "v2b"

    # When none pass, must NOT relax the rule
    dev_fail = {k: {"full_set": {"phishing_recall": 0.80}} for k in ("v2a", "v2b", "v2c", "v2d")}
    sel_none = apply_selection_rule(disj, dev_fail, fg)
    assert sel_none["status"] == "NO_VARIANT_PASSED"
    assert sel_none["selected_variant"] is None


def test_phase7_variants_synthetic_end_to_end_isolated(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    protected = [
        p
        for p in (
            BASE_DIR / "models" / "model.pkl",
            BASE_DIR / "models" / "model_final.pkl",
            BASE_DIR / "models" / "model_candidate.pkl",
            BASE_DIR / "models" / "model_v2a.pkl",
            BASE_DIR / "data" / "feedback" / "review_queue.db",
        )
        if p.exists()
    ]
    sha_before = {p: _sha256(p) for p in protected}

    shutil.copyfile(BASE_DIR / "models" / "model.pkl", models_dir / "model.pkl")
    shutil.copyfile(BASE_DIR / "models" / "model_final.pkl", models_dir / "model_final.pkl")
    if (BASE_DIR / "models" / "model_v2a.pkl").exists():
        shutil.copyfile(BASE_DIR / "models" / "model_v2a.pkl", models_dir / "model_v2a.pkl")
    else:
        shutil.copyfile(BASE_DIR / "models" / "model_final.pkl", models_dir / "model_v2a.pkl")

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
    phi_rows = [
        {"URL": f"https://www.phi-good-{i}.com", "label": 1} for i in range(6)
    ] + [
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

    out_json = tmp_path / "phase7_variants_results.json"
    res = run_phase7_variants(
        train_parquet=train_pq,
        test_parquet=test_pq,
        phiusiil_csv=phi_csv,
        dev_csv=dev_csv,
        output_json=out_json,
        enforce_phiusiil_counts=False,
    )

    assert (models_dir / "model_v2b.pkl").exists()
    assert (models_dir / "model_v2c.pkl").exists()
    assert (models_dir / "model_v2d.pkl").exists()
    assert out_json.exists()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["provenance"]["locked_test_read"] is False
    assert set(loaded["phreshphish_val_f1"].keys()) == {"v2a", "v2b", "v2c", "v2d"}
    assert set(loaded["dev_set_eval"].keys()) == {"v2a", "v2b", "v2c", "v2d"}
    assert loaded["selection_rule_result"]["status"] in ("SELECTED", "NO_VARIANT_PASSED")

    for p, h in sha_before.items():
        assert _sha256(p) == h
