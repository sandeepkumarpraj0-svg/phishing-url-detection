"""
Unit tests for src/fetch_phreshphish.py (offline, synthetic data only).
Does not download from Hugging Face or modify models/, reports/, or docs/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.fetch_phreshphish as fp


def test_dry_run_stops_without_yes(tmp_path, monkeypatch, capsys):
    called_load = {"flag": False}

    # Point parquet paths to non-existent temp paths so dry-run download gate is exercised
    monkeypatch.setattr(fp, "TRAIN_PARQUET_PATH", tmp_path / "missing_train.parquet")
    monkeypatch.setattr(fp, "TEST_PARQUET_PATH", tmp_path / "missing_test.parquet")

    monkeypatch.setattr(
        fp,
        "get_expected_download_size",
        lambda repo_id=fp.REPO_ID: {
            "repo_id": repo_id,
            "num_files": 2,
            "total_bytes": 123_456_789,
            "parquet_bytes": 120_000_000,
            "files": [],
        },
    )

    def _fail_if_loaded(*args, **kwargs):
        called_load["flag"] = True
        raise AssertionError("Dataset must not be downloaded when --yes is not passed!")

    monkeypatch.setattr(fp, "load_phreshphish_split_df", _fail_if_loaded)

    rc = fp.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert called_load["flag"] is False
    assert "Expected parquet download size" in out
    assert "--yes" in out


def test_safe_parse_malformed_url():
    # Malformed host with bracket triggers ValueError in urllib.parse.urlparse -> regex fallback
    scheme, host, path, used_fallback = fp.safe_parse("https://npaiaajvaxrjmmhagh.vi rpmoj .cn]/login?a=1")
    assert used_fallback is True
    assert scheme == "https"
    assert host == "npaiaajvaxrjmmhagh.vi rpmoj .cn]"
    assert path == "/login"

    scheme2, host2, path2, used_fallback2 = fp.safe_parse("http://[bad-ipv6-host/path")
    assert used_fallback2 is True
    assert scheme2 == "http"
    assert host2 == "[bad-ipv6-host"
    assert path2 == "/path"

    # Valid URL uses standard urlparse without fallback
    s_ok, h_ok, p_ok, fb_ok = fp.safe_parse("https://www.google.com/search?q=1")
    assert fb_ok is False
    assert s_ok == "https"
    assert h_ok == "www.google.com"
    assert p_ok == "/search"


def test_stats_and_no_html_column(tmp_path):
    phi_csv = tmp_path / "phiusiil.csv"
    pd.DataFrame(
        [
            {"URL": "https://www.good1.com", "label": 1},
            {"URL": "https://www.good2.com", "label": 1},
            {"URL": "http://bad1.com/login/", "label": 0},
            {"URL": "https://www.bad2.com", "label": 0},
        ]
    ).to_csv(phi_csv, index=False)

    df_train = pd.DataFrame(
        [
            {"url": "https://www.a.com/", "label": "benign", "target": "a", "date": "2026-01-01"},
            {"url": "https://www.a.com/", "label": "benign", "target": "a", "date": "2026-01-02"},
            {"url": "http://phish.xyz/login", "label": "phish", "target": "b", "date": "2026-01-03"},
            {"url": "https://npaiaajvaxrjmmhagh.vi rpmoj .cn]/x", "label": "phish", "target": "b", "date": "2026-01-04"},
        ]
    )
    df_test = pd.DataFrame(
        [
            {"url": "http://phish.xyz/login", "label": "phish", "target": "b", "date": "2026-02-01"},
            {"url": "https://site.org/about", "label": "benign", "target": "c", "date": "2026-02-05"},
        ]
    )
    fresh_csv = tmp_path / "fresh.csv"
    pd.DataFrame(
        [
            {"url": "https://a.com/", "label": 0, "sub_type": "legit_homepage", "domain": "a.com"},
            {"url": "https://unseen-home.org/", "label": 0, "sub_type": "legit_homepage", "domain": "unseen-home.org"},
            {"url": "https://site.org/p/1", "label": 0, "sub_type": "legit_deep_path", "domain": "site.org"},
            {"url": "http://phish.xyz/login", "label": 1, "sub_type": "phishing", "domain": "phish.xyz"},
        ]
    ).to_csv(fresh_csv, index=False)

    stats = fp.compute_all_stats(df_train, df_test, phiusiil_csv=phi_csv, fresh_csv=fresh_csv)

    assert stats["unique_label_strings"] == ["benign", "phish"]
    assert stats["splits"]["train"]["row_count"] == 4
    assert stats["splits"]["train"]["label_counts"] == {"benign": 2, "phish": 2}
    assert stats["splits"]["train"]["min_date"] == "2026-01-01"
    assert stats["splits"]["train"]["max_date"] == "2026-01-04"
    assert stats["splits"]["train"]["duplicate_urls"] == 1
    assert stats["splits"]["test"]["row_count"] == 2
    assert stats["splits"]["test"]["min_date"] == "2026-02-01"
    assert stats["splits"]["test"]["max_date"] == "2026-02-05"
    assert stats["duplicates_and_overlap"]["urls_in_both_splits"] == 1
    assert stats["duplicates_and_overlap"]["combined_duplicate_urls"] == 2

    # Fallback and feature extraction error counts tracked per split & label
    assert stats["parse_fallbacks"]["train"]["total"] == 1
    assert stats["parse_fallbacks"]["train"]["by_label"] == {"benign": 0, "phish": 1}
    assert stats["parse_fallbacks"]["test"]["total"] == 0

    fe_tr = stats["feature_extraction_errors"]["train"]
    assert fe_tr["total_exceptions"] == 1
    assert fe_tr["by_label"] == {"benign": 0, "phish": 1}
    assert len(fe_tr["examples"]) == 1
    assert "npaiaajvaxrjmmhagh" in fe_tr["examples"][0]["url"]

    pb = stats["url_format_shares"]["phreshphish_benign"]
    assert pb["count"] == 3
    assert pb["bare_path_share"] == 0.0
    assert pb["root_only_path_share"] == round(2 / 3, 6)
    assert pb["deep_path_share"] == round(1 / 3, 6)
    assert pb["query_string_share"] == 0.0
    assert pb["mean_url_length"] > 0
    assert pb["non_empty_path_share"] == 1.0
    assert pb["trailing_slash_share"] == round(2 / 3, 6)
    assert pb["https_scheme_share"] == 1.0
    assert pb["www_prefix_share"] == round(2 / 3, 6)

    ov = stats["registered_domain_overlaps"]
    assert ov["phreshphish_test_vs_phreshphish_train"]["overlapping_unique_domains"] == 1
    assert ov["fresh_homepages_vs_phreshphish_train"]["overlapping_unique_domains"] == 1
    assert ov["fresh_deep_paths_vs_phreshphish_train"]["overlapping_unique_domains"] == 0
    assert ov["fresh_phishing_vs_phreshphish_train"]["overlapping_unique_domains"] == 1

    pl = stats["url_format_shares"]["phiusiil_benign"]
    assert pl["non_empty_path_share"] == 0.0
    assert pl["trailing_slash_share"] == 0.0
    assert pl["https_scheme_share"] == 1.0
    assert pl["www_prefix_share"] == 1.0


def test_skips_download_when_parquets_exist_and_stats_only(tmp_path, monkeypatch):
    train_pq = tmp_path / "train_urls.parquet"
    test_pq = tmp_path / "test_urls.parquet"
    phi_csv = tmp_path / "phiusiil.csv"
    out_json = tmp_path / "phreshphish_stats.json"

    pd.DataFrame(
        [{"url": "https://www.ok.com/", "label": "benign", "target": "ok", "date": "2026-01-01"}]
    ).to_parquet(train_pq, index=False)
    pd.DataFrame(
        [{"url": "http://bad.com]/x", "label": "phish", "target": "bad", "date": "2026-01-02"}]
    ).to_parquet(test_pq, index=False)
    pd.DataFrame(
        [{"URL": "https://www.ok.com", "label": 1}, {"URL": "http://bad.com", "label": 0}]
    ).to_csv(phi_csv, index=False)

    monkeypatch.setattr(fp, "TRAIN_PARQUET_PATH", train_pq)
    monkeypatch.setattr(fp, "TEST_PARQUET_PATH", test_pq)
    monkeypatch.setattr(fp, "PHIUSIIL_CSV_PATH", phi_csv)
    monkeypatch.setattr(fp, "STATS_JSON_PATH", out_json)
    monkeypatch.setattr(fp, "load_phreshphish_split_df", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not download")))
    monkeypatch.setattr(fp, "get_expected_download_size", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not query hub")))

    assert fp.main([]) == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["parse_fallbacks"]["test"]["total"] == 1
    assert data["feature_extraction_errors"]["test"]["total_exceptions"] == 1

    out_json.unlink()
    assert fp.main(["--stats-only"]) == 0
    assert out_json.exists()
