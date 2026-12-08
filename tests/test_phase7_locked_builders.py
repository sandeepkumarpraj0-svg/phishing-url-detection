"""
Unit tests for Phase 7 Step 4 locked-set builders & src/ isolation guard.
Uses tiny synthetic data in temporary folders only; never reads real data/locked
files or modifies models/, reports/, or docs/.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.collect_legit_urls as clu
import src.collect_query_urls as cqu
import src.build_locked_test as blt
from src.build_locked_test import build_locked_test


def test_only_allowed_src_files_mention_data_locked():
    allowed = {
        "collect_query_urls.py",
        "collect_legit_urls.py",
        "build_locked_test.py",
        "phase7_locked_eval.py",
    }
    src_dir = BASE_DIR / "src"
    offenders = []
    for py_file in sorted(src_dir.rglob("*.py")):
        if py_file.name in allowed:
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore").lower()
        if "data/locked" in text or "data\\locked" in text:
            offenders.append(str(py_file.relative_to(BASE_DIR)))
    assert offenders == [], f"Unauthorized src/ files mention data/locked: {offenders}"


def test_collect_query_urls_respects_robots_and_filters_hrefs(tmp_path, monkeypatch, capsys):
    # Missing --top-csv must return error message cleanly (no traceback)
    missing_top = tmp_path / "missing_top.csv"
    rc_missing = cqu.main(["--top-csv", str(missing_top), "--out", str(tmp_path / "unused.csv")])
    captured_err = capsys.readouterr()
    assert rc_missing == 1
    assert str(missing_top) in captured_err.err
    assert "--top-csv" in captured_err.err

    top_csv = tmp_path / "top-1m.csv"
    pd.DataFrame(
        [
            [1501, "allowed-site.org"],
            [1502, "blocked-site.org"],
        ]
    ).to_csv(top_csv, header=False, index=False)

    responses = {
        "https://allowed-site.org/robots.txt": (200, b"User-agent: *\nAllow: /\n"),
        "https://allowed-site.org/": (
            200,
            (
                b"<html><body>"
                b'<a href="https://allowed-site.org/search?q=one">1</a>'
                b'<a href="https://sub.allowed-site.org/items?page=2&sort=asc">2</a>'
                b'<a href="https://allowed-site.org/search?q=one">dup</a>'
                b'<a href="https://allowed-site.org/sitemap.xml?p=1">sm</a>'
                b'<a href="https://allowed-site.org/doc.pdf?dl=1">pdf</a>'
                b'<a href="https://allowed-site.org/feed.json?v=1">json</a>'
                b'<a href="https://allowed-site.org/no-query">noq</a>'
                b'<a href="/relative?q=rel">rel</a>'
                b'<a href="https://other-domain.com/search?q=ext">ext</a>'
                b"</body></html>"
            ),
        ),
        "https://blocked-site.org/robots.txt": (200, b"User-agent: *\nDisallow: /\n"),
        "https://www.blocked-site.org/robots.txt": (200, b"User-agent: *\nDisallow: /\n"),
    }

    def fake_get(url: str):
        return responses.get(url, (None, None))

    monkeypatch.setattr(cqu, "http_get_with_status", fake_get)

    out_csv = tmp_path / "locked" / "legit_query_urls_locked.csv"
    rc = cqu.main(["--rank-from", "1501", "--rank-to", "1502", "--top-csv", str(top_csv), "--out", str(out_csv)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Random Sampled Rows" not in captured.out
    assert "https://allowed-site.org/search?q=one" not in captured.out

    df = pd.read_csv(out_csv)
    assert list(df.columns) == ["url", "source_domain", "rank", "fetched_date"]
    assert df["url"].tolist() == [
        "https://allowed-site.org/search?q=one",
        "https://sub.allowed-site.org/items?page=2&sort=asc",
    ]
    assert df["rank"].tolist() == [1501, 1501]
    assert "blocked-site.org" not in set(df["source_domain"])


def test_collect_legit_urls_rank_range_and_defaults(tmp_path, monkeypatch):
    top_csv = tmp_path / "top-1m.csv"
    rows = [[i, f"domain-{i}.example"] for i in range(1, 2005)]
    pd.DataFrame(rows).to_csv(top_csv, header=False, index=False)

    sliced = clu.load_domains_by_rank_range(top_csv, rank_from=1501, rank_to=2000)
    assert len(sliced) == 500
    assert sliced[0] == "domain-1501.example"
    assert sliced[-1] == "domain-2000.example"

    default_sliced = clu.load_domains_by_rank_range(top_csv)
    assert len(default_sliced) == 200
    assert default_sliced[0] == "domain-1.example"

    monkeypatch.setattr(clu, "collect_domain_urls", lambda d: [f"https://{d}/docs/page"])
    out_csv = tmp_path / "deep_locked.csv"
    clu.main(["--rank-from", "1501", "--rank-to", "1502", "--top-csv", str(top_csv), "--out", str(out_csv)])
    df = pd.read_csv(out_csv)
    assert list(df.columns) == ["url", "source_domain", "fetched_date"]
    assert df["url"].tolist() == [
        "https://domain-1501.example/docs/page",
        "https://domain-1502.example/docs/page",
    ]


def test_build_locked_test_filters_overlaps_and_writes_manifest(tmp_path, capsys):
    fresh_dir = tmp_path / "fresh_feeds"
    fresh_dir.mkdir(parents=True, exist_ok=True)

    # Exclusion reference datasets
    ph_train_pq = tmp_path / "train_urls.parquet"
    ph_test_pq = tmp_path / "test_urls.parquet"
    pd.DataFrame([{"url": "https://in-phresh-train.com/p", "label": "benign", "target": "n", "date": "2025-01-01"}]).to_parquet(ph_train_pq, index=False)
    pd.DataFrame([{"url": "https://in-phresh-test.org/p", "label": "benign", "target": "n", "date": "2025-02-01"}]).to_parquet(ph_test_pq, index=False)

    phi_csv = tmp_path / "phiusiil.csv"
    pd.DataFrame([{"URL": "https://www.in-phiusiil.net", "label": 1}]).to_csv(phi_csv, index=False)

    dev_csv = fresh_dir / "fresh_headline_balanced.csv"
    pd.DataFrame(
        [
            {"url": "https://in-dev.io/", "label": 0, "sub_type": "legit_homepage", "domain": "in-dev.io"},
            {"url": "http://earlier-phish-dev.xyz/login", "label": 1, "sub_type": "phishing", "domain": "earlier-phish-dev.xyz"},
        ]
    ).to_csv(dev_csv, index=False)

    earlier_snap = fresh_dir / "openphish_2026-11-24.txt"
    earlier_snap.write_text("http://earlier-phish-snap.top/auth\n", encoding="utf-8")

    dev_query_csv = fresh_dir / "legit_query_urls_dev.csv"
    pd.DataFrame([{"url": "https://in-dev-query.com/search?q=1"}]).to_csv(dev_query_csv, index=False)

    # Candidate locked inputs (including non-pages and --exclude-domains matches)
    phish_locked = fresh_dir / "openphish_2026-11-28_locked_test.txt"
    phish_locked.write_text(
        "\n".join(
            [
                "http://clean-locked-phish.icu/verify",
                "http://clean-locked-phish.icu/verify",  # duplicate URL
                "http://earlier-phish-snap.top/auth",    # earlier snapshot URL
                "http://sub.in-phresh-train.com/bad",    # PhreshPhish train domain overlap
                "http://phish-pdf-allowed.xyz/invoice.pdf",  # phishing rows must NOT be dropped by legit non-page filter
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    top_csv = fresh_dir / "top-1m.csv"
    pd.DataFrame(
        [
            [1501, "clean-locked-home.org"],
            [1502, "in-phresh-test.org"],
            [1503, "in-phiusiil.net"],
            [1504, "in-dev.io"],
            [1505, "in-dev-query.com"],
            [1506, "manual-excl.example"],
        ]
    ).to_csv(top_csv, header=False, index=False)

    deep_csv = tmp_path / "legit_deep_paths_locked.csv"
    pd.DataFrame(
        [
            {"url": "https://clean-locked-deep.net/docs/guide", "source_domain": "clean-locked-deep.net", "fetched_date": "2026-11-28"},
            {"url": "https://in-phiusiil.net/docs/a", "source_domain": "in-phiusiil.net", "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-xml.org/news-sitemap.xml", "source_domain": "nonpage-xml.org", "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-gz.org/post-archive.xml.gz", "source_domain": "nonpage-gz.org", "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-txt.org/robots.txt", "source_domain": "nonpage-txt.org", "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-pdf.org/manual.PDF", "source_domain": "nonpage-pdf.org", "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-sm.org/en/SiteMap", "source_domain": "nonpage-sm.org", "fetched_date": "2026-11-28"},
        ]
    ).to_csv(deep_csv, index=False)

    query_csv = tmp_path / "legit_query_urls_locked.csv"
    pd.DataFrame(
        [
            {"url": "https://clean-locked-query.com/search?q=ml", "source_domain": "clean-locked-query.com", "rank": 1507, "fetched_date": "2026-11-28"},
            {"url": "https://in-dev-query.com/other?x=2", "source_domain": "in-dev-query.com", "rank": 1505, "fetched_date": "2026-11-28"},
            {"url": "https://nonpage-json.org/api/feed.json?v=1", "source_domain": "nonpage-json.org", "rank": 1508, "fetched_date": "2026-11-28"},
            {"url": "https://manual-excl.example/search?q=1", "source_domain": "manual-excl.example", "rank": 1506, "fetched_date": "2026-11-28"},
        ]
    ).to_csv(query_csv, index=False)

    excl_file = tmp_path / "exclude_domains.txt"
    excl_file.write_text("# comment\nmanual-excl.example\n", encoding="utf-8")

    out_csv = tmp_path / "locked_test_urls.csv"
    manifest_json = tmp_path / "MANIFEST.json"

    manifest = build_locked_test(
        phish_locked_txt=phish_locked,
        top_csv=top_csv,
        deep_locked_csv=deep_csv,
        query_locked_csv=query_csv,
        phresh_train_pq=ph_train_pq,
        phresh_test_pq=ph_test_pq,
        phiusiil_csv=phi_csv,
        dev_csv=dev_csv,
        fresh_dir=fresh_dir,
        out_csv=out_csv,
        manifest_json=manifest_json,
        exclude_domains_file=excl_file,
    )
    captured = capsys.readouterr()

    # Requirement 4: never print individual locked URLs / rows
    assert "10 Random Rows" not in captured.out
    kept_urls = {
        "http://clean-locked-phish.icu/verify",
        "http://phish-pdf-allowed.xyz/invoice.pdf",
        "https://clean-locked-home.org/",
        "https://clean-locked-deep.net/docs/guide",
        "https://clean-locked-query.com/search?q=ml",
    }
    for u in kept_urls:
        assert u not in captured.out

    df_out = pd.read_csv(out_csv)
    assert list(df_out.columns) == ["url", "label", "subtype", "source", "fetched_date", "registered_domain"]
    assert set(df_out["subtype"]) == {"phishing", "homepage", "deep_path", "query"}
    assert len(df_out) == 5
    assert set(df_out["url"]) == kept_urls

    assert manifest["total_rows"] == 5
    assert manifest["counts_by_subtype"] == {"phishing": 2, "homepage": 1, "deep_path": 1, "query": 1}
    assert manifest["csv_sha256"] == hashlib.sha256(out_csv.read_bytes()).hexdigest()
    assert manifest["removals_summary"]["duplicate_url"] == 1
    assert manifest["removals_summary"]["earlier_phishing_url"] == 1
    assert manifest["removals_summary"]["non_pages_locked_legit"] == 6
    assert manifest["non_page_rule_counts"] == {
        "path_endswith_.xml": 1,
        "path_endswith_.txt": 1,
        "path_endswith_.json": 1,
        "path_endswith_.gz": 1,
        "path_endswith_.pdf": 1,
        "contains_sitemap": 2,
    }
    assert manifest["exclude_domains_summary"]["rows_removed"] == 2  # homepage + query for manual-excl.example

    # Conservation across every sequential removal step
    for step in manifest["removal_steps"]:
        for k in ("phishing", "homepage", "deep_path", "query", "total"):
            assert step["before"][k] - step["removed"][k] == step["after"][k]
    assert json.loads(manifest_json.read_text(encoding="utf-8"))["csv_sha256"] == manifest["csv_sha256"]


def test_build_locked_test_missing_inputs_no_traceback(tmp_path, capsys):
    missing_phish = tmp_path / "missing_openphish.txt"
    missing_deep = tmp_path / "missing_deep.csv"
    rc = blt.main(
        [
            "--phish-txt",
            str(missing_phish),
            "--deep-csv",
            str(missing_deep),
            "--out-csv",
            str(tmp_path / "out.csv"),
            "--manifest",
            str(tmp_path / "MANIFEST.json"),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert str(missing_phish) in captured.err
    assert "--phish-txt" in captured.err
    assert str(missing_deep) in captured.err
    assert "--deep-csv" in captured.err
