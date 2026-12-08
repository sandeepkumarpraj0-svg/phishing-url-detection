"""
Phase 7 Step 1: Fetch PhreshPhish URL Metadata (No HTML) & Compute Dataset Format Stats
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Loads train and test splits from the official Hugging Face repository
`phreshphish/phreshphish`, keeping ONLY `url`, `label`, `target`, `date`
(never keeping `html`).

Behavior:
    - If data/phreshphish/train_urls.parquet and test_urls.parquet already exist
      with columns (url, label, target, date) and no html, skips downloading and
      computes stats directly.
    - Otherwise, prints expected download size from Hugging Face Hub metadata and
      stops unless `--yes` is passed.
    - `--stats-only` reads existing local parquet files and computes/saves stats
      without downloading anything.

Outputs:
    - data/phreshphish/train_urls.parquet
    - data/phreshphish/test_urls.parquet
    - reports/phreshphish_stats.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import pyarrow.parquet as pq
import tldextract

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import extract_url_lexical_features

REPO_ID = "phreshphish/phreshphish"
KEEP_COLUMNS = ["url", "label", "target", "date"]

PHRESHPHISH_DIR = BASE_DIR / "data" / "phreshphish"
TRAIN_PARQUET_PATH = PHRESHPHISH_DIR / "train_urls.parquet"
TEST_PARQUET_PATH = PHRESHPHISH_DIR / "test_urls.parquet"
PHIUSIIL_CSV_PATH = BASE_DIR / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
FRESH_HEADLINE_CSV_PATH = BASE_DIR / "data" / "fresh_feeds" / "fresh_headline_balanced.csv"
STATS_JSON_PATH = BASE_DIR / "reports" / "phreshphish_stats.json"

FALLBACK_URL_RE = re.compile(
    r"^(?:(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*)://)?(?P<host>[^/?#]*)(?P<rest>.*)$"
)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes:,} bytes ({num_bytes / (1024 ** 3):.2f} GiB / {num_bytes / 1e9:.2f} GB)"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes:,} bytes ({num_bytes / (1024 ** 2):.2f} MiB / {num_bytes / 1e6:.2f} MB)"
    return f"{num_bytes:,} bytes"


def safe_parse_parts(url: str) -> Tuple[str, str, str, str, bool]:
    """
    Parse URL into (scheme, host, path, query, used_fallback).
    Falls back to a regex split when urllib.parse.urlparse raises ValueError.
    """
    u = "" if url is None else str(url).strip()
    try:
        parsed = urllib.parse.urlparse(u)
        return parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, False
    except ValueError:
        m = FALLBACK_URL_RE.match(u)
        if not m:
            return "", "", u, "", True
        scheme = (m.group("scheme") or "").lower()
        host = (m.group("host") or "").lower()
        rest = m.group("rest") or ""
        before_frag = rest.split("#", 1)[0]
        if "?" in before_frag:
            path, query = before_frag.split("?", 1)
        else:
            path, query = before_frag, ""
        return scheme, host, path, query, True


def safe_parse(url: str) -> Tuple[str, str, str, bool]:
    """Parse URL into (scheme, host, path, used_fallback) with ValueError regex fallback."""
    scheme, host, path, _, used_fallback = safe_parse_parts(url)
    return scheme, host, path, used_fallback


def get_tld_extractor() -> tldextract.TLDExtract:
    cache_path = BASE_DIR / ".cache_tldextract"
    return tldextract.TLDExtract(
        cache_dir=str(cache_path),
        suffix_list_urls=None,
        include_psl_private_domains=True,
    )


def extract_registered_domain(url: str, extractor: tldextract.TLDExtract) -> str:
    """Extract registered domain using tldextract(include_psl_private_domains=True) safely."""
    u = "" if url is None else str(url).strip()
    _, host, _, _, used_fallback = safe_parse_parts(u)
    host_clean = host.split("@")[-1].split(":")[0]
    target_input = host_clean if used_fallback and host_clean else u
    try:
        ext = extractor(target_input)
        dom = ext.top_domain_under_public_suffix if hasattr(ext, "top_domain_under_public_suffix") else ext.registered_domain
        if not dom:
            dom = ext.domain
        if (dom == "gitbook.io" or (ext.domain == "gitbook" and ext.suffix == "io")) and ext.subdomain:
            dom = f"{ext.subdomain}.gitbook.io"
        if dom:
            return dom.lower()
    except Exception:
        pass
    return host_clean.lower()


def existing_parquets_valid(
    train_path: Path = TRAIN_PARQUET_PATH,
    test_path: Path = TEST_PARQUET_PATH,
) -> bool:
    """Return True iff both parquet files exist, contain KEEP_COLUMNS, and do not contain 'html'."""
    for p in (train_path, test_path):
        if not p.exists():
            return False
        try:
            cols = pq.read_schema(p).names
        except Exception:
            return False
        if "html" in cols or not set(KEEP_COLUMNS).issubset(cols):
            return False
    return True


def get_expected_download_size(repo_id: str = REPO_ID) -> Dict[str, Any]:
    """Query Hugging Face Hub metadata for expected download size without downloading data."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=True)
    siblings = info.siblings or []

    files: List[Dict[str, Any]] = []
    total_bytes = 0
    parquet_bytes = 0
    for sib in siblings:
        fname = getattr(sib, "rfilename", "")
        fsize = int(getattr(sib, "size", 0) or 0)
        total_bytes += fsize
        if fname.lower().endswith(".parquet"):
            parquet_bytes += fsize
        files.append({"filename": fname, "size_bytes": fsize})

    return {
        "repo_id": repo_id,
        "num_files": len(files),
        "total_bytes": total_bytes,
        "parquet_bytes": parquet_bytes,
        "files": files,
    }


def _extract_label_strings(ds) -> pd.Series:
    """Convert Dataset 'label' column (ClassLabel int or string) into clean string labels."""
    raw_labels = ds["label"]
    feat = ds.features.get("label") if hasattr(ds, "features") else None
    if feat is not None and hasattr(feat, "int2str"):
        return pd.Series([str(feat.int2str(int(v))) for v in raw_labels], dtype="object")
    return pd.Series([str(v) for v in raw_labels], dtype="object")


def load_phreshphish_split_df(split_name: str, repo_id: str = REPO_ID) -> pd.DataFrame:
    """Load one split from official HF repo keeping only url, label, target, date (never html)."""
    from datasets import load_dataset

    try:
        ds = load_dataset(repo_id, split=split_name, columns=KEEP_COLUMNS)
    except (TypeError, ValueError):
        ds = load_dataset(repo_id, split=split_name)

    present_cols = set(ds.column_names)
    missing = [c for c in KEEP_COLUMNS if c not in present_cols]
    if missing:
        raise ValueError(f"Split '{split_name}' is missing expected columns {missing}; found {ds.column_names}")

    if len(present_cols) > len(KEEP_COLUMNS):
        ds = ds.select_columns(KEEP_COLUMNS)

    assert "html" not in ds.column_names, "CRITICAL: html column must not be kept!"

    df = ds.to_pandas()
    df["label"] = _extract_label_strings(ds)
    df = df[KEEP_COLUMNS].copy()
    assert "html" not in df.columns, "CRITICAL: html column must not be in DataFrame!"
    return df


def compute_url_format_shares(urls: pd.Series) -> Dict[str, Any]:
    """Compute path breakdown, trailing '/', https, www., query string, and mean URL length."""
    n = len(urls)
    if n == 0:
        return {
            "count": 0,
            "parse_fallback_count": 0,
            "bare_path_share": 0.0,
            "root_only_path_share": 0.0,
            "deep_path_share": 0.0,
            "non_empty_path_share": 0.0,
            "non_root_path_share": 0.0,
            "trailing_slash_share": 0.0,
            "https_scheme_share": 0.0,
            "www_prefix_share": 0.0,
            "query_string_share": 0.0,
            "mean_url_length": 0.0,
        }

    bare_path = 0
    root_only_path = 0
    deep_path = 0
    non_empty_path = 0
    trailing_slash = 0
    https_scheme = 0
    www_prefix = 0
    query_present = 0
    total_len = 0
    fallback_count = 0

    for raw in urls.fillna("").astype(str):
        u = raw.strip()
        total_len += len(u)
        scheme, host, path, query, used_fallback = safe_parse_parts(u)
        if used_fallback:
            fallback_count += 1
        if path == "":
            bare_path += 1
        elif path == "/":
            root_only_path += 1
            non_empty_path += 1
        else:
            deep_path += 1
            non_empty_path += 1
        if u.endswith("/"):
            trailing_slash += 1
        if scheme == "https":
            https_scheme += 1
        if host.startswith("www."):
            www_prefix += 1
        if query != "":
            query_present += 1

    return {
        "count": int(n),
        "parse_fallback_count": int(fallback_count),
        "bare_path_share": round(bare_path / n, 6),
        "root_only_path_share": round(root_only_path / n, 6),
        "deep_path_share": round(deep_path / n, 6),
        "non_empty_path_share": round(non_empty_path / n, 6),
        "non_root_path_share": round(deep_path / n, 6),
        "trailing_slash_share": round(trailing_slash / n, 6),
        "https_scheme_share": round(https_scheme / n, 6),
        "www_prefix_share": round(www_prefix / n, 6),
        "query_string_share": round(query_present / n, 6),
        "mean_url_length": round(total_len / n, 4),
    }


def _count_parse_fallbacks_by_label(df: pd.DataFrame) -> Dict[str, Any]:
    labels = df["label"].fillna("").astype(str).tolist()
    urls = df["url"].fillna("").astype(str).tolist()
    by_label: Dict[str, int] = {lbl: 0 for lbl in sorted(set(labels))}
    total = 0
    for u, lbl in zip(urls, labels):
        _, _, _, used_fallback = safe_parse(u)
        if used_fallback:
            total += 1
            by_label[lbl] = by_label.get(lbl, 0) + 1
    return {"total": int(total), "by_label": by_label}


def audit_feature_extraction(df: pd.DataFrame, max_examples: int = 5) -> Dict[str, Any]:
    """Run src.features.extract_url_lexical_features over every URL and record exceptions."""
    labels = df["label"].fillna("").astype(str).tolist()
    urls = df["url"].fillna("").astype(str).tolist()
    by_label: Dict[str, int] = {lbl: 0 for lbl in sorted(set(labels))}
    total = 0
    examples: List[Dict[str, str]] = []

    for u, lbl in zip(urls, labels):
        try:
            extract_url_lexical_features(u)
        except Exception as exc:
            total += 1
            by_label[lbl] = by_label.get(lbl, 0) + 1
            if len(examples) < max_examples:
                examples.append(
                    {
                        "url": u,
                        "label": lbl,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    return {
        "total_exceptions": int(total),
        "by_label": by_label,
        "examples": examples,
    }


def _split_stats(df: pd.DataFrame) -> Dict[str, Any]:
    urls = df["url"].fillna("").astype(str)
    labels = df["label"].fillna("").astype(str)
    dates = df["date"].dropna().astype(str)

    label_counts = {str(k): int(v) for k, v in labels.value_counts().items()}
    return {
        "row_count": int(len(df)),
        "label_counts": label_counts,
        "unique_labels": sorted(label_counts.keys()),
        "min_date": str(dates.min()) if len(dates) > 0 else None,
        "max_date": str(dates.max()) if len(dates) > 0 else None,
        "duplicate_urls": int(urls.duplicated().sum()),
        "unique_urls": int(urls.nunique()),
    }


def _classify_phreshphish_masks(labels: pd.Series) -> Tuple[pd.Series, pd.Series]:
    low = labels.fillna("").astype(str).str.strip().str.lower()
    is_benign = low.isin({"benign", "legitimate", "legit", "0"})
    is_phish = low.str.contains("phish", na=False) | (low == "1")
    return is_benign, is_phish


def _overlap_summary(target_domains: List[str], ref_domain_set: Set[str]) -> Dict[str, Any]:
    target_set = set(target_domains)
    overlap_domains = target_set & ref_domain_set
    rows_in_ref = sum(1 for d in target_domains if d in ref_domain_set)
    n_rows = len(target_domains)
    n_doms = len(target_set)
    return {
        "target_row_count": int(n_rows),
        "target_unique_domains": int(n_doms),
        "reference_unique_domains": int(len(ref_domain_set)),
        "overlapping_unique_domains": int(len(overlap_domains)),
        "overlapping_domain_share": round(len(overlap_domains) / n_doms, 6) if n_doms else 0.0,
        "target_rows_in_reference_domains": int(rows_in_ref),
        "target_row_overlap_share": round(rows_in_ref / n_rows, 6) if n_rows else 0.0,
    }


def compute_registered_domain_overlaps(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    df_phi: pd.DataFrame,
    fresh_csv: Optional[Path] = FRESH_HEADLINE_CSV_PATH,
) -> Dict[str, Any]:
    """Compute registered-domain overlaps using tldextract(include_psl_private_domains=True)."""
    extractor = get_tld_extractor()

    train_doms = [extract_registered_domain(u, extractor) for u in df_train["url"].fillna("").astype(str)]
    test_doms = [extract_registered_domain(u, extractor) for u in df_test["url"].fillna("").astype(str)]
    phi_doms = [extract_registered_domain(u, extractor) for u in df_phi["URL"].fillna("").astype(str)]

    train_dom_set = set(train_doms)
    phi_dom_set = set(phi_doms)

    overlaps: Dict[str, Any] = {
        "phreshphish_test_vs_phreshphish_train": _overlap_summary(test_doms, train_dom_set),
    }

    if fresh_csv is not None and fresh_csv.exists():
        df_fresh = pd.read_csv(fresh_csv)
        fresh_groups = {
            "fresh_homepages": df_fresh[df_fresh["sub_type"] == "legit_homepage"]["url"],
            "fresh_deep_paths": df_fresh[df_fresh["sub_type"] == "legit_deep_path"]["url"],
            "fresh_phishing": df_fresh[df_fresh["label"] == 1]["url"],
        }
        for grp_name, series_urls in fresh_groups.items():
            grp_doms = [extract_registered_domain(u, extractor) for u in series_urls.fillna("").astype(str)]
            overlaps[f"{grp_name}_vs_phreshphish_train"] = _overlap_summary(grp_doms, train_dom_set)
            overlaps[f"{grp_name}_vs_phiusiil"] = _overlap_summary(grp_doms, phi_dom_set)

    return overlaps


def compute_all_stats(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    phiusiil_csv: Path = PHIUSIIL_CSV_PATH,
    fresh_csv: Optional[Path] = FRESH_HEADLINE_CSV_PATH,
) -> Dict[str, Any]:
    """Compute split, label, date, duplicate, overlap, fallback, feature-error, and format stats."""
    train_s = _split_stats(df_train)
    test_s = _split_stats(df_test)

    train_urls = df_train["url"].fillna("").astype(str)
    test_urls = df_test["url"].fillna("").astype(str)
    all_urls = pd.concat([train_urls, test_urls], ignore_index=True)

    train_set = set(train_urls)
    test_set = set(test_urls)
    overlap_unique_urls = len(train_set & test_set)

    df_all = pd.concat([df_train, df_test], ignore_index=True)
    benign_all, phish_all = _classify_phreshphish_masks(df_all["label"])
    benign_tr, phish_tr = _classify_phreshphish_masks(df_train["label"])
    benign_te, phish_te = _classify_phreshphish_masks(df_test["label"])

    unique_label_strings = sorted(set(train_s["unique_labels"]) | set(test_s["unique_labels"]))

    if not phiusiil_csv.exists():
        raise FileNotFoundError(f"PhiUSIIL dataset not found at {phiusiil_csv}")
    df_phi = pd.read_csv(phiusiil_csv, usecols=["URL", "label"])
    phi_legit = df_phi[df_phi["label"] == 1]["URL"]
    phi_phish = df_phi[df_phi["label"] == 0]["URL"]

    parse_fallbacks = {
        "train": _count_parse_fallbacks_by_label(df_train),
        "test": _count_parse_fallbacks_by_label(df_test),
    }

    feature_errors = {
        "train": audit_feature_extraction(df_train, max_examples=5),
        "test": audit_feature_extraction(df_test, max_examples=5),
    }

    domain_overlaps = compute_registered_domain_overlaps(
        df_train, df_test, df_phi, fresh_csv=fresh_csv
    )

    return {
        "provenance": {
            "source_script": "src/fetch_phreshphish.py",
            "repo_id": REPO_ID,
            "columns_kept": KEEP_COLUMNS,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "splits": {
            "train": train_s,
            "test": test_s,
        },
        "unique_label_strings": unique_label_strings,
        "duplicates_and_overlap": {
            "train_duplicate_urls": train_s["duplicate_urls"],
            "test_duplicate_urls": test_s["duplicate_urls"],
            "combined_duplicate_urls": int(all_urls.duplicated().sum()),
            "urls_in_both_splits": int(overlap_unique_urls),
            "test_rows_appearing_in_train": int(test_urls.isin(train_set).sum()),
        },
        "registered_domain_overlaps": domain_overlaps,
        "parse_fallbacks": parse_fallbacks,
        "feature_extraction_errors": feature_errors,
        "url_format_shares": {
            "phreshphish_benign": compute_url_format_shares(df_all.loc[benign_all, "url"]),
            "phreshphish_phishing": compute_url_format_shares(df_all.loc[phish_all, "url"]),
            "phreshphish_train_benign": compute_url_format_shares(df_train.loc[benign_tr, "url"]),
            "phreshphish_train_phishing": compute_url_format_shares(df_train.loc[phish_tr, "url"]),
            "phreshphish_test_benign": compute_url_format_shares(df_test.loc[benign_te, "url"]),
            "phreshphish_test_phishing": compute_url_format_shares(df_test.loc[phish_te, "url"]),
            "phiusiil_all": compute_url_format_shares(df_phi["URL"]),
            "phiusiil_benign": compute_url_format_shares(phi_legit),
            "phiusiil_phishing": compute_url_format_shares(phi_phish),
        },
    }


def print_stats_summary(stats: Dict[str, Any]) -> None:
    print("\n" + "=" * 110)
    print("PHRESHPHISH DATASET & URL FORMAT SUMMARY")
    print("=" * 110)
    print(f"Unique label strings: {stats['unique_label_strings']}")

    for split_name in ("train", "test"):
        s = stats["splits"][split_name]
        pf = stats["parse_fallbacks"][split_name]
        fe = stats["feature_extraction_errors"][split_name]
        print(
            f"\n[{split_name.upper()}] rows={s['row_count']:,} | labels={s['label_counts']} | "
            f"date=[{s['min_date']} .. {s['max_date']}] | duplicate_urls={s['duplicate_urls']:,} "
            f"(unique={s['unique_urls']:,})"
        )
        print(f"  safe_parse fallbacks: total={pf['total']:,} | by_label={pf['by_label']}")
        print(f"  extract_url_lexical_features exceptions: total={fe['total_exceptions']:,} | by_label={fe['by_label']}")
        for idx, ex in enumerate(fe["examples"], 1):
            print(f"    example {idx} [{ex['label']}] {ex['error_type']}: {ex['url']!r} -> {ex['error']}")

    ov = stats["duplicates_and_overlap"]
    print(
        f"\nCombined duplicate URLs (train+test): {ov['combined_duplicate_urls']:,} | "
        f"Unique URLs in BOTH train and test: {ov['urls_in_both_splits']:,} "
        f"(test rows in train: {ov['test_rows_appearing_in_train']:,})"
    )

    print("\nRegistered-Domain Overlaps (tldextract, include_psl_private_domains=True):")
    for k, d in stats.get("registered_domain_overlaps", {}).items():
        print(
            f"  {k:40s} | domains_in_ref={d['overlapping_unique_domains']:,}/{d['target_unique_domains']:,} "
            f"({d['overlapping_domain_share']*100:.2f}%) | rows_in_ref={d['target_rows_in_reference_domains']:,}/{d['target_row_count']:,} "
            f"({d['target_row_overlap_share']*100:.2f}%)"
        )

    print("\nURL Format Shares:")
    print(
        f"{'Subset':22s} | {'Count':8s} | {'Bare':6s} | {'Root /':6s} | {'Deep':6s} | "
        f"{'Ends /':6s} | {'HTTPS':6s} | {'www.':6s} | {'Query':6s} | {'MeanLen':7s}"
    )
    print("-" * 110)
    for key in (
        "phreshphish_benign",
        "phreshphish_phishing",
        "phiusiil_benign",
        "phiusiil_phishing",
        "phiusiil_all",
    ):
        d = stats["url_format_shares"][key]
        print(
            f"{key:22s} | {d['count']:8,d} | "
            f"{d['bare_path_share']*100:5.2f}% | "
            f"{d['root_only_path_share']*100:5.2f}% | "
            f"{d['deep_path_share']*100:5.2f}% | "
            f"{d['trailing_slash_share']*100:5.2f}% | "
            f"{d['https_scheme_share']*100:5.2f}% | "
            f"{d['www_prefix_share']*100:5.2f}% | "
            f"{d['query_string_share']*100:5.2f}% | "
            f"{d['mean_url_length']:7.2f}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch phreshphish/phreshphish URL columns (no html) and save format stats."
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm downloading the dataset after inspecting expected download size.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip downloading and compute stats from existing local parquet files.",
    )
    args = parser.parse_args(argv)

    parquets_ready = existing_parquets_valid(TRAIN_PARQUET_PATH, TEST_PARQUET_PATH)

    if args.stats_only or parquets_ready:
        if not parquets_ready:
            print(
                f"Error: Expected valid parquet files with columns {KEEP_COLUMNS} (no html) at "
                f"{TRAIN_PARQUET_PATH} and {TEST_PARQUET_PATH}.",
                file=sys.stderr,
            )
            return 1
        print(
            f"Found existing local parquet files with columns {KEEP_COLUMNS} (no html); "
            "skipping download and computing stats..."
        )
        df_train = pd.read_parquet(TRAIN_PARQUET_PATH, columns=KEEP_COLUMNS)
        df_test = pd.read_parquet(TEST_PARQUET_PATH, columns=KEEP_COLUMNS)
        size_info = None
    else:
        print(f"Querying Hugging Face Hub metadata for '{REPO_ID}'...")
        try:
            size_info = get_expected_download_size(REPO_ID)
            print(f"Repository files: {size_info['num_files']}")
            print(f"Expected parquet download size: {_format_bytes(size_info['parquet_bytes'])}")
            print(f"Expected total repo size:       {_format_bytes(size_info['total_bytes'])}")
        except Exception as exc:
            print(f"Could not query Hugging Face Hub metadata: {exc}", file=sys.stderr)
            if not args.yes:
                return 1
            size_info = None

        if not args.yes:
            print("\nDry run complete. Re-run with --yes to download train/test URL columns and compute stats.")
            return 0

        print("\nDownloading train and test splits (columns: url, label, target, date; excluding html)...")
        df_train = load_phreshphish_split_df("train", repo_id=REPO_ID)
        df_test = load_phreshphish_split_df("test", repo_id=REPO_ID)

        PHRESHPHISH_DIR.mkdir(parents=True, exist_ok=True)
        df_train.to_parquet(TRAIN_PARQUET_PATH, index=False)
        df_test.to_parquet(TEST_PARQUET_PATH, index=False)
        print(f"Saved: {TRAIN_PARQUET_PATH} ({len(df_train):,} rows)")
        print(f"Saved: {TEST_PARQUET_PATH} ({len(df_test):,} rows)")

    stats = compute_all_stats(
        df_train,
        df_test,
        phiusiil_csv=PHIUSIIL_CSV_PATH,
        fresh_csv=FRESH_HEADLINE_CSV_PATH,
    )
    if size_info is not None:
        stats["provenance"]["hub_download_size_bytes"] = size_info["parquet_bytes"]

    STATS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print_stats_summary(stats)
    print(f"\n[SUCCESS] Saved stats to: {STATS_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
