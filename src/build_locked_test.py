"""
Build Locked Test Set (Zero Leakage, Zero Training/Dev Domain Overlap)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Inputs:
  - data/fresh_feeds/openphish_2026-11-28_locked_test.txt (phishing)
  - data/fresh_feeds/top-1m.csv ranks 1501-2000 (legit homepages: https://domain/)
  - data/locked/legit_deep_paths_locked.csv
  - data/locked/legit_query_urls_locked.csv
  - Optional: --exclude-domains <file> (one registered domain per line)

Sequential removal & audit steps:
  1. duplicates (exact duplicate URLs)
  2. domains seen in PhreshPhish (train or test)
  3. domains seen in PhiUSIIL
  4. domains seen in dev set (fresh_headline_balanced.csv & legit_query_urls_*.csv)
  5. earlier OpenPhish snapshots (URL or registered domain in earlier openphish_*.txt)
  6. non-pages from the locked legit set (path ending in .xml, .txt, .json, .gz, .pdf,
     or URL containing "sitemap" case-insensitive)
  7. --exclude-domains <file> (optional registered domains exclusion file)

Outputs:
  - data/locked/locked_test_urls.csv
      columns: url, label, subtype in {phishing, homepage, deep_path, query}, source, fetched_date, registered_domain
  - data/locked/MANIFEST.json (per-step subtype counts before/after, per-rule non-page counts, CSV SHA-256)

Does NOT print individual locked rows and does NOT load or run any ML model.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.collect_legit_urls import load_domains_by_rank_range
from src.collect_query_urls import NON_PAGE_EXTENSIONS, match_non_page_rules
from src.fetch_phreshphish import extract_registered_domain, get_tld_extractor

FRESH_DIR = BASE_DIR / "data" / "fresh_feeds"
LOCKED_DIR = BASE_DIR / "data" / "locked"

DEFAULT_PHISH_LOCKED_TXT = FRESH_DIR / "openphish_2026-11-28_locked_test.txt"
DEFAULT_TOP_CSV = FRESH_DIR / "top-1m.csv"
DEFAULT_DEEP_LOCKED_CSV = LOCKED_DIR / "legit_deep_paths_locked.csv"
DEFAULT_QUERY_LOCKED_CSV = LOCKED_DIR / "legit_query_urls_locked.csv"

DEFAULT_PHRESH_TRAIN_PQ = BASE_DIR / "data" / "phreshphish" / "train_urls.parquet"
DEFAULT_PHRESH_TEST_PQ = BASE_DIR / "data" / "phreshphish" / "test_urls.parquet"
DEFAULT_PHIUSIIL_CSV = BASE_DIR / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_DEV_CSV = FRESH_DIR / "fresh_headline_balanced.csv"

DEFAULT_OUT_CSV = LOCKED_DIR / "locked_test_urls.csv"
DEFAULT_MANIFEST_JSON = LOCKED_DIR / "MANIFEST.json"

SUBTYPES = ("phishing", "homepage", "deep_path", "query")
NON_PAGE_RULE_KEYS = [f"path_endswith_{ext}" for ext in NON_PAGE_EXTENSIONS] + ["contains_sitemap"]


def _read_url_lines(txt_path: Path) -> List[str]:
    if not txt_path.exists():
        raise FileNotFoundError(f"Missing URL text file: {txt_path}")
    lines = []
    for raw in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        u = raw.strip()
        if u and (u.lower().startswith("http://") or u.lower().startswith("https://")):
            lines.append(u)
    return lines


def _read_exclude_domains(exclude_file: Path, extractor) -> Set[str]:
    domains: Set[str] = set()
    for raw in exclude_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        reg = extract_registered_domain(line, extractor) or line.lower()
        if reg:
            domains.add(reg.lower())
    return domains


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_inputs_exist(
    phish_locked_txt: Path,
    top_csv: Path,
    deep_locked_csv: Path,
    query_locked_csv: Path,
    phresh_train_pq: Path,
    phresh_test_pq: Path,
    phiusiil_csv: Path,
    dev_csv: Path,
    exclude_domains_file: Optional[Path] = None,
) -> None:
    """Check all input paths upfront and raise a clear FileNotFoundError naming missing files and flags/commands."""
    checks: List[Tuple[Path, str]] = [
        (phish_locked_txt, "pass `--phish-txt <path>` or place the locked OpenPhish snapshot at this path"),
        (top_csv, "pass `--top-csv <path>` or run `python src/build_fresh_set.py`"),
        (
            deep_locked_csv,
            "pass `--deep-csv <path>` or run `python src/collect_legit_urls.py --rank-from 1501 --rank-to 2000 --out data/locked/legit_deep_paths_locked.csv`",
        ),
        (
            query_locked_csv,
            "pass `--query-csv <path>` or run `python src/collect_query_urls.py --rank-from 1501 --rank-to 2000 --out data/locked/legit_query_urls_locked.csv`",
        ),
        (phresh_train_pq, "run `python src/fetch_phreshphish.py --yes`"),
        (phresh_test_pq, "run `python src/fetch_phreshphish.py --yes`"),
        (phiusiil_csv, "place PhiUSIIL_Phishing_URL_Dataset.csv under data/"),
        (dev_csv, "run `python src/build_fresh_set.py`"),
    ]
    if exclude_domains_file is not None:
        checks.append((exclude_domains_file, "pass an existing file to `--exclude-domains <file>`"))

    missing = [(p, hint) for p, hint in checks if not Path(p).exists()]
    if missing:
        details = "\n".join(f"  - Missing file: {p} -> {hint}" for p, hint in missing)
        raise FileNotFoundError(f"Required input file(s) not found:\n{details}")


def _count_subtypes(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {st: 0 for st in SUBTYPES}
    for row in rows:
        st = row["subtype"]
        counts[st] = counts.get(st, 0) + 1
    counts["total"] = len(rows)
    return counts


def _apply_step(
    rows: List[Dict[str, Any]],
    step_name: str,
    should_remove: Callable[[Dict[str, Any]], bool],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    before = _count_subtypes(rows)
    kept: List[Dict[str, Any]] = []
    removed_rows: List[Dict[str, Any]] = []
    for row in rows:
        if should_remove(row):
            removed_rows.append(row)
        else:
            kept.append(row)
    after = _count_subtypes(kept)
    removed = _count_subtypes(removed_rows)
    return kept, removed_rows, {
        "step": step_name,
        "before": before,
        "removed": removed,
        "after": after,
    }


def _format_subtype_counts(counts: Dict[str, int]) -> str:
    return (
        f"total={counts['total']} "
        f"(phish={counts['phishing']}, home={counts['homepage']}, "
        f"deep={counts['deep_path']}, query={counts['query']})"
    )


def build_locked_test(
    phish_locked_txt: Path = DEFAULT_PHISH_LOCKED_TXT,
    top_csv: Path = DEFAULT_TOP_CSV,
    deep_locked_csv: Path = DEFAULT_DEEP_LOCKED_CSV,
    query_locked_csv: Path = DEFAULT_QUERY_LOCKED_CSV,
    phresh_train_pq: Path = DEFAULT_PHRESH_TRAIN_PQ,
    phresh_test_pq: Path = DEFAULT_PHRESH_TEST_PQ,
    phiusiil_csv: Path = DEFAULT_PHIUSIIL_CSV,
    dev_csv: Path = DEFAULT_DEV_CSV,
    fresh_dir: Path = FRESH_DIR,
    out_csv: Path = DEFAULT_OUT_CSV,
    manifest_json: Path = DEFAULT_MANIFEST_JSON,
    rank_from: int = 1501,
    rank_to: int = 2000,
    exclude_domains_file: Optional[Path] = None,
) -> Dict[str, Any]:
    _validate_inputs_exist(
        phish_locked_txt=phish_locked_txt,
        top_csv=top_csv,
        deep_locked_csv=deep_locked_csv,
        query_locked_csv=query_locked_csv,
        phresh_train_pq=phresh_train_pq,
        phresh_test_pq=phresh_test_pq,
        phiusiil_csv=phiusiil_csv,
        dev_csv=dev_csv,
        exclude_domains_file=exclude_domains_file,
    )

    extractor = get_tld_extractor()

    # 1. Load exclusion sets (registered domains and earlier phishing URLs)
    ph_train_urls = pd.read_parquet(phresh_train_pq, columns=["url"])["url"].fillna("").astype(str)
    ph_test_urls = pd.read_parquet(phresh_test_pq, columns=["url"])["url"].fillna("").astype(str)
    phresh_train_domains: Set[str] = {extract_registered_domain(u, extractor) for u in ph_train_urls}
    phresh_test_domains: Set[str] = {extract_registered_domain(u, extractor) for u in ph_test_urls}
    phresh_all_domains: Set[str] = phresh_train_domains | phresh_test_domains

    phi_urls = pd.read_csv(phiusiil_csv, usecols=["URL"])["URL"].fillna("").astype(str)
    phiusiil_domains: Set[str] = {extract_registered_domain(u, extractor) for u in phi_urls}

    df_dev = pd.read_csv(dev_csv)
    dev_urls = df_dev["url"].fillna("").astype(str).tolist()
    dev_phish_urls: Set[str] = {
        u.strip() for u, lbl in zip(dev_urls, df_dev["label"].tolist()) if int(lbl) == 1
    }

    dev_query_domains: Set[str] = set()
    for qp in sorted(fresh_dir.glob("legit_query_urls_*.csv")):
        df_q_dev = pd.read_csv(qp)
        if "url" in df_q_dev.columns:
            for u in df_q_dev["url"].dropna().astype(str):
                dev_query_domains.add(extract_registered_domain(u, extractor))

    dev_headline_domains: Set[str] = {extract_registered_domain(u, extractor) for u in dev_urls}
    dev_all_domains: Set[str] = dev_headline_domains | dev_query_domains

    earlier_openphish_urls: Set[str] = set()
    for p in sorted(fresh_dir.glob("openphish_*.txt")):
        if "locked_test" in p.name.lower():
            continue
        earlier_openphish_urls.update(_read_url_lines(p))
    earlier_openphish_domains: Set[str] = {
        extract_registered_domain(u, extractor) for u in earlier_openphish_urls
    }

    extra_exclude_domains: Set[str] = (
        _read_exclude_domains(exclude_domains_file, extractor) if exclude_domains_file is not None else set()
    )

    for s in (
        phresh_train_domains,
        phresh_test_domains,
        phresh_all_domains,
        phiusiil_domains,
        dev_headline_domains,
        dev_query_domains,
        dev_all_domains,
        earlier_openphish_domains,
        extra_exclude_domains,
    ):
        s.discard("")

    # 2. Assemble raw candidate inputs
    raw_rows: List[Dict[str, Any]] = []

    phish_urls = _read_url_lines(phish_locked_txt)
    phish_date = datetime.datetime.fromtimestamp(
        phish_locked_txt.stat().st_mtime, tz=datetime.timezone.utc
    ).strftime("%Y-%m-%d")
    for u in phish_urls:
        raw_rows.append(
            {
                "url": u,
                "label": 1,
                "subtype": "phishing",
                "source": phish_locked_txt.name,
                "fetched_date": phish_date,
                "registered_domain": extract_registered_domain(u, extractor),
            }
        )

    homepage_domains = load_domains_by_rank_range(top_csv, rank_from=rank_from, rank_to=rank_to)
    top_date = datetime.datetime.fromtimestamp(
        top_csv.stat().st_mtime, tz=datetime.timezone.utc
    ).strftime("%Y-%m-%d")
    for d in homepage_domains:
        u = f"https://{d}/"
        raw_rows.append(
            {
                "url": u,
                "label": 0,
                "subtype": "homepage",
                "source": f"Tranco_{rank_from}_{rank_to}",
                "fetched_date": top_date,
                "registered_domain": extract_registered_domain(u, extractor),
            }
        )

    df_deep = pd.read_csv(deep_locked_csv)
    for row in df_deep.to_dict(orient="records"):
        u = str(row.get("url", "")).strip()
        if u:
            raw_rows.append(
                {
                    "url": u,
                    "label": 0,
                    "subtype": "deep_path",
                    "source": deep_locked_csv.name,
                    "fetched_date": str(row.get("fetched_date", "")),
                    "registered_domain": extract_registered_domain(u, extractor),
                }
            )

    df_query = pd.read_csv(query_locked_csv)
    for row in df_query.to_dict(orient="records"):
        u = str(row.get("url", "")).strip()
        if u:
            raw_rows.append(
                {
                    "url": u,
                    "label": 0,
                    "subtype": "query",
                    "source": query_locked_csv.name,
                    "fetched_date": str(row.get("fetched_date", "")),
                    "registered_domain": extract_registered_domain(u, extractor),
                }
            )

    input_counts = _count_subtypes(raw_rows)

    # 3. Sequential removal pipeline with exact before/after subtype counts per step
    removal_steps: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()

    def _is_dup(row: Dict[str, Any]) -> bool:
        u = row["url"]
        if u in seen_urls:
            return True
        seen_urls.add(u)
        return False

    curr, rem_dup, step_dup = _apply_step(raw_rows, "duplicates", _is_dup)
    removal_steps.append(step_dup)

    curr, rem_empty, step_empty = _apply_step(
        curr, "invalid_or_empty_domain", lambda r: not r["registered_domain"]
    )
    if step_empty["removed"]["total"] > 0:
        removal_steps.append(step_empty)

    curr, rem_phresh, step_phresh = _apply_step(
        curr, "domains_seen_in_phreshphish", lambda r: r["registered_domain"] in phresh_all_domains
    )
    removal_steps.append(step_phresh)

    curr, rem_phi, step_phi = _apply_step(
        curr, "domains_seen_in_phiusiil", lambda r: r["registered_domain"] in phiusiil_domains
    )
    removal_steps.append(step_phi)

    curr, rem_dev, step_dev = _apply_step(
        curr,
        "domains_seen_in_dev",
        lambda r: (r["registered_domain"] in dev_all_domains) or (r["subtype"] == "phishing" and r["url"] in dev_phish_urls),
    )
    removal_steps.append(step_dev)

    curr, rem_earlier, step_earlier = _apply_step(
        curr,
        "earlier_openphish_snapshots",
        lambda r: (r["url"] in earlier_openphish_urls) or (r["registered_domain"] in earlier_openphish_domains),
    )
    removal_steps.append(step_earlier)

    non_page_rule_counts: Dict[str, int] = {k: 0 for k in NON_PAGE_RULE_KEYS}

    def _is_locked_legit_non_page(row: Dict[str, Any]) -> bool:
        if row["subtype"] == "phishing":
            return False
        matched = match_non_page_rules(row["url"])
        if matched:
            for rule_k in matched:
                non_page_rule_counts[rule_k] = non_page_rule_counts.get(rule_k, 0) + 1
            return True
        return False

    curr, rem_nonpage, step_nonpage = _apply_step(curr, "non_pages_locked_legit", _is_locked_legit_non_page)
    step_nonpage["per_rule_counts"] = non_page_rule_counts
    removal_steps.append(step_nonpage)

    curr, rem_excl, step_excl = _apply_step(
        curr,
        "exclude_domains_file",
        lambda r: bool(extra_exclude_domains) and (r["registered_domain"] in extra_exclude_domains),
    )
    step_excl["exclude_file_provided"] = exclude_domains_file is not None
    step_excl["exclude_domains_loaded"] = len(extra_exclude_domains)
    removal_steps.append(step_excl)

    # Aggregate summary counters (compat + full breakdown)
    removal_summary = {
        "duplicate_url": step_dup["removed"]["total"],
        "invalid_or_empty_domain": step_empty["removed"]["total"],
        "domains_seen_in_phreshphish": step_phresh["removed"]["total"],
        "domains_seen_in_phiusiil": step_phi["removed"]["total"],
        "domains_seen_in_dev": step_dev["removed"]["total"],
        "earlier_openphish_snapshots": step_earlier["removed"]["total"],
        "earlier_phishing_url": int(
            sum(
                1
                for r in (rem_dev + rem_earlier)
                if r["subtype"] == "phishing" and r["url"] in (dev_phish_urls | earlier_openphish_urls)
            )
        ),
        "non_pages_locked_legit": step_nonpage["removed"]["total"],
        "exclude_domains_file": step_excl["removed"]["total"],
        "total_removed": len(raw_rows) - len(curr),
    }

    df_locked = pd.DataFrame(
        curr,
        columns=["url", "label", "subtype", "source", "fetched_date", "registered_domain"],
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_locked.to_csv(out_csv, index=False)

    csv_sha256 = _sha256_file(out_csv)
    counts_by_subtype = {
        st: int((df_locked["subtype"] == st).sum()) if len(df_locked) > 0 else 0
        for st in SUBTYPES
    }
    counts_by_label = {
        "0_benign": int((df_locked["label"] == 0).sum()) if len(df_locked) > 0 else 0,
        "1_phishing": int((df_locked["label"] == 1).sum()) if len(df_locked) > 0 else 0,
    }

    manifest: Dict[str, Any] = {
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "csv_file": str(out_csv.name),
        "csv_sha256": csv_sha256,
        "total_rows": int(len(df_locked)),
        "counts_by_label": counts_by_label,
        "counts_by_subtype": counts_by_subtype,
        "input_counts": input_counts,
        "removal_steps": removal_steps,
        "non_page_rule_counts": non_page_rule_counts,
        "exclude_domains_summary": {
            "provided": exclude_domains_file is not None,
            "file": str(exclude_domains_file) if exclude_domains_file is not None else None,
            "domains_loaded": len(extra_exclude_domains),
            "rows_removed": step_excl["removed"]["total"],
            "removed_by_subtype": step_excl["removed"],
        },
        "removals_summary": removal_summary,
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 95)
    print("LOCKED TEST SET BUILD SUMMARY (COUNTS & REMOVAL REASONS ONLY — NO ROWS PRINTED)")
    print("=" * 95)
    print(f"Initial raw input counts: {_format_subtype_counts(input_counts)}")
    print("\nSequential Removal Steps (counts by subtype before -> removed -> after):")
    for step in removal_steps:
        print(f"  [{step['step']}]")
        print(f"    before : {_format_subtype_counts(step['before'])}")
        print(f"    removed: {_format_subtype_counts(step['removed'])}")
        print(f"    after  : {_format_subtype_counts(step['after'])}")
        if step["step"] == "non_pages_locked_legit":
            print(f"    non-page rule matches (a URL may match >1 rule): {non_page_rule_counts}")
        if step["step"] == "exclude_domains_file":
            status_tag = f"file domains loaded={len(extra_exclude_domains)}" if exclude_domains_file is not None else "no --exclude-domains file passed"
            print(f"    --exclude-domains ({status_tag}): removed={step['removed']['total']}")

    print(f"\nFinal kept rows: {len(df_locked):,} | SHA-256: {csv_sha256}")
    print(f"Final counts by subtype: {counts_by_subtype}")
    print(f"Final counts by label:   {counts_by_label}")
    print(f"\n[SAVED] {out_csv}")
    print(f"[SAVED] {manifest_json}")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build domain-disjoint locked_test_urls.csv and MANIFEST.json.")
    parser.add_argument("--phish-txt", type=Path, default=DEFAULT_PHISH_LOCKED_TXT)
    parser.add_argument("--top-csv", type=Path, default=DEFAULT_TOP_CSV)
    parser.add_argument("--deep-csv", type=Path, default=DEFAULT_DEEP_LOCKED_CSV)
    parser.add_argument("--query-csv", type=Path, default=DEFAULT_QUERY_LOCKED_CSV)
    parser.add_argument(
        "--exclude-domains",
        type=Path,
        default=None,
        help="Optional path to text file containing registered domains to exclude (one per line).",
    )
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_JSON)
    args = parser.parse_args(argv)

    try:
        build_locked_test(
            phish_locked_txt=args.phish_txt,
            top_csv=args.top_csv,
            deep_locked_csv=args.deep_csv,
            query_locked_csv=args.query_csv,
            exclude_domains_file=args.exclude_domains,
            out_csv=args.out_csv,
            manifest_json=args.manifest,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
