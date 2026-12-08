"""
Collect Real Legitimate URLs with Deep Paths (Real Traffic Collection)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Reads top 200 domains from data/fresh_feeds/top-1m.csv.
For each domain:
  1. Fetches robots.txt using a standard browser User-Agent
  2. Finds 'Sitemap:' directive links
  3. Downloads the first sitemap (handling gzip decompression and 1 level of sitemap index)
  4. Extracts <loc> URLs and filters for path depth >= 1
  5. Samples up to 5 real URLs per domain (never templates or synthesizes URLs)
  6. Enforces polite crawling (1s sleep between requests, skips failures/blocks)
  7. Saves results to data/fresh_feeds/legit_deep_paths.csv (columns: url, source_domain, fetched_date)
  8. Prints summary of successful domains and 15 random sampled rows
"""

from __future__ import annotations

import argparse
import gzip
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Set
import pandas as pd

# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent
FRESH_DIR = BASE_DIR / "data" / "fresh_feeds"
INPUT_CSV = FRESH_DIR / "top-1m.csv"
OUTPUT_CSV = FRESH_DIR / "legit_deep_paths.csv"

# Request Configuration
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 10  # seconds
REQUEST_DELAY = 1.0   # seconds between network requests

# Relaxed SSL context to avoid spurious local certificate authority failures on benign sites
SSL_CONTEXT = ssl.create_default_context()
SSL_CONTEXT.check_hostname = False
SSL_CONTEXT.verify_mode = ssl.CERT_NONE


def http_get(url: str) -> Optional[bytes]:
    """
    Fetches raw bytes via HTTP/HTTPS with custom User-Agent, timeout, and polite delay.
    Skips cleanly on any network, timeout, or HTTP error.
    """
    time.sleep(REQUEST_DELAY)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "close"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT, context=SSL_CONTEXT) as resp:
            content = resp.read()
            # Handle HTTP-level gzip compression
            if resp.headers.get("Content-Encoding") == "gzip" or content.startswith(b"\x1f\x8b"):
                try:
                    content = gzip.decompress(content)
                except Exception:
                    pass
            return content
    except Exception:
        return None


def fetch_robots_txt(domain: str) -> Optional[str]:
    """Attempts to fetch robots.txt over HTTPS, falling back to HTTP."""
    for scheme in ("https", "http"):
        url = f"{scheme}://{domain}/robots.txt"
        data = http_get(url)
        if data:
            try:
                return data.decode("utf-8", errors="ignore")
            except Exception:
                return data.decode("latin-1", errors="ignore")
    return None


def find_sitemap_urls(robots_text: str) -> List[str]:
    """Extracts all Sitemap directive URLs declared in robots.txt."""
    pattern = re.compile(r"^\s*Sitemap:\s*(https?://\S+)", re.IGNORECASE | re.MULTILINE)
    matches = pattern.findall(robots_text)
    # Strip any trailing semicolons or punctuation
    cleaned = [m.strip(" ;,\"'") for m in matches if m.strip()]
    return cleaned


def decompress_if_gzip(data: bytes, url: str) -> str:
    """Decompresses byte content if URL ends in .gz or magic bytes match."""
    if url.endswith(".gz") or data.startswith(b"\x1f\x8b"):
        try:
            decompressed = gzip.decompress(data)
            return decompressed.decode("utf-8", errors="ignore")
        except Exception:
            pass
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return data.decode("latin-1", errors="ignore")


def extract_loc_tags(xml_text: str) -> List[str]:
    """Extracts all URLs enclosed in <loc>...</loc> XML tags."""
    pattern = re.compile(r"<loc>\s*(https?://[^<]+?)\s*</loc>", re.IGNORECASE)
    return [m.strip() for m in pattern.findall(xml_text) if m.strip()]


def is_sitemap_index(xml_text: str) -> bool:
    """Checks whether the XML represents a sitemapindex rather than a direct urlset."""
    return ("<sitemapindex" in xml_text.lower()) or ("<sitemap>" in xml_text.lower())


def has_deep_path(url: str, min_depth: int = 1) -> bool:
    """Verifies that the URL has path depth >= min_depth (not a bare domain)."""
    try:
        parsed = urllib.parse.urlparse(url)
        segments = [p for p in parsed.path.split("/") if p]
        return len(segments) >= min_depth
    except Exception:
        return False


def collect_domain_urls(domain: str) -> List[str]:
    """
    Crawls sitemaps for a single domain to harvest up to 5 real URLs with deep paths.
    Never creates, templates, or guesses URLs.
    """
    robots = fetch_robots_txt(domain)
    if not robots:
        return []
    
    sitemap_links = find_sitemap_urls(robots)
    if not sitemap_links:
        return []
    
    first_sitemap_url = sitemap_links[0]
    raw_sitemap = http_get(first_sitemap_url)
    if not raw_sitemap:
        return []
    
    xml_text = decompress_if_gzip(raw_sitemap, first_sitemap_url)
    locs = extract_loc_tags(xml_text)
    if not locs:
        return []
    
    # Handle one level of Sitemap Index
    if is_sitemap_index(xml_text):
        child_sitemap_url = locs[0]
        raw_child = http_get(child_sitemap_url)
        if not raw_child:
            return []
        child_xml = decompress_if_gzip(raw_child, child_sitemap_url)
        locs = extract_loc_tags(child_xml)
        if not locs:
            return []
            
    # Filter for URLs with path depth >= 1
    valid_deep_urls = [u for u in locs if has_deep_path(u, min_depth=1)]
    if not valid_deep_urls:
        return []
    
    # Deduplicate while preserving order, then sample up to 5
    seen = set()
    unique_urls = []
    for u in valid_deep_urls:
        if u not in seen:
            seen.add(u)
            unique_urls.append(u)
            if len(unique_urls) == 5:
                break
                
    return unique_urls


def load_domains_by_rank_range(top_csv: Path, rank_from: int = 1, rank_to: int = 200) -> List[str]:
    """Read domains from top-1m.csv for inclusive [rank_from, rank_to]."""
    df_top = pd.read_csv(top_csv, header=None)
    if df_top.shape[1] == 1:
        sliced = df_top.iloc[max(0, rank_from - 1) : rank_to, 0]
        domains = sliced.dropna().astype(str).str.strip().tolist()
    else:
        df_sub = df_top.iloc[:, :2].copy()
        df_sub.columns = ["rank", "domain"]
        df_sub["rank"] = pd.to_numeric(df_sub["rank"], errors="coerce")
        df_sub = df_sub[(df_sub["rank"] >= rank_from) & (df_sub["rank"] <= rank_to)]
        domains = df_sub["domain"].dropna().astype(str).str.strip().tolist()
    return [d for d in domains if d and "." in d]


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Collect real deep-path URLs from robots.txt/sitemaps for Tranco rank ranges."
    )
    parser.add_argument("--rank-from", type=int, default=1, help="Inclusive start rank (default: 1)")
    parser.add_argument("--rank-to", type=int, default=200, help="Inclusive end rank (default: 200)")
    parser.add_argument("--out", type=Path, default=OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--top-csv", type=Path, default=INPUT_CSV, help="Input top-1m.csv path")
    args = parser.parse_args(argv)

    print("=" * 70)
    print("REAL LEGITIMATE URL CRAWLER (SITEMAP-BASED DEEP PATH HARVESTER)")
    print("=" * 70)

    if not args.top_csv.exists():
        print(f"[ERROR] Input CSV not found at: {args.top_csv}")
        sys.exit(1)

    print(f"Reading domains (ranks {args.rank_from}..{args.rank_to}) from: {args.top_csv}...")
    try:
        target_domains = load_domains_by_rank_range(args.top_csv, args.rank_from, args.rank_to)
    except Exception as e:
        print(f"[ERROR] Failed to read top-1m.csv: {e}")
        sys.exit(1)

    print(f"Loaded {len(target_domains)} domains for processing.\n")

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    records = []
    successful_domains: Set[str] = set()

    start_time = time.perf_counter()
    total_doms = len(target_domains)

    for idx, domain in enumerate(target_domains, 1):
        try:
            urls = collect_domain_urls(domain)
            if urls:
                successful_domains.add(domain)
                for u in urls:
                    records.append({
                        "url": u,
                        "source_domain": domain,
                        "fetched_date": today_str
                    })
                print(f"[{idx:3d}/{total_doms}] [OK]   {domain:30s} -> Extracted {len(urls)} real deep-path URLs")
            else:
                print(f"[{idx:3d}/{total_doms}] [SKIP] {domain:30s} -> No robots/sitemap deep paths found")
        except Exception as e:
            print(f"[{idx:3d}/{total_doms}] [ERR]  {domain:30s} -> Skipped ({e})")

    elapsed = time.perf_counter() - start_time
    print("\n" + "=" * 70)
    print(f"CRAWL SUMMARY:")
    print(f"  - Total Domains Attempted: {total_doms}")
    pct = (len(successful_domains) / total_doms * 100) if total_doms else 0.0
    print(f"  - Domains Succeeded:       {len(successful_domains)} / {total_doms} ({pct:.1f}%)")
    print(f"  - Total Real URLs Harvested: {len(records):,}")
    print(f"  - Total Elapsed Time:      {elapsed:.1f}s ({elapsed/60:.2f} mins)")
    print("=" * 70)

    if not records:
        print("[WARN] No URLs were collected. Output CSV was not created.")
        return

    # Save exclusively real fetched URLs
    df_out = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)
    print(f"\n[SAVED] Output written to: {args.out}")
    print(f"Columns: {list(df_out.columns)}\n")

    # Print 15 random rows
    n_sample = min(15, len(df_out))
    sample_rows = df_out.sample(n=n_sample, random_state=42).reset_index(drop=True)

    print(f"--- 15 Random Sampled Rows from {args.out.name} ---")
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 1000)
    print(sample_rows.to_string(index=True))
    print("=" * 70)


if __name__ == "__main__":
    main()
