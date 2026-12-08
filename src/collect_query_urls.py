"""
Collect Real Legitimate URLs with Query Strings (Homepage Hrefs Only)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

For each domain in the specified Tranco rank range (from data/fresh_feeds/top-1m.csv):
  1. Respects robots.txt (urllib.robotparser) with a standard User-Agent
  2. Fetches ONLY the homepage (https://domain/, falling back to https://www.domain/ if needed)
  3. Waits 1 second between requests; timeout 10 seconds
  4. Extracts absolute http(s) hrefs whose registered domain equals the domain's
     registered domain and that contain a '?' query string
  5. Keeps up to 5 unique query URLs per domain (never fabricates or stores HTML)
  6. Stores only: url, source_domain, rank, fetched_date
"""

from __future__ import annotations

import argparse
import gzip
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import tldextract

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.fetch_phreshphish import safe_parse_parts

NON_PAGE_EXTENSIONS = (".xml", ".txt", ".json", ".gz", ".pdf")


def match_non_page_rules(url: str) -> List[str]:
    """
    Return list of non-page rule names triggered by `url`:
      - path_endswith_.xml / .txt / .json / .gz / .pdf
      - contains_sitemap (case-insensitive)
    """
    u = "" if url is None else str(url).strip()
    _, _, path, _, _ = safe_parse_parts(u)
    path_low = path.lower()
    matched: List[str] = []
    for ext in NON_PAGE_EXTENSIONS:
        if path_low.endswith(ext):
            matched.append(f"path_endswith_{ext}")
    if "sitemap" in u.lower():
        matched.append("contains_sitemap")
    return matched

FRESH_DIR = BASE_DIR / "data" / "fresh_feeds"
DEFAULT_TOP_CSV = FRESH_DIR / "top-1m.csv"
DEFAULT_OUT_CSV = FRESH_DIR / "legit_query_urls_dev.csv"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 10
REQUEST_DELAY = 1.0

SSL_CONTEXT = ssl.create_default_context()
SSL_CONTEXT.check_hostname = False
SSL_CONTEXT.verify_mode = ssl.CERT_NONE


class _HrefExtractor(HTMLParser):
    """Lightweight HTML href extractor (never stores page HTML)."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() != "a":
            return
        for k, v in attrs:
            if k.lower() == "href" and v:
                self.hrefs.append(v.strip())


def get_tld_extractor() -> tldextract.TLDExtract:
    return tldextract.TLDExtract(
        cache_dir=str(BASE_DIR / ".cache_tldextract"),
        suffix_list_urls=None,
        include_psl_private_domains=True,
    )


def get_registered_domain(url_or_domain: str, extractor: tldextract.TLDExtract) -> str:
    try:
        ext = extractor(url_or_domain)
        dom = ext.top_domain_under_public_suffix if hasattr(ext, "top_domain_under_public_suffix") else ext.registered_domain
        if not dom:
            dom = ext.domain
        return dom.lower() if dom else ""
    except Exception:
        return ""


def http_get_with_status(url: str) -> Tuple[Optional[int], Optional[bytes]]:
    """Polite HTTP GET with 1s delay, 10s timeout, and normal browser User-Agent."""
    time.sleep(REQUEST_DELAY)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "close",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT, context=SSL_CONTEXT) as resp:
            status = getattr(resp, "status", 200)
            content = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip" or content.startswith(b"\x1f\x8b"):
                try:
                    content = gzip.decompress(content)
                except Exception:
                    pass
            return status, content
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception:
        return None, None


def is_allowed_by_robots(base_host: str, target_url: str) -> bool:
    """Fetch https://<base_host>/robots.txt and verify via urllib.robotparser."""
    robots_url = f"https://{base_host}/robots.txt"
    status, data = http_get_with_status(robots_url)
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)

    if status is None:
        return False
    if status in (401, 403):
        return False
    if status >= 400 or data is None:
        # 404 / no robots.txt -> allowed per RFC 9309
        return True

    text = data.decode("utf-8", errors="ignore")
    rp.parse(text.splitlines())
    return rp.can_fetch(USER_AGENT, target_url)


def extract_query_hrefs_from_html(
    html_text: str,
    domain: str,
    extractor: tldextract.TLDExtract,
    max_per_domain: int = 5,
) -> List[str]:
    """
    Extract absolute http(s) hrefs whose registered domain equals the domain's
    registered domain and that contain a '?' query string, up to max_per_domain unique URLs.
    """
    target_reg = get_registered_domain(domain, extractor)
    if not target_reg:
        return []

    parser = _HrefExtractor()
    try:
        parser.feed(html_text)
    except Exception:
        pass

    seen: Set[str] = set()
    kept: List[str] = []
    for href in parser.hrefs:
        low = href.lower()
        if not (low.startswith("http://") or low.startswith("https://")):
            continue
        if "?" not in href:
            continue
        try:
            parsed = urllib.parse.urlparse(href)
        except ValueError:
            continue
        if not parsed.netloc or not parsed.query:
            continue
        if match_non_page_rules(href):
            continue
        if get_registered_domain(href, extractor) != target_reg:
            continue
        if href not in seen:
            seen.add(href)
            kept.append(href)
            if len(kept) >= max_per_domain:
                break
    return kept


def collect_query_urls_for_domain(
    domain: str,
    extractor: tldextract.TLDExtract,
    max_per_domain: int = 5,
) -> List[str]:
    """Fetch homepage (https://domain/, then https://www.domain/ if needed) respecting robots.txt."""
    hosts_to_try = [domain] if domain.lower().startswith("www.") else [domain, f"www.{domain}"]

    for host in hosts_to_try:
        homepage_url = f"https://{host}/"
        if not is_allowed_by_robots(host, homepage_url):
            continue
        status, data = http_get_with_status(homepage_url)
        if status is not None and 200 <= status < 400 and data:
            html_text = data.decode("utf-8", errors="ignore")
            urls = extract_query_hrefs_from_html(html_text, domain, extractor, max_per_domain=max_per_domain)
            if urls:
                return urls
            # Homepage fetched cleanly even if no query links present; no need to retry www. unless empty
            return []
    return []


def load_domains_in_rank_range(top_csv: Path, rank_from: int, rank_to: int) -> List[Tuple[int, str]]:
    """Read (rank, domain) rows from top-1m.csv within inclusive [rank_from, rank_to]."""
    df_top = pd.read_csv(top_csv, header=None)
    if df_top.shape[1] == 1:
        df_top["rank"] = range(1, len(df_top) + 1)
        df_top["domain"] = df_top.iloc[:, 0].astype(str).str.strip()
    else:
        df_top = df_top.iloc[:, :2].copy()
        df_top.columns = ["rank", "domain"]
        df_top["rank"] = pd.to_numeric(df_top["rank"], errors="coerce")
        df_top["domain"] = df_top["domain"].astype(str).str.strip()

    sub = df_top[(df_top["rank"] >= rank_from) & (df_top["rank"] <= rank_to)]
    rows: List[Tuple[int, str]] = []
    for r, d in zip(sub["rank"].tolist(), sub["domain"].tolist()):
        if pd.notna(r) and d and "." in d:
            rows.append((int(r), d))
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect real query-string hrefs from homepages of ranked Tranco domains."
    )
    parser.add_argument("--rank-from", type=int, default=1001, help="Inclusive start rank in top-1m.csv")
    parser.add_argument("--rank-to", type=int, default=1500, help="Inclusive end rank in top-1m.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_CSV, help="Output CSV path")
    parser.add_argument("--top-csv", type=Path, default=DEFAULT_TOP_CSV, help="Path to top-1m.csv")
    args = parser.parse_args(argv)

    if not args.top_csv.exists():
        print(
            f"[ERROR] Missing required input file: {args.top_csv}\n"
            f"        Provide an existing Tranco CSV with `--top-csv <path>`, or run `python src/build_fresh_set.py`.",
            file=sys.stderr,
        )
        return 1

    ranked_domains = load_domains_in_rank_range(args.top_csv, args.rank_from, args.rank_to)
    print(f"Loaded {len(ranked_domains)} domains for ranks {args.rank_from}..{args.rank_to} from {args.top_csv}")

    extractor = get_tld_extractor()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    records: List[Dict[str, object]] = []
    succeeded = 0
    tried = 0

    for rank, domain in ranked_domains:
        tried += 1
        try:
            urls = collect_query_urls_for_domain(domain, extractor, max_per_domain=5)
            if urls:
                succeeded += 1
                for u in urls:
                    records.append(
                        {
                            "url": u,
                            "source_domain": domain,
                            "rank": rank,
                            "fetched_date": today_str,
                        }
                    )
                print(f"[{tried:3d}/{len(ranked_domains)}] [OK]   rank={rank} {domain:28s} -> {len(urls)} query URLs")
            else:
                print(f"[{tried:3d}/{len(ranked_domains)}] [SKIP] rank={rank} {domain:28s} -> 0 query URLs")
        except Exception as exc:
            print(f"[{tried:3d}/{len(ranked_domains)}] [ERR]  rank={rank} {domain:28s} -> {exc}")

    df_out = pd.DataFrame(records, columns=["url", "source_domain", "rank", "fetched_date"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)

    print("\n" + "=" * 80)
    print("QUERY URL COLLECTION SUMMARY")
    print("=" * 80)
    print(f"Domains tried:     {tried}")
    print(f"Domains succeeded: {succeeded}")
    print(f"Total URLs saved:  {len(df_out)}")
    print(f"Output CSV:        {args.out}")

    is_locked_target = "locked" in str(args.out).lower().replace("\\", "/")
    if len(df_out) > 0 and not is_locked_target:
        n_samp = min(20, len(df_out))
        print(f"\n--- {n_samp} Random Sampled Rows ---")
        pd.set_option("display.max_colwidth", None)
        pd.set_option("display.width", 1000)
        print(df_out.sample(n=n_samp, random_state=42).reset_index(drop=True).to_string(index=True))
    elif is_locked_target:
        print("\n(Individual locked rows omitted from stdout by policy.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
