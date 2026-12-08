"""
URL Lexical Feature Extractor v2 (Canonicalized Zero-Network Setup)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Computes the exact same 17 lexical features as src/features.py on a canonical URL:
  - Lowercase scheme and host
  - Strip a leading "www." from host
  - Strip a trailing "/" when the path is only "/"
  - Keep deeper paths and query strings unchanged
  - Read `has_https` from the RAW scheme before normalization
  - Parse via safe_parse (with regex fallback on ValueError)

Note: src/features.py remains untouched for Phase 1-6 & v2a compatibility.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any, Dict, List, Tuple, Union

import pandas as pd

from src.features import COMMON_TLDS, IPV4_PATTERN, IPV6_PATTERN, SHORTENER_DOMAINS, SUSPICIOUS_KEYWORDS
from src.fetch_phreshphish import safe_parse_parts


def canonicalize_url_v2(url_string: str) -> Tuple[str, int, str, str, bool]:
    """
    Canonicalize raw URL string into (canonical_url, has_https, domain, path, used_fallback).

    Rules:
      - has_https is read from the RAW scheme (1 if raw scheme == 'https' else 0).
      - Uses safe_parse_parts (catches ValueError and falls back to regex split).
      - Lowercases scheme and host.
      - Strips a leading "www." from host.
      - Strips a trailing "/" when path is only "/".
      - Keeps deeper paths and query strings unchanged.
    Raises ValueError if the input is empty or has no valid host after parsing.
    """
    if not isinstance(url_string, str) or not url_string.strip():
        raise ValueError("Empty or non-string URL")

    raw = url_string.strip()
    raw_scheme, raw_host, raw_path, raw_query, used_fallback = safe_parse_parts(raw)
    has_https = 1 if raw_scheme == "https" else 0

    if not raw_scheme:
        if raw.lower().startswith("ftp://"):
            scheme = "ftp"
            host = raw_host
            path = raw_path
            query = raw_query
            frag = ""
        else:
            # Match features.py normalization for schemeless URLs without altering has_https
            scheme, host, path, query, fb2 = safe_parse_parts("http://" + raw)
            used_fallback = used_fallback or fb2
            frag = ""
    else:
        scheme = raw_scheme
        host = raw_host
        path = raw_path
        query = raw_query
        if used_fallback:
            frag = ""
        else:
            try:
                frag = urllib.parse.urlparse(raw).fragment
            except ValueError:
                frag = ""

    host = host.lower()
    if not host:
        raise ValueError(f"Missing host in URL: {raw!r}")

    # Strip leading "www." from host (preserving userinfo@ if present)
    if "@" in host:
        userinfo, host_part = host.rsplit("@", 1)
        if host_part.startswith("www."):
            host_part = host_part[4:]
        host = f"{userinfo}@{host_part}"
        host_no_user = host_part
    else:
        if host.startswith("www."):
            host = host[4:]
        host_no_user = host

    if ":" in host_no_user and not host_no_user.endswith("]"):
        domain = host_no_user.split(":")[0]
    else:
        domain = host_no_user

    if not domain:
        raise ValueError(f"Empty domain after canonicalization: {raw!r}")

    # Strip trailing "/" only when the path is literally "/"
    if path == "/":
        path = ""

    canon = f"{scheme}://{host}{path}"
    if query != "":
        canon += f"?{query}"
    if frag != "":
        canon += f"#{frag}"

    return canon, has_https, domain, path, used_fallback


def extract_url_lexical_features_v2(url_string: str) -> Dict[str, Union[int, float]]:
    """
    Extract the 17 Setup A lexical features on the v2 canonical URL.
    Raises ValueError if the URL cannot be parsed into a valid host/domain.
    """
    canon, has_https, domain, path, _ = canonicalize_url_v2(url_string)
    url_len = len(canon)
    canon_lower = canon.lower()

    # Group 1: Length
    url_length = url_len
    domain_length = len(domain)
    path_length = len(path)

    # Group 2: Counts
    count_dots = canon.count(".")
    count_hyphens = canon.count("-")
    count_digits = sum(c.isdigit() for c in canon)
    count_letters = sum(c.isalpha() for c in canon)
    prd_special_chars = set("@?=&%")
    count_special_chars = sum(canon.count(c) for c in prd_special_chars)

    domain_parts = domain.split(".")
    count_subdomains = max(0, len(domain_parts) - 2) if len(domain_parts) >= 2 else 0

    # Group 3: Flags (has_https already read from raw scheme)
    has_ip = 1 if (IPV4_PATTERN.match(domain) or IPV6_PATTERN.match(domain)) else 0
    is_shortened = 1 if (domain in SHORTENER_DOMAINS or any(domain.endswith("." + s) for s in SHORTENER_DOMAINS)) else 0
    has_suspicious_keyword = 1 if any(kw in canon_lower for kw in SUSPICIOUS_KEYWORDS) else 0

    # Group 4: Ratios
    safe_len = max(url_len, 1)
    digit_ratio = round(count_digits / safe_len, 4)
    letter_ratio = round(count_letters / safe_len, 4)
    special_char_ratio = round(count_special_chars / safe_len, 4)

    # Group 5: Domain / TLD
    tld = domain_parts[-1] if domain_parts and not has_ip else ""
    tld_length = len(tld)
    is_common_tld = 1 if (tld in COMMON_TLDS) else 0

    return {
        "url_length": url_length,
        "domain_length": domain_length,
        "path_length": path_length,
        "count_dots": count_dots,
        "count_hyphens": count_hyphens,
        "count_digits": count_digits,
        "count_special_chars": count_special_chars,
        "count_subdomains": count_subdomains,
        "has_https": has_https,
        "has_ip_address": has_ip,
        "is_shortened": is_shortened,
        "has_suspicious_keyword": has_suspicious_keyword,
        "digit_ratio": digit_ratio,
        "letter_ratio": letter_ratio,
        "special_char_ratio": special_char_ratio,
        "tld_length": tld_length,
        "is_common_tld": is_common_tld,
    }


def extract_features_v2_safe(
    df: pd.DataFrame,
    url_col: str = "url",
    label_col: str = "label",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Run extract_url_lexical_features_v2 over every row in df inside try/except.
    Drops URLs that still fail and returns (df_valid, X_valid, drop_stats).
    """
    urls = df[url_col].fillna("").astype(str).tolist()
    labels = df[label_col].fillna("").astype(str).tolist()

    kept_indices: List[int] = []
    records: List[Dict[str, Any]] = []
    dropped_by_label: Dict[str, int] = {lbl: 0 for lbl in sorted(set(labels))}
    dropped_total = 0
    examples: List[Dict[str, str]] = []

    for idx, (u, lbl) in enumerate(zip(urls, labels)):
        try:
            feats = extract_url_lexical_features_v2(u)
            kept_indices.append(idx)
            records.append(feats)
        except Exception as exc:
            dropped_total += 1
            dropped_by_label[lbl] = dropped_by_label.get(lbl, 0) + 1
            if len(examples) < 5:
                examples.append(
                    {
                        "url": u,
                        "label": lbl,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    df_valid = df.iloc[kept_indices].reset_index(drop=True)
    X_valid = pd.DataFrame(records, columns=FEATURE_NAMES_V2)
    return df_valid, X_valid, {
        "dropped_total": int(dropped_total),
        "dropped_by_label": dropped_by_label,
        "examples": examples,
    }


FEATURE_NAMES_V2: List[str] = list(extract_url_lexical_features_v2("http://example.com").keys())
