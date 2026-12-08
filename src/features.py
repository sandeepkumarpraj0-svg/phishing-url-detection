"""
URL Lexical Feature Extractor (Setup A: Zero-Network)

Extracts URL-only lexical features strictly aligned with the PRD feature groups:
1. Length: url_length, domain_length, path_length
2. Counts: count_dots, count_hyphens, count_digits, count_special_chars (@, ?, =, &, %), count_subdomains
3. Flags: has_https, has_ip_address, is_shortened, has_suspicious_keyword
4. Ratios: digit_ratio, letter_ratio, special_char_ratio
5. Domain / TLD: tld_length, is_common_tld

Zero-network operation (no HTTP, no DNS, no external socket calls).
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Dict, List, Union
import pandas as pd

# Regular expressions for IPv4 and IPv6 detection
IPV4_PATTERN = re.compile(
    r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$"
)
IPV6_PATTERN = re.compile(r"^\[?[0-9a-fA-F:]+\]?$")

# Common URL shortening services
SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "bit.do", "cutt.ly", "shorturl.at", "tiny.cc",
    "rb.gy", "rebrand.ly", "clck.ru", "shorte.st"
}

# Suspicious words explicitly specified in PRD (login, verify, secure, update, etc.)
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "update", "signin", "account",
    "banking", "password", "confirm", "credential"
]

# Common trusted TLDs
COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "mil", "io", "co", "app", "dev",
    "uk", "de", "ca", "au", "fr", "jp", "in", "cn", "nl", "br"
}


def normalize_url(raw_url: str) -> str:
    """Standardize URL string format with valid scheme prefix without network calls."""
    if not isinstance(raw_url, str):
        return ""
    url = raw_url.strip()
    if not url:
        return ""
    if not (url.startswith("http://") or url.startswith("https://") or url.startswith("ftp://")):
        url = "http://" + url
    return url


def extract_url_lexical_features(url_string: str) -> Dict[str, Union[int, float]]:
    """
    Extracts lexical features strictly belonging to the 5 PRD feature groups:
    - Length: url_length, domain_length, path_length
    - Counts: count_dots, count_hyphens, count_digits, count_special_chars, count_subdomains
    - Flags: has_https, has_ip_address, is_shortened, has_suspicious_keyword
    - Ratios: digit_ratio, letter_ratio, special_char_ratio
    - Domain/TLD: tld_length, is_common_tld
    """
    if not isinstance(url_string, str) or not url_string.strip():
        return {
            "url_length": 0, "domain_length": 0, "path_length": 0,
            "count_dots": 0, "count_hyphens": 0, "count_digits": 0,
            "count_special_chars": 0, "count_subdomains": 0,
            "has_https": 0, "has_ip_address": 0, "is_shortened": 0,
            "has_suspicious_keyword": 0,
            "digit_ratio": 0.0, "letter_ratio": 0.0, "special_char_ratio": 0.0,
            "tld_length": 0, "is_common_tld": 0
        }

    raw = url_string.strip()
    norm_url = normalize_url(raw)
    parsed = urllib.parse.urlparse(norm_url)
    
    netloc = parsed.netloc.lower()
    if ":" in netloc and not netloc.endswith("]"):
        domain = netloc.split(":")[0]
    else:
        domain = netloc
        
    path = parsed.path
    url_lower = raw.lower()
    url_len = len(raw)
    
    # Group 1: Length
    url_length = url_len
    domain_length = len(domain)
    path_length = len(path)
    
    # Group 2: Counts
    count_dots = raw.count(".")
    count_hyphens = raw.count("-")
    count_digits = sum(c.isdigit() for c in raw)
    count_letters = sum(c.isalpha() for c in raw)
    # PRD explicitly lists special characters: (@, ?, =, &, %)
    prd_special_chars = set("@?=&%")
    count_special_chars = sum(raw.count(c) for c in prd_special_chars)
    
    domain_parts = domain.split(".")
    count_subdomains = max(0, len(domain_parts) - 2) if len(domain_parts) >= 2 else 0
    
    # Group 3: Flags
    has_https = 1 if raw.lower().startswith("https://") else 0
    has_ip = 1 if (IPV4_PATTERN.match(domain) or IPV6_PATTERN.match(domain)) else 0
    is_shortened = 1 if (domain in SHORTENER_DOMAINS or any(domain.endswith("." + s) for s in SHORTENER_DOMAINS)) else 0
    has_suspicious_keyword = 1 if any(kw in url_lower for kw in SUSPICIOUS_KEYWORDS) else 0
    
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
        # 1. Length
        "url_length": url_length,
        "domain_length": domain_length,
        "path_length": path_length,
        # 2. Counts
        "count_dots": count_dots,
        "count_hyphens": count_hyphens,
        "count_digits": count_digits,
        "count_special_chars": count_special_chars,
        "count_subdomains": count_subdomains,
        # 3. Flags
        "has_https": has_https,
        "has_ip_address": has_ip,
        "is_shortened": is_shortened,
        "has_suspicious_keyword": has_suspicious_keyword,
        # 4. Ratios
        "digit_ratio": digit_ratio,
        "letter_ratio": letter_ratio,
        "special_char_ratio": special_char_ratio,
        # 5. Domain / TLD
        "tld_length": tld_length,
        "is_common_tld": is_common_tld
    }


def extract_features_df(urls: List[str]) -> pd.DataFrame:
    """Vectorized batch extraction transforming a list of URL strings into a DataFrame."""
    records = [extract_url_lexical_features(u) for u in urls]
    return pd.DataFrame(records)


FEATURE_NAMES: List[str] = list(extract_url_lexical_features("http://example.com").keys())
