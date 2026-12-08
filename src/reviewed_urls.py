"""
Exact-URL Reviewer Verdict Registry (TTL-bounded Exact Lookup)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Provides:
  - review_key(url): normalizes scheme & host (lowercase), strips leading "www.",
    drops fragment, strips trailing "/" from path, and KEEPS query string verbatim.
  - REVIEW_TTL_DAYS = 90 (arbitrary expiry window documented in README.md).
  - get_reviewed_entry(url, db_path, now): full lookup status ("valid", "conflict",
    "expired", or "none") with metadata (queue id, reviewer_name, evidence, review_date,
    applies_until).
  - get_reviewed_verdict(url, db_path, now): returns the integer label (0 or 1) of the
    latest valid approved non-demo_seed non-archived row matching review_key(url),
    "conflict" if valid approved rows for that key disagree, or None otherwise.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.db import get_db_cursor, init_db
from src.fetch_phreshphish import safe_parse_parts

REVIEW_TTL_DAYS = 90


def review_key(url: str) -> str:
    """
    Canonical lookup key for exact-URL reviewer registry:
      - Lowercases scheme and host
      - Strips leading "www." from host
      - Drops URL fragment (#...)
      - Strips trailing "/" from path
      - Keeps query string (?...) verbatim
    """
    if not isinstance(url, str) or not url.strip():
        return ""
    raw = url.strip()
    scheme, host, path, query, _ = safe_parse_parts(raw)
    scheme = scheme.lower()
    host = host.lower()
    if "@" in host:
        userinfo, host_part = host.rsplit("@", 1)
        if host_part.startswith("www."):
            host_part = host_part[4:]
        host = f"{userinfo}@{host_part}"
    elif host.startswith("www."):
        host = host[4:]

    path = path.rstrip("/")
    base = f"{scheme}://{host}{path}" if scheme else f"{host}{path}"
    return f"{base}?{query}" if query else base


def _parse_utc_timestamp(ts: Optional[str]) -> Optional[datetime.datetime]:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def get_reviewed_entry(
    url: str,
    db_path: Optional[Path] = None,
    now: Optional[datetime.datetime] = None,
    ttl_days: int = REVIEW_TTL_DAYS,
) -> Dict[str, Any]:
    """
    Look up human-reviewed verdict metadata for `url` by `review_key(url)`.
    Only considers rows with:
      - status == 'approved' (archived/pending/rejected ignored)
      - source != 'demo_seed'
      - reviewer_label IS NOT NULL
    Rows older than `ttl_days` are treated as expired (ignored by active verdict
    lookup while staying in SQLite).
    """
    key = review_key(url)
    if not key:
        return {"status": "none", "label": None, "verdict": None, "key": key, "is_expired": False}

    init_db(db_path)
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            SELECT id, url, status, reviewer_label, source, evidence_type, evidence, reviewer_name,
                   created_at, reviewed_at
            FROM review_queue
            WHERE status = 'approved'
              AND source != 'demo_seed'
              AND reviewer_label IS NOT NULL
            ORDER BY id ASC
            """
        )
        rows = [dict(r) for r in cursor.fetchall()]

    ref_now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=datetime.timezone.utc)
    cutoff = ref_now - datetime.timedelta(days=ttl_days)

    valid_matches: List[Tuple[datetime.datetime, Dict[str, Any]]] = []
    expired_matches: List[Tuple[datetime.datetime, Dict[str, Any]]] = []

    for r in rows:
        if review_key(r["url"]) != key:
            continue
        dt = _parse_utc_timestamp(r.get("reviewed_at")) or _parse_utc_timestamp(r.get("created_at"))
        if dt is None:
            continue
        if dt < cutoff:
            expired_matches.append((dt, r))
        else:
            valid_matches.append((dt, r))

    if not valid_matches:
        if expired_matches:
            expired_matches.sort(key=lambda item: (item[0], int(item[1]["id"])))
            last_exp_dt, last_exp_row = expired_matches[-1]
            return {
                "status": "expired",
                "label": None,
                "verdict": None,
                "key": key,
                "is_expired": True,
                "expired_notice": "Earlier review expired",
                "entry": last_exp_row,
                "review_date": last_exp_dt.strftime("%Y-%m-%d"),
            }
        return {"status": "none", "label": None, "verdict": None, "key": key, "is_expired": False}

    valid_matches.sort(key=lambda item: (item[0], int(item[1]["id"])))
    labels = {int(r["reviewer_label"]) for _, r in valid_matches}
    latest_dt, latest_row = valid_matches[-1]

    if len(labels) > 1:
        return {
            "status": "conflict",
            "label": "conflict",
            "verdict": "conflict",
            "key": key,
            "is_expired": False,
            "entry": latest_row,
            "entries_count": len(valid_matches),
        }

    chosen_label = int(latest_row["reviewer_label"])
    applies_until_dt = latest_dt + datetime.timedelta(days=ttl_days)
    return {
        "status": "valid",
        "label": chosen_label,
        "verdict": chosen_label,
        "key": key,
        "is_expired": False,
        "entry": latest_row,
        "queue_id": int(latest_row["id"]),
        "reviewer_name": latest_row.get("reviewer_name") or "Anonymous reviewer",
        "evidence_type": latest_row.get("evidence_type") or "",
        "evidence": latest_row.get("evidence") or "",
        "review_date": latest_dt.strftime("%Y-%m-%d"),
        "applies_until": applies_until_dt.strftime("%Y-%m-%d"),
    }


def get_reviewed_verdict(
    url: str,
    db_path: Optional[Path] = None,
    now: Optional[datetime.datetime] = None,
    ttl_days: int = REVIEW_TTL_DAYS,
):
    """
    Return the integer label (0 or 1) of the latest valid approved row matching
    `review_key(url)`, "conflict" if non-expired approved rows disagree, or None
    if no active reviewed verdict exists (including expired, archived, or demo_seed rows).
    """
    info = get_reviewed_entry(url, db_path=db_path, now=now, ttl_days=ttl_days)
    if info["status"] == "conflict":
        return "conflict"
    if info["status"] == "valid":
        return info["label"]
    return None


def get_pending_user_reports(
    url: str,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Look up pending user reports (`status == 'pending'`, `source == 'user_report'`,
    never archived) matching `review_key(url)` (query preserved).
    Never used as a final verdict; only signals "NEEDS REVIEW" pending reviewer decision.
    """
    key = review_key(url)
    empty: Dict[str, Any] = {
        "has_pending": False,
        "conflict": False,
        "count": 0,
        "latest_id": None,
        "reported_label": None,
        "reported_label_text": None,
        "entries": [],
    }
    if not key:
        return empty

    init_db(db_path)
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            SELECT id, url, reported_label, source, status, created_at
            FROM review_queue
            WHERE status = 'pending'
              AND source = 'user_report'
              AND source != 'demo_seed'
            ORDER BY id ASC
            """
        )
        rows = [dict(r) for r in cursor.fetchall()]

    matches = [r for r in rows if review_key(r["url"]) == key]
    if not matches:
        return empty

    labels = {int(r["reported_label"]) for r in matches if r.get("reported_label") is not None}
    conflict = len(labels) > 1
    latest = matches[-1]
    rep_lbl = int(latest["reported_label"]) if latest.get("reported_label") is not None else None
    if rep_lbl == 1:
        rep_text = "phishing"
    elif rep_lbl == 0:
        rep_text = "legitimate"
    else:
        rep_text = "unknown"

    return {
        "has_pending": True,
        "conflict": conflict,
        "count": len(matches),
        "latest_id": int(latest["id"]),
        "reported_label": rep_lbl,
        "reported_label_text": rep_text,
        "entries": matches,
    }
