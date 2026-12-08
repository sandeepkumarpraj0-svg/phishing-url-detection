"""
Purge Demo-Seed Rows Utility
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Safely removes `source='demo_seed'` rows from the review_queue SQLite database
after printing the count to delete, asking for confirmation, deleting them,
and printing the remaining rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import get_db_cursor, init_db, resolve_db_path


def _fetch_remaining_rows(target_db: Path) -> List[Dict[str, Any]]:
    with get_db_cursor(target_db) as cursor:
        cursor.execute(
            "SELECT id, url, source, status FROM review_queue ORDER BY id ASC"
        )
        return [dict(r) for r in cursor.fetchall()]


def _print_remaining_rows(remaining_rows: List[Dict[str, Any]]) -> None:
    print(f"Remaining rows ({len(remaining_rows)}):")
    if not remaining_rows:
        print("  (none)")
        return
    for r in remaining_rows:
        print(
            f"  - id={r['id']} | url={r['url']} | source={r['source']} | status={r['status']}"
        )


def purge_demo_rows(
    db_path: Optional[Path] = None,
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """
    Print how many demo_seed rows will be deleted, ask for confirmation,
    delete them if confirmed, and print the remaining rows.
    """
    target_db = resolve_db_path(db_path)
    if not target_db.exists():
        print(f"Database file does not exist: {target_db}")
        print("Found 0 demo_seed row(s) to delete.")
        _print_remaining_rows([])
        return {
            "deleted": 0,
            "demo_count_before": 0,
            "aborted": False,
            "remaining_rows": [],
        }

    init_db(target_db)
    with get_db_cursor(target_db) as cursor:
        cursor.execute("SELECT COUNT(*) FROM review_queue WHERE source = 'demo_seed'")
        demo_count = int(cursor.fetchone()[0])

    print(f"Found {demo_count} demo_seed row(s) to delete in {target_db}.")

    if demo_count == 0:
        remaining = _fetch_remaining_rows(target_db)
        _print_remaining_rows(remaining)
        return {
            "deleted": 0,
            "demo_count_before": 0,
            "aborted": False,
            "remaining_rows": remaining,
        }

    try:
        answer = input_fn(
            f"Delete {demo_count} demo_seed row(s) from {target_db}? [y/N]: "
        ).strip().lower()
    except EOFError:
        answer = ""

    if answer not in ("y", "yes"):
        print("Aborted. No rows were deleted.")
        remaining = _fetch_remaining_rows(target_db)
        _print_remaining_rows(remaining)
        return {
            "deleted": 0,
            "demo_count_before": demo_count,
            "aborted": True,
            "remaining_rows": remaining,
        }

    with get_db_cursor(target_db) as cursor:
        cursor.execute("DELETE FROM review_queue WHERE source = 'demo_seed'")
        deleted = int(cursor.rowcount)

    print(f"Deleted {deleted} demo_seed row(s).")
    remaining = _fetch_remaining_rows(target_db)
    _print_remaining_rows(remaining)
    return {
        "deleted": deleted,
        "demo_count_before": demo_count,
        "aborted": False,
        "remaining_rows": remaining,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Purge source='demo_seed' rows from the review_queue SQLite database."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional path to SQLite DB (defaults to PHISHING_DB_PATH or review_queue.db).",
    )
    args = parser.parse_args(argv)
    purge_demo_rows(db_path=args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
