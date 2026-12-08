"""
Review Queue Database Management Module
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Manages the SQLite database for human-in-the-loop review queue and feedback logging:
- Table: review_queue
- Strictly planned columns: id, url, predicted_label, confidence, verdict, is_uncertain,
  reported_label, user_comment, source, status, reviewer_label, created_at, reviewed_at.
- Zero IP addresses or personal identifying data (PRD non-functional compliance).
- demo_seed tracking: rows seeded for demonstration are tagged source='demo_seed'.
"""

from __future__ import annotations

import datetime
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
FEEDBACK_DIR = BASE_DIR / "data" / "feedback"
DB_PATH = FEEDBACK_DIR / "review_queue.db"


def resolve_db_path(db_path: Optional[Path] = None) -> Path:
    """Resolve SQLite DB path: explicit argument > PHISHING_DB_PATH env var > default DB_PATH."""
    if db_path is not None:
        return Path(db_path)
    override = os.environ.get("PHISHING_DB_PATH")
    return Path(override) if override else DB_PATH


def get_verdict(confidence: float) -> Tuple[str, int]:
    """
    Computes system verdict and binary prediction from P(phishing).
    Thresholds:
    - Phishing: P > 0.60 (predicted_label = 1)
    - Legitimate: P < 0.40 (predicted_label = 0)
    - Needs review: 0.40 <= P <= 0.60 (predicted_label = 1 if P >= 0.50 else 0)
    """
    if confidence > 0.60:
        return "Phishing", 1
    elif confidence < 0.40:
        return "Legitimate", 0
    else:
        return "Needs review", 1 if confidence >= 0.50 else 0


@contextmanager
def get_db_cursor(db_path: Optional[Path] = None):
    """Context manager that guarantees transaction commit and immediate connection close (Windows file-lock safety)."""
    target_db = resolve_db_path(db_path)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_db), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        yield cursor
        conn.commit()
    finally:
        conn.close()


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target_db = resolve_db_path(db_path)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_db), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initializes the review_queue table schema and safely migrates missing nullable columns."""
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS review_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                confidence REAL NOT NULL,
                verdict TEXT NOT NULL,
                is_uncertain INTEGER NOT NULL,
                reported_label INTEGER,
                user_comment TEXT,
                source TEXT NOT NULL DEFAULT 'user_report',
                status TEXT NOT NULL DEFAULT 'pending',
                reviewer_label INTEGER,
                created_at TEXT NOT NULL,
                reviewed_at TEXT,
                evidence_type TEXT,
                evidence TEXT,
                reviewer_name TEXT
            )
            """
        )
        existing_cols = {
            row["name"]
            for row in cursor.execute("PRAGMA table_info(review_queue)").fetchall()
        }
        if "evidence_type" not in existing_cols:
            cursor.execute("ALTER TABLE review_queue ADD COLUMN evidence_type TEXT")
        if "evidence" not in existing_cols:
            cursor.execute("ALTER TABLE review_queue ADD COLUMN evidence TEXT")
        if "reviewer_name" not in existing_cols:
            cursor.execute("ALTER TABLE review_queue ADD COLUMN reviewer_name TEXT")


def insert_entry(
    url: str,
    confidence: float,
    reported_label: Optional[int] = None,
    user_comment: Optional[str] = None,
    source: str = "user_report",
    status: str = "pending",
    reviewer_label: Optional[int] = None,
    evidence: Optional[str] = None,
    reviewer_name: Optional[str] = None,
    reviewed_at: Optional[str] = None,
    db_path: Optional[Path] = None,
    evidence_type: Optional[str] = None,
) -> int:
    """Inserts a new URL report or uncertainty triage item into the queue."""
    init_db(db_path)
    verdict, predicted_label = get_verdict(confidence)
    is_uncertain = 1 if 0.40 <= confidence <= 0.60 else 0
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if reviewed_at is not None:
        reviewed_at_iso = reviewed_at
    else:
        reviewed_at_iso = now_iso if status in ("approved", "rejected") else None

    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            INSERT INTO review_queue (
                url, predicted_label, confidence, verdict, is_uncertain,
                reported_label, user_comment, source, status, reviewer_label,
                created_at, reviewed_at, evidence_type, evidence, reviewer_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                url.strip(),
                predicted_label,
                float(confidence),
                verdict,
                is_uncertain,
                reported_label,
                user_comment,
                source,
                status,
                reviewer_label,
                now_iso,
                reviewed_at_iso,
                evidence_type,
                evidence,
                reviewer_name,
            ),
        )
        return int(cursor.lastrowid)


def update_review_status(
    entry_id: int,
    status: str,
    reviewer_label: Optional[int],
    evidence: Optional[str] = None,
    reviewer_name: Optional[str] = None,
    db_path: Optional[Path] = None,
    evidence_type: Optional[str] = None,
) -> bool:
    """Updates a queue item's review status, ground truth label, evidence type/note, and reviewer name."""
    init_db(db_path)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            UPDATE review_queue
            SET status = ?, reviewer_label = ?, reviewed_at = ?, evidence_type = ?, evidence = ?, reviewer_name = ?
            WHERE id = ?
            """,
            (status, reviewer_label, now_iso, evidence_type, evidence, reviewer_name, entry_id),
        )
        return cursor.rowcount > 0


def get_user_report_counts(db_path: Optional[Path] = None) -> Dict[str, int]:
    """Return counts of approved phishing, approved legitimate, and pending user reports (source != 'demo_seed')."""
    init_db(db_path)
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status = 'approved' AND reviewer_label = 1 THEN 1 ELSE 0 END), 0) AS approved_phishing,
                COALESCE(SUM(CASE WHEN status = 'approved' AND reviewer_label = 0 THEN 1 ELSE 0 END), 0) AS approved_legitimate,
                COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending
            FROM review_queue
            WHERE source != 'demo_seed'
            """
        )
        row = cursor.fetchone()
        return {
            "approved_phishing": int(row["approved_phishing"]),
            "approved_legitimate": int(row["approved_legitimate"]),
            "pending": int(row["pending"]),
        }


def get_queue_items(
    status_filter: Optional[str] = None,
    uncertain_only: bool = False,
    include_archived: bool = False,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieves records from the review queue based on status, archive visibility, and uncertainty flags."""
    init_db(db_path)
    with get_db_cursor(db_path) as cursor:
        query = "SELECT * FROM review_queue WHERE 1=1"
        params: List[Any] = []

        if status_filter:
            if include_archived:
                query += " AND (status = ? OR status = 'archived')"
            else:
                query += " AND status = ?"
            params.append(status_filter)
        elif not include_archived:
            query += " AND status != 'archived'"

        if uncertain_only:
            query += " AND is_uncertain = 1"

        query += " ORDER BY is_uncertain DESC, created_at DESC"
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def find_active_queue_entry(url: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Return the first non-demo_seed pending or approved row matching exact trimmed URL, or None."""
    init_db(db_path)
    clean_url = url.strip()
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            SELECT * FROM review_queue
            WHERE url = ? AND status IN ('pending', 'approved') AND source != 'demo_seed'
            ORDER BY id ASC
            LIMIT 1
            """,
            (clean_url,),
        )
        row = cursor.fetchone()
        return dict(row) if row else None


def get_approved_for_training(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Retrieves approved rows eligible for retraining.
    STRICT COMPLIANCE RULE: Completely excludes any rows marked source='demo_seed'.
    """
    init_db(db_path)
    with get_db_cursor(db_path) as cursor:
        cursor.execute(
            """
            SELECT id, url, reviewer_label, source, created_at, reviewed_at
            FROM review_queue
            WHERE status = 'approved' AND source != 'demo_seed' AND reviewer_label IS NOT NULL
            ORDER BY id ASC
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def seed_demo_data(db_path: Optional[Path] = None) -> int:
    """
    Opt-in seeding of real model demo outputs (source='demo_seed').
    Runs ONLY when PHISHING_SEED_DEMO=1 is set AND target database is NOT the
    default database (data/feedback/review_queue.db).
    """
    if os.environ.get("PHISHING_SEED_DEMO") != "1":
        return 0

    target_db = resolve_db_path(db_path)
    if target_db.resolve() == DB_PATH.resolve():
        return 0

    init_db(target_db)

    # Check if demo_seed rows already exist
    with get_db_cursor(db_path) as cursor:
        cursor.execute("SELECT COUNT(*) FROM review_queue WHERE source = 'demo_seed'")
        existing_seeds = cursor.fetchone()[0]
        if existing_seeds > 0:
            return existing_seeds

    # Real model outputs for ambiguous fresh URLs under model_final.pkl
    # Empirically audited from scratch/audit_seed_candidates.py:
    # Exactly 2 URLs in fresh_headline_balanced.csv fall in [0.40, 0.60] under model_final.pkl:
    real_seeds = [
        {
            "url": "https://spi32.com/",
            "confidence": 0.5093,
            "reported_label": 1,
            "user_comment": "Automated triage: prediction in ambiguous zone (P=0.5093)",
            "source": "demo_seed",
            "status": "pending",
            "reviewer_label": None,
        },
        {
            "url": "https://cdn77.org/",
            "confidence": 0.5093,
            "reported_label": 0,
            "user_comment": "Automated triage: prediction in ambiguous zone (P=0.5093)",
            "source": "demo_seed",
            "status": "pending",
            "reviewer_label": None,
        },
    ]

    for item in real_seeds:
        insert_entry(
            url=item["url"],
            confidence=item["confidence"],
            reported_label=item["reported_label"],
            user_comment=item["user_comment"],
            source=item["source"],
            status=item["status"],
            reviewer_label=item["reviewer_label"],
            db_path=db_path,
        )

    return len(real_seeds)
