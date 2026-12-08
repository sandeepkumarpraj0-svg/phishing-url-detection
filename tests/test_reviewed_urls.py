"""
Unit and AppTest Integration Tests for src/reviewed_urls.py and Exact-URL Reviewer Registry.
Covers:
  - review_key normalization (scheme/host lowercase, leading www., trailing '/', fragment dropped, query kept)
  - latest approved verdict, conflict resolution, TTL expiry (stays in DB, app shows Earlier review expired)
  - demo_seed ignored and archived ignored
  - Candidate mode human-reviewed banner, metadata, "Model score (not used for this verdict)",
    never "Needs review", already reviewed (#id), and legit-vs-model-phishing warning
  - Non-candidate modes keep model verdict + notice to select Candidate
  - Sidebar user-report counts (source != demo_seed) + Known Limits TTL constant + Report personal-token warning
  - SQLite migration adding nullable evidence & reviewer_name columns without losing existing rows
"""

from __future__ import annotations

import datetime
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import get_user_report_counts, init_db, insert_entry, update_review_status
from src.features import FEATURE_NAMES
from src.features_v3 import FEATURE_NAMES_V3
from src.reviewed_urls import (
    REVIEW_TTL_DAYS,
    get_pending_user_reports,
    get_reviewed_entry,
    get_reviewed_verdict,
    review_key,
)


def _make_constant_model(path: Path, feature_names: list[str], model_name: str, always_phish: bool) -> None:
    rng = np.random.default_rng(7 if always_phish else 13)
    X = pd.DataFrame(rng.uniform(0, 5, size=(24, len(feature_names))), columns=feature_names)
    # Push label separation cleanly by biasing all rows or simple deterministic tree
    y = np.array([1] * 22 + [0, 0] if always_phish else [0] * 22 + [1, 1], dtype=int)
    if always_phish:
        X.iloc[-2:, 0] = 999.0
    else:
        X.iloc[-2:, 0] = 999.0
    clf = XGBClassifier(n_estimators=4, max_depth=2, random_state=42, eval_metric="logloss")
    clf.fit(X, y)
    joblib.dump(
        {
            "pipeline": Pipeline([("clf", clf)]),
            "model_name": model_name,
            "feature_names": feature_names,
            "positive_class": 1,
        },
        path,
    )


def test_review_key_normalization():
    # www., trailing '/', fragment dropped, scheme/host lowercased
    k1 = review_key("HTTPS://WWW.Example.COM/")
    k2 = review_key("https://example.com#section")
    assert k1 == "https://example.com"
    assert k2 == "https://example.com"

    k3 = review_key("https://www.Example.org/Docs/Guide/#top")
    k4 = review_key("https://example.org/Docs/Guide")
    assert k3 == "https://example.org/Docs/Guide"
    assert k4 == "https://example.org/Docs/Guide"

    # Query string KEPT verbatim (different queries remain distinct keys)
    q1 = review_key("HTTPS://www.Google.com/search/?q=Machine+Learning&id=1#frag")
    q2 = review_key("https://google.com/search?q=Machine+Learning&id=1")
    q3 = review_key("https://google.com/search?q=Machine+Learning&id=2")
    assert q1 == "https://google.com/search?q=Machine+Learning&id=1"
    assert q1 == q2
    assert q1 != q3


def test_reviewed_verdict_conflict_expiry_demoseed_and_archived(tmp_path):
    db_path = tmp_path / "queue.db"
    init_db(db_path)

    now = datetime.datetime.now(datetime.timezone.utc)
    expired_ts = (now - datetime.timedelta(days=REVIEW_TTL_DAYS + 5)).isoformat()

    # 1. demo_seed approved row -> ignored
    insert_entry("https://demo-site.org/", 0.5, 1, source="demo_seed", status="approved", reviewer_label=1, db_path=db_path)
    assert get_reviewed_verdict("https://www.demo-site.org/#f", db_path=db_path) is None

    # 2. archived user_report -> ignored
    insert_entry("https://archived-site.org/p/", 0.5, 1, source="user_report", status="archived", reviewer_label=1, db_path=db_path)
    assert get_reviewed_verdict("https://archived-site.org/p", db_path=db_path) is None

    # 3. expired approved row -> ignored by get_reviewed_verdict, stays in DB, status == 'expired'
    exp_id = insert_entry(
        "https://expired-site.net/page/",
        0.5,
        1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        evidence="old OpenPhish entry",
        reviewer_name="Akanksha",
        reviewed_at=expired_ts,
        db_path=db_path,
    )
    assert get_reviewed_verdict("https://www.expired-site.net/page", db_path=db_path, now=now) is None
    exp_entry = get_reviewed_entry("https://expired-site.net/page#top", db_path=db_path, now=now)
    assert exp_entry["status"] == "expired"
    assert exp_entry["expired_notice"] == "Earlier review expired"
    with sqlite3.connect(str(db_path)) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM review_queue WHERE id = ?", (exp_id,)).fetchone()[0]
    assert cnt == 1

    # 4. valid approved row matches normalized key (query kept)
    insert_entry(
        "https://www.Example.COM/app/?token=abc#h",
        0.52,
        1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        evidence="Chrome Safe Browsing warning",
        reviewer_name="ReviewerA",
        db_path=db_path,
    )
    assert get_reviewed_verdict("https://example.com/app?token=abc", db_path=db_path) == 1
    assert get_reviewed_verdict("https://example.com/app?token=other", db_path=db_path) is None

    # 5. conflicting approved rows for same key -> "conflict"
    insert_entry(
        "https://example.com/app?token=abc",
        0.52,
        0,
        source="user_report",
        status="approved",
        reviewer_label=0,
        evidence="disputed legit",
        reviewer_name="ReviewerB",
        db_path=db_path,
    )
    assert get_reviewed_verdict("https://www.example.com/app/?token=abc", db_path=db_path) == "conflict"


def test_sqlite_migration_adds_nullable_columns_preserving_rows(tmp_path):
    db_path = tmp_path / "legacy_queue.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE review_queue (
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
                reviewed_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO review_queue (
                url, predicted_label, confidence, verdict, is_uncertain,
                reported_label, user_comment, source, status, reviewer_label,
                created_at, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "https://legacy-row.org/portal",
                1,
                0.71,
                "Phishing",
                0,
                0,
                "old row",
                "user_report",
                "approved",
                0,
                "2026-11-28T00:00:00+00:00",
                "2026-11-28T01:00:00+00:00",
            ),
        )
        conn.commit()

    # Run init_db() migration
    init_db(db_path)

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(review_queue)").fetchall()}
        assert "evidence" in cols
        assert "reviewer_name" in cols
        assert cols["evidence"]["notnull"] == 0
        assert cols["reviewer_name"]["notnull"] == 0
        rows = [dict(r) for r in conn.execute("SELECT * FROM review_queue").fetchall()]

    assert len(rows) == 1
    assert rows[0]["url"] == "https://legacy-row.org/portal"
    assert rows[0]["evidence"] is None
    assert rows[0]["reviewer_name"] is None


def test_app_reviewed_registry_candidate_vs_other_modes_and_warnings(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import (
        OPTION_CANDIDATE,
        OPTION_V2G,
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "review_queue.db"
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(db_path))

    # Build tiny synthetic models where model predicts PHISHING (> 0.60) so we can test the
    # "Reviewer says legitimate, but the model says phishing: re-check the evidence" warning
    _make_constant_model(models_dir / "model_v2g.pkl", FEATURE_NAMES_V3, "synth_v2g_phish", always_phish=True)
    _make_constant_model(models_dir / "model_candidate_v2g.pkl", FEATURE_NAMES_V3, "synth_cand_phish", always_phish=True)
    _make_constant_model(models_dir / "model_final.pkl", FEATURE_NAMES, "synth_final_phish", always_phish=True)
    _make_constant_model(models_dir / "model.pkl", FEATURE_NAMES, "synth_base_phish", always_phish=True)

    init_db(db_path)
    # One approved legit (0), one pending user report, one expired row, one conflict URL
    legit_id = insert_entry(
        "https://www.trusted-portal.org/login/?ref=nav#top",
        0.88,
        0,
        source="user_report",
        status="approved",
        reviewer_label=0,
        evidence="official site of the company",
        reviewer_name="Akanksha",
        db_path=db_path,
    )
    insert_entry("https://pending-user.org/item", 0.50, 0, source="user_report", status="pending", db_path=db_path)

    old_ts = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=REVIEW_TTL_DAYS + 10)).isoformat()
    insert_entry(
        "https://old-expired.example/p",
        0.80,
        1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        evidence="listed in OpenPhish",
        reviewer_name="Akanksha",
        reviewed_at=old_ts,
        db_path=db_path,
    )
    insert_entry(
        "https://disputed.example/x",
        0.75,
        1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        evidence="suspicious",
        reviewer_name="Rev1",
        db_path=db_path,
    )
    insert_entry(
        "https://disputed.example/x",
        0.75,
        0,
        source="user_report",
        status="approved",
        reviewer_label=0,
        evidence="looks benign",
        reviewer_name="Rev2",
        db_path=db_path,
    )

    counts = get_user_report_counts(db_path)
    assert counts["approved_phishing"] == 2
    assert counts["approved_legitimate"] == 2
    assert counts["pending"] == 1

    # 1. Start in default v2g mode: analyze normalized matching URL
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    sidebar_caps = "\n".join(c.value for c in at.sidebar.caption)
    assert "Approved phishing" in sidebar_md
    assert "Approved legitimate" in sidebar_md
    assert "Pending user reports" in sidebar_md
    assert "Exact-URL match only. This is a reviewed list, not model learning." in sidebar_caps

    warnings_text = "\n".join(w.value for w in at.warning)
    assert f"expire after {REVIEW_TTL_DAYS} days" in warnings_text
    assert "Retraining with one reported URL changes the model only marginally." in warnings_text

    assert at.sidebar.radio[0].value == OPTION_V2G
    at.text_input[0].input("https://trusted-portal.org/login?ref=nav")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()

    # In v2g mode: keeps model verdict (PHISHING), shows notice to select Candidate
    assert any("VERDICT: PHISHING" in e.value for e in at.error)
    assert any("This URL has a reviewer verdict (legitimate); select Candidate to apply it" in i.value for i in at.info)
    assert any("Do not report URLs that contain personal tokens or IDs." in w.value for w in at.warning)
    assert any(f"already reviewed (#{legit_id})" in i.value for i in at.info)

    # 2. Switch to Candidate mode: human-reviewed verdict overrides model, shows metadata,
    # "Model score (not used for this verdict)", and legit-vs-phishing warning
    at.sidebar.radio[0].set_value(OPTION_CANDIDATE)
    at.run()
    assert any("HUMAN-REVIEWED: LEGITIMATE" in s.value for s in at.success)
    assert not any("VERDICT: NEEDS REVIEW" in w.value for w in at.warning)
    all_md = "\n".join(m.value for m in at.markdown)
    assert f"#{legit_id}" in all_md
    assert "Akanksha" in all_md
    assert "applies until" in all_md
    assert any(m.label == "Model score (not used for this verdict)" for m in at.metric)
    assert any("Reviewer says legitimate, but the model says phishing: re-check the evidence" in w.value for w in at.warning)

    # 3. Conflict URL in Candidate mode: shows "Conflicting reviews" + model verdict
    at.text_input[0].input("https://disputed.example/x")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    assert any("Conflicting reviews" in w.value for w in at.warning)
    assert any("VERDICT: PHISHING" in e.value for e in at.error)

    # 4. Expired review URL: shows "Earlier review expired" + model verdict
    at.text_input[0].input("https://old-expired.example/p")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    assert any("Earlier review expired" in i.value for i in at.info)
    assert any("VERDICT: PHISHING" in e.value for e in at.error)


def test_sqlite_migration_adds_nullable_evidence_type_without_losing_rows(tmp_path):
    """Existing DBs missing evidence_type column migrate cleanly and preserve existing rows."""
    db_path = tmp_path / "legacy_before_evidence_type.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE review_queue (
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
                evidence TEXT,
                reviewer_name TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO review_queue (
                url, predicted_label, confidence, verdict, is_uncertain,
                reported_label, user_comment, source, status, reviewer_label,
                created_at, reviewed_at, evidence, reviewer_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "https://keep-row.org/path",
                1,
                0.75,
                "Phishing",
                0,
                0,
                "safe portal",
                "user_report",
                "pending",
                None,
                "2026-11-28T00:00:00+00:00",
                None,
                None,
                None,
            ),
        )
        conn.commit()

    init_db(db_path)

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(review_queue)").fetchall()}
        assert "evidence_type" in cols
        assert cols["evidence_type"]["notnull"] == 0
        rows_before = [dict(r) for r in conn.execute("SELECT * FROM review_queue").fetchall()]

    assert len(rows_before) == 1
    assert rows_before[0]["url"] == "https://keep-row.org/path"
    assert rows_before[0]["evidence_type"] is None

    ok = update_review_status(
        rows_before[0]["id"],
        status="approved",
        reviewer_label=0,
        evidence="verified official site",
        reviewer_name="Akanksha",
        db_path=db_path,
        evidence_type="Official company site",
    )
    assert ok is True
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row_after = dict(conn.execute("SELECT * FROM review_queue WHERE id = ?", (rows_before[0]["id"],)).fetchone())
    assert row_after["evidence_type"] == "Official company site"
    assert row_after["evidence"] == "verified official site"


def test_get_pending_user_reports_query_exact_and_conflict(tmp_path):
    db_path = tmp_path / "pending_lookup.db"
    init_db(db_path)

    # Same path, different query strings must NOT collide
    pid_a = insert_entry(
        "https://example.org/search?q=one",
        0.85,
        reported_label=0,
        source="user_report",
        status="pending",
        db_path=db_path,
    )
    insert_entry(
        "https://example.org/search?q=two",
        0.85,
        reported_label=1,
        source="user_report",
        status="archived",
        db_path=db_path,
    )
    # Non-user_report pending row (e.g. uncertainty_triage) must not trigger pending user report
    insert_entry(
        "https://triage-only.org/p",
        0.50,
        reported_label=1,
        source="uncertainty_triage",
        status="pending",
        db_path=db_path,
    )

    info_a = get_pending_user_reports("HTTPS://WWW.Example.ORG/search/?q=one#frag", db_path=db_path)
    assert info_a["has_pending"] is True
    assert info_a["conflict"] is False
    assert info_a["latest_id"] == pid_a
    assert info_a["reported_label"] == 0
    assert info_a["reported_label_text"] == "legitimate"

    # Archived query=two should return False
    info_b = get_pending_user_reports("https://example.org/search?q=two", db_path=db_path)
    assert info_b["has_pending"] is False

    # uncertainty_triage row should return False
    info_triage = get_pending_user_reports("https://triage-only.org/p", db_path=db_path)
    assert info_triage["has_pending"] is False

    # Adding a conflicting pending user report triggers conflict=True
    insert_entry(
        "https://example.org/search?q=one",
        0.85,
        reported_label=1,
        source="user_report",
        status="pending",
        db_path=db_path,
    )
    info_conflict = get_pending_user_reports("https://example.org/search?q=one", db_path=db_path)
    assert info_conflict["has_pending"] is True
    assert info_conflict["conflict"] is True


def test_app_pending_user_reports_needs_review_all_modes_and_priority(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import (
        OPTION_BASE,
        OPTION_CANDIDATE,
        OPTION_FINAL,
        OPTION_V2G,
    )

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "review_queue.db"
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(db_path))

    # Model predicts PHISHING (> 0.60) on all four models
    _make_constant_model(models_dir / "model_v2g.pkl", FEATURE_NAMES_V3, "synth_v2g_phish", always_phish=True)
    _make_constant_model(models_dir / "model_candidate_v2g.pkl", FEATURE_NAMES_V3, "synth_cand_phish", always_phish=True)
    _make_constant_model(models_dir / "model_final.pkl", FEATURE_NAMES, "synth_final_phish", always_phish=True)
    _make_constant_model(models_dir / "model.pkl", FEATURE_NAMES, "synth_base_phish", always_phish=True)

    init_db(db_path)

    # 1. URL with pending user report as LEGITIMATE (0) - reported_label must NEVER become verdict!
    pending_id = insert_entry(
        "https://www.pending-only.org/login/?ref=1",
        0.91,
        reported_label=0,
        source="user_report",
        status="pending",
        db_path=db_path,
    )
    # 2. URL with conflicting pending user reports (0 and 1)
    insert_entry(
        "https://pending-conflict.org/check",
        0.91,
        reported_label=1,
        source="user_report",
        status="pending",
        db_path=db_path,
    )
    insert_entry(
        "https://pending-conflict.org/check",
        0.91,
        reported_label=0,
        source="user_report",
        status="pending",
        db_path=db_path,
    )
    # 3. URL with BOTH valid approved reviewer verdict (1) AND pending user report (0): reviewed verdict keeps priority
    insert_entry(
        "https://reviewed-priority.org/pay",
        0.91,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        evidence_type="OpenPhish listing",
        evidence="confirmed OpenPhish listing",
        reviewer_name="Akanksha",
        db_path=db_path,
    )
    insert_entry(
        "https://reviewed-priority.org/pay",
        0.91,
        reported_label=0,
        source="user_report",
        status="pending",
        db_path=db_path,
    )

    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    # Check Known limits warning text
    warnings_text = "\n".join(w.value for w in at.warning)
    assert "Anyone can submit a report, so a pending report only triggers Needs review; it never sets a verdict." in warnings_text
    assert "This demo has no rate limiting or user accounts." in warnings_text

    # Pending report triggers NEEDS REVIEW + Model score in EVERY model mode, never LEGITIMATE/PHISHING
    for mode_opt in (OPTION_V2G, OPTION_FINAL, OPTION_BASE, OPTION_CANDIDATE):
        at.sidebar.radio[0].set_value(mode_opt)
        at.run()
        at.text_input[0].input("https://pending-only.org/login?ref=1")
        [b for b in at.button if b.label == "Analyze URL"][0].click()
        at.run()

        assert any("VERDICT: NEEDS REVIEW" in w.value for w in at.warning), f"Missing NEEDS REVIEW in {mode_opt}"
        assert not any("VERDICT: PHISHING" in e.value for e in at.error)
        assert not any("VERDICT: LEGITIMATE" in s.value for s in at.success)
        assert any(
            f"Reported by a user as legitimate (queue #{pending_id}); awaiting reviewer decision" in i.value
            for i in at.info
        ), f"Missing awaiting reviewer message in {mode_opt}"
        assert any(m.label == "Model score" for m in at.metric), f"Missing Model score metric in {mode_opt}"
        assert any("Model verdict:" in m.value for m in at.markdown)

    # Conflicting pending reports message
    at.sidebar.radio[0].set_value(OPTION_V2G)
    at.run()
    at.text_input[0].input("https://pending-conflict.org/check")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    assert any("Conflicting pending reports" in w.value for w in at.warning)
    assert any("VERDICT: NEEDS REVIEW" in w.value for w in at.warning)
    assert any(m.label == "Model score" for m in at.metric)

    # Reviewed verdict keeps priority over pending report in non-Candidate mode (existing notice) and Candidate mode (HUMAN-REVIEWED)
    at.text_input[0].input("https://reviewed-priority.org/pay")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    assert any("VERDICT: PHISHING" in e.value for e in at.error)
    assert not any("VERDICT: NEEDS REVIEW" in w.value for w in at.warning)
    assert any("This URL has a reviewer verdict (phishing); select Candidate to apply it" in i.value for i in at.info)

    at.sidebar.radio[0].set_value(OPTION_CANDIDATE)
    at.run()
    assert any("HUMAN-REVIEWED: PHISHING" in e.value for e in at.error)
    assert not any("VERDICT: NEEDS REVIEW" in w.value for w in at.warning)
