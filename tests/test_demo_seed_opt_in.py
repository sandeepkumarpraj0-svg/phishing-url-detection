"""
Tests for Opt-In Demo Seeding, Duplicate/Pending Isolation from demo_seed,
and src/purge_demo_rows.py (all isolated in temporary directories).
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.db as src_db
from src.db import find_active_queue_entry, init_db, insert_entry, seed_demo_data
from src.purge_demo_rows import purge_demo_rows
from src.reviewed_urls import get_pending_user_reports


def _isolate_test_env(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    src_models = BASE_DIR / "models"
    for fname in ("model_final.pkl", "model.pkl", "model_v2g.pkl"):
        if (src_models / fname).exists():
            shutil.copyfile(src_models / fname, models_dir / fname)
    cand_src = src_models / "model_candidate_v2g.pkl"
    if not cand_src.exists():
        cand_src = src_models / "model_v2g.pkl"
    if cand_src.exists():
        shutil.copyfile(cand_src, models_dir / "model_candidate_v2g.pkl")

    tmp_db = tmp_path / "review_queue.db"
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_db))
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    return tmp_db, models_dir


def test_seed_demo_data_opt_in_and_never_default_db(tmp_path, monkeypatch):
    fake_default_db = tmp_path / "default_review_queue.db"
    monkeypatch.setattr(src_db, "DB_PATH", fake_default_db)

    custom_db = tmp_path / "custom_demo.db"
    monkeypatch.delenv("PHISHING_SEED_DEMO", raising=False)

    # Off by default even on custom DB
    assert seed_demo_data(custom_db) == 0
    assert not custom_db.exists()

    # Still refuses default DB even when PHISHING_SEED_DEMO=1
    monkeypatch.setenv("PHISHING_SEED_DEMO", "1")
    monkeypatch.delenv("PHISHING_DB_PATH", raising=False)
    assert seed_demo_data() == 0
    assert seed_demo_data(fake_default_db) == 0
    assert not fake_default_db.exists()

    # On for non-default DB when PHISHING_SEED_DEMO=1
    seeded = seed_demo_data(custom_db)
    assert seeded == 2
    with sqlite3.connect(str(custom_db)) as conn:
        rows = conn.execute("SELECT url, source FROM review_queue ORDER BY id ASC").fetchall()
    assert rows == [("https://spi32.com/", "demo_seed"), ("https://cdn77.org/", "demo_seed")]


def test_app_start_and_retrain_never_seed_demo_rows(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    monkeypatch.setenv("PHISHING_SEED_DEMO", "1")

    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    with sqlite3.connect(str(tmp_db)) as conn:
        count_demo = conn.execute("SELECT COUNT(*) FROM review_queue WHERE source = 'demo_seed'").fetchone()[0]
    assert count_demo == 0

    retrain_src = (BASE_DIR / "src" / "retrain.py").read_text(encoding="utf-8")
    assert "seed_demo_data" not in retrain_src


def test_duplicate_check_and_pending_lookup_ignore_demo_seed(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import OPTION_FINAL

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db(tmp_db)

    # Insert both pending and approved demo_seed entries for spi32.com
    insert_entry(
        "https://spi32.com/",
        0.5093,
        reported_label=1,
        source="demo_seed",
        status="pending",
        db_path=tmp_db,
    )
    insert_entry(
        "https://spi32.com/",
        0.5093,
        reported_label=1,
        source="demo_seed",
        status="approved",
        reviewer_label=1,
        db_path=tmp_db,
    )

    assert find_active_queue_entry("https://spi32.com/", db_path=tmp_db) is None
    assert get_pending_user_reports("https://spi32.com/", db_path=tmp_db)["has_pending"] is False

    # In the app UI, Report submission must NOT be blocked by demo_seed rows
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(OPTION_FINAL)
    at.run()

    at.text_input[0].input("https://spi32.com/")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()

    assert not any("Reported by a user" in i.value for i in at.info)

    [r for r in at.radio if r.label == "Proposed Correction:"][0].set_value("Phishing (1)")
    [b for b in at.button if b.label == "Submit to Review Queue"][0].click()
    at.run()

    assert not any("already in the review queue" in i.value for i in at.info)
    assert not any("already reviewed" in i.value for i in at.info)
    assert any("Submitted. The verdict above is unchanged." in s.value for s in at.success)

    with sqlite3.connect(str(tmp_db)) as conn:
        user_rows = conn.execute(
            "SELECT url, source, status FROM review_queue WHERE source != 'demo_seed'"
        ).fetchall()
    assert user_rows == [("https://spi32.com/", "user_report", "pending")]


def test_purge_demo_rows_confirms_deletes_and_prints_remaining(tmp_path, monkeypatch, capsys):
    tmp_db = tmp_path / "purge_test.db"
    monkeypatch.setenv("PHISHING_SEED_DEMO", "1")
    seed_demo_data(tmp_db)
    keep_id = insert_entry(
        "https://keep-me.example/login",
        0.80,
        reported_label=1,
        source="user_report",
        status="pending",
        db_path=tmp_db,
    )

    # 1. Declining confirmation aborts without deleting anything
    res_abort = purge_demo_rows(db_path=tmp_db, input_fn=lambda _prompt: "n")
    out_abort = capsys.readouterr().out
    assert res_abort["aborted"] is True
    assert res_abort["deleted"] == 0
    assert res_abort["demo_count_before"] == 2
    assert len(res_abort["remaining_rows"]) == 3
    assert "Found 2 demo_seed row(s) to delete" in out_abort
    assert "Aborted" in out_abort

    # 2. Confirming deletes only demo_seed rows and prints remaining rows
    res_ok = purge_demo_rows(db_path=tmp_db, input_fn=lambda _prompt: "y")
    out_ok = capsys.readouterr().out
    assert res_ok["aborted"] is False
    assert res_ok["deleted"] == 2
    assert len(res_ok["remaining_rows"]) == 1
    assert res_ok["remaining_rows"][0]["id"] == keep_id
    assert "Found 2 demo_seed row(s) to delete" in out_ok
    assert "Deleted 2 demo_seed row(s)." in out_ok
    assert "Remaining rows (1):" in out_ok
    assert "https://keep-me.example/login" in out_ok
