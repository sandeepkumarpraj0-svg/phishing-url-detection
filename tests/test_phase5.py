"""
Unit Tests for Phase 5 (Web App, Verdict Thresholds, Review Queue, Retraining Isolation)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Test Coverage strictly validates:
1. Feature Extraction Path (FR1, FR2):
   - Raw URL string -> extract_url_lexical_features -> exactly 17 features with valid numerical types.
   - Batch extraction matches schema.
2. Three-State Verdict Threshold Logic at P = 0.39, 0.40, 0.60, 0.61:
   - P = 0.39 -> Legitimate (P < 0.40)
   - P = 0.40 -> Needs review (0.40 <= P <= 0.60)
   - P = 0.60 -> Needs review (0.40 <= P <= 0.60)
   - P = 0.61 -> Phishing (P > 0.60)
3. Demo Seed Exclusion in Retraining (Correction 3, Rule e):
   - Confirms that rows marked source='demo_seed' are strictly excluded from retraining data,
     even if marked status='approved'.
4. Candidate Model Isolation:
   - Confirms that retrain.py saves to models/model_candidate.pkl and does NOT modify
     or touch models/model_final.pkl (checksum and mtime invariance).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import sys
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import DB_PATH, get_approved_for_training, get_verdict, init_db, insert_entry
from src.features import extract_features_df, extract_url_lexical_features, FEATURE_NAMES
from src.retrain import (
    MODEL_CANDIDATE_FILE,
    MODEL_CANDIDATE_V2G_FILE,
    MODEL_FINAL_FILE,
    MODEL_V2G_FILE,
    run_retraining,
)

REAL_MODEL_BASE_FILE = BASE_DIR / "models" / "model.pkl"
REAL_MODEL_V2G_FILE = MODEL_V2G_FILE


def _file_fingerprint(path: Path) -> tuple[str, int]:
    """Return (sha256_hex, st_mtime_ns) for an existing file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest(), path.stat().st_mtime_ns


def _isolate_test_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    copy_candidate: bool = True,
) -> tuple[Path, Path]:
    """Point PHISHING_DB_PATH and PHISHING_MODELS_DIR to tmp_path and stage isolated model copies."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL_FINAL_FILE, models_dir / "model_final.pkl")
    shutil.copyfile(REAL_MODEL_BASE_FILE, models_dir / "model.pkl")
    if REAL_MODEL_V2G_FILE.exists():
        shutil.copyfile(REAL_MODEL_V2G_FILE, models_dir / "model_v2g.pkl")
    if copy_candidate:
        cand_src = MODEL_CANDIDATE_V2G_FILE if MODEL_CANDIDATE_V2G_FILE.exists() else REAL_MODEL_V2G_FILE
        shutil.copyfile(cand_src, models_dir / "model_candidate_v2g.pkl")

    tmp_db = tmp_path / "review_queue.db"
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_db))
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    return tmp_db, models_dir


def _build_tiny_retrain_datasets(tmp_path: Path) -> dict[str, Path]:
    import pandas as pd

    data_dir = tmp_path / "synth_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    for i in range(12):
        train_rows.append(
            {"url": f"https://www.good-site-{i}.com/p/{i}", "label": "benign", "target": "n", "date": f"2025-01-{i+1:02d}"}
        )
        train_rows.append(
            {"url": f"http://phish-site-{i}.xyz/login?id={i}", "label": "phish", "target": "b", "date": f"2025-01-{i+1:02d}"}
        )
    test_rows = [
        {"url": "https://www.test-good-1.org/news", "label": "benign", "target": "n", "date": "2025-02-01"},
        {"url": "https://www.good-site-0.com/other", "label": "benign", "target": "n", "date": "2025-02-02"},
        {"url": "http://test-phish-1.top/signin", "label": "phish", "target": "b", "date": "2025-02-03"},
        {"url": "http://test-phish-2.top/update", "label": "phish", "target": "b", "date": "2025-02-04"},
    ]
    train_pq = data_dir / "train_urls.parquet"
    test_pq = data_dir / "test_urls.parquet"
    pd.DataFrame(train_rows).to_parquet(train_pq, index=False)
    pd.DataFrame(test_rows).to_parquet(test_pq, index=False)

    phi_csv = data_dir / "phiusiil.csv"
    phi_rows = [{"URL": f"https://www.phi-good-{i}.com", "label": 1} for i in range(6)] + [
        {"URL": f"http://phi-bad-{i}.xyz/", "label": 0} for i in range(6)
    ]
    pd.DataFrame(phi_rows).to_csv(phi_csv, index=False)

    dev_csv = data_dir / "fresh_dev.csv"
    pd.DataFrame(
        [
            {"url": "https://good-site-0.com/", "label": 0, "sub_type": "legit_homepage", "domain": "good-site-0.com"},
            {"url": "https://unseen-dev.net/", "label": 0, "sub_type": "legit_homepage", "domain": "unseen-dev.net"},
            {"url": "https://unseen-deep.org/a/b", "label": 0, "sub_type": "legit_deep_path", "domain": "unseen-deep.org"},
            {"url": "http://unseen-phish.icu/login", "label": 1, "sub_type": "phishing", "domain": "unseen-phish.icu"},
        ]
    ).to_csv(dev_csv, index=False)

    q_train_csv = data_dir / "legit_query_urls_train.csv"
    pd.DataFrame(
        [
            {"url": "https://q-train-a.com/search?q=1", "source_domain": "q-train-a.com", "rank": 10, "fetched_date": "2026-11-28"},
            {"url": "https://q-train-a.com/search?q=2", "source_domain": "q-train-a.com", "rank": 10, "fetched_date": "2026-11-28"},
            {"url": "https://q-train-a.com/search?q=3", "source_domain": "q-train-a.com", "rank": 10, "fetched_date": "2026-11-28"},
        ]
    ).to_csv(q_train_csv, index=False)

    q_dev_csv = data_dir / "legit_query_urls_dev.csv"
    pd.DataFrame(
        [
            {"url": "https://q-dev-only.io/list?p=1", "source_domain": "q-dev-only.io", "rank": 1001, "fetched_date": "2026-11-28"},
        ]
    ).to_csv(q_dev_csv, index=False)

    return {
        "train_parquet": train_pq,
        "test_parquet": test_pq,
        "phiusiil_csv": phi_csv,
        "dev_csv": dev_csv,
        "query_train_csv": q_train_csv,
        "query_dev_csv": q_dev_csv,
    }


# =====================================================================
# 1. FEATURE EXTRACTION PATH TESTS
# =====================================================================
def test_feature_path_schema_and_types():
    sample_url = "https://secure-login.portal.bank.com/account/auth?session=xyz#top"
    feats = extract_url_lexical_features(sample_url)

    assert isinstance(feats, dict), "Feature extractor must return a dict."
    assert len(feats) == 17, f"Expected exactly 17 features, got {len(feats)}."
    assert set(feats.keys()) == set(FEATURE_NAMES), "Feature names do not match Setup A schema."

    for k, v in feats.items():
        assert isinstance(v, (int, float)), f"Feature {k} value {v} is not a valid number."
        assert not (isinstance(v, float) and (v != v)), f"Feature {k} contains NaN!"

    # Test batch extraction
    urls = [
        "https://example.com/",
        "http://phish-attack-site.xyz/login.php",
    ]
    df_batch = extract_features_df(urls)
    assert df_batch.shape == (2, 17), f"Expected shape (2, 17), got {df_batch.shape}"
    assert list(df_batch.columns) == FEATURE_NAMES, "Batch DataFrame columns mismatch."


# =====================================================================
# 2. VERDICT THRESHOLDS AT P = 0.39, 0.40, 0.60, 0.61
# =====================================================================
@pytest.mark.parametrize(
    "prob, expected_verdict, expected_label, expected_uncertain",
    [
        (0.39, "Legitimate", 0, False),
        (0.40, "Needs review", 0, True),
        (0.50, "Needs review", 1, True),
        (0.60, "Needs review", 1, True),
        (0.61, "Phishing", 1, False),
    ],
)
def test_verdict_threshold_boundaries(prob, expected_verdict, expected_label, expected_uncertain):
    verdict, label = get_verdict(prob)
    is_uncertain = 0.40 <= prob <= 0.60

    assert verdict == expected_verdict, f"For P={prob}, expected verdict '{expected_verdict}', got '{verdict}'"
    assert label == expected_label, f"For P={prob}, expected label {expected_label}, got {label}"
    assert is_uncertain == expected_uncertain, f"For P={prob}, expected uncertain={expected_uncertain}, got {is_uncertain}"


# =====================================================================
# 3. DEMO SEED EXCLUSION IN RETRAINING
# =====================================================================
def test_demo_seed_exclusion(tmp_path, monkeypatch):
    test_db_path, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db()

    # 1. Insert demo_seed row marked as approved (must be IGNORED)
    insert_entry(
        url="https://demo-seed-fake.com/",
        confidence=0.52,
        reported_label=1,
        source="demo_seed",
        status="approved",
        reviewer_label=1,
    )

    # 2. Insert another demo_seed row pending (must be IGNORED)
    insert_entry(
        url="https://demo-seed-pending.com/",
        confidence=0.48,
        reported_label=0,
        source="demo_seed",
        status="pending",
        reviewer_label=None,
    )

    # 3. Insert real user_report row that is pending (not approved yet, must be IGNORED)
    insert_entry(
        url="https://real-user-pending.com/",
        confidence=0.85,
        reported_label=1,
        source="user_report",
        status="pending",
        reviewer_label=None,
    )

    # 4. Insert real user_report row that IS approved (must be INCLUDED)
    insert_entry(
        url="https://real-user-approved.com/login",
        confidence=0.72,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
    )

    # Query approved training rows via PHISHING_DB_PATH
    approved_for_training = get_approved_for_training()

    assert len(approved_for_training) == 1, (
        f"Expected exactly 1 approved row for training, got {len(approved_for_training)}"
    )
    assert approved_for_training[0]["url"] == "https://real-user-approved.com/login"
    assert approved_for_training[0]["source"] == "user_report"

    # Verify zero demo_seed rows ever returned
    sources = [r["source"] for r in approved_for_training]
    assert "demo_seed" not in sources, "CRITICAL: demo_seed row was not excluded from training!"


# =====================================================================
# 4. CANDIDATE RETRAINING ISOLATION (DO NOT TOUCH v2g OR LEGACY MODELS)
# =====================================================================
def test_retrain_does_not_touch_model_final(tmp_path, monkeypatch):
    assert MODEL_V2G_FILE.exists(), f"Prerequisite {MODEL_V2G_FILE.name} does not exist!"
    test_db, models_dir = _isolate_test_env(tmp_path, monkeypatch, copy_candidate=False)
    tmp_final = models_dir / "model_final.pkl"
    tmp_v2g = models_dir / "model_v2g.pkl"
    tmp_legacy_cand = models_dir / "model_candidate.pkl"
    if MODEL_CANDIDATE_FILE.exists():
        shutil.copyfile(MODEL_CANDIDATE_FILE, tmp_legacy_cand)
    tmp_cand_v2g = models_dir / "model_candidate_v2g.pkl"

    # Record stat and sha256 checksums before running retrain
    protected = [p for p in (tmp_final, tmp_v2g, tmp_legacy_cand) if p.exists()]
    fp_before = {p: _file_fingerprint(p) for p in protected}

    init_db(test_db)
    synth = _build_tiny_retrain_datasets(tmp_path)
    result = run_retraining(enforce_phiusiil_counts=False, **synth)

    assert "candidate_file" in result
    assert Path(result["candidate_file"]) == tmp_cand_v2g
    assert tmp_cand_v2g.exists(), "Candidate v2g model file was not generated in isolated tmp_path."

    # Record stat and sha256 checksums after running retrain
    for p, before_fp in fp_before.items():
        after_fp = _file_fingerprint(p)
        assert after_fp[1] == before_fp[1], f"CRITICAL: {p.name} mtime was modified by retrain.py!"
        assert after_fp[0] == before_fp[0], f"CRITICAL: {p.name} SHA256 checksum changed after retrain.py!"


# =====================================================================
# 5. STREAMLIT INPUT SCHEME VALIDATION
# =====================================================================
def test_missing_scheme_shows_warning_and_no_verdict(tmp_path, monkeypatch):
    _, models_dir = _isolate_test_env(tmp_path, monkeypatch)
    from app.streamlit_app import (
        MISSING_SCHEME_WARNING,
        has_http_scheme,
        inspect_url_submission,
    )

    class _DummyUI:
        def __init__(self):
            self.warnings = []
            self.verdict_calls = []

        def warning(self, msg, **kwargs):
            self.warnings.append(msg)

        def subheader(self, msg, **kwargs):
            self.verdict_calls.append(("subheader", msg))

        def error(self, msg, **kwargs):
            self.verdict_calls.append(("error", msg))

        def success(self, msg, **kwargs):
            self.verdict_calls.append(("success", msg))

        def metric(self, *args, **kwargs):
            self.verdict_calls.append(("metric", args))

    class _FailIfCalledPipeline:
        def predict_proba(self, df):
            raise AssertionError("predict_proba must not be called for URL without scheme")

    assert not has_http_scheme("google.com/search?q=machine+learning")
    assert not has_http_scheme("ftp://google.com")
    assert has_http_scheme("http://google.com")
    assert has_http_scheme("https://www.google.com/search?q=machine+learning")

    ui = _DummyUI()
    ran_verdict = inspect_url_submission(
        "google.com/search?q=machine+learning",
        pipeline=_FailIfCalledPipeline(),
        feature_names=FEATURE_NAMES,
        active_model_path=models_dir / "model_final.pkl",
        ui=ui,
    )

    assert ran_verdict is False
    assert ui.warnings == [MISSING_SCHEME_WARNING]
    assert ui.verdict_calls == []


# =====================================================================
# 6. CLI URL CHECKER TESTS (src/check_url.py)
# =====================================================================
def test_check_url_matches_app_feature_path(tmp_path, monkeypatch):
    import joblib
    import pandas as pd
    import subprocess

    from src.check_url import evaluate_url, main as check_url_main

    _, models_dir = _isolate_test_env(tmp_path, monkeypatch)
    test_url = "https://www.google.com/search?q=machine+learning"
    model_final = models_dir / "model_final.pkl"
    model_cand = models_dir / "model_candidate_v2g.pkl"
    artifact = joblib.load(model_final)
    feats = extract_url_lexical_features(test_url)
    df_one = pd.DataFrame([feats])[artifact["feature_names"]]
    expected_prob = float(artifact["pipeline"].predict_proba(df_one)[0, 1])
    expected_verdict, expected_label = get_verdict(expected_prob)

    prob, verdict, label = evaluate_url(test_url, model_path=model_final)
    assert prob == expected_prob
    assert verdict == expected_verdict
    assert label == expected_label

    # Verify CLI accepts --model pointing to isolated candidate file
    assert model_cand.exists()
    assert check_url_main([test_url, "--model", str(model_cand)]) == 0

    # Verify CLI rejects missing scheme with no silent normalization
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "src" / "check_url.py"), "google.com/search?q=machine+learning"],
        capture_output=True,
        text=True,
        cwd=str(BASE_DIR),
    )
    assert proc.returncode == 1
    assert "Enter the full URL including http:// or https://" in proc.stderr


# =====================================================================
# 7. UI-LEVEL END-TO-END FLOW WITH STREAMLIT APPTEST
# =====================================================================
def test_analyze_and_submit_report_persists_verdict_and_logs_row(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import OPTION_FINAL

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)

    test_url = "https://google.com/search?q=machine+learning"
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    # Select Final (legacy) for this false-positive report submission flow
    at.sidebar.radio[0].set_value(OPTION_FINAL)
    at.run()

    # Enter full URL and click Analyze URL
    at.text_input[0].input(test_url)
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()

    verdict_errors_before = [e.value for e in at.error]
    verdict_metrics_before = [(m.label, m.value) for m in at.metric]
    assert len(verdict_errors_before) == 1
    assert "VERDICT: PHISHING" in verdict_errors_before[0]
    assert any(label == "Phishing Probability" for label, _ in verdict_metrics_before)

    # Choose Legitimate (0) and click Submit to Review Queue
    [r for r in at.radio if r.label == "Proposed Correction:"][0].set_value("Legitimate (0)")
    [b for b in at.button if b.label == "Submit to Review Queue"][0].click()
    at.run()

    # Verdict text and probability metric must remain unchanged after submitting
    assert [e.value for e in at.error] == verdict_errors_before
    assert [(m.label, m.value) for m in at.metric] == verdict_metrics_before
    assert any("Submitted. The verdict above is unchanged." in s.value for s in at.success)

    # Exactly one new non-demo_seed row must exist with status='pending'
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM review_queue WHERE source != 'demo_seed'"
            ).fetchall()
        ]

    assert len(rows) == 1, f"Expected 1 new row in temporary DB, found {len(rows)}: {rows}"
    assert rows[0]["url"] == test_url
    assert rows[0]["reported_label"] == 0
    assert rows[0]["status"] == "pending"
    assert rows[0]["source"] != "demo_seed"


# =====================================================================
# 8. MODEL SELECTOR OPTIONS & CANDIDATE ISOLATION TESTS
# =====================================================================
def test_model_selector_loads_expected_files_and_preserves_model_final(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tmp_db, models_dir = _isolate_test_env(tmp_path, monkeypatch)
    tmp_final = models_dir / "model_final.pkl"
    tmp_base = models_dir / "model.pkl"
    tmp_cand = models_dir / "model_candidate_v2g.pkl"
    tmp_v2g = models_dir / "model_v2g.pkl"

    from app.streamlit_app import (
        CANDIDATE_SELECTED_CAPTION,
        OPTION_BASE,
        OPTION_CANDIDATE,
        OPTION_FINAL,
        OPTION_V2G,
        V2G_ACTIVE_CAPTION,
        get_model_options,
        resolve_model_choice,
    )

    assert tmp_final.exists()
    assert tmp_cand.exists()
    assert tmp_v2g.exists()

    # Record isolated model_final.pkl mtime and sha256 before
    fp_before = _file_fingerprint(tmp_final)

    # Helper resolution checks
    missing_candidate = tmp_path / "does_not_exist.pkl"
    assert get_model_options(missing_candidate) == [OPTION_V2G, OPTION_FINAL, OPTION_BASE]
    assert get_model_options(tmp_cand) == [OPTION_V2G, OPTION_FINAL, OPTION_BASE, OPTION_CANDIDATE]

    p_v2g, _, is_cand_g = resolve_model_choice(OPTION_V2G, tmp_cand)
    p_final, _, is_cand_f = resolve_model_choice(OPTION_FINAL, tmp_cand)
    p_base, _, is_cand_b = resolve_model_choice(OPTION_BASE, tmp_cand)
    p_cand, _, is_cand_c = resolve_model_choice(OPTION_CANDIDATE, tmp_cand)
    assert p_v2g == tmp_v2g and not is_cand_g
    assert p_final == tmp_final and not is_cand_f
    assert p_base == tmp_base and not is_cand_b
    assert p_cand == tmp_cand and is_cand_c

    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    # Default is model_v2g.pkl with active v2g caption
    assert at.sidebar.radio[0].value == OPTION_V2G
    assert any("**Loaded:** `model_v2g.pkl`" in c.value for c in at.sidebar.caption)
    assert any(V2G_ACTIVE_CAPTION in c.value for c in at.sidebar.caption)

    # Switch to Final (legacy) -> loads model_final.pkl
    at.sidebar.radio[0].set_value(OPTION_FINAL)
    at.run()
    assert any("**Loaded:** `model_final.pkl`" in c.value for c in at.sidebar.caption)

    # Switch to Baseline -> loads model.pkl
    at.sidebar.radio[0].set_value(OPTION_BASE)
    at.run()
    assert any("**Loaded:** `model.pkl`" in c.value for c in at.sidebar.caption)

    # Switch to Candidate -> loads model_candidate_v2g.pkl and shows out-of-sample warning caption
    at.sidebar.radio[0].set_value(OPTION_CANDIDATE)
    at.run()
    assert any("**Loaded:** `model_candidate_v2g.pkl`" in c.value for c in at.sidebar.caption)
    assert any(CANDIDATE_SELECTED_CAPTION in c.value for c in at.sidebar.caption)

    # When candidate file is missing, Candidate option is omitted/disabled with guidance note
    monkeypatch.setenv("PHISHING_CANDIDATE_MODEL_PATH", str(missing_candidate))
    at_missing = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at_missing.run()
    assert OPTION_CANDIDATE not in at_missing.sidebar.radio[0].options
    assert any(r"run src\retrain.py first" in c.value for c in at_missing.sidebar.caption)

    # Confirm model_final.pkl was never modified or overwritten
    fp_after = _file_fingerprint(tmp_final)
    assert fp_after == fp_before


# =====================================================================
# 9. RETRAINING DEDUPLICATION & CONFLICT EXCLUSION TESTS
# =====================================================================
def test_retrain_deduplicates_and_excludes_conflicts(tmp_path, monkeypatch, capsys):
    from src.retrain import deduplicate_approved_rows

    test_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db(test_db)

    # Same URL approved twice with the same label -> keep latest, 1 duplicate removed
    insert_entry(
        url="https://dup-same.com/login",
        confidence=0.80,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        db_path=test_db,
    )
    latest_dup_id = insert_entry(
        url="https://dup-same.com/login",
        confidence=0.82,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        db_path=test_db,
    )

    # Conflicting reviewer labels for the same URL -> warn and exclude completely
    insert_entry(
        url="https://conflict-url.com/path",
        confidence=0.65,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        db_path=test_db,
    )
    insert_entry(
        url="https://conflict-url.com/path",
        confidence=0.65,
        reported_label=0,
        source="user_report",
        status="approved",
        reviewer_label=0,
        db_path=test_db,
    )

    # Unique approved URL -> kept
    insert_entry(
        url="https://unique-legit.com/home",
        confidence=0.55,
        reported_label=0,
        source="user_report",
        status="approved",
        reviewer_label=0,
        db_path=test_db,
    )

    raw_rows = get_approved_for_training(test_db)
    assert len(raw_rows) == 5

    deduped, dups_removed, conflicts = deduplicate_approved_rows(raw_rows)
    captured = capsys.readouterr()

    assert dups_removed == 1
    assert conflicts == ["https://conflict-url.com/path"]
    assert "Conflicting reviewer labels" in captured.out
    assert len(deduped) == 2
    urls_kept = {r["url"]: r for r in deduped}
    assert set(urls_kept.keys()) == {"https://dup-same.com/login", "https://unique-legit.com/home"}
    assert urls_kept["https://dup-same.com/login"]["id"] == latest_dup_id


# =====================================================================
# 10. DUPLICATE SUBMISSION BLOCKED IN UI
# =====================================================================
def test_duplicate_submission_blocked_and_shows_existing_id(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import OPTION_FINAL

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)

    test_url = "https://google.com/search?q=machine+learning"
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    # Select Final (legacy) for this false-positive report submission flow
    at.sidebar.radio[0].set_value(OPTION_FINAL)
    at.run()

    at.text_input[0].input(test_url)
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()

    # First submission inserts 1 row
    [r for r in at.radio if r.label == "Proposed Correction:"][0].set_value("Legitimate (0)")
    [b for b in at.button if b.label == "Submit to Review Queue"][0].click()
    at.run()

    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        rows_after_first = [
            dict(r) for r in conn.execute("SELECT * FROM review_queue WHERE source != 'demo_seed'").fetchall()
        ]
    assert len(rows_after_first) == 1
    first_id = rows_after_first[0]["id"]

    # Second submission for the same URL (still pending) is blocked and shows existing ID
    [b for b in at.button if b.label == "Submit to Review Queue"][0].click()
    at.run()

    expected_msg = f"This URL is already in the review queue (ID #{first_id})"
    assert any(expected_msg in i.value for i in at.info), f"Expected '{expected_msg}' in {[i.value for i in at.info]}"

    with sqlite3.connect(str(tmp_db)) as conn:
        rows_after_second = conn.execute("SELECT * FROM review_queue WHERE source != 'demo_seed'").fetchall()
    assert len(rows_after_second) == 1

    # Approve the row and confirm an approved row also blocks re-submission
    from src.db import update_review_status
    update_review_status(first_id, status="approved", reviewer_label=0, db_path=tmp_db)
    [b for b in at.button if b.label == "Submit to Review Queue"][0].click()
    at.run()
    assert any(expected_msg in i.value for i in at.info)

    with sqlite3.connect(str(tmp_db)) as conn:
        rows_after_approved = conn.execute("SELECT * FROM review_queue WHERE source != 'demo_seed'").fetchall()
    assert len(rows_after_approved) == 1


# =====================================================================
# 11. REVIEWER ACTION TERMINAL DEFAULTS & TABLE SCHEMA
# =====================================================================
def test_reviewer_terminal_requires_explicit_id_and_decision(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db(tmp_db)
    insert_entry("https://queue-item-one.example/", 0.51, reported_label=1, source="user_report", status="pending", db_path=tmp_db)
    insert_entry("https://queue-item-two.example/", 0.52, reported_label=0, source="user_report", status="pending", db_path=tmp_db)

    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    # Queue table includes reviewer_label column
    assert len(at.dataframe) == 1
    assert "reviewer_label" in at.dataframe[0].value.columns

    # Both Record ID and Reviewer Decision default to None (no pre-selected action)
    id_box = [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0]
    dec_box = [sb for sb in at.selectbox if sb.label == "Reviewer Decision:"][0]
    assert id_box.value is None
    assert dec_box.value is None

    # Clicking Commit with neither selected does nothing
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM review_queue ORDER BY id ASC").fetchall()]
    assert all(r["status"] == "pending" and r["reviewer_label"] is None for r in rows)

    # Selecting only ID (without decision) still does nothing
    target_id = rows[0]["id"]
    [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0].set_value(target_id)
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        row_mid = dict(conn.execute("SELECT * FROM review_queue WHERE id = ?", (target_id,)).fetchone())
    assert row_mid["status"] == "pending" and row_mid["reviewer_label"] is None

    # Selecting ID and Decision WITHOUT reviewer name / evidence blocks approval
    [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0].set_value(target_id)
    [sb for sb in at.selectbox if sb.label == "Reviewer Decision:"][0].set_value("Approve as Legitimate (0)")
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()
    assert any("Evidence Note are required" in e.value for e in at.error)
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        row_req = dict(conn.execute("SELECT * FROM review_queue WHERE id = ?", (target_id,)).fetchone())
    assert row_req["status"] == "pending"

    # Choosing "Other" with a short note (< 15 chars) is rejected cleanly
    [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0].set_value(target_id)
    [sb for sb in at.selectbox if sb.label == "Reviewer Decision:"][0].set_value("Approve as Legitimate (0)")
    [sb for sb in at.selectbox if sb.label == "Evidence type:"][0].set_value("Other")
    [ti for ti in at.text_input if ti.label == "Reviewer Name (required for approval):"][0].input("Akanksha")
    [ti for ti in at.text_input if ti.label == "Evidence Note (required for approval):"][0].input("too short")
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()
    assert any("at least 15 characters" in e.value for e in at.error)
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        row_short = dict(conn.execute("SELECT * FROM review_queue WHERE id = ?", (target_id,)).fetchone())
    assert row_short["status"] == "pending"

    # Filling Reviewer Name, Evidence type, and Evidence Note commits the approval cleanly
    [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0].set_value(target_id)
    [sb for sb in at.selectbox if sb.label == "Reviewer Decision:"][0].set_value("Approve as Legitimate (0)")
    [sb for sb in at.selectbox if sb.label == "Evidence type:"][0].set_value("Official company site")
    [ti for ti in at.text_input if ti.label == "Reviewer Name (required for approval):"][0].input("Akanksha")
    [ti for ti in at.text_input if ti.label == "Evidence Note (required for approval):"][0].input("official site of the company")
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        row_after = dict(conn.execute("SELECT * FROM review_queue WHERE id = ?", (target_id,)).fetchone())
    assert row_after["status"] == "approved"
    assert row_after["reviewer_label"] == 0
    assert row_after["reviewer_name"] == "Akanksha"
    assert row_after["evidence_type"] == "Official company site"
    assert row_after["evidence"] == "official site of the company"


# =====================================================================
# 12. ARCHIVE ROW (SOFT DELETE) & RETRAIN EXCLUSION TESTS
# =====================================================================
def test_archive_row_soft_deletes_and_hides_by_default(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    tmp_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db(tmp_db)
    insert_entry("https://archive-one.example/", 0.51, reported_label=1, source="user_report", status="pending", db_path=tmp_db)
    insert_entry("https://archive-two.example/", 0.52, reported_label=0, source="user_report", status="pending", db_path=tmp_db)

    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    initial_ids = at.dataframe[0].value["id"].tolist()
    assert len(initial_ids) == 2
    target_id = int(initial_ids[0])

    # Archive the first row
    [sb for sb in at.selectbox if sb.label == "Select Record ID to Review:"][0].set_value(target_id)
    [sb for sb in at.selectbox if sb.label == "Reviewer Decision:"][0].set_value("Archive row")
    [b for b in at.button if b.label == "Commit Decision"][0].click()
    at.run()

    # Row must still exist in SQLite with status='archived' (soft delete)
    with sqlite3.connect(str(tmp_db)) as conn:
        conn.row_factory = sqlite3.Row
        all_rows = [dict(r) for r in conn.execute("SELECT * FROM review_queue ORDER BY id ASC").fetchall()]
    assert len(all_rows) == 2
    archived_row = [r for r in all_rows if r["id"] == target_id][0]
    assert archived_row["status"] == "archived"

    # Hidden by default when Show archived is unchecked (both pending and All)
    visible_ids_default = at.dataframe[0].value["id"].tolist()
    assert target_id not in visible_ids_default

    [sb for sb in at.selectbox if sb.label == "Filter Queue by Status:"][0].set_value("All")
    at.run()
    visible_ids_all_hidden = at.dataframe[0].value["id"].tolist()
    assert target_id not in visible_ids_all_hidden

    # Checking "Show archived" reveals the archived row
    [cb for cb in at.checkbox if cb.label == "Show archived"][0].set_value(True)
    at.run()
    visible_ids_shown = at.dataframe[0].value["id"].tolist()
    assert target_id in visible_ids_shown


def test_retrain_ignores_archived_rows(tmp_path, monkeypatch):
    from src.retrain import deduplicate_approved_rows

    test_db, _ = _isolate_test_env(tmp_path, monkeypatch)
    init_db(test_db)

    insert_entry(
        url="https://approved-active.com/login",
        confidence=0.80,
        reported_label=1,
        source="user_report",
        status="approved",
        reviewer_label=1,
        db_path=test_db,
    )
    insert_entry(
        url="https://archived-entry.com/home",
        confidence=0.75,
        reported_label=0,
        source="user_report",
        status="archived",
        reviewer_label=0,
        db_path=test_db,
    )

    eligible = get_approved_for_training(test_db)
    assert [r["url"] for r in eligible] == ["https://approved-active.com/login"]

    # Even if an archived row dict is passed directly, deduplicate_approved_rows ignores it
    synthetic = eligible + [{"id": 99, "url": "https://archived-entry.com/home", "status": "archived", "reviewer_label": 0}]
    deduped, _, _ = deduplicate_approved_rows(synthetic)
    assert [r["url"] for r in deduped] == ["https://approved-active.com/login"]


# =====================================================================
# 13. CANDIDATE MODEL CACHE INVALIDATION ON MTIME CHANGE
# =====================================================================
def test_candidate_loader_reloads_when_mtime_changes(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from app.streamlit_app import OPTION_CANDIDATE, load_model_artifact

    _, models_dir = _isolate_test_env(tmp_path, monkeypatch, copy_candidate=False)
    tmp_cand = models_dir / "model_candidate_v2g.pkl"

    # v1: copy model_v2g.pkl to tmp_cand
    shutil.copyfile(models_dir / "model_v2g.pkl", tmp_cand)
    t1 = 1_700_000_000.0
    os.utime(tmp_cand, (t1, t1))

    art_v1 = load_model_artifact(tmp_cand)
    assert art_v1["model_name"] == "XGBoost_v2g_CanonV3_Mix_Aug_QueryW20"

    # Verify UI loads v1, displays Last modified, and scores with v1
    test_url = "https://www.google.com/search?q=machine+learning"
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(OPTION_CANDIDATE)
    at.run()
    captions_v1 = [c.value for c in at.sidebar.caption]
    assert any("**Last modified:**" in c for c in captions_v1)
    mtime_cap_v1 = [c for c in captions_v1 if "**Last modified:**" in c][0]

    at.text_input[0].input(test_url)
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    prob_v1 = [m.value for m in at.metric if m.label == "Phishing Probability"][0]

    # v2: overwrite tmp_cand with baseline model.pkl and advance mtime
    shutil.copyfile(models_dir / "model.pkl", tmp_cand)
    t2 = t1 + 10.0
    os.utime(tmp_cand, (t2, t2))

    # Direct loader returns new model artifact without clearing cache
    art_v2 = load_model_artifact(tmp_cand)
    assert art_v2["model_name"] != art_v1["model_name"]

    # UI picks up updated mtime and new model score on re-run without restart
    at.run()
    captions_v2 = [c.value for c in at.sidebar.caption]
    mtime_cap_v2 = [c for c in captions_v2 if "**Last modified:**" in c][0]
    assert mtime_cap_v2 != mtime_cap_v1

    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    prob_v2 = [m.value for m in at.metric if m.label == "Phishing Probability"][0]
    assert prob_v2 != prob_v1


# =====================================================================
# 14. REAL PROJECT ARTIFACTS INVARIANCE DURING RETRAIN SUITE
# =====================================================================
def test_real_project_artifacts_unchanged_by_retrain_suite(tmp_path, monkeypatch, capsys):
    real_files = [
        MODEL_V2G_FILE,
        MODEL_CANDIDATE_FILE,
        MODEL_FINAL_FILE,
        REAL_MODEL_BASE_FILE,
        DB_PATH,
    ]
    if MODEL_CANDIDATE_V2G_FILE.exists():
        real_files.append(MODEL_CANDIDATE_V2G_FILE)
    for p in real_files:
        assert p.exists(), f"Missing real artifact: {p}"

    before = {p: _file_fingerprint(p) for p in real_files}

    # Exercise all suite parts that invoke retrain / DB / deduplication in isolated subdirs
    test_demo_seed_exclusion(tmp_path / "sub_seed", monkeypatch)
    test_retrain_does_not_touch_model_final(tmp_path / "sub_retrain", monkeypatch)
    test_retrain_deduplicates_and_excludes_conflicts(tmp_path / "sub_dedup", monkeypatch, capsys)
    test_retrain_ignores_archived_rows(tmp_path / "sub_archive", monkeypatch)

    after = {p: _file_fingerprint(p) for p in real_files}
    for p in real_files:
        assert after[p][0] == before[p][0], f"SHA-256 changed on real file {p}!"
        assert after[p][1] == before[p][1], f"mtime changed on real file {p}!"
