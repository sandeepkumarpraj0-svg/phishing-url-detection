"""
Phase 8 Integration Tests: v2g Default Model, features_v3 Extractor, Captions,
Dynamic Known Limits, Model Card Generator, Model File Invariance, and data/locked Guard.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.build_model_card_v2g import generate_model_card_v2g
from src.db import init_db, insert_entry
from src.features import extract_url_lexical_features
from src.features_v3 import extract_url_lexical_features_v3
from src.retrain import run_retraining


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stage_models(tmp_path: Path, monkeypatch, include_v2g_candidate: bool = True) -> Path:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("model_v2g.pkl", "model_final.pkl", "model.pkl", "model_candidate.pkl"):
        src = BASE_DIR / "models" / fname
        if src.exists():
            shutil.copyfile(src, models_dir / fname)
    if include_v2g_candidate:
        v2g_cand = BASE_DIR / "models" / "model_candidate_v2g.pkl"
        shutil.copyfile(v2g_cand if v2g_cand.exists() else (BASE_DIR / "models" / "model_v2g.pkl"), models_dir / "model_candidate_v2g.pkl")
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_path / "review_queue.db"))
    return models_dir


def test_v2g_selector_loads_right_file_and_extractor(tmp_path, monkeypatch):
    from app.streamlit_app import (
        CANDIDATE_UNAVAILABLE_NOTE,
        OPTION_BASE,
        OPTION_CANDIDATE,
        OPTION_FINAL,
        OPTION_V2G,
        compute_url_analysis,
        get_active_candidate_path,
        get_model_options,
        resolve_model_runtime,
    )

    models_dir = _stage_models(tmp_path, monkeypatch, include_v2g_candidate=True)
    cand_path = models_dir / "model_candidate_v2g.pkl"
    legacy_cand_path = models_dir / "model_candidate.pkl"
    assert legacy_cand_path.exists()

    # Legacy candidate MUST NOT be loadable even if explicitly targeted via env override
    monkeypatch.setenv("PHISHING_CANDIDATE_MODEL_PATH", str(legacy_cand_path))
    assert get_active_candidate_path() == cand_path
    monkeypatch.delenv("PHISHING_CANDIDATE_MODEL_PATH")

    options = get_model_options(cand_path)
    assert options[0] == OPTION_V2G
    assert options == [OPTION_V2G, OPTION_FINAL, OPTION_BASE, OPTION_CANDIDATE]

    expected = {
        OPTION_V2G: (models_dir / "model_v2g.pkl", False, True, extract_url_lexical_features_v3),
        OPTION_FINAL: (models_dir / "model_final.pkl", False, False, extract_url_lexical_features),
        OPTION_BASE: (models_dir / "model.pkl", False, False, extract_url_lexical_features),
        OPTION_CANDIDATE: (cand_path, True, True, extract_url_lexical_features_v3),
    }

    for opt, (exp_path, exp_cand, exp_v2g, exp_ext) in expected.items():
        path, _, is_cand, is_v2g, ext_fn = resolve_model_runtime(opt, cand_path)
        assert path == exp_path
        assert is_cand is exp_cand
        assert is_v2g is exp_v2g
        assert ext_fn is exp_ext

    # When ONLY legacy model_candidate.pkl exists (no model_candidate_v2g.pkl), Candidate option is disabled
    models_no_v2g_cand = _stage_models(tmp_path / "only_legacy", monkeypatch, include_v2g_candidate=False)
    assert (models_no_v2g_cand / "model_candidate.pkl").exists()
    assert not (models_no_v2g_cand / "model_candidate_v2g.pkl").exists()
    assert get_model_options() == [OPTION_V2G, OPTION_FINAL, OPTION_BASE]
    assert r"run src\retrain.py first" in CANDIDATE_UNAVAILABLE_NOTE

    # Restore models_dir env var for remaining feature assertions
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))

    # Verify v2g ignores query string, fragment, leading www., and trailing '/' while preserving has_https & SHAP
    art_v2g = joblib.load(models_dir / "model_v2g.pkl")
    pipe_v2g = art_v2g["pipeline"]
    fnames_v2g = art_v2g["feature_names"]
    a1 = compute_url_analysis(
        "https://google.com/search?q=machine+learning&utm=1#top",
        pipe_v2g,
        fnames_v2g,
        models_dir / "model_v2g.pkl",
        feature_extractor=extract_url_lexical_features_v3,
    )
    a2 = compute_url_analysis(
        "https://www.google.com/search",
        pipe_v2g,
        fnames_v2g,
        models_dir / "model_v2g.pkl",
        feature_extractor=extract_url_lexical_features_v3,
    )
    assert a1["prob_phish"] == a2["prob_phish"]
    assert a1["top_positive"] == a2["top_positive"]
    assert a1["top_negative"] == a2["top_negative"]

    # Homepage variant invariance under v2g
    h1 = compute_url_analysis(
        "https://www.example.org/?noredirect=1#sec",
        pipe_v2g,
        fnames_v2g,
        models_dir / "model_v2g.pkl",
        feature_extractor=extract_url_lexical_features_v3,
    )
    h2 = compute_url_analysis(
        "https://example.org",
        pipe_v2g,
        fnames_v2g,
        models_dir / "model_v2g.pkl",
        feature_extractor=extract_url_lexical_features_v3,
    )
    assert h1["prob_phish"] == h2["prob_phish"]


def test_v2g_ui_default_caption_known_limits_and_scheme_check(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import (
        MISSING_SCHEME_WARNING,
        OPTION_BASE,
        OPTION_V2G,
        V2G_ACTIVE_CAPTION,
    )

    _stage_models(tmp_path, monkeypatch)
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    assert at.sidebar.radio[0].value == OPTION_V2G
    assert any(V2G_ACTIVE_CAPTION in c.value for c in at.sidebar.caption)
    assert any(V2G_ACTIVE_CAPTION in c.value for c in at.caption)

    # Known Limits box shows saved locked-test numbers (never hand-typed stale CV headline numbers)
    warnings_text = "\n".join(w.value for w in at.warning)
    for token in (
        "87.50%",
        "9.97%",
        "15.91%",
        "17.39%",
        "indicative only: 21 domains",
        "1501-2000",
        "0.40 <= P <= 0.60",
        "web.whatsapp.com",
        "35.05%",
        "84.09%",
    ):
        assert token in warnings_text, f"Expected {token!r} in Known Limits notice"

    # Switching away from v2g removes the v2g caption
    at.sidebar.radio[0].set_value(OPTION_BASE)
    at.run()
    assert not any(V2G_ACTIVE_CAPTION in c.value for c in at.sidebar.caption)
    assert not any(V2G_ACTIVE_CAPTION in c.value for c in at.caption)

    # Scheme check still blocks schemeless URLs without verdict
    at.sidebar.radio[0].set_value(OPTION_V2G)
    at.run()
    at.text_input[0].input("example.com/search?q=1")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()
    assert any(MISSING_SCHEME_WARNING in w.value for w in at.warning)
    assert len(at.metric) == 4  # only the 4 Tab 3 summary metrics, no verdict probability metric


def test_no_unauthorized_script_mentions_data_locked():
    allowed = {
        "collect_query_urls.py",
        "collect_legit_urls.py",
        "build_locked_test.py",
        "phase7_locked_eval.py",
    }
    offenders = []
    for folder in ("src", "app"):
        root = BASE_DIR / folder
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            if py_file.name in allowed:
                continue
            text = py_file.read_text(encoding="utf-8", errors="ignore").lower()
            if "data/locked" in text or "data\\locked" in text:
                offenders.append(str(py_file.relative_to(BASE_DIR)))
    assert offenders == [], f"Unauthorized script mentions data/locked: {offenders}"


def test_model_files_unchanged_sha256_and_model_card_generation(tmp_path):
    pkl_files = sorted((BASE_DIR / "models").glob("*.pkl"))
    assert len(pkl_files) >= 4
    before = {p: _sha256(p) for p in pkl_files}

    tmp_card = tmp_path / "MODEL_CARD_v2g.md"
    generate_model_card_v2g(output_md=tmp_card)
    card_txt = tmp_card.read_text(encoding="utf-8")
    for required_piece in ("CC BY 4.0", "anti-phishing research use only", "features_v3.py", "87.50%", "9.97%", "15.91%", "17.39%", "indicative only", "35.05%", "84.09%"):
        assert required_piece in card_txt

    after = {p: _sha256(p) for p in pkl_files}
    assert after == before


def test_retrain_v2g_synthetic_and_app_legacy_candidate_blocked(tmp_path, monkeypatch, capsys):
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import (
        CANDIDATE_SELECTED_CAPTION,
        OPTION_CANDIDATE,
    )

    models_dir = _stage_models(tmp_path, monkeypatch, include_v2g_candidate=False)
    v2g_path = models_dir / "model_v2g.pkl"
    legacy_cand_path = models_dir / "model_candidate.pkl"
    assert legacy_cand_path.exists()
    assert not (models_dir / "model_candidate_v2g.pkl").exists()

    v2g_sha_before = _sha256(v2g_path)
    legacy_sha_before = _sha256(legacy_cand_path)

    # Confirm UI disables Candidate when only legacy model_candidate.pkl is present
    at_legacy_only = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at_legacy_only.run()
    assert OPTION_CANDIDATE not in at_legacy_only.sidebar.radio[0].options
    assert any(r"run src\retrain.py first" in c.value for c in at_legacy_only.sidebar.caption)

    # Seed isolated review DB with approved, demo_seed, archived, and conflicting rows
    db_path = tmp_path / "review_queue.db"
    init_db(db_path)
    insert_entry("https://demo-ignored.com/", 0.5, 1, source="demo_seed", status="approved", reviewer_label=1, db_path=db_path)
    insert_entry("https://archived-ignored.com/", 0.5, 1, source="user_report", status="archived", reviewer_label=1, db_path=db_path)
    insert_entry("https://conflict.org/p", 0.5, 1, source="user_report", status="approved", reviewer_label=1, db_path=db_path)
    insert_entry("https://conflict.org/p", 0.5, 0, source="user_report", status="approved", reviewer_label=0, db_path=db_path)
    insert_entry("https://approved-legit.org/docs", 0.55, 0, source="user_report", status="approved", reviewer_label=0, db_path=db_path)
    insert_entry("http://approved-phish.xyz/login", 0.52, 1, source="user_report", status="approved", reviewer_label=1, db_path=db_path)

    # Build tiny synthetic PhreshPhish/PhiUSIIL/dev datasets (NO locked data)
    train_pq = tmp_path / "train.parquet"
    test_pq = tmp_path / "test.parquet"
    pd.DataFrame(
        [{"url": f"https://www.good-{i}.com/p/{i}", "label": "benign", "target": "n", "date": f"2025-01-{i+1:02d}"} for i in range(10)]
        + [{"url": f"http://bad-{i}.xyz/login?id={i}", "label": "phish", "target": "b", "date": f"2025-01-{i+1:02d}"} for i in range(10)]
    ).to_parquet(train_pq, index=False)
    pd.DataFrame(
        [
            {"url": "https://unseen-test.org/home", "label": "benign", "target": "n", "date": "2025-02-01"},
            {"url": "http://unseen-phish.top/auth", "label": "phish", "target": "b", "date": "2025-02-02"},
        ]
    ).to_parquet(test_pq, index=False)

    phi_csv = tmp_path / "phi.csv"
    pd.DataFrame(
        [{"URL": f"https://www.phi-g-{i}.com", "label": 1} for i in range(6)]
        + [{"URL": f"http://phi-b-{i}.xyz/", "label": 0} for i in range(6)]
    ).to_csv(phi_csv, index=False)

    dev_csv = tmp_path / "dev.csv"
    pd.DataFrame(
        [
            {"url": "https://dev-h.net/", "label": 0, "sub_type": "legit_homepage", "domain": "dev-h.net"},
            {"url": "https://dev-d.org/a/b", "label": 0, "sub_type": "legit_deep_path", "domain": "dev-d.org"},
            {"url": "http://dev-p.icu/login", "label": 1, "sub_type": "phishing", "domain": "dev-p.icu"},
        ]
    ).to_csv(dev_csv, index=False)

    q_tr_csv = tmp_path / "q_tr.csv"
    pd.DataFrame(
        [{"url": "https://q-tr.com/s?q=1", "source_domain": "q-tr.com", "rank": 10, "fetched_date": "2026-11-28"}]
    ).to_csv(q_tr_csv, index=False)
    q_dv_csv = tmp_path / "q_dv.csv"
    pd.DataFrame(
        [{"url": "https://q-dv.io/s?q=1", "source_domain": "q-dv.io", "rank": 1001, "fetched_date": "2026-11-28"}]
    ).to_csv(q_dv_csv, index=False)

    res = run_retraining(
        db_path=db_path,
        train_parquet=train_pq,
        test_parquet=test_pq,
        phiusiil_csv=phi_csv,
        dev_csv=dev_csv,
        query_train_csv=q_tr_csv,
        query_dev_csv=q_dv_csv,
        enforce_phiusiil_counts=False,
    )
    out_txt = capsys.readouterr().out

    cand_v2g_path = models_dir / "model_candidate_v2g.pkl"
    assert Path(res["candidate_file"]) == cand_v2g_path
    assert cand_v2g_path.exists()
    assert res["approved_count"] == 2
    assert res["metadata"]["sample_weights"]["approved_feedback"] == 20.0
    assert res["metadata"]["extractor"] == "features_v3.py"
    assert "SIDE-BY-SIDE COMPARISON: v2g VS CANDIDATE" in out_txt
    assert "Dev Phishing Recall" in out_txt
    assert "PhreshPhish Disjoint F1" in out_txt

    # Base v2g and legacy candidate hashes strictly unchanged
    assert _sha256(v2g_path) == v2g_sha_before
    assert _sha256(legacy_cand_path) == legacy_sha_before

    # Now UI loads model_candidate_v2g.pkl and keeps out-of-sample warning caption
    at_after = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at_after.run()
    assert OPTION_CANDIDATE in at_after.sidebar.radio[0].options
    at_after.sidebar.radio[0].set_value(OPTION_CANDIDATE)
    at_after.run()
    assert any("**Loaded:** `model_candidate_v2g.pkl`" in c.value for c in at_after.sidebar.caption)
    assert any(CANDIDATE_SELECTED_CAPTION in c.value for c in at_after.sidebar.caption)


def _write_tiny_synthetic_model(path: Path, feature_names: list[str], model_name: str, bias: int) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    rng = np.random.default_rng(42 + bias)
    X = pd.DataFrame(rng.uniform(0, 10, size=(20, len(feature_names))), columns=feature_names)
    y = np.array(([0, 1] * 10), dtype=int)
    if bias > 0:
        # Bias slightly differently per model so compare_all_models shows distinct model scores
        X.iloc[1::2, 0] += float(bias)
    clf = XGBClassifier(n_estimators=2, max_depth=2, random_state=42 + bias, eval_metric="logloss")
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


def test_ui_improvements_with_tiny_synthetic_models(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app.streamlit_app import (
        OPTION_BASE,
        OPTION_CANDIDATE,
        OPTION_FINAL,
        OPTION_V2G,
        compare_all_models_for_url,
        render_analysis_result,
    )
    from src.features import FEATURE_NAMES
    from src.features_v3 import FEATURE_NAMES_V3

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_path / "review_queue.db"))

    _write_tiny_synthetic_model(models_dir / "model_v2g.pkl", FEATURE_NAMES_V3, "synth_v2g", bias=0)
    _write_tiny_synthetic_model(models_dir / "model_final.pkl", FEATURE_NAMES, "synth_final", bias=5)
    _write_tiny_synthetic_model(models_dir / "model.pkl", FEATURE_NAMES, "synth_base", bias=10)
    _write_tiny_synthetic_model(models_dir / "model_candidate_v2g.pkl", FEATURE_NAMES_V3, "synth_cand_v2g", bias=15)

    # 1. Compare helper uses v3 for v2g/Candidate (invariant to query) and raw features for Final/Baseline
    r_q1 = compare_all_models_for_url("https://www.google.com/search?q=alpha", models_dir / "model_candidate_v2g.pkl")
    r_q2 = compare_all_models_for_url("https://www.google.com/search?q=completely+different+query&id=99999", models_dir / "model_candidate_v2g.pkl")
    map_q1 = {r["Model"]: r for r in r_q1}
    map_q2 = {r["Model"]: r for r in r_q2}
    assert set(map_q1.keys()) == {OPTION_V2G, OPTION_FINAL, OPTION_BASE, OPTION_CANDIDATE}
    assert map_q1[OPTION_V2G]["prob_raw"] == map_q2[OPTION_V2G]["prob_raw"]
    assert map_q1[OPTION_CANDIDATE]["prob_raw"] == map_q2[OPTION_CANDIDATE]["prob_raw"]

    # 2. AppTest: sidebar expander, Known limits query-blind line, Compare all models expander, and auto-recompute on model change
    at = AppTest.from_file(str(BASE_DIR / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()

    sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert any(exp.label == "What are these models?" for exp in at.sidebar.expander)
    assert "Different models give different scores for the same URL because they were trained on different data." in sidebar_md
    assert "blind to query/www./trailing slash" in sidebar_md
    assert "PhiUSIIL + 600 fresh URLs" in sidebar_md
    assert "PhiUSIIL only" in sidebar_md
    assert "reviewer-approved feedback, not promoted" in sidebar_md

    warnings_text = "\n".join(w.value for w in at.warning)
    assert "v2g ignores the query string and fragment, so content hidden in the query is not seen (for example two different Google search queries receive the same score)" in warnings_text

    # Analyze URL under default v2g
    at.text_input[0].input("https://www.example.com/search?q=test123")
    [b for b in at.button if b.label == "Analyze URL"][0].click()
    at.run()

    assert any("**Loaded:** `model_v2g.pkl`" in c.value for c in at.sidebar.caption)
    assert any("Engine: `model_v2g.pkl`" in c.value for c in at.caption)
    assert any(exp.label == "Compare all models" for exp in at.expander)
    assert len(at.table) == 1
    assert len(at.table[0].value) == 4
    assert any("anecdote, not a rate" in c.value for c in at.caption)

    # Switch active model AFTER an analysis -> recomputes automatically so displayed Engine matches selected model
    at.sidebar.radio[0].set_value(OPTION_FINAL)
    at.run()
    assert any("**Loaded:** `model_final.pkl`" in c.value for c in at.sidebar.caption)
    assert any("Engine: `model_final.pkl`" in c.value for c in at.caption)
    assert not any("Engine: `model_v2g.pkl`" in c.value for c in at.caption)

    # 3. Direct render guard check: if a stale analysis dict is ever passed cleanly, mismatch notice prints
    class _SpyUI:
        def __init__(self):
            self.warnings = []
            self.captions = []
        def markdown(self, *a, **kw): pass
        def subheader(self, *a, **kw): pass
        def warning(self, msg, **kw): self.warnings.append(msg)
        def error(self, *a, **kw): pass
        def success(self, *a, **kw): pass
        def metric(self, *a, **kw): pass
        def caption(self, msg, **kw): self.captions.append(msg)
        def progress(self, *a, **kw): pass
        def info(self, *a, **kw): pass
        def write(self, *a, **kw): pass
        def columns(self, n):
            class _Ctx:
                def __enter__(self_inner): return self
                def __exit__(self_inner, *a): return False
            return [_Ctx() for _ in range(len(n) if isinstance(n, list) else n)]
        def expander(self, *a, **kw):
            class _Ctx:
                def __enter__(self_inner): return self
                def __exit__(self_inner, *a): return False
            return _Ctx()
        def form(self, *a, **kw):
            return self.expander()
        def radio(self, *a, **kw): return "Phishing (1)"
        def text_input(self, *a, **kw): return ""
        def form_submit_button(self, *a, **kw): return False

    spy = _SpyUI()
    stale_analysis = {
        "url": "https://example.org/",
        "prob_phish": 0.15,
        "verdict": "Legitimate",
        "pred_label": 0,
        "model_name": "model_v2g.pkl",
        "model_choice": OPTION_V2G,
        "top_positive": [],
        "top_negative": [],
    }
    render_analysis_result(stale_analysis, ui=spy, current_model_choice=OPTION_FINAL)
    assert any(f"Result is from {OPTION_V2G}; press Analyze URL to refresh" in w for w in spy.warnings)


