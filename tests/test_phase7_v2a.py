"""
Unit tests for src/phase7_v2a.py (tiny synthetic data in temporary folders).
Uses PHISHING_MODELS_DIR and PHISHING_DB_PATH temporary folders; never touches
real models/, reports/, or data/feedback/.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.phase7_v2a import compute_base_rate_precisions, run_phase7_v2a


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase7_v2a_synthetic_pipeline_isolated(tmp_path, monkeypatch):
    # Stage isolated models & DB directories
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    real_base = BASE_DIR / "models" / "model.pkl"
    real_final = BASE_DIR / "models" / "model_final.pkl"
    real_cand = BASE_DIR / "models" / "model_candidate.pkl"
    real_db = BASE_DIR / "data" / "feedback" / "review_queue.db"

    sha_before = {p: _sha256(p) for p in (real_base, real_final, real_cand, real_db) if p.exists()}

    shutil.copyfile(real_base, models_dir / "model.pkl")
    shutil.copyfile(real_final, models_dir / "model_final.pkl")

    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_path / "review_queue.db"))

    # Synthetic PhreshPhish train (20 valid + 1 malformed bracketed URL that raises in features.py)
    train_rows = []
    for i in range(10):
        train_rows.append(
            {
                "url": f"https://www.benign-site-{i}.com/article/{i}",
                "label": "benign",
                "target": "none",
                "date": f"2025-01-{i+1:02d}",
            }
        )
        train_rows.append(
            {
                "url": f"http://phish-login-{i}.xyz/verify/account?id={i}",
                "label": "phish",
                "target": "bank",
                "date": f"2025-01-{i+1:02d}",
            }
        )
    train_rows.append(
        {
            "url": "https://npaiaajvaxrjmmhagh.vi rpmoj .cn]/bad",
            "label": "phish",
            "target": "bank",
            "date": "2025-01-15",
        }
    )

    test_rows = [
        {"url": "https://www.new-benign-1.org/news/today", "label": "benign", "target": "none", "date": "2025-02-01"},
        {"url": "https://www.new-benign-2.org/about", "label": "benign", "target": "none", "date": "2025-02-02"},
        {"url": "http://new-phish-1.top/signin", "label": "phish", "target": "pay", "date": "2025-02-03"},
        {"url": "http://new-phish-2.top/update", "label": "phish", "target": "pay", "date": "2025-02-04"},
    ]

    train_pq = tmp_path / "train_urls.parquet"
    test_pq = tmp_path / "test_urls.parquet"
    pd.DataFrame(train_rows).to_parquet(train_pq, index=False)
    pd.DataFrame(test_rows).to_parquet(test_pq, index=False)

    # Synthetic PhiUSIIL CSV (label=1 legitimate, label=0 phishing)
    phi_csv = tmp_path / "phiusiil.csv"
    pd.DataFrame(
        [
            {"URL": "https://www.example1.com", "label": 1},
            {"URL": "https://www.example2.org", "label": 1},
            {"URL": "http://scam-portal.xyz/login", "label": 0},
            {"URL": "http://192.168.1.5/bank", "label": 0},
        ]
    ).to_csv(phi_csv, index=False)

    # Synthetic fresh CSV (includes one domain overlapping PhreshPhish train and unseen domains)
    fresh_csv = tmp_path / "fresh.csv"
    pd.DataFrame(
        [
            {"url": "https://benign-site-0.com/", "label": 0, "sub_type": "legit_homepage", "domain": "benign-site-0.com"},
            {"url": "https://unseen-home.net/", "label": 0, "sub_type": "legit_homepage", "domain": "unseen-home.net"},
            {"url": "https://unseen-deep.org/docs/page", "label": 0, "sub_type": "legit_deep_path", "domain": "unseen-deep.org"},
            {"url": "http://unseen-phish.icu/login", "label": 1, "sub_type": "phishing", "domain": "unseen-phish.icu"},
        ]
    ).to_csv(fresh_csv, index=False)

    out_json = tmp_path / "phase7_v2a_results.json"

    res = run_phase7_v2a(
        train_parquet=train_pq,
        test_parquet=test_pq,
        phiusiil_csv=phi_csv,
        fresh_csv=fresh_csv,
        output_json=out_json,
        enforce_phiusiil_counts=False,
    )

    assert (models_dir / "model_v2a.pkl").exists()
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))

    # Malformed URL dropped & counted
    assert loaded["data_summary"]["phreshphish_train_dropped"]["dropped_total"] == 1
    assert loaded["data_summary"]["phreshphish_train_dropped"]["dropped_by_label"] == {"benign": 0, "phish": 1}
    assert set(loaded["phreshphish_test_comparison"].keys()) == {"model_v2a", "model.pkl", "model_final.pkl"}
    assert loaded["phiusiil_all_v2a"]["count"] == 4
    assert loaded["fresh_600_v2a"]["full_set"]["sizes"]["total"] == 4
    assert loaded["fresh_600_v2a"]["unseen_domain_subset_not_in_phreshphish_train"]["sizes"]["total"] == 3
    assert set(loaded["format_grid_v2a"].keys()) == {"https://d/", "https://d", "https://www.d/", "https://www.d"}
    assert len(loaded["base_rate_precision_calculations_v2a"]) == 3
    assert len(loaded["anecdote_urls"]) == 6
    assert isinstance(loaded["top_8_features_by_gain_v2a"], list)

    # Check exact base-rate precision formula
    brs = compute_base_rate_precisions(tpr=0.90, fpr=0.02, base_rates=[0.01])
    expected_prec = (0.90 * 0.01) / (0.90 * 0.01 + 0.02 * 0.99)
    assert abs(brs[0]["calculated_precision"] - expected_prec) < 1e-5

    # Ensure no real models or DB were touched
    for p, h in sha_before.items():
        assert _sha256(p) == h
