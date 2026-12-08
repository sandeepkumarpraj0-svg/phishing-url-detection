"""
Unit and synthetic integration tests for src/phase7_locked_eval.py.
Uses tiny synthetic data in temporary folders (PHISHING_MODELS_DIR / PHISHING_DB_PATH).
Tests rerun guard, --force non-overwrite redirect, SHA-256 mismatch guard, domain
overlap guard, bootstrap reproducibility, <40 domain indicative flag, and zero locked row printing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.phase7_locked_eval import (
    bootstrap_rate_ci,
    main as locked_eval_main,
    run_phase7_locked_eval,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup_synthetic_locked_env(tmp_path: Path, monkeypatch, home_domains_count: int = 42):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("PHISHING_DB_PATH", str(tmp_path / "review_queue.db"))

    # Copy existing lightweight/valid model stubs or fallback to model_final.pkl
    base_model = BASE_DIR / "models" / "model_final.pkl"
    for fname in ("model_final.pkl", "model_v2a.pkl", "model_v2d.pkl", "model_v2e.pkl", "model_v2g.pkl"):
        src_p = BASE_DIR / "models" / fname
        shutil.copyfile(src_p if src_p.exists() else base_model, models_dir / fname)

    fresh_dir = tmp_path / "fresh_feeds"
    fresh_dir.mkdir(parents=True, exist_ok=True)

    ph_train_pq = tmp_path / "train_urls.parquet"
    ph_test_pq = tmp_path / "test_urls.parquet"
    pd.DataFrame([{"url": "https://train-seen.com/p", "label": "benign"}]).to_parquet(ph_train_pq, index=False)
    pd.DataFrame([{"url": "https://test-seen.org/p", "label": "benign"}]).to_parquet(ph_test_pq, index=False)

    phi_csv = tmp_path / "phiusiil.csv"
    pd.DataFrame([{"URL": "https://www.phiusiil-seen.net", "label": 1}]).to_csv(phi_csv, index=False)

    dev_csv = fresh_dir / "fresh_headline_balanced.csv"
    pd.DataFrame([{"url": "https://dev-seen.io/", "label": 0, "sub_type": "legit_homepage", "domain": "dev-seen.io"}]).to_csv(dev_csv, index=False)

    dev_q_csv = fresh_dir / "legit_query_urls_dev.csv"
    pd.DataFrame([{"url": "https://dev-query-seen.org/search?q=1"}]).to_csv(dev_q_csv, index=False)

    # Synthetic locked set (disjoint domains)
    locked_rows = []
    for i in range(6):
        locked_rows.append(
            {
                "url": f"http://locked-phish-secret-{i}.xyz/login",
                "label": 1,
                "subtype": "phishing",
                "source": "openphish_locked",
                "fetched_date": "2026-11-28",
                "registered_domain": f"locked-phish-secret-{i}.xyz",
            }
        )
    for i in range(home_domains_count):
        locked_rows.append(
            {
                "url": f"https://locked-home-secret-{i}.org/",
                "label": 0,
                "subtype": "homepage",
                "source": "Tranco",
                "fetched_date": "2026-11-28",
                "registered_domain": f"locked-home-secret-{i}.org",
            }
        )
    for i in range(5):
        locked_rows.append(
            {
                "url": f"https://locked-deep-secret-{i}.net/docs/guide",
                "label": 0,
                "subtype": "deep_path",
                "source": "deep_locked",
                "fetched_date": "2026-11-28",
                "registered_domain": f"locked-deep-secret-{i}.net",
            }
        )
    for i in range(4):
        locked_rows.append(
            {
                "url": f"https://locked-query-secret-{i}.com/find?q=test",
                "label": 0,
                "subtype": "query",
                "source": "query_locked",
                "fetched_date": "2026-11-28",
                "registered_domain": f"locked-query-secret-{i}.com",
            }
        )

    locked_csv = tmp_path / "locked" / "locked_test_urls.csv"
    locked_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(locked_rows).to_csv(locked_csv, index=False)

    manifest_json = tmp_path / "locked" / "MANIFEST.json"
    manifest_json.write_text(json.dumps({"csv_sha256": _sha256(locked_csv)}), encoding="utf-8")

    variants2_json = tmp_path / "phase7_variants2_results.json"
    variants2_json.write_text(json.dumps({"chosen_variant": "v2g"}), encoding="utf-8")

    return {
        "locked_csv": locked_csv,
        "manifest_json": manifest_json,
        "variants2_json": variants2_json,
        "ph_train_pq": ph_train_pq,
        "ph_test_pq": ph_test_pq,
        "phi_csv": phi_csv,
        "dev_csv": dev_csv,
        "fresh_dir": fresh_dir,
        "out_json": tmp_path / "phase7_locked_eval.json",
    }


def test_locked_eval_bootstrap_reproducibility_and_cluster_effect():
    indicators = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 1], dtype=float)
    clusters = ["a.com", "a.com", "b.org", "b.org", "c.net", "d.io", "e.io", "f.io", "g.xyz", "g.xyz"]

    res1 = bootstrap_rate_ci(indicators, cluster_ids=clusters, n_resamples=2000, seed=42)
    res2 = bootstrap_rate_ci(indicators, cluster_ids=clusters, n_resamples=2000, seed=42)
    assert res1 == res2
    assert res1["point_estimate"] == 0.5
    assert 0.0 <= res1["ci_95_low"] <= res1["point_estimate"] <= res1["ci_95_high"] <= 1.0

    url_only_1 = bootstrap_rate_ci(indicators, cluster_ids=None, n_resamples=2000, seed=42)
    url_only_2 = bootstrap_rate_ci(indicators, cluster_ids=None, n_resamples=2000, seed=42)
    assert url_only_1 == url_only_2


def test_locked_eval_sha_mismatch_and_overlap_guards(tmp_path, monkeypatch):
    env = _setup_synthetic_locked_env(tmp_path, monkeypatch, home_domains_count=5)

    # 1. SHA mismatch stops before creating output JSON
    df = pd.read_csv(env["locked_csv"])
    df.loc[len(df)] = {
        "url": "https://extra-tampered.example/",
        "label": 0,
        "subtype": "homepage",
        "source": "tamper",
        "fetched_date": "2026-11-28",
        "registered_domain": "extra-tampered.example",
    }
    df.to_csv(env["locked_csv"], index=False)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_phase7_locked_eval(
            locked_csv=env["locked_csv"],
            manifest_json=env["manifest_json"],
            variants2_json=env["variants2_json"],
            phresh_train_pq=env["ph_train_pq"],
            phresh_test_pq=env["ph_test_pq"],
            phiusiil_csv=env["phi_csv"],
            dev_csv=env["dev_csv"],
            fresh_dir=env["fresh_dir"],
            output_json=env["out_json"],
        )
    assert not env["out_json"].exists()

    # 2. Repair SHA so SHA passes, but inject a domain overlapping dev query CSV
    df.loc[len(df) - 1, "url"] = "https://sub.dev-query-seen.org/page"
    df.loc[len(df) - 1, "registered_domain"] = "dev-query-seen.org"
    df.to_csv(env["locked_csv"], index=False)
    env["manifest_json"].write_text(json.dumps({"csv_sha256": _sha256(env["locked_csv"])}), encoding="utf-8")

    with pytest.raises(AssertionError, match="Zero-overlap guard failed"):
        run_phase7_locked_eval(
            locked_csv=env["locked_csv"],
            manifest_json=env["manifest_json"],
            variants2_json=env["variants2_json"],
            phresh_train_pq=env["ph_train_pq"],
            phresh_test_pq=env["ph_test_pq"],
            phiusiil_csv=env["phi_csv"],
            dev_csv=env["dev_csv"],
            fresh_dir=env["fresh_dir"],
            output_json=env["out_json"],
        )
    assert not env["out_json"].exists()


def test_locked_eval_rerun_guard_force_and_no_row_printing(tmp_path, monkeypatch, capsys):
    protected = [
        p
        for p in (
            BASE_DIR / "models" / "model.pkl",
            BASE_DIR / "models" / "model_final.pkl",
            BASE_DIR / "models" / "model_candidate.pkl",
            BASE_DIR / "models" / "model_v2a.pkl",
            BASE_DIR / "models" / "model_v2d.pkl",
            BASE_DIR / "reports" / "phase7_variants_results.json",
            BASE_DIR / "data" / "feedback" / "review_queue.db",
        )
        if p.exists()
    ]
    sha_before = {p: _sha256(p) for p in protected}

    env = _setup_synthetic_locked_env(tmp_path, monkeypatch, home_domains_count=41)

    res = run_phase7_locked_eval(
        locked_csv=env["locked_csv"],
        manifest_json=env["manifest_json"],
        variants2_json=env["variants2_json"],
        phresh_train_pq=env["ph_train_pq"],
        phresh_test_pq=env["ph_test_pq"],
        phiusiil_csv=env["phi_csv"],
        dev_csv=env["dev_csv"],
        fresh_dir=env["fresh_dir"],
        output_json=env["out_json"],
    )
    captured = capsys.readouterr()

    # No individual locked URL or domain printed
    assert "locked-phish-secret" not in captured.out
    assert "locked-home-secret" not in captured.out
    assert "locked-deep-secret" not in captured.out
    assert "locked-query-secret" not in captured.out

    assert env["out_json"].exists()
    orig_bytes = env["out_json"].read_bytes()

    # Check schema, criteria, indicative flag (<40 domains), references
    assert res["chosen_variant"] == "v2g"
    assert res["chosen_model_evaluation"]["role"] == "chosen"
    assert set(res["reference_evaluations"].keys()) == {"v2d", "v2e", "v2a", "model_final"}
    for ref_k, ref_ev in res["reference_evaluations"].items():
        assert ref_ev["role"] == "reference (not chosen)"
    assert res["chosen_model_evaluation"]["subtypes"]["homepage"]["indicative_only"] is False  # 41 domains
    assert res["chosen_model_evaluation"]["subtypes"]["phishing"]["indicative_only"] is True    # 6 domains < 40
    assert res["chosen_model_evaluation"]["subtypes"]["query"]["indicative_only"] is True       # 4 domains < 40
    assert len(res["criteria_verdict"]["checks"]) == 4
    assert "model_final.pkl stays in the app" in res["criteria_fixed_in_advance"]["failure_policy"]

    # Rerun without --force MUST refuse
    with pytest.raises(FileExistsError):
        run_phase7_locked_eval(
            locked_csv=env["locked_csv"],
            manifest_json=env["manifest_json"],
            variants2_json=env["variants2_json"],
            phresh_train_pq=env["ph_train_pq"],
            phresh_test_pq=env["ph_test_pq"],
            phiusiil_csv=env["phi_csv"],
            dev_csv=env["dev_csv"],
            fresh_dir=env["fresh_dir"],
            output_json=env["out_json"],
            force=False,
        )
    assert env["out_json"].read_bytes() == orig_bytes

    # CLI without --force returns exit code 1 cleanly without modifying output
    rc_refuse = locked_eval_main(
        [
            "--locked-csv",
            str(env["locked_csv"]),
            "--manifest",
            str(env["manifest_json"]),
            "--variants2-json",
            str(env["variants2_json"]),
            "--out",
            str(env["out_json"]),
        ]
    )
    assert rc_refuse == 1
    assert env["out_json"].read_bytes() == orig_bytes

    # Rerun WITH force writes ONLY to a differently named file and prints loud warning
    res_force = run_phase7_locked_eval(
        locked_csv=env["locked_csv"],
        manifest_json=env["manifest_json"],
        variants2_json=env["variants2_json"],
        phresh_train_pq=env["ph_train_pq"],
        phresh_test_pq=env["ph_test_pq"],
        phiusiil_csv=env["phi_csv"],
        dev_csv=env["dev_csv"],
        fresh_dir=env["fresh_dir"],
        output_json=env["out_json"],
        force=True,
    )
    cap_force = capsys.readouterr()
    assert "LOUD WARNING" in cap_force.out
    assert env["out_json"].read_bytes() == orig_bytes
    redirected_name = res_force["provenance"]["actual_output"]
    assert redirected_name != env["out_json"].name
    assert (tmp_path / redirected_name).exists()
    assert res_force["provenance"]["is_canonical_single_run"] is False

    for p, h in sha_before.items():
        assert _sha256(p) == h
