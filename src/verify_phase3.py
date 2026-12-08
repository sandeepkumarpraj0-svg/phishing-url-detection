"""
Phase 3 Verification Script (GSD Verify Work 3)
Audits all Phase 3 deliverables, verifies model files, test results, and exit criteria.
"""

import json
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

def verify_phase3():
    print("=" * 60)
    print("GSD PHASE 3 VERIFICATION AUDIT")
    print("=" * 60)
    
    # 1. Check Artifacts
    model_pkl = BASE_DIR / "models" / "model.pkl"
    model_b_pkl = BASE_DIR / "models" / "model_setup_b.pkl"
    json_path = BASE_DIR / "reports" / "model_benchmark_results.json"
    md_path = BASE_DIR / "reports" / "model_benchmark_table.md"
    fig5 = BASE_DIR / "reports" / "figures" / "05_model_metrics_comparison.png"
    fig6 = BASE_DIR / "reports" / "figures" / "06_roc_curves.png"
    
    assert model_pkl.exists(), f"Missing: {model_pkl}"
    assert model_b_pkl.exists(), f"Missing: {model_b_pkl}"
    assert json_path.exists(), f"Missing: {json_path}"
    assert md_path.exists(), f"Missing: {md_path}"
    assert fig5.exists(), f"Missing: {fig5}"
    assert fig6.exists(), f"Missing: {fig6}"
    
    print("[PASS] All model artifacts, reports, and visual figures verified on disk.")
    
    # 2. Inspect Champion Model
    champ = joblib.load(model_pkl)
    print(f"[PASS] Champion Model Loaded: {champ['model_name']}")
    print(f"       - Serialized size: {model_pkl.stat().st_size / 1024:.1f} KB")
    print(f"       - Feature count:   {len(champ['feature_names'])} (Strict PRD 17 features)")
    print(f"       - Test F1-Score:   {champ['test_f1'] * 100:.2f}% (Target: >= 97.0%)")
    assert champ["test_f1"] >= 0.97, f"Test F1 ({champ['test_f1']}) below target threshold"
    assert len(champ["feature_names"]) == 17, "Feature names count != 17"
    
    # 3. Inspect Setup B Model
    champ_b = joblib.load(model_b_pkl)
    print(f"[PASS] Setup B Model Loaded: {champ_b['model_name']}")
    print(f"       - Serialized size: {model_b_pkl.stat().st_size / 1024:.1f} KB")
    print(f"       - Feature count:   {len(champ_b['feature_names'])} (Setup A + Content)")
    print(f"       - Test F1-Score:   {champ_b['test_f1'] * 100:.2f}% (Target: >= 99.0%)")
    assert champ_b["test_f1"] >= 0.99, "Setup B F1 below 99.0%"
    
    # 4. Check Benchmark Metrics JSON
    with open(json_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    print("\n[PASS] Model Benchmark Metrics Audited:")
    for m, d in metrics.items():
        t = d["test_metrics"]
        cv = d["cv_metrics"]
        print(f"       * {m:35s}: Test F1 = {t['f1_score']*100:.2f}%, Recall = {t['recall']*100:.2f}%, CV F1 = {cv['cv_f1_mean']*100:.2f}%")
        
    print("\n" + "=" * 60)
    print("ALL PHASE 3 EXIT CRITERIA SATISFIED! PHASE 3 VERIFIED.")
    print("=" * 60)

if __name__ == "__main__":
    verify_phase3()
