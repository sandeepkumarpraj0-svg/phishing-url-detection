# Implementation Roadmap: Phishing URL Detection System

Aligned with the 6-Week Project Timeline and PRD Milestone Schedule.

```mermaid
flowchart TD
    P1[Phase 1: Environment Setup, Data Ingestion & EDA] --> P2[Phase 2: URL-Only Feature Extraction Engine]
    P2 --> P3[Phase 3: 4-Model Baseline Benchmark & Tuning]
    P3 --> P4[Phase 4: Scientific Paper Gap Experiments G1-G8]
    P4 --> P5[Phase 5: Interactive Web App & Feedback Queue]
    P5 --> P6[Phase 6: Final Documentation, Viva Pack & Delivery]
    
    style P1 fill:#2ecc71,stroke:#27ae60,color:#fff
    style P2 fill:#2ecc71,stroke:#27ae60,color:#fff
    style P3 fill:#2ecc71,stroke:#27ae60,color:#fff
    style P4 fill:#2ecc71,stroke:#27ae60,color:#fff
    style P5 fill:#3498db,stroke:#2980b9,color:#fff
```

---

## Phase 1: Environment Setup, Data Ingestion & EDA (Week 1) — [VERIFIED]
- **Status:** Verified. 235,795 rows analyzed with 0 missing values and mild 1.34:1 class distribution.

---

## Phase 2: URL-Only Lexical Feature Engineering (Week 2) — [VERIFIED]
- **Status:** Verified. 17 PRD features extracted across all 235k rows at 43,650 URLs/sec. 12/12 unit and pipeline tests passing.

---

## Phase 3: Core Model Training & Baseline Benchmarking (Week 3) — [VERIFIED]
- **Status:** Verified. All 4 classical ML models evaluated. Champion XGBoost serialized to `models/model.pkl` (F1: 99.52%).

---

## Phase 4: Rigorous Scientific Evaluation & Paper Gap Experiments (Week 4) — [COMPLETED]
**Goal:** Empirically execute and document experiments addressing gaps G1 through G8 of the base paper and requested ablations.
- **Tasks:**
  - [x] 4.1 **G1 (Cross-Dataset Validation):** Tested on 2,000 fresh external URLs (including 500 legitimate URLs with real deep paths). Phishing Recall: 100.0%, Accuracy: 67.10%, proving path_length shortcut in PhiUSIIL.
  - [x] 4.2 **G2 (Domain Leakage Evaluation):** Evaluated `GroupKFold` vs `StratifiedKFold` on 220,086 unique domains (F1 delta: 0.00% to -0.01%).
  - [x] 4.3 **G3 (Crowdsource Noise Injection):** Tested 0%, 5%, 10%, 20% user report noise with uncertainty triage ($|P - 0.5| \le 0.10$).
  - [x] 4.4 **G4 (Controlled Benchmark):** Synthesized 4-model results against literature benchmarks.
  - [x] 4.5 **G5 (True End-to-End Latency):** Micro-benchmarked 1,000 URLs: 0.078 ms feature extraction + 6.32 ms inference = 6.40 ms total.
  - [x] 4.6 **G6 (Explainability via SHAP):** Fitted `shap.TreeExplainer` and generated `07_shap_summary.png` + local top-3 attribution reasons.
  - [x] 4.7 **G7 (Balancing Ablation):** Compared Natural vs Cost-Sensitive vs Undersampling.
  - [x] 4.8 **G8 (Adversarial Evasion Stress Test):** Tested 500 phishing URLs across 4 mutations (retaining 100.0% recall).
  - [x] 4.9 **Extra Shortcut Ablation:** Retrained Setup A without `has_https` and `path_length` (15 features), reaching 99.18% F1 on PhiUSIIL.
- **Exit Criteria:** All 8 gap experiments and extra ablation executed and verified. Output documented in `reports/experimental_findings.json` and `phase4_experimental_findings_report.md`.

---

## Phase 5: Interactive Web Application & Feedback Queue (Week 5) — [COMPLETED]
**Goal:** Deliver a polished, functional Streamlit web application with explainability and uncertainty triage.
- **Tasks:**
  - [x] 5.1 Build Streamlit UI layout (`app/streamlit_app.py`) featuring URL input, instant prediction badge, and confidence meter.
  - [x] 5.2 Integrate local SHAP explainability panel displaying top-3 positive/negative feature contributors for the entered URL.
  - [x] 5.3 Implement "Report URL" feedback submission module persisting reports to SQLite (`data/feedback/review_queue.db`).
  - [x] 5.4 Implement uncertainty-first ranking logic prioritizing ambiguous classifications ($0.40 \le P \le 0.60$) for reviewer triage.
  - [x] 5.5 Develop offline retrain script (`src/retrain.py`) that audits approved reports, merges clean data, and generates candidate model versions.
- **Exit Criteria:** Fully responsive Streamlit application running locally; end-to-end user testing of prediction and reporting workflows. 8/8 unit tests passing (`tests/test_phase5.py`). Offline retraining verified with model isolation (`model_candidate.pkl`).

---

## Phase 6: Final Academic Artifacts & Viva Defense Package (Week 6) — [COMPLETED]
**Goal:** Finalize academic report, visual presentations, and critical viva defense readiness.
- **Tasks:**
  - [x] 6.1 Pinned dependencies via `pip freeze` into `requirements.txt`.
  - [x] 6.2 Programmatic generation of `docs/RESULTS.md` with G1–G8 tables, script provenance, and Claims Audit.
  - [x] 6.3 Creation of `docs/VIVA_QA.md` with 10 critical viva defense questions and answers strictly based on empirical results.
  - [x] 6.4 Complete overhaul of root `README.md` with reproduction commands, folder layout, and dataset download instructions (zero absolute paths).
- **Exit Criteria:** All documentation and reproducible scripts verified; all metrics generated via automated scripts from saved result files.
