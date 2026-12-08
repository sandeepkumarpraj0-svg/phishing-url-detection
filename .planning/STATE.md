# Project State & Memory: Phishing URL Detection System

**Current Milestone:** Project Complete (Phases 1–6 Verified)  
**Current Phase:** Phase 6 — Documentation, Viva Defense Pack & Delivery  
**Status:** Completed & Verified  
**Last Updated:** 2026-11-24  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)

---

## 1. Executive Status
- **Phase 1 (EDA & Ingestion):** 100% Complete & Verified.
- **Phase 2 (Feature Engineering):** 100% Complete & Verified.
- **Phase 3 (Core Model Benchmarking):** 100% Complete & Verified.
- **Phase 4 (Scientific Gap Experiments G1–G8):** 100% Complete & Verified.
- **Phase 5 (Interactive Web App & Feedback Queue):** 100% Complete & Verified.
- **Phase 6 (Final Documentation & Viva Defense Package):** **100% Complete & Verified**.
  - Pinned all dependencies via `pip freeze` into `requirements.txt`.
  - Programmatically generated `docs/RESULTS.md` from saved result files with script provenance and comprehensive Claims Audit.
  - Created `docs/VIVA_QA.md` with 10 critical viva questions and answers strictly based on empirical evidence.
  - Fully updated root `README.md` with reproduction commands, dataset download guides, and folder layout using relative paths only.

---

## 2. Active Decisions & Architectural Log
- **Decision 01 (Novelty Documentation):** Documented the empirical discovery of the dataset artifact shortcut as the primary analytical contribution of this project for the academic viva defense.
- **Decision 02 (Streamlit Architecture for Phase 5):** Integrated production model (`model_final.pkl`) and baseline champion (`model.pkl`) with cached `TreeExplainer`, 3-state verdict badges (`Phishing`, `Legitimate`, `Needs review`), and honest transparency labels.
- **Decision 03 (Offline Model Isolation):** Retraining pipeline (`src/retrain.py`) strictly writes to `models/model_candidate.pkl` with side-by-side evaluation comparison; manual promotion required.
- **Decision 04 (Zero Hand-Typed Metrics for Delivery):** Generated `docs/RESULTS.md` via `src/build_results_doc.py` to ensure programmatic provenance of all reported numbers from saved result artifacts.

---

## 3. Milestones & Progress

| Phase | Description | Status | Progress |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Ingestion & Full EDA on PhiUSIIL (235,795 rows) | **Verified** | 100% |
| **Phase 2** | URL Lexical Feature Extractor & Setup A/B Matrices | **Verified** | 100% |
| **Phase 3** | 4-Model Baseline Benchmark & Tuning (model.pkl) | **Verified** | 100% |
| **Phase 4** | Scientific Paper Gap Experiments (G1–G8) & Ablation | **Verified** | 100% |
| **Phase 5** | Streamlit Web App & Feedback Loop | **Verified** | 100% |
| **Phase 6** | Documentation, Viva Defense Pack & Polish | **Verified** | 100% |
