# Project: Phishing URL Detection using Machine Learning

## 1. Overview & Vision
Phishing attacks remain one of the primary vectors for identity theft, credential harvesting, and financial fraud. Static domain blacklists and heuristic rules frequently fail against newly minted zero-day phishing domains.

This project delivers an end-to-end, reproducible, lightweight machine learning system that classifies arbitrary URLs as **Phishing** or **Legitimate** using **URL-only lexical features**. Unlike deep-learning black-boxes or systems that require fetching live web pages (introducing security vulnerabilities, latency, and page unavailability), this system performs zero-network static URL inspection in `< 50ms`.

The project is structured as a **B.Tech Semester 3 Mini Project** (authored by @Akanksha, Nov 24, 2026), scientifically replicating and critically addressing the limitations of the foundational research paper:
> **Aldhuwayhi & Alromih (IEEE Access, 2026)**: *"A Dynamic Phishing URL Detection System Integrating Advanced Machine Learning and Crowdsourced Threat Intelligence"*.

Rather than escalating model complexity (e.g., LSTM + Attention) on synthetic benchmarks, this project prioritizes **scientific rigor, defensible methodology, explainability, and real-world evaluation**.

---

## 2. Problem Statement & Core Value Proposition
- **The Problem:** The base paper claims 99.88% accuracy using an LSTM + Attention model, but relies on page-content scraping features (Setup B) and synthetic data splits. In practice:
  1. Live page fetching adds seconds of latency and poses severe Server-Side Request Forgery (SSRF) / malware hazards.
  2. Random splitting causes domain leakage between train and test sets.
  3. The crowdsourcing feedback loop is simulated without accounting for noisy or malicious user reports.
- **Our Value Proposition:**
  1. **Zero-Network URL Lexical Feature Engine:** Real-time extraction (length, character counts, security flags, lexical ratios, TLD scores) without making HTTP requests.
  2. **Rigorous Benchmarking Across 4 Classical Models:** Logistic Regression, Decision Tree, Random Forest, and XGBoost trained on unified splits with 5-fold cross-validation.
  3. **Fair Evaluation (Setup A vs Setup B):** Clear differentiation between URL-only features (realistic deployment) vs full content features (paper baseline).
  4. **Empirical Paper Gap Closures (G1 - G8):** Including cross-dataset testing on fresh URLs (PhishTank/OpenPhish/Tranco), domain-grouped splitting, class balancing ablations, and adversarial evasion testing.
  5. **Explainable AI (XAI):** SHAP feature attribution providing human-interpretable reasons for every prediction.
  6. **Uncertainty-First Human-in-the-Loop Feedback Loop:** Active learning triage directing low-confidence classifications to a review queue, tested against label noise injection (5%, 10%, 20%).
  7. **Interactive Streamlit Web Dashboard:** Clean, intuitive UI for real-time URL evaluation and community reporting.

---

## 3. Scope & Non-Goals

### In-Scope (v1 Deliverables)
- **Feature Extraction Engine:** 20+ lexical features extracted solely from URL text strings.
- **Model Training Pipeline:** Stratified 80/20 train/test splits, 5-fold cross-validation, hyperparameter tuning for 4 classical algorithms.
- **Evaluation Benchmark:** Precision, Recall, F1-score, ROC-AUC, confusion matrix, focusing on phishing recall minimization.
- **Gap Experiments:**
  - *G1 (Cross-Dataset Validation):* Testing PhiUSIIL-trained model against fresh live feeds.
  - *G2 (Domain Leakage Test):* Random split vs Domain-Grouped Split comparison.
  - *G3 (Crowdsource Noise Robustness):* Simulating 5%, 10%, 20% poisoned/erroneous user submissions.
  - *G4 (Unified Baseline Comparison):* Direct reproducible comparison of all 4 models.
  - *G5 (End-to-End Latency Profiling):* Sub-second end-to-end inference benchmark.
  - *G6 (Explainability):* Top-3 feature contributors per prediction via Tree SHAP.
  - *G7 (Class Balance Ablation):* Original distribution vs Class Weights vs Undersampling.
  - *G8 (Adversarial Evasion Study):* URL mutations (subdomains, HTTPS insertion, path padding, hyphens).
- **Interactive UI:** Streamlit web application with URL inspection, confidence dial, SHAP reason breakdown, and "Report URL" button.
- **Retraining Engine:** Safe offline retraining script merging human-verified submissions.
- **Academic Defense Package:** Viva critique points, comparative performance tables, and pipeline architecture diagrams.

### Out-of-Scope (Explicit Non-Goals)
- Deep learning architectures (LSTM, CNN, Transformers) — unwarranted training overhead and high inference footprint for tabular URL features.
- Live website crawling or HTML DOM rendering — creates security attack surface and external dependencies.
- Browser extensions (Chrome/Firefox extensions) — deferred to future work.
- Automated unsupervised retraining without human-in-the-loop review — vulnerable to dataset poisoning attacks.

---

## 4. Technical Stack & Architecture

| Component | Technology | Rationale |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Standard ecosystem for machine learning and security tools |
| **Data Processing** | `pandas`, `numpy` | Tabular data manipulation and array computation |
| **Feature Extraction** | `urllib.parse`, `tldextract`, `re` | Standard library and specialized TLD parsing without network calls |
| **Machine Learning** | `scikit-learn`, `xgboost` | Robust classical tabular algorithms with high performance |
| **Explainability** | `shap` | TreeExplainer for local feature importance and decision explanation |
| **Model Persistence**| `joblib` | Fast serialization of scikit-learn and XGBoost pipelines |
| **Web Dashboard** | `Streamlit` | Rapid, interactive web UI deployment for ML demos |
| **Data Storage** | SQLite (`feedback.db`) / JSON | Lightweight, self-contained persistence for feedback review queue |
| **Testing** | `pytest` | Automated unit and integration testing |

---

## 5. Success Metrics & Targets

1. **Classification Quality:**
   - Setup A (URL-only): **F1-score $\ge 97.0\%$** and **Recall $\ge 97.0\%$** on held-out test data.
   - Setup B (Content features): **F1-score $\ge 99.0\%$** (replicating paper baseline).
2. **Inference Latency:**
   - Feature extraction + Model prediction: **$< 50\text{ ms}$** per URL (well under the 1.0s requirement NFR1).
3. **Robustness:**
   - Graceful fallback on malformed, internationalized, or truncated URLs without process crashes.
4. **Academics & Defense:**
   - 100% reproducible experiments with seed control (`random_state=42`).
   - Comprehensive viva readiness addressing paper discrepancies (sample count mismatch, 48-byte model size fallacy).
