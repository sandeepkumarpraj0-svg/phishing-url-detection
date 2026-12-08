# Requirements Specification: Phishing URL Detection System

## 1. Traceable Requirements Matrix

### Functional Requirements (FR)

| Req ID | Description | Type | Priority | Validation Method |
| :--- | :--- | :--- | :--- | :--- |
| **FR-1** | Accept arbitrary user-typed or pasted URL string | Functional | **Must** | UI & CLI input handling; handles standard, IP-based, and un-prefixed URLs |
| **FR-2** | Automatically extract URL-only lexical features (lengths, counts, flags, ratios, TLDs) | Functional | **Must** | Unit tests in `test_features.py` asserting feature vector dimensions and correctness |
| **FR-3** | Predict classification verdict (**Phishing** vs **Legitimate**) along with calibrated probability/confidence score | Functional | **Must** | Model inference pipeline returning `{verdict: str, confidence: float}` |
| **FR-4** | Compute and display top contributing features pushing the verdict (local explainability via SHAP / feature importance) | Functional | **Should** | Local SHAP waterfall / bar plot rendered in Streamlit UI and report |
| **FR-5** | "Report URL" button allowing users to submit perceived misclassifications or zero-day URLs to an offline review queue | Functional | **Should** | SQLite persistence capturing submission timestamp, URL, suggested label, and initial model score |
| **FR-6** | Retraining script that merges human-reviewed submissions into the training dataset and saves updated model checkpoints | Functional | **Could** | `retrain.py` script executing verification checks before generating `model_v2.pkl` |
| **FR-7** | Uncertainty-first triage algorithm sending borderline predictions (e.g. $0.40 \le P(\text{phishing}) \le 0.60$) to the top of the review queue | Functional | **Should** | Review queue priority ranking based on distance from decision boundary $|P - 0.5|$ |

---

### Non-Functional Requirements (NFR)

| Req ID | Description | Type | Priority | Validation Method |
| :--- | :--- | :--- | :--- | :--- |
| **NFR-1** | End-to-end prediction time under 1.0 second per URL on standard consumer hardware | Non-Functional | **Must** | Micro-benchmark measuring lexical extraction + model inference ($< 50\text{ ms}$) |
| **NFR-2** | Minimum test set Accuracy $\ge 97.0\%$ and F1-score $\ge 97.0\%$ for Setup A (URL-only) | Non-Functional | **Must** | Automated evaluation script calculating metrics on held-out stratified 20% test split |
| **NFR-3** | Zero-network operation: No URL is ever fetched, visited, resolved via DNS, or crawled over the internet | Non-Functional | **Must** | Security review verifying zero socket/HTTP calls in feature extraction pipeline |
| **NFR-4** | Platform portability: Runs seamlessly on a standard consumer laptop under Python 3.10+ | Non-Functional | **Should** | Cross-platform compatibility check without requiring GPU or CUDA dependencies |
| **NFR-5** | Hold-out validation on fresh real-world URLs unseen in historical training distributions | Non-Functional | **Must** | Separate evaluation run on fresh PhishTank/OpenPhish feeds and Tranco top-10k sites |

---

### Base Paper Gap Mitigations (G1 – G8)

| Gap ID | Limitation in Aldhuwayhi & Alromih (2026) | Our Implementation & Mitigation | Priority | Deliverable / Output |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | Trained and tested solely on single dataset (PhiUSIIL) with 1 random split; no real-world generalization test | **Cross-dataset validation:** Train on PhiUSIIL; test on newly collected live phishing feeds (OpenPhish / PhishTank) and top legitimate domains (Tranco) | **Must** | Cross-dataset performance comparison table and drop-off analysis |
| **G2** | Standard random train/test split allows identical domains to appear in both sets, causing optimistic data leakage | **Domain-grouped split:** Implement GroupKFold / domain-stratified splitting keeping parent domains strictly disjoint between train and test | **Must** | Leakage ablation table: Random Split vs Domain-Grouped Split |
| **G3** | Crowdsourcing evaluated purely via training size curve (10%-100%); ignores label noise and definition of "novel" URLs | **Robust Feedback Loop:** Uncertainty sampling prioritizes ambiguous URLs; simulated noise injection (5%, 10%, 20% poisoned reports) tests degradation | **Must** | Noise injection degradation curve and review queue triage report |
| **G4** | Paper compares results against only 2 prior papers using published claims rather than running models directly | **Controlled 4-Model Benchmark:** Re-run Logistic Regression, Decision Tree, Random Forest, and XGBoost on identical train/test splits | **Must** | Comparative 4-model performance matrix and ROC-AUC curve overlay |
| **G5** | Paper claims 0.20 ms latency, but measures only batch tensor inference, ignoring web page download latency | **True End-to-End Latency Benchmark:** Time end-to-end pipeline (string preprocessing, lexical extraction, vectorization, and inference) | **Should** | Latency breakdown plot (Lexical Extraction vs Model Inference) |
| **G6** | LSTM + Attention hybrid remains an opaque black box with no local feature attribution | **Explainable AI (XAI):** Integrate Tree SHAP to extract the top-3 influential features explaining each prediction verdict | **Should** | Interactive SHAP explanation bar chart in Streamlit UI |
| **G7** | Paper arbitrarily undersamples 33,900 legitimate URLs without justifying the necessity of class reduction | **Balancing Ablation Study:** Compare raw distribution (~134.8k legit vs ~100.9k phish) against balanced class weights and undersampling | **Should** | Class balancing ablation table in final report |
| **G8** | Base paper leaves adversarial evasion and robustness to future work | **Adversarial Evasion Stress Test:** Systematically inject known evasion tactics (HTTPS prefix, subdomain padding, path lengthening, hyphenation) | **Could** | Evasion resilience table showing recall drop per mutation type |

---

### Academic & Defense Deliverables (DELIV)

| Deliverable ID | Component | Target Output | Format |
| :--- | :--- | :--- | :--- |
| **DELIV-1** | Production ML Model | Best performing tuned model pipeline | `models/best_model_setup_a.pkl` |
| **DELIV-2** | Interactive Web Dashboard | End-user demonstration app | `app/streamlit_app.py` |
| **DELIV-3** | Experimental Research Report | Comprehensive experimental writeup | `reports/experimental_findings.md` |
| **DELIV-4** | Viva Defense Preparation Pack | Critical paper analysis, FAQ, and question bank | `.planning/RESEARCH.md` & `reports/viva_defense_guide.md` |
