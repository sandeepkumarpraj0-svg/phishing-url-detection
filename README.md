# Phishing URL Detection System using Machine Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML-blue.svg)](https://xgboost.readthedocs.io/)

A fast, lightweight, and scientifically defensible machine learning system that classifies arbitrary URLs as **Phishing** or **Legitimate** using **17 URL-only lexical features** in $< 10\text{ ms}$ without network requests.

Developed as a **B.Tech Semester 3 Mini Project** by **@Akanksha** (Nov 2026).  
Critically replicates, evaluates, and extends:
> **Aldhuwayhi & Alromih (IEEE Access, 2026)**: *"A Dynamic Phishing URL Detection System Integrating Advanced Machine Learning and Crowdsourced Threat Intelligence"*.

---

## 🎯 Project Goals & Core Novelty

1. **Zero-Network Static Analysis (Setup A):** Inspects URLs purely as string tokens without fetching remote HTML DOM content, resolving DNS, or visiting target servers. Eliminates Server-Side Request Forgery (SSRF) attack surfaces and remote crawler latency.
2. **Scientific Discovery of Dataset Artifact Shortcuts:** Empirical discovery that 100% of legitimate URLs in the standard PhiUSIIL benchmark are bare-domain HTTPS without paths or trailing slashes, creating an artificial shortcut that causes unadapted models to predict 100% of real-world fresh web pages as phishing.
3. **Closing 8 Critical Base Paper Gaps (G1 – G8):**
   - **G1 (Cross-Dataset Holdout):** Testing on verified live feeds (OpenPhish, Tranco Top 400, crawled deep paths).
   - **G2 (Domain Leakage):** Quantifying leakage across 220,086 unique domains via `GroupKFold` vs random splits (< 0.01% F1 delta).
   - **G3 (Crowdsource Noise):** Simulating 5%, 10%, 20% flipped label noise across 10%, 25%, 50% training batches with an uncertainty triage filter ($|P - 0.5| \le 0.10$).
   - **G4 (Controlled Benchmark):** Re-running Logistic Regression, Decision Tree, Random Forest, and XGBoost on unified splits.
   - **G5 (True End-to-End Latency):** Profiling lexical extraction (0.06 ms) + inference (5.78 ms) = 5.85 ms total latency (machine-dependent).
   - **G6 (Explainable AI):** Exact local and global feature attribution via Tree SHAP.
   - **G7 (Balancing Ablation):** Direct comparison of Natural (1.34:1), Cost-Sensitive, and Undersampled training regimes.
   - **G8 (Adversarial Evasion):** Stress-testing 5 evasion mutations, identifying trailing slash sensitivity (-11.00% recall drop).
4. **Human-in-the-Loop Web Application & Retraining Engine:** 3-tab Streamlit web application with local SHAP attributions, SQLite review queue, and safe offline candidate retraining.

---

## 📦 Dataset Inputs & Download Instructions

All raw inputs must be placed inside the relative `data/` subdirectories:

1. **PhiUSIIL Phishing URL Dataset (Historical Training Split):**
   - Sourced from the **UCI Machine Learning Repository**: [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
   - Save file to: `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` (235,795 rows: 134,850 legitimate, 100,945 phishing).

2. **OpenPhish Community Threat Feed (Fresh Phishing Attacks):**
   - Live threat feed: `https://openphish.com/feed.txt`
   - Historical snapshot used for reproducible evaluation: `data/fresh_feeds/openphish_2026-11-24.txt` (300 confirmed phishing URLs dated 2026-11-24).

3. **Tranco Top 1M Portals (Fresh Legitimate Homepages):**
   - Sourced from the **Tranco Research Project**: `https://tranco-list.eu/`
   - Snapshot used: `data/fresh_feeds/top-1m.csv` (Ranks 1 to 400 HTTPS homepages).

4. **Legitimate Deep-Path URLs (Fresh Legitimate Pages with Paths):**
   - Harvested via sitemap crawling across 50 top-ranked domains: `data/fresh_feeds/legit_deep_paths.csv` (Path depth $\ge 1$, `.xml` and `sitemap` pages excluded).

---

## ⚙️ Installation & Dependency Setup

All direct project dependencies are pinned in `requirements.txt`:

```bash
# 1. Clone repository and navigate to root directory
cd phishing-url-detection

# 2. Install pinned dependencies
pip install -r requirements.txt
```

---

## 🚀 Exact Commands to Reproduce Each Phase

Execute these commands from the project root directory:

### Phase 1 & 2: Feature Engineering & Ingestion
Extracts 17 URL-only lexical features across all 235,795 PhiUSIIL rows without network requests:
```bash
python src/features.py
```
*Output:* Creates `data/processed/features_setup_a.parquet` (6.2 MB) and extracts at ~43,650 URLs/sec.

### Phase 3: 4-Model Baseline Benchmark
Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost on the unified 80/20 split:
```bash
python src/train.py
```
*Output:* Serializes the baseline champion model to `models/model.pkl` and benchmark tables to `reports/model_benchmark_results.json`.

### Phase 4: Fresh Feeds, Gap Experiments (G1–G8) & Final Retraining
1. **Build Verified Fresh Headline Evaluation Sets:**
   ```bash
   python src/build_fresh_set.py
   ```
   *Output:* Generates balanced `data/fresh_feeds/fresh_headline_balanced.csv` (600 URLs) and full `data/fresh_feeds/fresh_full_unbalanced.csv` (920 URLs).

2. **Diagnose Dataset Format Artifacts:**
   ```bash
   python src/phase4_format_artifact.py
   ```
   *Output:* Diagnoses root `/` and `www.` shortcut sensitivities; generates `reports/phase4_format_artifact.md`.

3. **Execute Gap Experiments G1–G8 & Final Model Retraining:**
   ```bash
   python src/phase4_final_experiments.py
   ```
   *Output:* Evaluates G8 evasion, 15-feature ablation, G3 noise batches, G7 balancing, and G5 latency. Retrains final production model with fresh sample weight $W=50$ to `models/model_final.pkl` and generates `models/MODEL_CARD.md`.

4. **Programmatically Compile Academic Results Document:**
   ```bash
   python src/build_results_doc.py
   ```
   *Output:* Compiles all verified numbers into `docs/RESULTS.md`.

### Phase 5: Web Application & Offline Retraining Pipeline
1. **Launch Interactive Streamlit Web Application:**
   ```bash
   streamlit run app/streamlit_app.py
   ```
   Features 3 tabs: URL inspector with color progress meter and local TreeSHAP attributions, reviewer triage queue, and academic model card.

2. **Run Offline Retraining Pipeline (Candidate Generation):**
   ```bash
   python src/retrain.py
   ```
   Audits approved reports from `data/feedback/review_queue.db` (excluding `demo_seed` and conflicts), trains `models/model_candidate_v2g.pkl` using `features_v3.py` on the `v2g` training mix plus approved reviewer rows at weight `20`, compares `v2g` vs candidate on the dev set and PhreshPhish validation/domain-disjoint split (no locked data), and guarantees `models/model_v2g.pkl`, `models/model_candidate.pkl`, and `models/model_final.pkl` remain untouched. `models/model_candidate_v2g.pkl` only changes when `python src\retrain.py` is run.

**Environment Variables:**
- `PHISHING_DB_PATH` — path to the review-queue SQLite database (default: `data/feedback/review_queue.db`).
- `PHISHING_MODELS_DIR` — directory containing `model_v2g.pkl`, `model_candidate_v2g.pkl`, `model_final.pkl`, and `model.pkl` (default: `models/`).

### Demo: feedback loop
1. **Analyze:** Open the **Inspect URL** tab in `streamlit run app/streamlit_app.py`, enter a full URL (with `http://` or `https://`), and click **Analyze URL**.
2. **Report:** Expand **Report URL / Submit Correction to Review Queue**, select the proposed label, and click **Submit to Review Queue**.
3. **Approve:** Switch to the **Reviewer Triage Queue** tab, select the pending record ID, choose an approval decision, and click **Commit Decision**.
4. **Retrain:** Run `python src\retrain.py` to train `models/model_candidate_v2g.pkl` from approved non-demo rows without altering `models/model_v2g.pkl`, `models/model_candidate.pkl`, or `models/model_final.pkl`.
5. **Select Candidate:** In the sidebar **Active Model Engine** selector, choose **Candidate** to inspect predictions with the retrained `v2g` candidate (`model_candidate_v2g.pkl`). In Candidate mode, active exact-URL reviewer verdicts (`src/reviewed_urls.py`, normalized by scheme/host, stripping `www.`, dropping fragment, stripping trailing `/` from path, and keeping query string) are applied directly; verdicts remain active for `REVIEW_TTL_DAYS = 90` days (an arbitrary expiry choice; expired rows remain in SQLite but are ignored by lookup).

*(Note: In this demo, the reporter and reviewer are the same person; that is a demo-only simplification—in production, reporting and approval must be separated across independent roles.)*

### Automated Unit Test Suite
Execute the full automated test suite:
```bash
python -m pytest -q
```
The test suite runs in isolated temporary directories (via `PHISHING_DB_PATH` and `PHISHING_MODELS_DIR`) and never changes `models/` or `data/feedback/`. `models/model_candidate_v2g.pkl` only changes when `python src\retrain.py` is run.

---

## 📂 Project Directory Layout

```text
phishing-url-detection/
├── app/
│   └── streamlit_app.py          # 3-tab Streamlit dashboard (Inspect, Review Queue, Model Card)
├── data/
│   ├── feedback/
│   │   └── review_queue.db       # SQLite human-in-the-loop review queue
│   ├── fresh_feeds/
│   │   ├── fresh_headline_balanced.csv  # 600 balanced fresh URLs (300 phish, 150 home, 150 deep)
│   │   ├── fresh_full_unbalanced.csv    # 920 full fresh URLs
│   │   ├── legit_deep_paths.csv         # 150 crawled deep-path legitimate URLs
│   │   ├── openphish_2026-11-24.txt     # 300 OpenPhish attacks dated 2026-11-24
│   │   └── top-1m.csv                   # Tranco top-400 portals snapshot
│   ├── processed/
│   │   └── features_setup_a.parquet     # Extracted 17 lexical features (235,795 rows)
│   └── raw/
│       └── PhiUSIIL_Phishing_URL_Dataset.csv
├── docs/
│   ├── RESULTS.md                # Programmatically compiled tables for G1 to G8 and claims audit
│   └── VIVA_QA.md                # 10 critical viva defense questions and answers
├── models/
│   ├── model.pkl                 # Baseline champion model (trained on PhiUSIIL only)
│   ├── model_final.pkl           # Legacy retrained model (PhiUSIIL + Fresh feeds at W=50)
│   ├── model_v2g.pkl             # Default production model (features_v3, locked-test evaluated)
│   ├── model_candidate_v2g.pkl   # Isolated v2g candidate model produced by src/retrain.py
│   ├── model_candidate.pkl       # Legacy Setup A candidate artifact (not loaded by app)
│   ├── MODEL_CARD_v2g.md         # Programmatic model card for default model v2g
│   └── MODEL_CARD.md             # Legacy model card for model_final.pkl (CV metrics)
├── reports/
│   ├── figures/                  # Publication-grade exploratory and evaluation plots
│   ├── eda_report.md             # Full exploratory data analysis report
│   ├── experimental_findings.json# Saved numerical metrics for G1-G8 gap experiments
│   ├── model_benchmark_results.json # Saved numerical metrics for 4 classical algorithms
│   └── phase4_format_artifact.md # Format artifact probe and feedback loop diagnostic
├── src/
│   ├── build_fresh_set.py        # Constructs balanced fresh evaluation feeds
│   ├── build_results_doc.py      # Programmatic generator for docs/RESULTS.md
│   ├── db.py                     # SQLite database manager for review queue
│   ├── experiments.py            # Initial paper gap experiments runner
│   ├── features.py               # 17 URL-only lexical feature extractor engine
│   ├── phase4_final_experiments.py # Final G8 evasion, ablation, G3 noise, G7 balancing & model_final
│   ├── phase4_format_artifact.py # Diagnostic probe on root slashes, www-prefix, and weights
│   ├── retrain.py                # Safe offline candidate model retraining engine
│   └── train.py                  # 4-model baseline training and cross-validation benchmark
├── tests/
│   ├── test_features.py          # Unit tests for URL lexical extractor
│   └── test_phase5.py            # 8 unit tests for app verdict boundaries, DB, and retrain isolation
├── requirements.txt              # Pinned environment dependencies via pip freeze
└── README.md                     # Comprehensive project documentation
```

---

## 📊 Summary of Key Empirical Results

Headline operational metrics are the locked-test numbers of `v2g` read from `reports/phase7_locked_eval.json` (see `models/MODEL_CARD_v2g.md` and Section **Locked test evaluation** in [`docs/RESULTS.md`](docs/RESULTS.md)). The legacy `model_final.pkl` 5-fold CV numbers below are optimistic.

| Evaluation Experiment | Baseline Champion (`model.pkl`) | Legacy `model_final.pkl` (CV, optimistic) | Key Finding |
| :--- | :---: | :---: | :--- |
| **G1: Fresh Feeds F1-Score** | 66.67% | **84.18% +/- 2.56%** | Retraining at $W=50$ overcomes the format artifact shortcut. |
| **G1: Legit Homepage FPR (CV, optimistic)** | 100.00% | **12.67% +/- 3.89%** | `model_final`, 5-fold CV on the dev set (optimistic; the same model scored 35.05% / 84.09% on the locked test). |
| **G1: Legit Deep-Path FPR (CV, optimistic)** | 100.00% | **59.33% +/- 14.82%** | `model_final`, 5-fold CV on the dev set (optimistic; the same model scored 35.05% / 84.09% on the locked test). `v2g` reaches 15.91% deep-path FPR on the locked test (read from `reports/phase7_locked_eval.json`), which is consistent with the PhiUSIIL-trained model's failure coming from its training-data format rather than from a limit of lexical features; this was not isolated by a separate experiment. |
| **G1: Fresh Phishing Recall** | 100.00% | **98.67% +/- 1.25%** | Retains high recall on active zero-day phishing feeds. |
| **G1: Historical Retention** | 99.52% | **99.21% +/- 0.02%** | No catastrophic forgetting on historical PhiUSIIL test data. |
| **G5: True Pipeline Latency** | - | **5.85 ms/URL** | 0.06 ms extraction + 5.78 ms inference (machine-dependent sub-10ms scan). |
| **G8: Trailing Slash Evasion**| - | **-11.00% Recall Drop** | Stripping root `/` drops recall to 87.67%, exposing formatting sensitivity. |

### Known Limits
- **Confident errors outside triage:** Review triage only flags 0.40 <= P <= 0.60, so confident errors are not flagged. Two hand-picked examples (anecdotes, not rates) scored by `model_final`: `https://google.com/search?q=machine+learning` scored 96.57% phishing and `https://web.whatsapp.com/` scored 97.84% phishing, although both are legitimate. The headline rates are the locked-test numbers of the default model `v2g`, read from `reports/phase7_locked_eval.json`. Such cases need the Report URL button.
- **Homepage Format Sensitivity (`model_final` only; `v2g` ignores `www.` and `/` by construction):** For `model_final`, the 12.67% (CV, optimistic) homepage FPR is measured on the `https://domain/` format only. On held-out domains, `https://domain` gave 100.00% FPR and constructed `https://www.domain/` 98.67%, while constructed `https://www.domain` gave 0.00% (`reports/format_grid.json`), showing `model_final` learned the URL templates of its training data. In contrast, `v2g` ignores `www.` and the trailing `/` by construction (`src/features_v3.py`).

### Experiment v2a (exploratory)
- **Setup:** Trains `models/model_v2a.pkl` on `data/phreshphish/train_urls.parquet` using the 17 lexical features from `src/features.py` and the `MODEL_CARD.md` XGBoost hyperparameters (holding out the most recent 10% of train by date for early stopping/reporting), then evaluates at threshold `0.50` on PhreshPhish test, all PhiUSIIL rows, the 600 fresh set (full and unseen registered domains), the 150-homepage format grid, assumed base rates (`0.05%`, `1%`, `5%`), top-8 gain features, and 6 public anecdote URLs (`reports/phase7_v2a_results.json`).
- **Methodology & Governance:** The 600 fresh set was **not** used for any choice of `model_v2a`. Further variants must be chosen on the PhreshPhish validation split only, and the decisive evaluation will be a locked test set.
- **Commands:**
  ```bash
  python src/fetch_phreshphish.py --stats-only
  python src/phase7_v2a.py
  python src/build_results_doc.py
  ```

### Experiment v2 variants (dev set)
- **Setup:** Compares `v2a` against `v2b` (raw `features.py` on PhreshPhish fit + PhiUSIIL <=100k/class + fit-side `www.`/trailing-`/` format augmentation), `v2c` (`features_v2.py` canonical URL features on PhreshPhish fit only), and `v2d` (`features_v2.py` on the `v2b` mix with the same augmentation), with early stopping on PhreshPhish time-ordered validation only (`reports/phase7_variants_results.json`).
- **Pre-Registered Selection Rule & Governance:** Selects the variant with lowest worst-case FPR across the 4 dev homepage formats subject to dev phishing recall `>= 90%` and PhreshPhish domain-disjoint F1 within 5 points of `v2a` (without relaxing the rule if none pass). Final claims will come only from the locked test set, and no query-string benign URLs exist in any training data (PhreshPhish benign: `0.02%`, PhiUSIIL benign: `0%`).
- **Commands:**
  ```bash
  python src/phase7_variants.py
  python src/build_results_doc.py
  ```


### Experiment v2 variants 2 (dev set)
- **Setup:** Adds `src/features_v3.py` (canonical scheme + host + path only, stripping query string and fragment before every feature) and compares `v2d`, `v2e` (`features_v3`, no query URLs), `v2f`/`v2f1` (`features_v2`, capped benign query URLs at weight `20`/`1`), and `v2g`/`v2g1` (`features_v3`, capped benign query URLs at weight `20`/`1`) trained with the `v2d` mix and early stopping on PhreshPhish validation (`reports/phase7_variants2_results.json`).
- **Pre-Registered Selection Rule & Governance:** Applies across all six variants (`v2d`, `v2e`, `v2f`, `v2f1`, `v2g`, `v2g1`): chooses the variant with the lowest mean of dev homepage FPR, dev deep-path FPR, and dev query FPR subject to dev phishing recall `>= 88%` and PhreshPhish domain-disjoint F1 within 6 points of `v2a` (without relaxing the rule if none pass). Final claims come only from the locked test set.
- **Outcome:** Chosen variant `v2g` (`SELECTED`): Selected v2g with mean 3-subtype dev FPR 7.62% (home=1.33%, deep=8.00%, query[all_urls]=13.54%; dev recall 89.67%, PhreshPhish domain-disjoint F1 86.44%).
- **Commands:**
  ```
  python src/phase7_variants2.py
  python src/build_results_doc.py
  ```

### Locked test evaluation
- **Protocol (Runs Once):** Reads `chosen_variant` only from `reports/phase7_variants2_results.json` (plus labelled references `v2d`, `v2e`, `v2a`, `model_final.pkl`), verifies the `locked_test_urls.csv` SHA-256 against `MANIFEST.json` and zero domain overlap with PhreshPhish/PhiUSIIL/dev, evaluates at `0.50` with 2,000-resample 95% bootstrap intervals (`seed=42`), and saves to `reports/phase7_locked_eval.json` (never overwriting).
- **Pre-Registered Criteria & Governance:** Phishing recall `>= 85%`, homepage FPR `<= 10%`, deep-path FPR `<= 25%`, query FPR `<= 30%` (subtypes with `< 40` domains flagged `indicative only`). If any criterion fails, `models/model_final.pkl` stays in the app and the result is reported as it is.
- **Outcome (`ALL_CRITERIA_PASSED`):** All pre-registered locked-test criteria passed on point estimates.
- **Commands:**
  ```
  python src/phase7_locked_eval.py
  python src/build_results_doc.py
  ```

---

## 🎓 Academic Defense Resources
- **Key Results & Claims Audit:** [`docs/RESULTS.md`](docs/RESULTS.md)
- **Viva Defense Questions & Answers:** [`docs/VIVA_QA.md`](docs/VIVA_QA.md)
- **Production Model Card:** [`models/MODEL_CARD.md`](models/MODEL_CARD.md)

---

## 📜 License
This project is licensed under the MIT License.
