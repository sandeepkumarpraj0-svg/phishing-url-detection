# Model Card: Phishing URL Detector (Setup A - Final Retrained)

## 1. Model Details
- **Model Name:** `XGBoost_SetupA_Retrained_Fresh_W50`
- **File Location:** `models/model_final.pkl`
- **Architecture:** Gradient Boosted Decision Trees (XGBoost 3.4.1) wrapped in scikit-learn Pipeline
- **Hyperparameters:** `n_estimators=150`, `max_depth=8`, `learning_rate=0.1`, `eval_metric='logloss'`, `random_state=42`
- **Features:** 17 URL-only lexical features (Setup A from IEEE Access PRD specification). Zero DOM, HTML, or external DNS dependencies.
- **Decision Threshold:** Fixed standard threshold of 0.50 (P(phish) >= 0.50). Zero threshold tuning was performed on fresh feeds.

---

## 2. Training Data & Weighting Scheme
The final production model (`model_final.pkl`) is trained on a composite dataset designed to eliminate historical dataset shortcuts while preserving high-volume pattern retention:
- **Historical Baseline Split:** 188,636 URLs from PhiUSIIL (80% stratified training split) with unit sample weight (W=1).
- **Fresh Threat Feeds:** 600 verified URLs from `data/fresh_feeds/fresh_headline_balanced.csv` with upweighted sample weight (W=50):
  - 300 Phishing URLs from OpenPhish Community Feed
  - 150 Legitimate Homepages from Tranco Top 400
  - 150 Legitimate Deep Paths from crawled sitemaps
- **Effective Combined Sample Mass:** 188,636 + (600 x 50) = 218,636 equivalent weighted samples.

---

## 3. Fresh Threat Intelligence Source Dates
All fresh URLs were sourced exclusively from real, live, non-synthetic external feeds:
- **OpenPhish Community Feed:** Snapshot date **2026-11-24** (300 deduplicated phishing URLs).
- **Tranco Top 1M Portals:** Snapshot date **2026-11-22** (Ranks 1 to 400 HTTPS homepages).
- **Legitimate Deep Paths:** Crawl date **2026-11-23** (Path depth >= 1, `.xml` and `sitemap` pages excluded).

---

## 4. Headline Performance & Cross-Validation Metrics

> [!IMPORTANT]
> **Headline Performance Evaluation:**  
> The headline operational metrics reported below are the **5-fold StratifiedGroupKFold cross-validation numbers on held-out fresh data** (W=50, grouped on registered domains with `include_psl_private_domains=True`, `random_state=42`).  
> This is because `model_final.pkl` was trained on all 600 fresh URLs in addition to the PhiUSIIL training split, and therefore has **no independent held-out fresh evaluation split**. The 5-fold grouped CV represents the true out-of-sample generalization capability.

### Headline Cross-Validation Performance (Held-Out Fresh Feeds, W=50)
| Evaluation Dimension | Metric | Baseline Champion (W=0) | Final Retrained Model (W=50 CV) |
| :--- | :--- | :---: | :---: |
| **Headline: Held-Out Fresh Feeds** | **F1-Score** | 66.67% +/- 0.00% | **84.18% +/- 2.56%** |
| | **Legit Homepage FPR** | 100.00% +/- 0.00% | **12.67% +/- 3.89%** |
| | **Legit Deep-Path FPR** | 100.00% +/- 0.00% | **59.33% +/- 14.82%** |
| | **Accuracy** | 50.00% +/- 0.00% | **81.33% +/- 3.60%** |
| | **Precision** | 50.00% +/- 0.00% | **73.53% +/- 4.26%** |
| | **Phishing Recall** | 100.00% +/- 0.00% | **98.67% +/- 1.25%** |
| **Cross-Validation Historical Retention** | **PhiUSIIL Test F1-Score** | 99.52% +/- 0.00% | **99.21% +/- 0.02%** |

### Secondary Historical Evaluation
- **PhiUSIIL Test Split Retention (`model_final.pkl` evaluated on 47,159 test rows):**  
  - F1-Score: **99.17%** (Secondary historical reference; baseline champion was 99.52%)  
  - Accuracy: **99.29%** | Precision: **99.91%** | Phishing Recall: **98.43%**

---

## 5. Documented Operational Limitations
1. **Limited Breadth of Legitimate Deep Paths (50 Domains):**  
   The 150 legitimate deep-path URLs were harvested across only **50 top-ranked domains** via sitemap crawling. While path depth >= 1 is guaranteed, diversity is constrained to high-reputation portals.
2. **Single OpenPhish Daily Threat Snapshot:**  
   The 300 phishing attacks represent a single daily snapshot (**dated 2026-11-24**). Temporal drift and evasive zero-day campaigns across longer operational horizons will require continuous feed integration.
3. **Popular-Site Bias in Legitimate URLs:**  
   Legitimate homepages are derived from Tranco Top 400 websites. Consequently, the model's baseline representation of legitimate sites favors established, high-traffic domains over long-tail, low-volume legitimate personal or small-business websites.
4. **Adversarial Trailing Slash Sensitivity (Root Path Evasion):**  
   Adversarial stress testing (Experiment G8) revealed that **stripping the root trailing `/` drops phishing recall from 98.67% to 87.67%** (an evasion drop of **-11.00%**), which shows the model is sensitive to URL formatting.
