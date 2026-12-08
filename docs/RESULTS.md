# Empirical Results & Paper Gap Closures (G1 – G8)

**Project:** Phishing URL Detection System using Machine Learning
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)
**Base Paper:** Aldhuwayhi & Alromih (*IEEE Access*, 2026)
**Provenance Note:** All metrics in this document were compiled programmatically by `src/build_results_doc.py` directly from saved execution result files (`reports/*.json` and `models/MODEL_CARD.md`). Zero numbers were typed by hand.

---

## Experiment G1: Cross-Dataset Generalization on Real Fresh Feeds

### Table G1-A: Baseline Champion on Raw Fresh Feeds (N = 600)
*Evaluated on `data/fresh_feeds/fresh_headline_balanced.csv`. (Source: `reports/experimental_findings.json`)*

| Metric | Fresh Headline Value | Historical PhiUSIIL Test Set | Real-World Delta | Producing Script |
| :--- | :---: | :---: | :---: | :--- |
| **Accuracy** | **50.00%** | 99.59% | -49.59% | `src/experiments.py` |
| **Precision** | **50.00%** | 99.91% | -49.91% | `src/experiments.py` |
| **Phishing Recall** | **100.00%** (300/300) | 99.15% | +0.85% | `src/experiments.py` |
| **F1-Score** | **66.67%** | 99.52% | -32.85% | `src/experiments.py` |
| **ROC-AUC** | **0.7430** | 0.9982 | -0.2552 | `src/experiments.py` |
| **Overall False Positive Rate (FPR)** | **100.00%** (300/300) | 0.08% | +99.92% | `src/experiments.py` |
| **Legit Homepage FPR** | **100.00%** (150/150) | - | - | `src/experiments.py` |
| **Legit Deep-Path FPR** | **100.00%** (150/150) | - | - | `src/experiments.py` |

### Table G1-B: Legacy Retrained Model on Held-Out Fresh Feeds (5-Fold StratifiedGroupKFold, W=50)
*Evaluated with PSL private domain grouping across 5 folds (optimistic legacy `model_final` CV; headline metrics are the locked-test numbers of `v2g` read from `reports/phase7_locked_eval.json`).*

| Metric | Baseline Champion (W=0) | Retrained Model (W=50 CV) | Producing Script |
| :--- | :---: | :---: | :--- |
| **Fresh Feeds F1-Score** | 66.67% +/- 0.00% | **84.18% +/- 2.56%** | `src/phase4_final_experiments.py` |
| **Legit Homepage FPR (CV, optimistic)** | 100.00% +/- 0.00% | **12.67% +/- 3.89%** | `src/phase4_final_experiments.py` |
| **Legit Deep-Path FPR (CV, optimistic)** | 100.00% +/- 0.00% | **59.33% +/- 14.82%** | `src/phase4_final_experiments.py` |
| **Fresh Accuracy** | 50.00% +/- 0.00% | **81.33% +/- 3.60%** | `src/phase4_final_experiments.py` |
| **Fresh Precision** | 50.00% +/- 0.00% | **73.53% +/- 4.26%** | `src/phase4_final_experiments.py` |
| **Fresh Phishing Recall** | 100.00% +/- 0.00% | **98.67% +/- 1.25%** | `src/phase4_final_experiments.py` |
| **PhiUSIIL Test Retention F1** | 99.52% +/- 0.00% | **99.21% +/- 0.02%** | `src/phase4_final_experiments.py` |

### Table G1-C: Phishing Recall Split by Hosting Platform (Baseline Model)
*Note: Baseline flags every URL as phishing, so recall by platform is uninformative (all categories exhibit 100% recall).*

| Hosting Platform Category | Sample Count | Phish Caught | Recall (%) | Producing Script |
| :--- | :---: | :---: | :---: | :--- |
| **Abuse Platforms (`pages.dev`, `netlify.app`, `blogspot.com`, `gitbook.io`)** | **154** | **154** | **100.00%** | `src/experiments.py` |
| **All Other Phishing Domains** | **146** | **146** | **100.00%** | `src/experiments.py` |
| **Total Phishing URLs** | **300** | **300** | **100.00%** | `src/experiments.py` |

### Table G1-D: Held-Out Legitimate Homepage Format Grid (5-Fold StratifiedGroupKFold, W=50)
*The www. variants (https://www.d/ and https://www.d) are constructed strings, not verified URLs. (Source: `reports/format_grid.json`)*

| URL Variant | String Type | FPR @ 0.50 (Mean +/- Std) | Mean P(phish) (Mean +/- Std) | Producing Script |
| :--- | :--- | :---: | :---: | :--- |
| `https://d/` (CV, optimistic) | Non-`www.` string | **12.67% +/- 3.89%** | 0.1894 +/- 0.0282 | `src/phase6_format_grid.py` |
| `https://d` | Non-`www.` string | **100.00% +/- 0.00%** | 0.9896 +/- 0.0057 | `src/phase6_format_grid.py` |
| `https://www.d/` | Constructed `www.` string (not verified) | **98.67% +/- 1.63%** | 0.9410 +/- 0.0116 | `src/phase6_format_grid.py` |
| `https://www.d` | Constructed `www.` string (not verified) | **0.00% +/- 0.00%** | 0.0056 +/- 0.0048 | `src/phase6_format_grid.py` |

---

## Experiment G2: Domain Leakage Evaluation (Random Split vs Domain-Grouped Split)
*Evaluated across 220,086 unique domains on the full PhiUSIIL dataset. (Source: `reports/experimental_findings.json`)*

| Model Architecture | Random Split F1 | Domain-Grouped F1 | F1 Difference | Producing Script |
| :--- | :---: | :---: | :---: | :--- |
| **Decision Tree** | 99.48% | 99.48% | **+0.00%** | `src/experiments.py` |
| **Random Forest** | 99.48% | 99.49% | **+0.01%** | `src/experiments.py` |
| **XGBoost** | 99.51% | 99.51% | **+0.00%** | `src/experiments.py` |

---

## Experiment G3: Crowdsourced Label Noise Injection & Uncertainty Triage

### 1. Uncertainty Triage Queue (|P - 0.5| <= 0.10)
*Scope: PhiUSIIL test split, baseline model. (Source: `reports/experimental_findings.json`)*
- **Flagged for Human Review:** **16** / 47,159 test URLs (**0.03%**)
- **Auto-Resolved Confident:** **47143** / 47,159 test URLs (**99.97%**)

### 2. Fresh-Data Label Noise Cross-Validation (W = 10)
*Produced by: `src/phase4_final_experiments.py` (Source: `reports/phase4_final_experiments_results.json`)*

F1 drops from 80.79% at 0% noise to 75.21% at 20% noise, and overall legit FPR rises from 46.67% to 62.33%. PhiUSIIL test F1 stays near 99.3% - 99.4% because fresh data represents approximately 2.5% of total training sample weight.

| Noise Level | Held-Out Fresh F1 | Overall Legit FPR | Legit Home FPR | Legit Deep FPR | PhiUSIIL F1 | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0% Noise** | 80.79% +/- 1.66% | 46.67% +/- 5.06% | 25.33% +/- 4.52% | 68.00% +/- 9.57% | 99.33% +/- 0.01% | `src/phase4_final_experiments.py` |
| **5% Noise** | 80.42% +/- 1.88% | 47.33% +/- 6.20% | 26.00% +/- 4.42% | 68.67% +/- 12.75% | 99.34% +/- 0.02% | `src/phase4_final_experiments.py` |
| **10% Noise** | 79.28% +/- 2.52% | 51.00% +/- 8.47% | 30.67% +/- 8.54% | 71.33% +/- 16.94% | 99.37% +/- 0.01% | `src/phase4_final_experiments.py` |
| **20% Noise** | 75.21% +/- 2.81% | 62.33% +/- 9.29% | 48.00% +/- 8.59% | 76.67% +/- 14.14% | 99.42% +/- 0.03% | `src/phase4_final_experiments.py` |

---

## Experiment G4: Controlled 4-Model Baseline Benchmark on PhiUSIIL
*Evaluated on 47,159 held-out PhiUSIIL test samples. (Source: `reports/model_benchmark_results.json`)*

| Model Architecture | Feature Setup | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression** | Setup A (17 Lexical) | 99.13% | 99.34% | 98.62% | **98.98%** | 0.9954 | `src/train.py` |
| **Decision Tree** | Setup A (17 Lexical) | 99.58% | 99.85% | 99.16% | **99.50%** | 0.9973 | `src/train.py` |
| **Random Forest** | Setup A (17 Lexical) | 99.58% | 99.87% | 99.16% | **99.51%** | 0.9978 | `src/train.py` |
| **XGBoost** | Setup A (17 Lexical) | 99.59% | 99.89% | 99.15% | **99.52%** | 0.9982 | `src/train.py` |
| **Setup B (XGBoost with Content)** | Setup B (DOM Content) | 99.99% | 100.00% | 99.99% | **99.99%** | 1.0000 | `src/train.py` |

---

## Experiment G5: True End-to-End Latency Benchmark
*Produced by: `src/phase4_final_experiments.py` (Source: `reports/phase4_final_experiments_results.json`)*
*Latency is machine-dependent.*

### 1. Single-URL Latency (Sequential Profiling on 1,000 URLs)
- **Feature Extraction:** 0.0643 ms/URL
- **Model Inference (XGBoost):** 5.7832 ms/URL
- **Total End-to-End Mean:** **5.8475 ms/URL**
- **95th Percentile Latency:** **8.9281 ms/URL**

### 2. Batch-Amortized Latency (Vectorized Batch of 1,000 URLs)
- **Batch Feature Extraction:** 0.0284 ms/URL
- **Batch Model Inference:** 0.0056 ms/URL
- **Total Batch-Amortized:** **0.0340 ms/URL**

### 3. Remote Webpage Content Fetch Latency
- **HTML DOM Download:** *500 - 2,000 ms (assumption, not measured)*

---

## Experiment G6: Explainability & Feature Importance via Tree SHAP
*Produced by: `src/experiments.py` (Source: `reports/experimental_findings.json`)*

| Rank | Feature Identifier | Mean Absolute SHAP Value | Lexical Dimension | Producing Script |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `has_https` | **3.9077** | Structural Lexical | `src/experiments.py` |
| 2 | `path_length` | **3.3908** | Structural Lexical | `src/experiments.py` |
| 3 | `url_length` | **0.8942** | Structural Lexical | `src/experiments.py` |
| 4 | `is_common_tld` | **0.3691** | Structural Lexical | `src/experiments.py` |
| 5 | `count_digits` | **0.3689** | Structural Lexical | `src/experiments.py` |
| 6 | `count_subdomains` | **0.2423** | Structural Lexical | `src/experiments.py` |
| 7 | `count_dots` | **0.1926** | Structural Lexical | `src/experiments.py` |
| 8 | `tld_length` | **0.1808** | Structural Lexical | `src/experiments.py` |
| 9 | `letter_ratio` | **0.1564** | Structural Lexical | `src/experiments.py` |
| 10 | `domain_length` | **0.1394** | Structural Lexical | `src/experiments.py` |

---

## Experiment G7: Class Balancing Ablation Study (on PhiUSIIL only)
*Produced by: `src/experiments.py` & `src/phase4_final_experiments.py` (Source: `reports/experimental_findings.json`)*

| Balancing Regime | Training Composition | Test Accuracy | Test Precision | Phishing Recall | Test F1-Score | Producing Script |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Natural (Unmodified)** | 107,880 Legit / 80,756 Phish (1.34:1) | 99.59% | 99.91% | 99.15% | **99.53%** | `src/experiments.py` |
| **Cost-Sensitive (Weighted)** | scale_pos_weight=1.3359 | 99.58% | 99.86% | 99.16% | **99.51%** | `src/experiments.py` |
| **Undersampling (Paper Method)** | 80,756 Legit / 80,756 Phish (dropped 27,124 legit) | 99.59% | 99.87% | 99.16% | **99.52%** | `src/experiments.py` |

---

## Experiment G8: Adversarial Evasion Stress Testing
*Evaluated across 5-fold StratifiedGroupKFold on held-out phishing URLs (W=50). (Source: `reports/phase4_final_experiments_results.json`)*

| Adversarial Strategy | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean +/- Std | Signed Evasion Difference | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unmutated Baseline Phishing** | 100.00% | 98.33% | 98.33% | 96.67% | 100.00% | **98.67% +/- 1.25%** | **Baseline (0.00%)** | `src/phase4_final_experiments.py` |
| **Mutation A: Prepend/Ensure HTTPS** | 100.00% | 96.67% | 98.33% | 95.00% | 100.00% | **98.00% +/- 1.94%** | **-0.67%** | `src/phase4_final_experiments.py` |
| **Mutation B: Prepend 'www.' Subdomain** | 100.00% | 100.00% | 100.00% | 98.33% | 100.00% | **99.67% +/- 0.67%** | **+1.00%** | `src/phase4_final_experiments.py` |
| **Mutation C: Add Benign Path (/about)** | 100.00% | 98.33% | 100.00% | 98.33% | 100.00% | **99.33% +/- 0.82%** | **+0.67%** | `src/phase4_final_experiments.py` |
| **Mutation D: Add Hyphen Brand ('paypal-')** | 100.00% | 98.33% | 100.00% | 100.00% | 100.00% | **99.67% +/- 0.67%** | **+1.00%** | `src/phase4_final_experiments.py` |
| **Mutation E: Strip Root Trailing '/'** | 88.33% | 90.00% | 81.67% | 91.67% | 86.67% | **87.67% +/- 3.43%** | **-11.00%** | `src/phase4_final_experiments.py` |

---

## Shortcut Feature Ablation: 17 Features vs 15 Features

### Setup (a): Old Model, No Fresh Data (Historical PhiUSIIL Trained)
*Produced by: `src/experiments.py` (Source: `reports/experimental_findings.json`)*

| Evaluation Dimension | 17 Features (Baseline) | 15 Features (Ablated: -https, -path) | Difference (Delta) | Producing Script |
| :--- | :---: | :---: | :---: | :--- |
| **PhiUSIIL Test Accuracy** | 99.59% | **99.30%** | -0.29% | `src/experiments.py` |
| **PhiUSIIL Test Phish Recall** | 99.15% | **98.84%** | -0.31% | `src/experiments.py` |
| **PhiUSIIL Test F1-Score** | 99.52% | **99.18%** | -0.34% | `src/experiments.py` |
| **Fresh Feeds Accuracy** | 50.00% | **49.67%** | -0.33% | `src/experiments.py` |
| **Fresh Feeds Phish Recall** | 100.00% | **99.33%** | -0.67% | `src/experiments.py` |
| **Fresh Feeds F1-Score** | 66.67% | **66.37%** | -0.30% | `src/experiments.py` |
| **Fresh Feeds Deep-Path FPR** | 100.00% | **100.00%** | 0.00% | `src/experiments.py` |
| **Fresh Feeds Homepage FPR** | 100.00% | **100.00%** | 0.00% | `src/experiments.py` |

### Setup (b): Retrained Model with Fresh Data (W = 50, 5-Fold Grouped CV)
*Produced by: `src/phase4_final_experiments.py` (Source: `reports/phase4_final_experiments_results.json`)*

| Evaluation Dimension | 17 Features (Full Setup A) | 15 Features (Ablated: -https, -path) | Difference (Delta) | Producing Script |
| :--- | :---: | :---: | :---: | :--- |
| **Held-Out Fresh F1-Score (%)** | 84.18% +/- 2.56% | **80.61% +/- 1.08%** | **-3.57%** | `src/phase4_final_experiments.py` |
| **Held-Out Legit Home FPR (%) (CV, optimistic)** | 12.67% +/- 3.89% | **14.00% +/- 3.27%** | **+1.33%** | `src/phase4_final_experiments.py` |
| **Held-Out Legit Deep FPR (%) (CV, optimistic)** | 59.33% +/- 14.82% | **73.33% +/- 6.99%** | **+14.00%** | `src/phase4_final_experiments.py` |
| **Historical PhiUSIIL F1-Score (%)** | 99.21% +/- 0.02% | **98.80% +/- 0.03%** | **-0.41%** | `src/phase4_final_experiments.py` |

---

## Claims Audit: Empirical Evidence vs Non-Claims & Limits

### 1. What the Empirical Evidence Supports
- **Zero-Network Lexical Feasibility:** 17 URL-only lexical features classify historical PhiUSIIL test URLs with 99.52% F1-score (PhiUSIIL random split) and 5.85 ms end-to-end latency without visiting or downloading remote web pages.
- **Identification of Dataset Format Artifact Shortcut:** In PhiUSIIL, 100% of legitimate URLs start with https://www. (phishing: 41.36%), 100% are https, 100% have an empty path and none ends with '/'. Fresh legitimate URLs that differed in any of these (trailing '/', missing www., or a path) were flagged as phishing.
- **Canonical Query-Blind Generalization (`v2g`, Single-Run Locked Test Set, Threshold 0.50):** Training `model_v2g.pkl` (`features_v3.py` canonical scheme + host + path, ignoring query/fragment, leading `www.`, and root `/`) on PhreshPhish + PhiUSIIL balanced sample + fit-side augmentation + capped benign query URLs (weight 20) achieved **87.50%** phishing recall (95% CI [83.56%, 91.07%], N=280), **9.97%** homepage FPR ([6.75%, 13.50%], 311 domains), **15.91%** deep-path FPR ([8.31%, 24.68%], 63 domains), and **17.39%** query FPR ([3.39%, 35.72%], 21 domains; indicative only), with **13.37%** overall legit FPR. On the exact same locked set, legacy `model_final.pkl` scored **35.05%** homepage FPR, **84.09%** deep-path FPR, and **97.10%** query FPR, confirming its earlier CV estimates were optimistic.
- **Invariance Across Classical Balancing Regimes (on PhiUSIIL only):** Natural class distribution (1.34:1), cost-sensitive weighting, and artificial undersampling produce virtually identical performance (~99.51% - 99.53% F1 on PhiUSIIL only); no measurable benefit from undersampling was seen on PhiUSIIL with these models.
- **Legacy Formatting Sensitivity in Raw Features (G8):** Under legacy raw features (`model_final` 5-fold CV), stripping the root '/' dropped recall by 11.00 points (98.67% to 87.67%). Canonicalizing leading `www.` and root `/` in `features_v2.py` / `features_v3.py` removes this formatting sensitivity.

### 2. What the Empirical Evidence Does NOT Support
- **Does NOT prove universal zero-day generalization:** Locked-set testing across 968 disjoint URLs gives 87.50% phishing recall, 9.97% homepage FPR, 15.91% deep-path FPR, and 17.39% query FPR (indicative only, 21 domains), and does not prove immunity to time shift or future adversarial campaigns.
- **No campaign leak detected with coarse clustering:** Normalizing hostnames into pattern templates showed legacy CV recall changed from 98.67% to 98.33% (-0.34 points, within fold std 1.05), indicating no cross-fold campaign memorization under this clustering scheme, without guaranteeing absence of subtle registrar correlations.
- **Does NOT replace content inspection for high-assurance enterprise security:** `v2g` still exhibits 15.91% deep-path FPR and 17.39% query FPR (indicative only) on lexical features alone and ignores query strings/fragments completely, so query-only attacks and subtle legitimate paths still require content or reputation telemetry.
- **Confident errors outside triage:** Review triage only flags `0.40 <= P <= 0.60`, so confident errors are not flagged. Two hand-picked examples (anecdotes, not rates) scored by `model_final`: `https://google.com/search?q=machine+learning` scored **96.57%** phishing (`v2g`: **16.65%**) and `https://web.whatsapp.com/` scored **97.84%** phishing (`v2g`: **63.40%**), although both are legitimate. The headline rates are the locked-test numbers of the default model `v2g`, read from `reports/phase7_locked_eval.json` (homepage FPR 9.97%, deep-path FPR 15.91%, query FPR 17.39% indicative, phishing recall 87.50%). Such cases need the Report URL button.

### 3. Documented Operational Limitations
1. **Popular-Site Bias in Legitimate Distribution:** Locked legitimate homepages, deep paths, and query URLs come from Tranco ranks 1501-2000 (and historical PhiUSIIL contains bare HTTPS www-prefixed portals), so long-tail and small legitimate domains are not represented.
2. **Query Subtype Indicative Only (21 Domains):** Locked query evaluation covers 69 URLs across only 21 registered domains (< 40 domain adequacy threshold), producing a wide bootstrap CI ([3.39%, 35.72%]).
3. **Time Shift & Single Locked Snapshot:** PhreshPhish and 2024 PhiUSIIL training URLs precede the locked OpenPhish snapshot; multi-month temporal drift requires ongoing feed ingestion and monitoring.
4. **Query-Blind Trade-Off (`features_v3.py`):** Removing query strings and fragments before feature extraction eliminates the ~91%-98% query false-positive collapse seen in `v2d`, at the cost that malicious payloads hidden exclusively inside query parameters are invisible to `v2g`.
5. **Residual Deep-Path False Positive Rate (15.91%):** Complex legitimate deep paths still incur false positives without page content or domain-reputation context (though markedly lower than legacy `model_final`'s 84.09% on the exact same locked set).
6. **Legacy Model Optimism (`model_final.pkl`):** On the locked test set, `model_final.pkl` suffered 35.05% homepage FPR and 84.09% deep-path FPR, showing its earlier 5-fold CV estimates were optimistic.

---

## Experiment v2a (exploratory)
*Note: The 600 fresh set was NOT used for any choice of `model_v2a`. Further variants must be chosen on the PhreshPhish validation split only, and the decisive evaluation will be a locked test set.*

*Trained `models/model_v2a.pkl` on PhreshPhish train only (fit=448,429, 10% time-ordered validation=49,825, dropped train=1, dropped test=0). Evaluated at fixed threshold 0.50. (Source: `reports/phase7_v2a_results.json`)*

### (a) PhreshPhish Test Set Comparison @ 0.50
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FPR | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **model_v2a** | 91.74% | 92.57% | 89.07% | **90.78%** | 0.9717 | 6.02% | `src/phase7_v2a.py` |
| **model.pkl** | 33.84% | 38.39% | 74.05% | **50.57%** | 0.3964 | 100.00% | `src/phase7_v2a.py` |
| **model_final.pkl** | 46.18% | 44.60% | 73.35% | **55.47%** | 0.6175 | 76.68% | `src/phase7_v2a.py` |

### (b) All PhiUSIIL Rows (N = 235,795) for `model_v2a`
- Accuracy: **39.22%** | Precision: **40.68%** | Recall: **91.61%** | F1-Score: **56.34%** | ROC-AUC: **0.5160** | FPR: **100.00%**

### (c) 600 Fresh URLs for `model_v2a` (Full vs Unseen Registered Domain Subset)
| Subset | Total (Phish / Home / Deep) | Overall Acc | Overall F1 | Phishing Recall | Homepage FPR | Deep-Path FPR | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **full_set** | 600 (300 / 150 / 150) | 89.67% | 89.94% | 92.33% | 13.33% | 12.67% | `src/phase7_v2a.py` |
| **unseen_domain_subset_not_in_phreshphish_train** | 379 (285 / 71 / 23) | 89.18% | 92.79% | 92.63% | 18.31% | 30.43% | `src/phase7_v2a.py` |

### (d) Fresh Homepage Format Grid for `model_v2a`
| URL Variant | String Type | FPR @ 0.50 | Mean P(phish) | Producing Script |
| :--- | :--- | :---: | :---: | :--- |
| `https://d/` | non-www string | **13.33%** | 0.3347 | `src/phase7_v2a.py` |
| `https://d` | non-www string | **100.00%** | 0.9815 | `src/phase7_v2a.py` |
| `https://www.d/` | constructed string, not a verified URL | **20.00%** | 0.3903 | `src/phase7_v2a.py` |
| `https://www.d` | constructed string, not a verified URL | **100.00%** | 0.9916 | `src/phase7_v2a.py` |

### Calculated Precision at Assumed Phishing Base Rates (Calculation, Not Measurement)
| Assumed Base Rate | Calculated Precision | Formula Note |
| :---: | :---: | :--- |
| **0.05%** | **0.73%** | calculation from measured TPR and FPR on PhreshPhish test, not a direct measurement |
| **1.00%** | **13.00%** | calculation from measured TPR and FPR on PhreshPhish test, not a direct measurement |
| **5.00%** | **43.78%** | calculation from measured TPR and FPR on PhreshPhish test, not a direct measurement |

### Top 8 Features by Gain (`model_v2a`)
| Rank | Feature | Gain |
| :---: | :--- | :---: |
| 1 | `path_length` | 328.3045 |
| 2 | `count_special_chars` | 268.8067 |
| 3 | `is_common_tld` | 160.7527 |
| 4 | `has_https` | 140.2727 |
| 5 | `domain_length` | 106.6101 |
| 6 | `digit_ratio` | 96.3302 |
| 7 | `has_suspicious_keyword` | 90.7577 |
| 8 | `count_subdomains` | 89.3871 |

### Public URL Anecdotes (Anecdotes Only, Not Population Rates)
| URL | `model_v2a` P(phish) | `model_final.pkl` P(phish) |
| :--- | :---: | :---: |
| `https://www.google.com/search?q=machine+learning` | 97.74% | 57.12% |
| `https://google.com/search?q=machine+learning` | 99.28% | 96.57% |
| `https://web.whatsapp.com/` | 43.42% | 97.84% |
| `https://www.youtube.com` | 99.00% | 0.12% |
| `https://en.wikipedia.org/wiki/Machine_learning` | 1.45% | 70.77% |
| `https://github.com/scikit-learn/scikit-learn` | 2.00% | 10.89% |

---

## Experiment v2 variants (dev set)
*Note: Variants `v2b`, `v2c`, `v2d` are evaluated and selected on the 600-URL dev set (`data/fresh_feeds/fresh_headline_balanced.csv`) only. Final claims will come only from the locked test set. No query-string benign URLs exist in any training data (PhreshPhish benign: 0.02%, PhiUSIIL benign: 0%).*

### 1. PhreshPhish Validation F1 & PhreshPhish Test (All vs Domain-Disjoint)
| Variant | Val F1 | Test All F1 (N) | Test All FPR | Test All AUC | Domain-Disjoint F1 (N) | Domain-Disjoint FPR | Producing Script |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v2a** | 76.20% | 90.78% (168,060) | 6.02% | 0.9717 | 90.58% (85,547) | 13.06% | `src/phase7_variants.py` |
| **v2b** | 76.25% | 87.11% (168,060) | 4.57% | 0.9551 | 87.38% (85,547) | 8.29% | `src/phase7_variants.py` |
| **v2c** | 76.94% | 88.38% (168,060) | 5.02% | 0.9602 | 87.81% (85,547) | 9.34% | `src/phase7_variants.py` |
| **v2d** | 75.81% | 87.84% (168,060) | 5.33% | 0.9507 | 87.84% (85,547) | 8.85% | `src/phase7_variants.py` |

### 2. PhiUSIIL Evaluation (Benign FPR & Phishing Recall)
| Variant | Evaluation Scope | Benign Count | Benign FPR | Phishing Count | Phishing Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v2a** | all_phiusiil_rows (model not trained on PhiUSIIL) | 134,850 | 100.00% | 100,945 | 91.61% |
| **v2b** | unsampled_holdout_not_in_training_sample | 34,850 | 7.96% | 945 | 91.01% |
| **v2c** | all_phiusiil_rows (model not trained on PhiUSIIL) | 134,850 | 14.61% | 100,945 | 89.82% |
| **v2d** | unsampled_holdout_not_in_training_sample | 34,850 | 3.51% | 945 | 92.70% |

### 3. Dev Set (600 URLs) — Full vs Unseen Training Domains
| Variant | Subset | N (Phish / Home / Deep) | Overall F1 | Phish Recall | Homepage FPR | Deep-Path FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v2a** | full_set | 600 (300/150/150) | 89.94% | 92.33% | 13.33% | 12.67% |
| **v2a** | unseen_domains_not_in_any_training_data | 379 (285/71/23) | 92.79% | 92.63% | 18.31% | 30.43% |
| **v2b** | full_set | 600 (300/150/150) | 91.03% | 89.67% | 1.33% | 13.33% |
| **v2b** | unseen_domains_not_in_any_training_data | 377 (285/69/23) | 93.09% | 89.82% | 1.45% | 34.78% |
| **v2c** | full_set | 600 (300/150/150) | 92.28% | 91.67% | 11.33% | 2.67% |
| **v2c** | unseen_domains_not_in_any_training_data | 379 (285/71/23) | 93.57% | 91.93% | 15.49% | 8.70% |
| **v2d** | full_set | 600 (300/150/150) | 94.18% | 91.67% | 1.33% | 4.67% |
| **v2d** | unseen_domains_not_in_any_training_data | 377 (285/69/23) | 94.93% | 91.93% | 1.45% | 17.39% |

### 4. Dev Homepage 4-Format Grid (`www.` variants are constructed strings)
| Variant | `https://d/` | `https://d` | `https://www.d/` (constructed) | `https://www.d` (constructed) |
| :--- | :---: | :---: | :---: | :---: |
| **v2a** | 13.33% | 100.00% | 20.00% | 100.00% |
| **v2b** | 1.33% | 1.33% | 4.00% | 3.33% |
| **v2c** | 11.33% | 11.33% | 11.33% | 11.33% |
| **v2d** | 1.33% | 1.33% | 1.33% | 1.33% |

### 5. Calculated Precision at Assumed Base Rates (Calculation, Not Measurement)
| Variant | 0.05% Base Rate | 1.00% Base Rate | 5.00% Base Rate |
| :--- | :---: | :---: | :---: |
| **v2a** | 0.73% | 13.00% | 43.78% |
| **v2b** | 0.88% | 15.24% | 48.37% |
| **v2c** | 0.83% | 14.45% | 46.82% |
| **v2d** | 0.78% | 13.63% | 45.11% |

### 6. Pre-Registered Selection Rule Result: `SELECTED`
- **Outcome:** Selected v2d with worst-case format FPR 1.33% (dev recall 91.67%, PhreshPhish domain-disjoint F1 87.84%).

### 7. Public URL Anecdotes (Anecdotes Only, Not Population Rates)
| URL | `v2a` | `v2b` | `v2c` | `v2d` | `model_final.pkl` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `https://www.google.com/search?q=machine+learning` | 97.74% | 88.11% | 97.85% | 99.52% | 57.12% |
| `https://google.com/search?q=machine+learning` | 99.28% | 98.69% | 97.85% | 99.52% | 96.57% |
| `https://web.whatsapp.com/` | 43.42% | 12.37% | 72.72% | 63.36% | 97.84% |
| `https://www.youtube.com` | 99.00% | 12.03% | 29.17% | 7.26% | 0.12% |
| `https://en.wikipedia.org/wiki/Machine_learning` | 1.45% | 2.36% | 2.57% | 3.75% | 70.77% |
| `https://github.com/scikit-learn/scikit-learn` | 2.00% | 3.88% | 0.44% | 0.84% | 10.89% |

---

## Experiment v2 variants 2 (dev set)
*Note: Variants `v2d`, `v2e`, `v2f`, `v2f1`, `v2g`, `v2g1` are evaluated and selected on dev data only (`data/fresh_feeds/fresh_headline_balanced.csv` and `data/fresh_feeds/legit_query_urls_dev.csv`), using fixed query sample weights (`20` for `v2f`/`v2g`, `1` for `v2f1`/`v2g1`) and `features_v3.py` (scheme + host + path only). Final claims come only from the locked test set.*

*Training query capping (`data/fresh_feeds/legit_query_urls_train.csv`, dev domains excluded): before cap=502 rows (149 domains) -> after <=2/domain SHA-256 cap=260 rows (149 domains). (Source: `reports/phase7_variants2_results.json`)*

### 1. Training Mix & Fixed Query Weights
| Variant | Extractor | Mix Rows (w=1) | Query Rows | Query Weight | Query Domains | Effective Query Weight Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v2d** | `features_v2.py` | 1,512,624 | 0 | 0 | 0 | 0.00% |
| **v2e** | `features_v3.py` | 1,512,624 | 0 | 0 | 0 | 0.00% |
| **v2f** | `features_v2.py` | 1,512,624 | 260 | 20 | 149 | 0.34% |
| **v2f1** | `features_v2.py` | 1,512,624 | 260 | 1 | 149 | 0.02% |
| **v2g** | `features_v3.py` | 1,512,624 | 260 | 20 | 149 | 0.34% |
| **v2g1** | `features_v3.py` | 1,512,624 | 260 | 1 | 149 | 0.02% |

### 2. Dev Table & Pre-Registered Selection Rule
| Variant | Home FPR | Deep FPR | Query FPR (All) | Query FPR (<=2/dom) | Mean 3-FPR (All) | Dev Phish Recall (>=88%) | PhreshPhish Disjoint F1 (vs v2a -6pt) | Rule Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2d** | 1.33% | 4.67% | 98.46% | 98.85% | 34.82% | 91.67% (PASS) | 87.84% (PASS) | **PASS** |
| **v2e** | 1.33% | 9.33% | 13.54% | 17.24% | 8.07% | 90.00% (PASS) | 86.42% (PASS) | **PASS** |
| **v2f** | 1.33% | 5.33% | 46.77% | 50.00% | 17.81% | 91.00% (PASS) | 87.76% (PASS) | **PASS** |
| **v2f1** | 1.33% | 6.67% | 84.00% | 83.33% | 30.67% | 91.33% (PASS) | 88.02% (PASS) | **PASS** |
| **v2g** | 1.33% | 8.00% | 13.54% | 17.24% | 7.62% | 89.67% (PASS) | 86.44% (PASS) | **PASS** |
| **v2g1** | 1.33% | 9.33% | 13.23% | 17.24% | 7.97% | 90.33% (PASS) | 86.38% (PASS) | **PASS** |

- **Selection Outcome (`SELECTED`, chosen=`v2g`):** Selected v2g with mean 3-subtype dev FPR 7.62% (home=1.33%, deep=8.00%, query[all_urls]=13.54%; dev recall 89.67%, PhreshPhish domain-disjoint F1 86.44%).

### 3. Dev Query Subtype Details (`data/fresh_feeds/legit_query_urls_dev.csv`)
| Variant | All URLs (N / Domains / FPR) | Capped <=2/Domain (N / Domains / FPR) |
| :--- | :---: | :---: |
| **v2d** | 325 / 102 / 98.46% | 174 / 102 / 98.85% |
| **v2e** | 325 / 102 / 13.54% | 174 / 102 / 17.24% |
| **v2f** | 325 / 102 / 46.77% | 174 / 102 / 50.00% |
| **v2f1** | 325 / 102 / 84.00% | 174 / 102 / 83.33% |
| **v2g** | 325 / 102 / 13.54% | 174 / 102 / 17.24% |
| **v2g1** | 325 / 102 / 13.23% | 174 / 102 / 17.24% |

### 4. Dev Homepage 4-Format Grid (`www.` variants are constructed strings)
| Variant | `https://d/` | `https://d` | `https://www.d/` (constructed) | `https://www.d` (constructed) |
| :--- | :---: | :---: | :---: | :---: |
| **v2d** | 1.33% | 1.33% | 1.33% | 1.33% |
| **v2e** | 1.33% | 1.33% | 1.33% | 1.33% |
| **v2f** | 1.33% | 1.33% | 1.33% | 1.33% |
| **v2f1** | 1.33% | 1.33% | 1.33% | 1.33% |
| **v2g** | 1.33% | 1.33% | 1.33% | 1.33% |
| **v2g1** | 1.33% | 1.33% | 1.33% | 1.33% |

### 5. PhreshPhish Validation F1, Test (All & Disjoint), and PhiUSIIL Holdout
| Variant | Val F1 | Phresh Test All F1 (N) | Test All AUC | Phresh Disjoint F1 (N) | PhiUSIIL Holdout Benign FPR (N) | PhiUSIIL Phish Recall (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2d** | 75.81% | 87.84% (168,060) | 0.9507 | 87.84% (85,547) | 3.51% (34,850) | 92.70% (945) |
| **v2e** | 70.10% | 84.90% (168,060) | 0.9378 | 86.42% (85,547) | 3.64% (34,850) | 91.75% (945) |
| **v2f** | 75.44% | 87.52% (168,060) | 0.9497 | 87.76% (85,547) | 3.52% (34,850) | 92.80% (945) |
| **v2f1** | 75.97% | 87.85% (168,060) | 0.9500 | 88.02% (85,547) | 3.54% (34,850) | 92.70% (945) |
| **v2g** | 69.83% | 84.94% (168,060) | 0.9371 | 86.44% (85,547) | 3.89% (34,850) | 91.85% (945) |
| **v2g1** | 70.22% | 85.08% (168,060) | 0.9375 | 86.38% (85,547) | 3.87% (34,850) | 91.75% (945) |

### 6. Public URL Anecdotes (Anecdotes Only, Not Population Rates)
| URL | `v2d` | `v2e` | `v2f` | `v2f1` | `v2g` | `v2g1` | `model_final.pkl` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `https://www.google.com/search?q=machine+learning` | 99.52% | 14.34% | 5.84% | 64.51% | 16.65% | 16.83% | 57.12% |
| `https://google.com/search?q=machine+learning` | 99.52% | 14.34% | 5.84% | 64.51% | 16.65% | 16.83% | 96.57% |
| `https://web.whatsapp.com/` | 63.36% | 66.94% | 64.91% | 64.04% | 63.40% | 65.55% | 97.84% |
| `https://www.youtube.com` | 7.26% | 7.95% | 7.27% | 7.15% | 7.97% | 7.84% | 0.12% |
| `https://en.wikipedia.org/wiki/Machine_learning` | 3.75% | 4.00% | 3.43% | 3.49% | 4.47% | 4.12% | 70.77% |
| `https://github.com/scikit-learn/scikit-learn` | 0.84% | 0.56% | 0.86% | 0.88% | 0.70% | 0.81% | 10.89% |

---

## Locked test evaluation
*Pre-registered single-run evaluation on the domain-disjoint locked set (`locked_test_urls.csv`) at fixed threshold `0.50` with 2,000-resample 95% bootstrap confidence intervals (`seed=42`; domain cluster-bootstrap for legit subtypes, URL bootstrap for phishing). Criteria fixed in advance: phishing recall `>= 85%`, homepage FPR `<= 10%`, deep-path FPR `<= 25%`, query FPR `<= 30%` (subtypes with `< 40` domains are marked **indicative only**). If any criterion fails, `models/model_final.pkl` stays in the app and the result is reported as it is.*

*Source: `reports/phase7_locked_eval.json` | Locked CSV SHA-256: `25cb2cca876a0c4358dc35eba5afde77d5a47b25d6d3b32ec80de562164d3dcb` | Chosen variant (`reports/phase7_variants2_results.json`): `v2g`*

### 1. Chosen Variant & Reference Evaluations (Point Estimate [95% Bootstrap CI], N, Domains)
| Model | Role | Extractor | Phishing Recall | Homepage FPR | Deep-Path FPR | Query FPR | Overall Legit FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v2g** | chosen | `features_v3.py` | **87.50%** [83.56%, 91.07%] (N=280, doms=258) | **9.97%** [6.75%, 13.50%] (N=311, doms=311) | **15.91%** [8.31%, 24.68%] (N=308, doms=63) | **17.39%** [3.39%, 35.72%] (N=69, doms=21) *(indicative only)* | **13.37%** [8.98%, 18.04%] (N=688, doms=315) |
| **v2d** | reference (not chosen) | `features_v2.py` | **88.21%** [84.29%, 92.14%] (N=280, doms=258) | **9.32%** [6.11%, 12.86%] (N=311, doms=311) | **15.91%** [8.41%, 24.75%] (N=308, doms=63) | **91.30%** [78.21%, 100.00%] (N=69, doms=21) *(indicative only)* | **20.49%** [15.54%, 25.72%] (N=688, doms=315) |
| **v2e** | reference (not chosen) | `features_v3.py` | **88.21%** [84.29%, 91.79%] (N=280, doms=258) | **9.97%** [6.75%, 13.50%] (N=311, doms=311) | **17.21%** [9.51%, 26.05%] (N=308, doms=63) | **17.39%** [3.39%, 35.72%] (N=69, doms=21) *(indicative only)* | **13.95%** [9.41%, 18.58%] (N=688, doms=315) |
| **v2a** | reference (not chosen) | `features.py` | **90.36%** [86.79%, 93.93%] (N=280, doms=258) | **25.72%** [21.22%, 30.87%] (N=311, doms=311) | **17.53%** [9.03%, 27.04%] (N=308, doms=63) | **89.86%** [79.16%, 100.00%] (N=69, doms=21) *(indicative only)* | **28.49%** [23.09%, 33.69%] (N=688, doms=315) |
| **model_final** | reference (not chosen) | `features.py` | **99.29%** [98.21%, 100.00%] (N=280, doms=258) | **35.05%** [29.26%, 40.51%] (N=311, doms=311) | **84.09%** [76.24%, 90.85%] (N=308, doms=63) | **97.10%** [92.96%, 100.00%] (N=69, doms=21) *(indicative only)* | **63.23%** [57.57%, 68.28%] (N=688, doms=315) |

### 2. Pre-Registered Criteria Verdict: `ALL_CRITERIA_PASSED`
- **Governance Outcome:** All pre-registered locked-test criteria passed on point estimates.

| Criterion | Measured | 95% Bootstrap CI | Domain Adequacy | Result |
| :--- | :---: | :---: | :--- | :---: |
| `phishing_recall >= 85%` | 87.50% | [83.56%, 91.07%] | adequate (>=40 domains) | **PASS** |
| `homepage_fpr <= 10%` | 9.97% | [6.75%, 13.50%] | adequate (>=40 domains) | **PASS** |
| `deep_path_fpr <= 25%` | 15.91% | [8.31%, 24.68%] | adequate (>=40 domains) | **PASS** |
| `query_fpr <= 30%` | 17.39% | [3.39%, 35.72%] | indicative only (<40 domains) | **PASS** |

### 3. Calculated Precision at Assumed Base Rates (Calculation Only, Not Measurement)
| Assumed Base Rate | Calculated Precision (`chosen`) | Note |
| :---: | :---: | :--- |
| **0.05%** | **0.33%** | calculation from locked TPR and overall legit FPR, not a direct measurement |
| **1.00%** | **6.20%** | calculation from locked TPR and overall legit FPR, not a direct measurement |
| **5.00%** | **25.62%** | calculation from locked TPR and overall legit FPR, not a direct measurement |
