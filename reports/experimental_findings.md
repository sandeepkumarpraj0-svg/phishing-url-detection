# Phase 4 Empirical Findings: Scientific Paper Gap Experiments (G1–G8) & Shortcut Ablation

**Project:** Phishing URL Detection using Machine Learning  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)  
**Base Paper:** Aldhuwayhi & Alromih (*IEEE Access*, 2026)  
**Execution Script:** `src/experiments.py` & `src/build_fresh_set.py`  
**Execution Environment:** Python 3.14.6 | scikit-learn 1.9.1 | XGBoost 3.4.1 | SHAP 0.54.1  
**Verification Rule:** All reported numbers were produced by executed commands in this project session.

---

## 1. Fresh Feeds Composition & Unique Domain Audit

Derived exclusively from real threat intelligence, Tranco top domains, and crawled sitemaps (**zero templated or synthesized URLs**). Legit deep-path URLs ending in `.xml` or containing `"sitemap"` were excluded, refilling to 150 real web pages.

* **Balanced Headline Evaluation Set (`fresh_headline_balanced.csv`):**
  - Total URLs: **600**
  - Total Unique Domains: **448**
  - Phishing URLs (OpenPhish `openphish_2026-11-24.txt`): **300** across **278** unique domains
  - Legit Homepages (Tranco `top-1m.csv` Ranks 1–400): **150** across **150** unique domains
  - Legit Deep Paths (Crawled `legit_deep_paths.csv`): **150** across **32** unique domains
  - Domain-Disjoint Subset: **564** URLs (0% domain overlap with PhiUSIIL 80% train split)
* **Full Unbalanced Set (`fresh_full_unbalanced.csv`):**
  - Total URLs: **920**
  - Total Unique Domains: **708**
  - Phishing URLs: **300** | Legitimate URLs: **620**

---

## 2. G1: Real Fresh-URL Cross-Dataset Evaluation

### Table G1-A: Balanced Headline Set ($N = 600$)
| Metric | Real Fresh Feed Value | Historical PhiUSIIL Test Set | Real-World Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **50.00%** | 99.59% | -49.59% |
| **Precision** | **50.00%** | 99.91% | -49.91% |
| **Recall (Phishing Caught)** | **100.00%** (300/300) | 99.15% | +0.85% |
| **F1-Score** | **66.67%** | 99.52% | -32.85% |
| **ROC-AUC** | **0.7430** | 0.9982 | -0.2552 |
| **Overall False Positive Rate (FPR)** | **100.00%** (300/300) | 0.08% | +99.92% |
| **Overall False Negative Rate (FNR)** | **0.00%** (0/300) | 0.85% | -0.85% |
| **Legit Homepages FPR** | **100.00%** (150/150) | - | - |
| **Legit Deep Paths FPR** | **100.00%** (150/150) | - | - |

### Table G1-B: Domain-Disjoint Subset of Headline Set ($N = 564$)
*URLs whose parent domain never appeared in the PhiUSIIL 80% training split.*
* **Sample Count:** 564 URLs (Phishing: 298, Legitimate: 266)
* **Accuracy:** **52.84%**
* **Precision:** **52.84%**
* **Phishing Recall:** **100.00%** (TP: 298 / 298)
* **F1-Score:** **69.14%**
* **ROC-AUC:** **0.7364**
* **Overall FPR:** **100.00%** (266 / 266)
* **Legit Homepages FPR:** **100.00%** (146 / 146)
* **Legit Deep Paths FPR:** **100.00%** (120 / 120)

### Table G1-C: Full Unbalanced Set ($N = 920$)
*Full union of all verified disjoint URLs (300 phishing + 400 Tranco homepages + 220 crawled deep path pages).*
* **Sample Count:** 920 URLs (Phishing: 300, Legitimate: 620)
* **Accuracy:** **32.61%**
* **Precision:** **32.61%**
* **Phishing Recall:** **100.00%** (TP: 300 / 300)
* **F1-Score:** **49.18%**
* **ROC-AUC:** **0.7364**
* **Overall FPR:** **100.00%** (620 / 620)
* **Legit Homepages FPR:** **100.00%** (400 / 400)
* **Legit Deep Paths FPR:** **100.00%** (220 / 220)

### Table G1-D: Phishing Recall Split by Hosting Platform
| Hosting Platform Group | Sample Count | Phish Caught | Recall (%) |
| :--- | :---: | :---: | :---: |
| **Abuse Platforms (`pages.dev`, `netlify.app`, `blogspot.com`, `gitbook.io`)** | **154** | **154** | **100.00%** |
| **All Other Phishing Domains** | **146** | **146** | **100.00%** |
| **Total Phishing URLs** | **300** | **300** | **100.00%** |

*Detailed platform breakdown:*
- `pages.dev`: 126 URLs | Caught: 126 | Recall: **100.00%**
- `netlify.app`: 4 URLs | Caught: 4 | Recall: **100.00%**
- `blogspot.com`: 17 URLs | Caught: 17 | Recall: **100.00%**
- `gitbook.io`: 7 URLs | Caught: 7 | Recall: **100.00%**

---

## 3. G2: Domain-Grouped Split vs Random Split

Evaluated on full 235,795 rows across 220,086 unique domains:
| Model Architecture | Random Split F1 | Domain-Grouped F1 | F1 Drop (Delta) |
| :--- | :---: | :---: | :---: |
| **Decision Tree** | 99.48% (Acc: 99.6%) | 99.48% (Acc: 99.6%) | **-0.01%** |
| **Random Forest** | 99.48% (Acc: 99.6%) | 99.49% (Acc: 99.6%) | **+0.00%** |
| **XGBoost** | 99.51% (Acc: 99.6%) | 99.51% (Acc: 99.6%) | **-0.00%** |

---

## 4. G3: Uncertainty Triage & Crowdsourced Noise Batches

### Uncertainty-First Review Queue ($|P - 0.5| \le 0.10$)
- **Flagged for Human Review:** **16** / 47,159 URLs (**0.03%**)
- **Auto-Resolved Confident:** **47,143** / 47,159 URLs (**99.97%**)

### Noise Batches at 10%, 25%, and 50% of Training Size ($N=188,636$)
| Batch Size (% of Train) | Batch Samples | Noise Rate | Test Accuracy | Phishing Recall | Test F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10%** (18,863 URLs) | 18,863 | **0%** | 99.60% | 99.16% | 99.53% |
| **10%** (18,863 URLs) | 18,863 | **5%** | 99.60% | 99.16% | 99.54% |
| **10%** (18,863 URLs) | 18,863 | **10%** | 99.59% | 99.15% | 99.53% |
| **10%** (18,863 URLs) | 18,863 | **20%** | 99.60% | 99.15% | 99.53% |
| **25%** (47,159 URLs) | 47,159 | **0%** | 99.60% | 99.16% | 99.53% |
| **25%** (47,159 URLs) | 47,159 | **5%** | 99.60% | 99.14% | 99.53% |
| **25%** (47,159 URLs) | 47,159 | **10%** | 99.59% | 99.13% | 99.52% |
| **25%** (47,159 URLs) | 47,159 | **20%** | 99.60% | 99.16% | 99.54% |
| **50%** (94,318 URLs) | 94,318 | **0%** | 99.60% | 99.16% | 99.53% |
| **50%** (94,318 URLs) | 94,318 | **5%** | 99.60% | 99.13% | 99.53% |
| **50%** (94,318 URLs) | 94,318 | **10%** | 99.59% | 99.13% | 99.52% |
| **50%** (94,318 URLs) | 94,318 | **20%** | 99.59% | 99.12% | 99.52% |

---

## 5. G5: True End-to-End Latency Benchmark

Profiled sequentially on 1,000 URLs:
- **String Parsing & Feature Extraction:** **0.0722 ms/URL**
- **Model Inference (XGBoost):** **5.5698 ms/URL**
- **True End-to-End Latency (Mean):** **5.6420 ms/URL**
- **95th Percentile Latency:** **6.7718 ms/URL**

---

## 6. G6: Tree SHAP Explainability

Global top 8 features by mean $|SHAP|$ value:
1. `has_https`: **3.9077**
2. `path_length`: **3.3908**
3. `url_length`: **0.8942**
4. `is_common_tld`: **0.3691**
5. `count_digits`: **0.3689**
6. `count_subdomains`: **0.2423**
7. `count_dots`: **0.1926**
8. `tld_length`: **0.1808**

---

## 7. G7: Class Balancing Ablation Study (Full Benchmark Table)

| Balancing Regime | Training Composition | Test Accuracy | Test Precision | Phishing Recall | Test F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Natural (Unmodified)** | 107,880 Legit / 80,756 Phish (1.34:1) | **99.59%** | **99.91%** | **99.15%** | **99.53%** |
| **Cost-Sensitive (Weighted)** | `scale_pos_weight = 1.3359` | **99.58%** | **99.86%** | **99.16%** | **99.51%** |
| **Undersampling (Paper Method)** | 80,756 Legit / 80,756 Phish (dropped 27,124 legit) | **99.59%** | **99.87%** | **99.16%** | **99.52%** |

---

## 8. G8: Adversarial Evasion Stress Testing (Real OpenPhish URLs)

Evaluated by attacking champion model with 300 confirmed real phishing attacks:
| Adversarial Strategy | Phishing Recall | Evasion Drop (Delta) |
| :--- | :---: | :---: |
| **Original Unmodified Phishing** | **100.00%** | **0.00%** |
| **Mutation 1: HTTPS Prefix Injection** | **100.00%** | **0.00%** |
| **Mutation 2: Trusted Brand Subdomain** | **100.00%** | **0.00%** |
| **Mutation 3: Benign Path Elongation** | **100.00%** | **0.00%** |
| **Mutation 4: Hyphen Token Obfuscation** | **100.00%** | **0.00%** |

---

## 9. Shortcut Ablation: Retraining Setup A Without `has_https` and `path_length`

### Performance on Historical PhiUSIIL Test Set (47,159 samples)
| Metric | 17 Features (Baseline) | 15 Features (Ablated) | Drop (Delta) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 99.59% | **99.30%** | **-0.29%** |
| **Phishing Recall** | 99.15% | **98.84%** | **-0.31%** |
| **F1-Score** | 99.52% | **99.18%** | **-0.34%** |

### Performance on Real Fresh Feeds ($N = 600$)
- **Fresh Set Accuracy (15 feats):** **49.67%**
- **Fresh Set Phish Recall (15 feats):** **99.33%**
- **Fresh Set Precision (15 feats):** **49.83%**
- **Fresh Set F1-Score (15 feats):** **66.37%**
- **Legit Deep Paths FPR (15 feats):** **100.00%** (150/150)
- **Legit Homepages FPR (15 feats):** **100.00%** (150/150)
