# Phase 4 Format Artifact & Feedback Loop Investigation

**Project:** Phishing URL Detection using Machine Learning  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)  
**Execution Script:** `src/phase4_format_artifact.py`  
**Execution Environment:** Python 3.14.6 | scikit-learn 1.9.1 | XGBoost 3.4.1 | tldextract 5.4.0  
**Verification Rule:** All reported numbers were produced by executed commands in this session.

---

## 1. Part 1: URL Format Probe on Fresh Homepages & Phishing Attacks

Evaluated across the 150 fresh legit homepages (Tranco Top 400) and 300 fresh phishing attacks (OpenPhish) under 4 formatting transformations:

| URL Format Variant | Legit Home Mean $P(\text{phish})$ | Legit FPR @ 0.5 | Phish Mean $P(\text{phish})$ | Phish Recall @ 0.5 |
| :--- | :---: | :---: | :---: | :---: |
| **Variant (a): As is (raw URL)** | 0.999978 | **100.00%** | 0.999982 | **100.00%** |
| **Variant (b): Strip root '/'** | 0.997059 | **100.00%** | 0.862549 | **86.00%** |
| **Variant (c): Strip root '/' + add 'www.'** | 0.006414 | **0.67%** | 0.887919 | **88.67%** |
| **Variant (d): Add 'www.' only** | 0.999816 | **100.00%** | 0.999982 | **100.00%** |

---

## 2. Part 2: Evaluation on Format-Compliant PhiUSIIL Subset

Condition: `has_https == 1` and `path_length == 0`.  
- **Test Subset:** 27,435 samples (26,970 Legit, 465 Phishing).  
- **Train Subset:** 109,670 samples (107,880 Legit, 1,790 Phishing).  

| Evaluation Mode | Accuracy | Precision | Phishing Recall | F1-Score | Confusion Matrix | Legit FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Champion (Trained on Full PhiUSIIL)** | **99.29%** | **93.02%** | **63.01%** | **75.13%** | TN=26,948, FP=22, FN=172, TP=293 | **0.08%** |
| **XGBoost Retrained on Subset Only** | **99.29%** | **92.99%** | **62.80%** | **74.97%** | TN=26,948, FP=22, FN=173, TP=292 | **0.08%** |

---

## 3. Part 3: Feedback-Loop Retraining on Fresh Feeds (StratifiedGroupKFold on Registered Domain)

Evaluated across 5 folds with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and `include_psl_private_domains=True` so `*.pages.dev`, `*.netlify.app`, `*.blogspot.com`, and `*.gitbook.io` form independent domain groups.

### Held-Out Fresh Folds Performance (Mean $\pm$ Std Across 5 Folds)
| Training Regime | Fresh Accuracy | Fresh Precision | Phishing Recall | Fresh F1-Score | Legit Home FPR | Legit Deep FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 50.00% $\pm$ 0.00% | 50.00% $\pm$ 0.00% | 100.00% $\pm$ 0.00% | 66.67% $\pm$ 0.00% | **100.00%** | **100.00%** |
| **Retrained ($W = 1$)** | 61.67% $\pm$ 3.12% | 56.69% $\pm$ 2.06% | 99.67% $\pm$ 0.67% | 72.26% $\pm$ 1.75% | **78.00%** | **74.67%** |
| **Retrained ($W = 10$)** | 76.33% $\pm$ 2.51% | 68.12% $\pm$ 2.38% | 99.33% $\pm$ 0.82% | 80.79% $\pm$ 1.66% | **25.33%** | **68.00%** |
| **Retrained ($W = 50$)** | 81.33% $\pm$ 3.60% | 73.53% $\pm$ 4.26% | 98.67% $\pm$ 1.25% | 84.18% $\pm$ 2.56% | **12.67%** | **59.33%** |

### Historical PhiUSIIL Test Retention (Mean $\pm$ Std Across 5 Folds)
| Training Regime | Accuracy | Precision | Phishing Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 99.59% | 99.91% | 99.15% | 99.52% |
| **Retrained ($W = 1$)** | 99.58% $\pm$ 0.01% | 99.91% $\pm$ 0.00% | 99.12% $\pm$ 0.02% | 99.51% $\pm$ 0.01% |
| **Retrained ($W = 10$)** | 99.43% $\pm$ 0.01% | 99.91% $\pm$ 0.01% | 98.74% $\pm$ 0.02% | 99.33% $\pm$ 0.01% |
| **Retrained ($W = 50$)** | 99.33% $\pm$ 0.01% | 99.91% $\pm$ 0.01% | 98.52% $\pm$ 0.03% | 99.21% $\pm$ 0.02% |

---

## 4. Per-Fold Detailed Breakdowns with Baseline Comparison

### Held-Out Fresh F1-Score (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 66.67% | 66.67% | 66.67% | 66.67% | 66.67% | **66.67% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 71.43% | 70.24% | 72.29% | 75.47% | 71.86% | **72.26% $\pm$ 1.75%** |
| **Retrained ($W=10$)** | 81.08% | 78.15% | 81.63% | 83.10% | 80.00% | **80.79% $\pm$ 1.66%** |
| **Retrained ($W=50$)** | 86.33% | 80.82% | 83.10% | 87.88% | 82.76% | **84.18% $\pm$ 2.56%** |

### Held-Out Legit Home FPR (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | **100.00% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 93.33% | 80.00% | 70.00% | 70.00% | 76.67% | **78.00% $\pm$ 8.59%** |
| **Retrained ($W=10$)** | 26.67% | 23.33% | 20.00% | 23.33% | 33.33% | **25.33% $\pm$ 4.52%** |
| **Retrained ($W=50$)** | 13.33% | 10.00% | 10.00% | 10.00% | 20.00% | **12.67% $\pm$ 3.89%** |

### Held-Out Legit Deep FPR (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | **100.00% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 66.67% | 83.33% | 83.33% | 60.00% | 80.00% | **74.67% $\pm$ 9.57%** |
| **Retrained ($W=10$)** | 66.67% | 83.33% | 70.00% | 53.33% | 66.67% | **68.00% $\pm$ 9.57%** |
| **Retrained ($W=50$)** | 50.00% | 80.00% | 66.67% | 36.67% | 63.33% | **59.33% $\pm$ 14.82%** |

### Held-Out Fresh Accuracy (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 50.00% | 50.00% | 50.00% | 50.00% | 50.00% | **50.00% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 60.00% | 58.33% | 61.67% | 67.50% | 60.83% | **61.67% $\pm$ 3.12%** |
| **Retrained ($W=10$)** | 76.67% | 72.50% | 77.50% | 80.00% | 75.00% | **76.33% $\pm$ 2.51%** |
| **Retrained ($W=50$)** | 84.17% | 76.67% | 80.00% | 86.67% | 79.17% | **81.33% $\pm$ 3.60%** |

### Held-Out Fresh Phishing Recall (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | **100.00% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 100.00% | 98.33% | 100.00% | 100.00% | 100.00% | **99.67% $\pm$ 0.67%** |
| **Retrained ($W=10$)** | 100.00% | 98.33% | 100.00% | 98.33% | 100.00% | **99.33% $\pm$ 0.82%** |
| **Retrained ($W=50$)** | 100.00% | 98.33% | 98.33% | 96.67% | 100.00% | **98.67% $\pm$ 1.25%** |

### Historical PhiUSIIL Test F1-Score Retention (%)
| Training Regime | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Champion, $W=0$)** | 99.52% | 99.52% | 99.52% | 99.52% | 99.52% | **99.52% $\pm$ 0.00%** |
| **Retrained ($W=1$)** | 99.53% | 99.51% | 99.52% | 99.51% | 99.50% | **99.51% $\pm$ 0.01%** |
| **Retrained ($W=10$)** | 99.32% | 99.35% | 99.32% | 99.31% | 99.32% | **99.33% $\pm$ 0.01%** |
| **Retrained ($W=50$)** | 99.19% | 99.21% | 99.22% | 99.19% | 99.23% | **99.21% $\pm$ 0.02%** |
