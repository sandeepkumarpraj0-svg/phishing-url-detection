# Model Card: Phishing URL Detector (`model_v2g`)

*Generated programmatically by `src/build_model_card_v2g.py` from `reports/phase7_variants2_results.json` and `reports/phase7_locked_eval.json`. Zero hand-typed numbers.*

## 1. Model Details
- **Model Variant:** `v2g` (`XGBoost_v2g_CanonV3_Mix_Aug_QueryW20`)
- **File Location:** `models/model_v2g.pkl`
- **Architecture:** XGBoost Classifier (`n_estimators=150`, `max_depth=8`, `learning_rate=0.1`, `eval_metric='logloss'`, early stopping on 10% time-ordered PhreshPhish validation)
- **Decision Threshold:** Fixed standard `0.50` (`P(phish) >= 0.50`; triage review band `0.40 <= P <= 0.60`), never tuned on dev or locked test data.
- **Feature Extractor:** `src/features_v3.py` (17 lexical features computed strictly on canonical `scheme + host + path`; zero network calls or HTML fetching).

### Canonicalization Rules (`src/features_v3.py`)
- Query string and fragment are discarded completely before every feature is computed.
- Scheme and host are lowercased, a leading `www.` is stripped from the host, and a root-only trailing `/` is removed (deeper paths stay unchanged).
- `has_https` is read from the raw input scheme before normalization.

---

## 2. Training Data, Format Augmentation & Query Weighting
- **PhreshPhish Train Fit Split:** 448,429 earliest URLs sorted by date (validation early-stopping split: 49,826 most recent train URLs).
- **PhiUSIIL Balanced Sample (`random_state=42`, weight 1):** 100,000 benign + 100,000 phishing URLs (holding out 34,850 benign + 945 phishing rows for holdout checks).
- **Fit-Side Format Augmentation (weight 1):** Across 648,429 fit rows, 288,065 bare/root URLs generated 864,195 leading-`www.` / trailing-`/` variants, yielding 1,512,624 mix rows.
- **Capped Benign Query URLs (`data/fresh_feeds/legit_query_urls_train.csv`, weight 20):** 553 raw rows (164 domains), minus 51 dev-domain rows -> 502 rows (149 domains) before cap -> **260 query rows** across **149 domains** after deterministic SHA-256 cap (`<= 2`/domain).
- **Effective Weight Share (`v2g`):** Query weight sum = 5,200 (260 x 20) out of 1,517,824 total weight (**0.34%** share; all other rows weight 1).

---

## 3. Pre-Registered Dev Selection Rule & Result
- **Rule:** Lowest mean of (homepage FPR, deep-path FPR, query FPR [all_urls]) on dev, subject to dev phishing recall >= 88% and PhreshPhish domain-disjoint F1 within 6 points of v2a.
- **Outcome (`SELECTED`, chosen=`v2g`):** Selected v2g with mean 3-subtype dev FPR 7.62% (home=1.33%, deep=8.00%, query[all_urls]=13.54%; dev recall 89.67%, PhreshPhish domain-disjoint F1 86.44%).

| Variant | Query Weight | Home FPR | Deep FPR | Query FPR (All) | Mean 3-FPR | Dev Recall (>=88%) | PhreshPhish Disjoint F1 (vs v2a -6pt) | Rule Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2d** | 0 | 1.33% | 4.67% | 98.46% | 34.82% | 91.67% (PASS) | 87.84% (PASS) | **PASS** |
| **v2e** | 0 | 1.33% | 9.33% | 13.54% | 8.07% | 90.00% (PASS) | 86.42% (PASS) | **PASS** |
| **v2f** | 20 | 1.33% | 5.33% | 46.77% | 17.81% | 91.00% (PASS) | 87.76% (PASS) | **PASS** |
| **v2f1** | 1 | 1.33% | 6.67% | 84.00% | 30.67% | 91.33% (PASS) | 88.02% (PASS) | **PASS** |
| **v2g** | 20 | 1.33% | 8.00% | 13.54% | 7.62% | 89.67% (PASS) | 86.44% (PASS) | **PASS** |
| **v2g1** | 1 | 1.33% | 9.33% | 13.23% | 7.97% | 90.33% (PASS) | 86.38% (PASS) | **PASS** |

---

## 4. Locked Test Set Evaluation (Single Run, Zero Domain Overlap)
- **Locked CSV SHA-256:** `25cb2cca876a0c4358dc35eba5afde77d5a47b25d6d3b32ec80de562164d3dcb` | Total rows: **968** | Bootstrap: 2,000 resamples (`seed=42`; cluster-resampled by registered domain for legit subtypes, URL-resampled for phishing).
- **Reference Domain Overlaps Verified Zero:** PhreshPhish=0, PhiUSIIL=0, Dev=0, Fresh Query=0.

### `v2g` Subtype Metrics vs Legacy `model_final.pkl` on the Same Locked Set
| Subtype / Aggregate | `v2g` (Chosen, `features_v3.py`) | Legacy `model_final.pkl` (`features.py`) | Pre-Registered Criterion | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Phishing Recall** | **87.50%** (95% CI: [83.56%, 91.07%], N=280, domains=258) | **99.29%** (95% CI: [98.21%, 100.00%], N=280, domains=258) | `phishing_recall >= 85%` | **PASS** |
| **Homepage FPR** | **9.97%** (95% CI: [6.75%, 13.50%], N=311, domains=311) | **35.05%** (95% CI: [29.26%, 40.51%], N=311, domains=311) | `homepage_fpr <= 10%` | **PASS** |
| **Deep-Path FPR** | **15.91%** (95% CI: [8.31%, 24.68%], N=308, domains=63) | **84.09%** (95% CI: [76.24%, 90.85%], N=308, domains=63) | `deep_path_fpr <= 25%` | **PASS** |
| **Query FPR** | **17.39%** (95% CI: [3.39%, 35.72%], N=69, domains=21) **(indicative only)** | **97.10%** (95% CI: [92.96%, 100.00%], N=69, domains=21) **(indicative only)** | `query_fpr <= 30%` | **PASS** |
| **Overall Legit FPR** | **13.37%** (95% CI: [8.98%, 18.04%], N=688, domains=315) | **63.23%** (95% CI: [57.57%, 68.28%], N=688, domains=315) | *(reported aggregate)* | — |

- **Locked Overall Binary Metrics (`v2g`):** Accuracy **86.88%** | Precision **72.70%** | Recall **87.50%** | F1 **79.42%** | ROC-AUC **0.9542**.
- **Calculated Precision at Assumed Phishing Base Rates (`v2g`, calculation from locked TPR and overall legit FPR, not a direct measurement):** 0.05%: **0.33%** | 1.00%: **6.20%** | 5.00%: **25.62%**

---

## 5. PhreshPhish Dataset License Notice
- **Dataset:** `phreshphish/phreshphish` (Hugging Face, URL/metadata columns only; HTML excluded).
- **License:** **Creative Commons Attribution 4.0 (CC BY 4.0)** — restricted to **anti-phishing research use only**.

---

## 6. Documented Limitations
1. **Query Subtype Indicative Only:** The locked query subset contains **69 URLs** across only **21 registered domains** (< 40 domain threshold), yielding a wide bootstrap interval ([3.39%, 35.72%]).
2. **Popular-Site Bias:** Locked legitimate homepages, deep paths, and query URLs come from Tranco ranks 1501–2000; long-tail and small legitimate sites remain unrepresented.
3. **Time Shift:** PhreshPhish and 2024 PhiUSIIL phishing training feeds precede the locked OpenPhish snapshot; evolving phishing URL kits can shift performance over time.
4. **Review Triage Blind Spot:** Human-in-the-loop triage only flags uncertain scores (`0.40 <= P <= 0.60`), so confident misclassifications require explicit user reporting.
5. **Query-Blind Trade-Off & Anecdote:** `features_v3` ignores query strings, fragments, leading `www.`, and root `/` completely, so query-only phishing payloads are invisible to `v2g`. Separately (anecdote, not a rate), `https://web.whatsapp.com/` scores **63.40%** phishing with `v2g` (vs **97.84%** with legacy `model_final.pkl`).
