# Research & Architecture Notes: Phishing URL Detection System

## 1. Deep Analysis of the Base Paper
**Citation:** Aldhuwayhi, A., & Alromih, A. (2026). *A Dynamic Phishing URL Detection System Integrating Advanced Machine Learning and Crowdsourced Threat Intelligence.* IEEE Access, 14, 88393–88404.

### The Paper's Core Approach
The authors propose a hybrid framework combining:
1. Feature extraction from URLs and web page HTML content.
2. A deep learning model combining Bidirectional Long Short-Term Memory (BiLSTM) and Additive Self-Attention.
3. A simulated crowdsourcing loop claimed to dynamically retrain the model as new threats are identified.
4. Reported headline accuracy: **99.88%** on the PhiUSIIL dataset.

### Critical Academic Flaws & Viva Critique Points
When presenting or defending this project in an academic viva, the following points demonstrate exceptional critical thinking and deep reading:
1. **Abstract vs. Body Statistic Discrepancy:**
   - Abstract explicitly claims an accuracy of **99.8%**, whereas Table 2 and the Results discussion report **99.88%**. While minor, this indicates inconsistent editorial rigor.
2. **Dataset Arithmetic Inconsistency:**
   - The paper states the PhiUSIIL dataset contains **235,804** instances.
   - However, summing the reported legitimate instances (**134,850**) and phishing instances (**100,945**) yields **235,795** instances — an unexplained discrepancy of 9 instances.
3. **Simulated vs. Real Crowdsourcing:**
   - The paper claims to evaluate "crowdsourced retraining", but its actual experiment merely trains the model on progressive subsamples (10%, 20%, ..., 100%) of the *fixed historical dataset*.
   - It never injects real user submissions, never tests against malicious or noisy adversarial reports, and provides no mathematical criterion for determining when a URL is "novel".
4. **Implausible Model Footprint:**
   - The paper asserts a deployed model size of **48 bytes**.
   - An LSTM + Attention model with word/character embeddings and millions of floating-point weights requires dozens of megabytes. 48 bytes corresponds at most to a 64-bit memory pointer or file descriptor, not a serialized deep neural network.
5. **Latency Measurement Deception:**
   - The paper boasts an inference latency of **0.20 ms** per URL (evaluating 40,342 samples in ~8 seconds).
   - However, this latency measures *only* the tensor forward pass. It completely ignores the HTTP network round-trip time required to fetch the webpage content features that the model depends on (which in the real world takes 500 ms to 3,000 ms per page, or fails entirely if the phishing site has been taken down).

---

## 2. Experimental Architecture: Setup A vs Setup B

```mermaid
flowchart LR
    URL[Raw URL String] --> FE[Zero-Network Lexical Extractor]
    FE --> FeaturesA[Setup A: 20+ URL Lexical Features]
    FeaturesA --> Models[Classical ML Models<br/>LR, DT, RF, XGBoost]
    Models --> Verdict[Prediction: Legitimate / Phishing]
    
    subgraph Setup B - Paper Baseline
    URL --> HTTP[HTTP GET Request]
    HTTP --> HTML[HTML Content Extracted]
    HTML --> FeaturesB[Setup B: Content + Lexical Features]
    FeaturesB -.-> Models
    end
```

### Setup A: URL-Only (Primary & Realistic)
- **Features:** 20+ purely lexical features extracted directly from the URL string.
- **Network Access:** Zero. No DNS lookups, no socket connections, no HTTP GET requests.
- **Latency:** $< 5\text{ ms}$ feature extraction, $< 50\text{ ms}$ end-to-end.
- **Safety:** Immunized against Server-Side Request Forgery (SSRF), drive-by malware downloads, and connection timeouts.
- **Target Metric:** F1-score $\ge 97.0\%$.

### Setup B: Full Dataset (Paper Baseline Replication)
- **Features:** Uses the full set of PhiUSIIL features (including HTML DOM elements, iframe counts, external redirects).
- **Purpose:** Used strictly as a comparative baseline to reproduce the ~99.8% metric reported in the literature and highlight the trade-offs of content dependency.

---

## 3. Feature Engineering Specification (Setup A)

The lexical extractor analyzes the URL string across 5 structural dimensions:

### Group 1: Length Metrics
1. `url_length`: Total character count of full URL string.
2. `domain_length`: Length of Fully Qualified Domain Name (FQDN).
3. `path_length`: Length of URL path hierarchy.
4. `query_length`: Length of query parameter substring.

### Group 2: Frequency / Character Counts
5. `count_dots`: Number of `.` characters (phishing URLs frequently nest subdomains).
6. `count_hyphens`: Number of `-` characters (common in typosquatting and deceptive brand names).
7. `count_digits`: Total numeric characters.
8. `count_special_chars`: Total count of `@`, `?`, `=`, `&`, `%`, `_`.
9. `count_subdomains`: Number of distinct subdomain labels.

### Group 3: Security & Structural Flags (Binary)
10. `has_ip_address`: 1 if hostname is an IPv4 or IPv6 address instead of a domain, else 0.
11. `has_https`: 1 if URL scheme is HTTPS, else 0.
12. `is_shortened`: 1 if domain matches known URL shorteners (bit.ly, tinyurl, t.co, goo.gl, etc.), else 0.
13. `has_at_symbol`: 1 if `@` exists (browsers treat preceding characters as userinfo, ignoring them for routing).
14. `has_suspicious_keyword`: 1 if lexical tokens include high-risk terms (`login`, `verify`, `account`, `update`, `banking`, `secure`, `signin`, `confirm`, `credential`), else 0.

### Group 4: Character Ratios
15. `digit_ratio`: $\frac{\text{count\_digits}}{\text{url\_length}}$
16. `letter_ratio`: $\frac{\text{count\_alphabet\_chars}}{\text{url\_length}}$
17. `special_char_ratio`: $\frac{\text{count\_special\_chars}}{\text{url\_length}}$

### Group 5: Domain & TLD Indicators
18. `tld_length`: Character length of top-level domain suffix.
19. `is_common_tld`: 1 if TLD is among top trusted registries (`.com`, `.org`, `.edu`, `.gov`, `.net`, `.io`), else 0.
20. `num_path_segments`: Count of `/` delimiters in path.

---

## 4. Scientific Experimental Protocols (G1 – G8)

### G1: Cross-Dataset Generalization
- **Hypothesis:** Models trained on historical static datasets suffer severe performance degradation when exposed to fresh live feeds.
- **Protocol:** Train model on PhiUSIIL (2024). Test without retraining on 1,000 fresh phishing URLs collected from OpenPhish / PhishTank and 1,000 legitimate domains from the Tranco Top Sites list. Record $\Delta \text{Accuracy}$, $\Delta \text{F1}$, and False Positive Rate.

### G2: Domain-Grouped vs Random Split
- **Hypothesis:** Random train/test splits overestimate real-world performance because identical parent domains leak into both train and test partitions.
- **Protocol:** Run 5-fold cross-validation under two regimes:
  1. Standard StratifiedKFold (Random Split).
  2. GroupKFold grouped by registered domain (e.g., `google.com`, `paypal-security.com`).
  Quantify the drop in validation metrics to measure data leakage.

### G3: Crowdsourced Feedback & Noise Injection
- **Hypothesis:** Unfiltered community retraining poisons model accuracy when noisy or malicious users submit false labels.
- **Protocol:** Create a review queue. Inject synthetic label noise into the submitted batch at 5%, 10%, and 20% error rates. Measure the degradation of the retrained model. Demonstrate that an **Uncertainty-First Review Queue** combined with manual human verification protects against poisoning.

### G4: Fair 4-Model Baseline Benchmark
- **Protocol:** Train Logistic Regression, Decision Tree, Random Forest, and XGBoost on identical train/val/test splits using fixed random seed (`42`). Report Accuracy, Precision, Recall, F1, and ROC-AUC side-by-side.

### G5: End-to-End Latency Measurement
- **Protocol:** Measure wall-clock time over 1,000 sequential URL inferences. Decompose elapsed time into:
  1. String parsing and feature extraction ($T_{\text{feat}}$).
  2. Model inference ($T_{\text{infer}}$).
  Verify that $T_{\text{total}} \ll 1,000\text{ ms}$.

### G6: Explainable AI with SHAP
- **Protocol:** Fit `shap.TreeExplainer` on the best Random Forest / XGBoost model. For any user-entered URL, compute local Shapley values and output the top-3 features most heavily biasing the decision towards phishing or legitimate.

### G7: Class Balance Ablation Study
- **Protocol:** Compare three training conditions:
  1. Unmodified dataset (natural ratio: ~57% legitimate, ~43% phishing).
  2. Cost-sensitive learning (`class_weight='balanced'`).
  3. Random undersampling (reducing legitimate set to match phishing count).

### G8: Adversarial Evasion Stress Testing
- **Protocol:** Take 500 confirmed phishing URLs from the test set and apply synthetic evasion mutations:
  - *Mutation 1:* Prepend valid `https://`.
  - *Mutation 2:* Insert deceptive subdomains (e.g., `paypal.com.account-update.xyz`).
  - *Mutation 3:* Elongate path with benign keywords (`/help/faq/en-us/login`).
  - *Mutation 4:* Replace characters with hyphens.
  Measure the drop in Recall (the evasion rate).
