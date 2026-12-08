# Academic Viva Defense: 15 Critical Questions & Answers

**Project:** Phishing URL Detection System using Machine Learning  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)  
**Base Paper:** Aldhuwayhi & Alromih (*IEEE Access*, 2026)  
**Scope:** Strictly derived from verified empirical results, experimental findings, and documented limitations.

---

### Question 1: Why did your baseline champion model (99.52% F1 on PhiUSIIL) fail completely on real fresh feeds (100% false positive rate)?
**Answer:**  
Deep empirical diagnosis revealed severe dataset artifacts in the PhiUSIIL benchmark: 100% of its legitimate URLs are bare-domain HTTPS portals (e.g., `https://www.google.com`) with zero path characters (`path_length = 0`), zero trailing slashes, zero subdomains, and zero special characters. When evaluated on real-world fresh web pages (Tranco homepages ending with `/` and crawled legitimate deep paths like `/about` or `/search`), the model relied on these historical shortcut features (`has_https` SHAP: 3.91, `path_length` SHAP: 3.39), classifying 100% of legitimate fresh URLs (150/150 homepages and 150/150 deep paths) as phishing.

---

### Question 2: Why did you choose XGBoost (Setup A) over the BiLSTM + Self-Attention architecture proposed in the base paper?
**Answer:**  
1. **Tabular Efficiency:** For structured lexical features, gradient boosted decision trees (XGBoost) match or exceed deep learning while training in seconds (4.17s fit time vs. hours for BiLSTM).
2. **Game-Theoretic Explainability:** XGBoost natively supports exact Tree SHAP (`shap.TreeExplainer`), computing true feature attribution vectors in polynomial time, unlike heuristic deep attention maps.
3. **Sample Weight Adaptability:** XGBoost supports per-sample instance weights ($W=50$), allowing seamless integration of small fresh threat feeds into massive historical datasets without catastrophic forgetting.
4. **Sub-10ms Inference:** XGBoost achieves a single-URL inference latency of 5.78 ms (and 5.85 ms total pipeline latency, with 0.0340 ms batch-amortized latency), satisfying real-time inline URL inspection requirements without GPU acceleration.

---

### Question 3: What were the critical academic flaws you identified in the base paper (Aldhuwayhi & Alromih, IEEE Access, 2026)?
**Answer:**  
1. **Reported model size:** A serialized BiLSTM with attention and embeddings is unlikely to be 48 bytes; this should be checked against the paper's table, since 48 bytes may be an in-memory object size rather than the model file.
2. **Latency comparison:** The paper's 0.20 ms covers the model forward pass; fetching page content for Setup B would add network time. We did not measure that; any 500-2,000 ms figure is an assumption, not a result.
3. **Dataset Arithmetic Discrepancy:** The paper stated PhiUSIIL contains 235,804 instances, but summing legitimate (134,850) and phishing (100,945) instances yields 235,795 (a 9-instance mismatch).
4. **Simulated Crowdsourcing:** The base paper simulated crowdsourcing by training on 10%–100% static subsamples of historical data, never injecting real user reports, label noise, or zero-day feeds.

---

### Question 4: Why did the earlier `model_final.pkl` model card report 5-fold StratifiedGroupKFold cross-validation numbers on fresh feeds, and what happened on the independent locked test set?
**Answer:**  
`models/model_final.pkl` was retrained on all 600 fresh URLs (in addition to the PhiUSIIL training split at $W=50$), so evaluating it on those same 600 URLs would measure training error. Earlier, 5-fold StratifiedGroupKFold CV gave optimistic numbers (`Homepage FPR: 12.67%`, `Deep-Path FPR: 59.33%`). When we later evaluated `model_final.pkl` out-of-sample on the 968-URL domain-disjoint **locked test set**, it scored **35.05%** homepage FPR, **84.09%** deep-path FPR, and **97.10%** query FPR (63.23% overall legit FPR), confirming the earlier CV figures were optimistic. The current default model (`model_v2g.pkl`) resolves this and achieves **9.97%** homepage FPR, **15.91%** deep-path FPR, **17.39%** query FPR (indicative only, 21 domains), and **87.50%** phishing recall on that exact same locked set.

---

### Question 5: What did your G8 adversarial evasion stress testing reveal, and what is the primary evasion vulnerability of the system?
**Answer:**  
Under the retrained model (5-fold CV, $W=50$), prefix and token mutations showed minimal impact: prepending HTTPS had 98.00% recall (-0.67%), prepending "www." had 99.67% (+1.00%), adding benign path (/about) had 99.33% (+0.67%), and adding hyphenated brand prefixes (paypal-) had 99.67% (+1.00%). However, **stripping the root trailing slash** (e.g., converting `https://example.com/` to `https://example.com`) caused phishing recall to drop from 98.67% down to 87.67% (an evasion drop of **-11.00%**). This demonstrates that the model remains sensitive to URL string formatting.

---

### Question 6: Did you observe data leakage between training and testing splits in Experiment G2?
**Answer:**  
We evaluated 235,795 rows across 220,086 unique domains by comparing standard random splitting against `GroupKFold` on registered domains. The performance delta across all models was $< 0.01\%$ (Decision Tree: -0.01% F1; Random Forest: +0.00%; XGBoost: -0.00%). This demonstrates that while domain leakage is a valid theoretical risk in small web datasets, for PhiUSIIL with 220k unique domains, lexical feature distributions generalized across domain boundaries rather than relying on memorization of specific domain names.

---

### Question 7: How does label noise in user reports affect the model, and how does the uncertainty triage queue address it (Experiment G3)?
**Answer:**  
In cross-validation retraining on fresh data at $W=10$, injecting label noise caused held-out fresh F1 to drop from 80.79% at 0% noise down to 75.21% at 20% noise, while overall legitimate FPR increased from 46.67% to 62.33%. PhiUSIIL test retention F1 remained stable (99.33% - 99.42%) because fresh data represented only ~2.5% of total training sample weight. On the historical PhiUSIIL test split under the baseline model, the uncertainty triage algorithm ($|P - 0.5| \le 0.10$) flagged only 16 borderline URLs (0.03%) for human review, auto-resolving 99.97% with high confidence.

---

### Question 8: Does your campaign-leak clustering check prove that the model generalizes to all future zero-day phishing campaigns?
**Answer:**  
No. The campaign-leak check clustered phishing URLs by normalized hostname patterns (replacing numeric strings and random tokens) to verify that cross-validation gains were not caused by identical campaign templates leaking across training and validation folds (recall remained 98.67%, delta +0.00%). However, this coarse clustering does **not** prove universal generalization. Threat actors continuously evolve hosting infrastructures, bulletproof registrars, and domain rotation techniques, which requires ongoing feed ingestion.

---

### Question 9: Why did the shortcut ablation (removing `has_https` and `path_length`) fail to solve the cross-dataset false positive rate on fresh URLs?
**Answer:**  
In the 15-feature ablation, removing `has_https` and `path_length` preserved 99.18% F1 on PhiUSIIL (dropping only -0.34%), but on fresh feeds, false positive rates on both homepages and deep paths remained 100.00% (Accuracy: 49.67%, F1: 66.37%). This proved that the format artifact in PhiUSIIL was not isolated to two features; secondary features like `count_dots`, `count_subdomains`, and `url_length` also shared the artificial zero-distribution of PhiUSIIL legitimate URLs. The artifact was systemic across the dataset, confirming that diverse fresh feed retraining ($W=50$) was necessary.

---

### Question 10: What are the primary documented operational limitations of this system for real-world production deployment?
**Answer:**  
Based on the single-run **locked test evaluation (`v2g`, `reports/phase7_locked_eval.json`)**:
1. **Locked False Positive & Recall Limits:** On the 968-row locked set (`v2g`, threshold `0.50`), phishing recall is **87.50%** [83.56%, 91.07%], homepage FPR is **9.97%** [6.75%, 13.50%], deep-path FPR is **15.91%** [8.31%, 24.68%], and query FPR is **17.39%** [3.39%, 35.72%]. While vastly stronger than legacy `model_final.pkl` (**35.05%** homepage / **84.09%** deep-path / **97.10%** query FPR on the same set), deep paths and query URLs still trigger ~16–17% false alarms without DOM/reputation context.
2. **Query Subtype Indicative Only (21 Domains):** The locked query subset contains only 69 URLs across **21 registered domains** (< 40 domain adequacy threshold), producing a wide confidence interval.
3. **Popular-Site Bias (Tranco Ranks 1501–2000):** Locked legitimate homepages, deep paths, and query URLs come from Tranco ranks 1501–2000, so long-tail and small personal/SMB domains are unrepresented.
4. **Time Shift:** PhreshPhish and 2024 PhiUSIIL phishing training feeds precede the locked OpenPhish snapshot; evolving campaigns create temporal drift.
5. **Triage Band Blind Spot:** Review triage only flags `0.40 <= P <= 0.60`, so confident mistakes (such as the anecdote `https://web.whatsapp.com/` at ~63.40% phishing with `v2g`) require manual reporting.

---

### Question 11: Why did you introduce the PhreshPhish dataset (`phreshphish/phreshphish`) instead of relying only on PhiUSIIL and 600 fresh URLs?
**Answer:**  
PhiUSIIL (235,795 rows) encodes an artificial formatting artifact where 100% of legitimate URLs are bare `https://www.<domain>` strings with zero paths and zero query strings. Retraining solely on 600 fresh URLs at $W=50$ left `model_final.pkl` fragile out-of-sample (35.05% homepage and 84.09% deep-path FPR on the locked set). PhreshPhish contributes 498,255 time-ordered training URLs (with `benign` URLs containing real non-empty paths across 258+ domains) under a **CC BY 4.0 (anti-phishing research use only)** license, breaking the bare-homepage shortcut when combined with a balanced 100k/class PhiUSIIL sample and fit-side format augmentation.

---

### Question 12: Why did you enforce a strict dev / locked test split?
**Answer:**  
All model architecture, feature-canonicalization (`features_v2.py` vs `features_v3.py`), query capping (`<=2`/domain), and sample-weight (`20` vs `1`) decisions were made exclusively on the **dev set** (`fresh_headline_balanced.csv` + `legit_query_urls_dev.csv`, Tranco ranks 1001–1500) and a time-ordered 10% PhreshPhish validation split. The **locked test set** (Tranco ranks 1501–2000 plus a held-out OpenPhish snapshot, SHA-256 verified against `MANIFEST.json` with asserted **0 registered-domain overlap** against PhreshPhish, PhiUSIIL, and dev) was touched **only once** by `src/phase7_locked_eval.py` against `chosen_variant` (`v2g`), with pre-registered pass/fail criteria written before evaluation.

---

### Question 13: What does the single-run locked test evaluation show?
**Answer:**  
Evaluating `v2g` once on the 968 domain-disjoint locked URLs (`0.50` threshold, 2,000-resample 95% bootstrap CIs with registered-domain cluster resampling for legit subtypes) passed all four pre-registered criteria:
- **Phishing recall:** **87.50%** (CI [83.56%, 91.07%], N=280, 258 domains) vs `>= 85%` -> **PASS**
- **Homepage FPR:** **9.97%** (CI [6.75%, 13.50%], N=311, 311 domains) vs `<= 10%` -> **PASS**
- **Deep-path FPR:** **15.91%** (CI [8.31%, 24.68%], N=308, 63 domains) vs `<= 25%` -> **PASS**
- **Query FPR:** **17.39%** (CI [3.39%, 35.72%], N=69, **21 domains — indicative only**) vs `<= 30%` -> **PASS**
- **Overall legit FPR:** **13.37%** (CI [8.98%, 18.04%], N=688, 315 domains), vs **63.23%** overall legit FPR for `model_final.pkl` on the exact same locked set.

---

### Question 14: Why did the pre-registered selection rule choose `v2g` over `v2d`, `v2e`, `v2f`, `v2f1`, and `v2g1`?
**Answer:**  
Because PhreshPhish benign URLs (~0.02%) and PhiUSIIL benign URLs (0%) contain virtually no benign query strings, models using `features_v2.py` (which keeps `?query`) flagged almost all benign query URLs (`v2d` query FPR: 98.46% dev / 91.30% locked; `v2f1` @ weight 1: 84.00% dev; `v2f` @ weight 20: 46.77% dev). Switching to `src/features_v3.py` (scheme + host + path only, ignoring query strings and fragments) plus 260 capped training query URLs across 149 domains at fixed sample weight `20` (`v2g`, 0.34% of total training weight) achieved the lowest pre-registered 3-subtype dev FPR mean (**7.62%**: home 1.33%, deep 8.00%, query 13.54%) while meeting `dev phishing recall >= 88%` (**89.67%**) and `PhreshPhish domain-disjoint F1` within 6 points of `v2a` (**86.44%** vs 90.58%).

---

### Question 15: What can `v2g` NOT do?
**Answer:**  
1. **Cannot inspect query strings or fragments:** By design, `features_v3.py` drops query parameters, fragments, leading `www.`, and root `/` before feature extraction; therefore, attacks whose suspicious signal lives *only* in query parameters (e.g., an open-redirect `?next=...` on a clean domain/path) are invisible to `v2g`.
2. **Cannot fetch HTML, DOM, TLS certificates, or DNS/WHOIS signals:** It inspects URL strings strictly offline as text.
3. **Cannot catch every legitimate portal with long subdomains or paths without content:** Complex portals outside training patterns (like the anecdote `https://web.whatsapp.com/`, 63.40% phishing) fall above the `0.40–0.60` triage queue and depend on human reporting or external reputation signals.
4. **Cannot provide statistical certainty on query URLs or small niche domains:** The locked query estimate rests on only 21 domains (`indicative only`), and locked benign evaluation comes from Tranco ranks 1501–2000 rather than long-tail sites.
