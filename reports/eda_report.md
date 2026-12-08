# Phase 1: Exploratory Data Analysis Report

**Project:** Phishing URL Detection using Machine Learning  
**Author:** @Akanksha (B.Tech Semester 3 Mini Project)  
**Dataset:** PhiUSIIL Phishing URL Dataset (UCI Machine Learning Repository, 2024)  
**Total Records Analyzed:** 235,795  

---

## 1. Overview & Dataset Verification
The full **PhiUSIIL Phishing URL Dataset** was loaded and analyzed across all 56 columns.

- **Total Records:** 235,795
- **Total Columns:** 56
- **Missing Values:** Exactly 0 missing values across all records.
- **Data Integrity Check:** Matches the historical class breakdown reported by UCI ML Repository:
  - **Legitimate (Class 1):** 134,850 URLs (57.19%)
  - **Phishing (Class 0):** 100,945 URLs (42.81%)
  - **Mild Class Imbalance:** 1.34:1

![Class Distribution](figures/01_class_distribution.png)

---

## 2. Architecture Split: Setup A (URL-Only) vs Setup B (Page Content)
The PRD establishes that deep learning systems achieving ~99.9% accuracy rely on fetching the live website to extract DOM elements. This introduces serious vulnerabilities (malware execution, SSRF, server delays).

In our analysis of the 56 columns:
- **Setup A (URL-Only, 18 features):** `URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`.
- **Setup B (Content-Dependent, 28 features):** `LineOfCode`, `LargestLineLength`, `HasTitle`, `DomainTitleMatchScore`, `URLTitleMatchScore`, `HasFavicon`, `Robots`, `IsResponsive`, `NoOfURLRedirect`, `NoOfSelfRedirect`, `HasDescription`, `NoOfPopup`, `NoOfiFrame`, `HasExternalFormSubmit`, `HasSocialNet`, `HasSubmitButton`, `HasHiddenFields`, `HasPasswordField`, `Bank`, `Pay`, `Crypto`, `HasCopyrightInfo`, `NoOfImage`, `NoOfCSS`, `NoOfJS`, `NoOfSelfRef`, `NoOfEmptyRef`, `NoOfExternalRef`.

---

## 3. Lexical Distribution Analysis (Setup A)

The statistical comparison between Legitimate and Phishing URLs reveals significant structural patterns:

| Feature | Legitimate Mean | Legitimate Median | Phishing Mean | Phishing Median | Key Insight |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **URLLength** | 26.23 | 26.0 | 45.72 | 34.0 | Phishing URLs are on average **74% longer** (with high standard deviation: 61.15). |
| **DomainLength** | 19.23 | 19.0 | 24.47 | 22.0 | Attackers register longer, deceptive domain names. |
| **DigitRatioInURL** | 0.002 | 0.000 | 0.064 | 0.000 | Phishing URLs have **32x higher density of numeric digits** (hashes, session tokens, IPs). |
| **SpecialCharRatio**| 0.048 | 0.042 | 0.083 | 0.080 | Phishing URLs contain nearly double the ratio of special characters (`@`, `?`, `=`, `&`, `_`). |
| **NoOfSubDomain** | 1.162 | 1.0 | 1.169 | 1.0 | Similar medians, but phishing subdomains show higher variance (std 0.791 vs 0.404). |

![URL and Domain Length Distributions](figures/02_url_domain_length_boxplots.png)

---

## 4. Security Flags & Protocol Adoption

| Security Indicator | Legitimate (%) | Phishing (%) | Separation Power |
| :--- | :--- | :--- | :--- |
| **IsHTTPS** | **100.00%** | **49.22%** | High ($|r| = 0.609$). While modern phishing increasingly uses SSL certificates, over half of phishing links in the dataset remain plain HTTP. |
| **IsDomainIP** | **0.00%** | **0.63%** | Strict indicator. Zero legitimate sites use raw IP hostnames, whereas hundreds of phishing sites rely on raw IPs. |
| **HasObfuscation**| **0.00%** | **0.48%** | Phishing sites utilize character obfuscation (punycode, URL-encoding) to evade blacklists. |

![Security Flags Comparison](figures/03_security_flags_comparison.png)

---

## 5. Domain Diversity & Empirical Proof of Gap G2 (Domain Leakage)
In the base paper (Aldhuwayhi & Alromih, 2026), models are evaluated using a standard random split. Our domain diversity analysis reveals:
- **Total URLs:** 235,795
- **Unique Domains:** 220,086
- **Shared Domain Records:** Over **15,700 URLs** in the dataset share identical domain names with other rows.

> [!IMPORTANT]
> When a standard random 80/20 train/test split is applied, thousands of test URLs belong to parent domains that the model already saw during training. The classifier simply memorizes the domain rather than learning generalizable phishing syntax. This directly validates our proposed **Domain-Grouped Split (G2)** using `GroupKFold`, which ensures strict parent-domain isolation.

---

## 6. Feature Correlation Ranking (Setup A)

The top 10 URL-only features ranked by Pearson correlation with the target verdict:

| Rank | Feature Name | Absolute Correlation ($|r|$) | Behavioral Meaning |
| :---: | :--- | :---: | :--- |
| **1** | `IsHTTPS` | **0.6091** | Protocol security presence |
| **2** | `SpacialCharRatioInURL` | **0.5335** | High density of syntax delimiters |
| **3** | `DegitRatioInURL` | **0.4320** | Random numeric tokens / IP addresses |
| **4** | `LetterRatioInURL` | **0.3678** | Proportion of alphabetic text |
| **5** | `NoOfOtherSpecialCharsInURL` | **0.3589** | Rare ASCII special characters |
| **6** | `DomainLength` | **0.2832** | Deceptive domain brand lengthening |
| **7** | `NoOfLettersInURL` | **0.2581** | Total character count |
| **8** | `URLLength` | **0.2334** | Full string length |
| **9** | `NoOfDegitsInURL` | **0.1780** | Absolute count of digits |
| **10** | `NoOfQMarkInURL` | **0.1756** | Parameter query indicators |

![Top Feature Correlations](figures/04_top_feature_correlations.png)
