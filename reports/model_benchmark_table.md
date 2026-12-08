# Model Performance Benchmark Summary

| Model Setup | 5-Fold CV F1 | Test Accuracy | Test Precision | Test Recall (Phishing) | Test F1-Score | Test ROC-AUC | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 98.96% ± 0.001 | 99.13% | 99.34% | 98.62% | **98.98%** | 0.9954 | 0.0006 ms |
| **Decision Tree** | 99.46% ± 0.000 | 99.58% | 99.85% | 99.16% | **99.50%** | 0.9973 | 0.0003 ms |
| **Random Forest** | 99.49% ± 0.000 | 99.58% | 99.87% | 99.16% | **99.51%** | 0.9978 | 0.0096 ms |
| **XGBoost** | 99.51% ± 0.000 | 99.59% | 99.89% | 99.15% | **99.52%** | 0.9982 | 0.0042 ms |
| **Setup B (XGBoost with Content)** | 99.99% ± 0.000 | 99.99% | 100.00% | 99.99% | **99.99%** | 1.0000 | 0.0046 ms |
