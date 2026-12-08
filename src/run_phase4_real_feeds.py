"""
Phase 4: Real-Feed Scientific Gap Experiments Runner
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Executes all Phase 4 Gap Experiments using real feeds:
  - G1: Fresh-URL Cross-Dataset Evaluation (Headline, Domain-Disjoint, Full Unbalanced, Hosting Platform Split)
  - G2: Domain-Grouped Split (GroupKFold on Domain vs Random Split)
  - G3: Uncertainty Triage & Crowdsourced Noise Batches (10%, 25%, 50% of training size)
  - G5: True End-to-End Latency Benchmark
  - G6: Tree SHAP Explainability
  - G7: Full Class Balancing Ablation Table
  - G8: Adversarial Evasion Stress Testing
  - Extra Ablation: Retraining Setup A Without 'has_https' & 'path_length'
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.experiments import run_all_experiments

if __name__ == "__main__":
    run_all_experiments()
