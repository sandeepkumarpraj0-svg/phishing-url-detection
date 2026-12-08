"""
Phase 6 Held-Out Legitimate Homepage Format Grid (5-Fold StratifiedGroupKFold, W=50)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

For each of the 5 StratifiedGroupKFold folds (include_psl_private_domains=True,
random_state=42), trains XGBoost on PhiUSIIL train + fresh training fold (W=50)
and evaluates the held-out Tranco legitimate homepages across 4 URL format strings:
  1. https://d/
  2. https://d
  3. https://www.d/   (constructed string, not a verified URL)
  4. https://www.d    (constructed string, not a verified URL)

Reports per-variant FPR at threshold 0.50 and mean P(phish) as mean +/- std over folds,
and saves structured results to reports/format_grid.json.
"""

from __future__ import annotations

import datetime
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import FEATURE_NAMES, extract_features_df
from src.phase4_final_experiments import extract_registered_domain, get_tld_extractor

PARQUET_FILE = BASE_DIR / "data" / "processed" / "features_setup_a.parquet"
FRESH_HEADLINE_CSV = BASE_DIR / "data" / "fresh_feeds" / "fresh_headline_balanced.csv"
OUTPUT_JSON = BASE_DIR / "reports" / "format_grid.json"

THRESHOLD = 0.50
FRESH_WEIGHT = 50.0


def main() -> None:
    print("=" * 95)
    print("PHASE 6: HELD-OUT LEGITIMATE HOMEPAGE FORMAT GRID (5-FOLD STRATIFIEDGROUPKFOLD, W=50)")
    print("=" * 95)
    print("Note: The www. variants (https://www.d/ and https://www.d) are constructed strings, not verified URLs.")

    df_parquet = pd.read_parquet(PARQUET_FILE)
    df_fresh = pd.read_csv(FRESH_HEADLINE_CSV)

    y_phiusiil = (df_parquet["label"] == 0).astype(int)
    phi_train_idx, _ = train_test_split(
        df_parquet.index, test_size=0.20, random_state=42, stratify=y_phiusiil
    )
    X_phi_train = df_parquet.loc[phi_train_idx, FEATURE_NAMES].copy()
    y_phi_train = y_phiusiil.loc[phi_train_idx].values

    df_fresh_feats = extract_features_df(df_fresh["url"].tolist())[FEATURE_NAMES]

    tld_ext = get_tld_extractor()
    df_fresh["group_domain"] = df_fresh["url"].apply(
        lambda u: extract_registered_domain(u, tld_ext)
    )

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df_fresh, df_fresh["label"], groups=df_fresh["group_domain"]))

    variants = [
        ("https://d/", lambda d: f"https://{d}/", False),
        ("https://d", lambda d: f"https://{d}", False),
        ("https://www.d/", lambda d: f"https://www.{d}/", True),
        ("https://www.d", lambda d: f"https://www.{d}", True),
    ]

    per_variant_fpr: Dict[str, List[float]] = {name: [] for name, _, _ in variants}
    per_variant_mean_p: Dict[str, List[float]] = {name: [] for name, _, _ in variants}
    fold_counts: List[int] = []

    for fold_i, (tr_idx, val_idx) in enumerate(splits, 1):
        X_fr_train = df_fresh_feats.iloc[tr_idx]
        y_fr_train = df_fresh.iloc[tr_idx]["label"].values

        X_comb = pd.concat([X_phi_train, X_fr_train], axis=0)
        y_comb = np.concatenate([y_phi_train, y_fr_train])
        weights_comb = np.concatenate([
            np.ones(len(y_phi_train), dtype=np.float32),
            np.full(len(y_fr_train), FRESH_WEIGHT, dtype=np.float32),
        ])

        clf = XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss",
        )
        clf.fit(X_comb, y_comb, sample_weight=weights_comb)

        val_df = df_fresh.iloc[val_idx]
        home_domains = [
            str(d).strip()
            for d in val_df[val_df["sub_type"] == "legit_homepage"]["domain"].tolist()
        ]
        assert len(home_domains) > 0, f"Fold {fold_i} has 0 legit_homepage domains!"
        fold_counts.append(len(home_domains))

        for var_name, builder, _ in variants:
            urls = [builder(d) for d in home_domains]
            feats = extract_features_df(urls)[FEATURE_NAMES]
            probs = clf.predict_proba(feats)[:, 1]
            fpr = float(np.mean(probs >= THRESHOLD))
            mean_p = float(np.mean(probs))
            per_variant_fpr[var_name].append(fpr)
            per_variant_mean_p[var_name].append(mean_p)

    print(f"\nHeld-out legit homepage counts per fold: {fold_counts} (total={sum(fold_counts)})")
    print(f"\n{'Variant':18s} | {'Constructed www.':16s} | {'FPR @ 0.50 (Mean +/- Std)':26s} | {'Mean P(phish) (Mean +/- Std)':28s}")
    print("-" * 98)

    variants_out = {}
    for var_name, _, is_www in variants:
        fprs = per_variant_fpr[var_name]
        mps = per_variant_mean_p[var_name]
        fpr_mean = float(np.mean(fprs))
        fpr_std = float(np.std(fprs))
        mp_mean = float(np.mean(mps))
        mp_std = float(np.std(mps))

        tag = "Yes (constructed)" if is_www else "No"
        print(
            f"{var_name:18s} | {tag:16s} | "
            f"{fpr_mean * 100:6.2f}% +/- {fpr_std * 100:5.2f}%       | "
            f"{mp_mean:.4f} +/- {mp_std:.4f}"
        )

        variants_out[var_name] = {
            "is_constructed_www": is_www,
            "fpr_per_fold": [round(v, 6) for v in fprs],
            "fpr_mean": round(fpr_mean, 6),
            "fpr_std": round(fpr_std, 6),
            "fpr_pct_display": f"{fpr_mean * 100:.2f}% +/- {fpr_std * 100:.2f}%",
            "mean_p_per_fold": [round(v, 6) for v in mps],
            "mean_p_mean": round(mp_mean, 6),
            "mean_p_std": round(mp_std, 6),
            "mean_p_display": f"{mp_mean:.4f} +/- {mp_std:.4f}",
        }

    payload = {
        "provenance": {
            "source_script": "src/phase6_format_grid.py",
            "date": datetime.date.today().isoformat(),
            "fresh_dataset": "data/fresh_feeds/fresh_headline_balanced.csv (sub_type == 'legit_homepage')",
            "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
            "group_extractor": "tldextract(include_psl_private_domains=True)",
            "fresh_sample_weight": FRESH_WEIGHT,
            "threshold": THRESHOLD,
            "held_out_counts_per_fold": fold_counts,
            "note": "The www. variants (https://www.d/ and https://www.d) are constructed strings, not verified URLs.",
        },
        "variants": variants_out,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[SUCCESS] Saved format grid results to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
