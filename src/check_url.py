"""
CLI URL Checker (Offline, Zero-Fetch, Zero-Normalization)
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Evaluates a single URL string using the exact same feature extraction and
verdict threshold path as app/streamlit_app.py without fetching or normalizing.

Usage:
    python src/check_url.py <url> [--model models/model_final.pkl]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple, Union

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import get_verdict
from src.features import extract_url_lexical_features

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "model_final.pkl"
MISSING_SCHEME_MSG = (
    "Enter the full URL including http:// or https://. "
    "The model was trained on full URLs and gives unreliable results without a scheme."
)


def has_http_scheme(url: str) -> bool:
    """Return True only when the URL explicitly starts with http:// or https://."""
    return url.strip().lower().startswith(("http://", "https://"))


def resolve_model_path(model_arg: str) -> Path:
    """Resolve a model path relative to CWD or repository root."""
    p = Path(model_arg)
    if p.exists():
        return p
    rel = BASE_DIR / p
    if rel.exists():
        return rel
    raise FileNotFoundError(f"Model file not found: {model_arg}")


def evaluate_url(raw_url: str, model_path: Path = DEFAULT_MODEL_PATH) -> Tuple[float, str, int]:
    """Extract features directly from raw_url and return (prob_phish, verdict, pred_label)."""
    clean_url = raw_url.strip()
    if not has_http_scheme(clean_url):
        raise ValueError(MISSING_SCHEME_MSG)

    artifact: Dict = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    feature_names = artifact["feature_names"]

    feats_dict = extract_url_lexical_features(clean_url)
    df_one = pd.DataFrame([feats_dict])[feature_names]

    prob_phish = float(pipeline.predict_proba(df_one)[0, 1])
    verdict, pred_label = get_verdict(prob_phish)
    return prob_phish, verdict, pred_label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a URL using the same zero-fetch lexical path as the Streamlit app."
    )
    parser.add_argument("url", help="Full URL string starting with http:// or https://")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to serialized model artifact (e.g., models/model_final.pkl or models/model_candidate.pkl)",
    )
    args = parser.parse_args(argv)

    try:
        model_path = resolve_model_path(args.model)
        prob_phish, verdict, _ = evaluate_url(args.url, model_path=model_path)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"URL: {args.url.strip()}")
    print(f"Model: {model_path}")
    print(f"P(phish): {prob_phish:.4f} ({prob_phish * 100:.2f}%)")
    print(f"Verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
