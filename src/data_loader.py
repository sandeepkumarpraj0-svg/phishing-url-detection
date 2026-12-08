"""
Data Loader & Dataset Acquisition Module

Handles ingestion of:
1. PhiUSIIL Phishing URL Dataset (UCI Repository, Prasad & Chandra 2024).
2. Fresh phishing URL feeds (PhishTank / OpenPhish snapshots).
3. Legitimate top domains (Tranco Top Sites list).
4. Local offline synthetic benchmark generation for instant verification.
"""

from __future__ import annotations

import os
import zipfile
import urllib.request
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FRESH_DIR = DATA_DIR / "fresh_feeds"

# UCI Machine Learning Repository PhiUSIIL URL (zip containing CSV)
PHIUSIIL_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"


def ensure_directories() -> None:
    """Ensure all required data directories exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FRESH_DIR.mkdir(parents=True, exist_ok=True)


def download_phiusiil_dataset(force: bool = False) -> Path:
    """
    Downloads and extracts the PhiUSIIL dataset from UCI ML Repository if not already present.
    Returns path to the extracted CSV.
    """
    ensure_directories()
    csv_candidates = list(RAW_DIR.glob("*.csv"))
    if csv_candidates and not force:
        return csv_candidates[0]

    zip_path = RAW_DIR / "phiusiil.zip"
    print(f"Downloading PhiUSIIL dataset from {PHIUSIIL_URL}...")
    urllib.request.urlretrieve(PHIUSIIL_URL, zip_path)
    
    print("Extracting dataset archive...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(RAW_DIR)
        
    csv_candidates = list(RAW_DIR.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError("PhiUSIIL CSV was not found after archive extraction.")
    return csv_candidates[0]


def generate_benchmark_sample(
    num_samples: int = 5000,
    output_path: Optional[Path] = None,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generates a realistic, self-contained offline dataset of legitimate and phishing URLs
    for instant local training, CI testing, and rapid prototyping.
    """
    np.random.seed(seed)
    n_phish = int(num_samples * 0.43)
    n_legit = num_samples - n_phish
    
    legit_domains = [
        "google.com", "github.com", "wikipedia.org", "microsoft.com", "apple.com",
        "amazon.com", "youtube.com", "linkedin.com", "stackoverflow.com", "reddit.com",
        "nih.gov", "stanford.edu", "mit.edu", "nytimes.com", "bbc.co.uk", "cloudflare.com"
    ]
    legit_paths = [
        "", "index.html", "about-us", "search?q=info", "article/2026/05", "docs/api/v1",
        "profile/user", "blog/latest-tech", "help/support", "products/catalog"
    ]
    
    phish_targets = ["paypal", "chase", "bankofamerica", "netflix", "wellsfargo", "appleid", "dhl-tracking"]
    phish_actions = ["login-verify", "update-billing", "secure-account", "auth-token", "confirm-identity"]
    phish_tlds = ["xyz", "top", "ru", "live", "cc", "work", "club", "info"]
    
    urls = []
    labels = []
    
    # Generate Legitimate
    for _ in range(n_legit):
        d = np.random.choice(legit_domains)
        p = np.random.choice(legit_paths)
        prefix = "https://" if np.random.rand() > 0.1 else "http://"
        url = f"{prefix}www.{d}/{p}" if p else f"{prefix}www.{d}"
        urls.append(url)
        labels.append(0)  # 0 = Legitimate
        
    # Generate Phishing
    for _ in range(n_phish):
        pattern_type = np.random.choice(["subdomain", "hyphenated", "ip", "shortener"])
        target = np.random.choice(phish_targets)
        action = np.random.choice(phish_actions)
        tld = np.random.choice(phish_tlds)
        
        if pattern_type == "subdomain":
            url = f"http://{target}.com.{action}-auth.{tld}/signin?ref=account"
        elif pattern_type == "hyphenated":
            url = f"http://{target}-online-secure-{action}.{tld}/index.php?user=verify"
        elif pattern_type == "ip":
            octets = ".".join(str(np.random.randint(10, 240)) for _ in range(4))
            url = f"http://{octets}/{target}/{action}.html"
        else:  # shortener
            rand_code = "".join(np.random.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), 6))
            url = f"https://bit.ly/{rand_code}"
            
        urls.append(url)
        labels.append(1)  # 1 = Phishing
        
    df = pd.DataFrame({"url": urls, "label": labels})
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved benchmark sample dataset ({len(df)} rows) to {output_path}")
        
    return df


if __name__ == "__main__":
    ensure_directories()
    sample_file = RAW_DIR / "sample_benchmark.csv"
    generate_benchmark_sample(num_samples=2000, output_path=sample_file)
