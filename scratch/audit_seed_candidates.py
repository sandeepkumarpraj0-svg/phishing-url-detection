import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import pandas as pd
import numpy as np
from src.features import extract_features_df

m = joblib.load('models/model_final.pkl')
pipeline = m['pipeline']
feats = m['feature_names']
df = pd.read_csv('data/fresh_feeds/fresh_headline_balanced.csv')

X = extract_features_df(df['url'].tolist())[feats]
probs = pipeline.predict_proba(X)[:, 1]
df['prob'] = probs

ambiguous = df[(df['prob'] >= 0.40) & (df['prob'] <= 0.60)]
print(f"Total fresh URLs: {len(df)}")
print(f"Count in [0.40, 0.60]: {len(ambiguous)}")

if len(ambiguous) > 0:
    for idx, row in ambiguous.iterrows():
        print(f"P={row['prob']:.4f} | Label={row['label']} ({row['sub_type']}) | URL={row['url']}")
else:
    print("None found in [0.40, 0.60].")

print("\nClosest 10 URLs to P=0.50:")
closest = df.iloc[np.abs(df['prob'] - 0.50).argsort()[:10]]
for idx, row in closest.iterrows():
    print(f"P={row['prob']:.4f} | Label={row['label']} ({row['sub_type']}) | URL={row['url']}")
