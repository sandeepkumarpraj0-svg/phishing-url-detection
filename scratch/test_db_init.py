import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import seed_demo_data, get_queue_items

n = seed_demo_data()
items = get_queue_items()
print(f"Seeded {n} real demo rows.")
for row in items:
    print(f"  ID={row['id']} | URL={row['url']} | P={row['confidence']} | Verdict={row['verdict']} | Source={row['source']}")
