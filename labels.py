import json
from pathlib import Path

DATA_DIR = Path("data")

with open(DATA_DIR / "label2id.json", "r", encoding="utf-8") as f:
    label2id = json.load(f)

with open(DATA_DIR / "id2label.json", "r", encoding="utf-8") as f:
    id2label = json.load(f)

NUM_LABELS = len(label2id)
