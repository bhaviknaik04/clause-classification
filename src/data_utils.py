import pandas as pd
import numpy as np
import json
import re
from sklearn.model_selection import train_test_split
from pathlib import Path

# ---------- 1.  PATHS ----------
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_FILE = DATA_DIR / "clauses.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
L2I_FILE = DATA_DIR / "label2id.json"
I2L_FILE = DATA_DIR / "id2label.json"

# ---------- 2.  TEXT CLEANING ----------
def clean_text(text: str) -> str:
    """Light cleaning without changing case or punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)              # collapse spaces/newlines
    text = text.replace("“", "\"").replace("”", "\"").replace("’", "'")
    text = text.replace("Ã¢", "").replace("‚¬", "")  # remove stray encoding junk
    return text.strip()

# ---------- 3.  MAIN PIPELINE ----------
def preprocess_dataset():
    print("📂 Loading raw dataset from", RAW_FILE)
    df = pd.read_csv(RAW_FILE)

    print(f"Total rows: {len(df)}")
    print("Cleaning text...")
    df["clause_text"] = df["clause_text"].apply(clean_text)

    # Drop empty or null texts
    df = df[df["clause_text"].str.strip() != ""].dropna(subset=["clause_text", "clause_type"])
    print(f"Remaining rows after cleaning: {len(df)}")

    # ---------- 4.  LABEL ENCODING ----------
    clause_types = sorted(df["clause_type"].unique())
    label2id = {label: idx for idx, label in enumerate(clause_types)}
    id2label = {idx: label for label, idx in label2id.items()}

    df["label"] = df["clause_type"].map(label2id)

    # ---------- 5.  TRAIN / TEST SPLIT ----------
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["clause_type"], random_state=42
    )

    # ---------- 6.  SAVE OUTPUTS ----------
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    with open(L2I_FILE, "w") as f:
        json.dump(label2id, f, indent=2)
    with open(I2L_FILE, "w") as f:
        json.dump(id2label, f, indent=2)

    print(f"✅ Saved {len(train_df)} train rows and {len(test_df)} test rows.")
    print("✅ label2id.json and id2label.json written to", DATA_DIR)
    print("Sample labels:", list(label2id.items())[:5])


if __name__ == "__main__":
    preprocess_dataset()