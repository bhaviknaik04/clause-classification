from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from labels import id2label  # from labels.py


MODEL_DIR = Path("models/deberta_clause_type")
device = torch.device("cpu")  # you’re on CPU


# Load once at import time
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


def classify_clause(text: str):
    """Return clause_type + risk_score (0–1) for a single clause."""
    with torch.no_grad():
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(device)

        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]

        pred_id = int(torch.argmax(probs).item())
        confidence = float(probs[pred_id].item())

    clause_type = id2label[str(pred_id)]

    # risk_score in [0,1] : low confidence -> high risk
    risk_score = round(1.0 - confidence, 4)

    return {
        "clause_type": clause_type,
        "risk_score": risk_score,
        "confidence": round(confidence, 4),
    }
