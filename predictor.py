import re
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# --- paths ---
ROOT_DIR = Path(__file__).resolve().parent  # if this file is at D:\clauses\predictor.py
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models" / "deberta_clause_type"

# --- label maps ---
with open(DATA_DIR / "label2id.json", "r", encoding="utf-8") as f:
    label2id = json.load(f)

with open(DATA_DIR / "id2label.json", "r", encoding="utf-8") as f:
    id2label = json.load(f)

# tokenizer from base model
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small", use_fast=False)

# fine-tuned model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


# ---------- RISK SCORING LOGIC ----------

HIGH_RISK_TYPES = {
    "Uncapped Liability",
    "Indemnification",
    "Non_Compete",
    "Termination",
    "Ip Ownership Assignment",
    "Unlimited/All-You-Can-Eat-License",
    "Change Of Control",
}

MEDIUM_RISK_TYPES = {
    "Cap On Liability",
    "Confidentiality",
    "Payment Terms",
    "Governing Law",
    "Warranty Duration",
    "Exclusivity",
    "License Grant",
    "Irrevocable Or Perpetual License",
}

LOW_RISK_TYPES = {
    "Headings",
    "WHEREAS",
    "NOW",
    "Document Name",
    "Parties",
    "Definitions",
    "Entire",
    "Miscellaneous",
    "Counterparts",
}


RISKY_KEYWORDS = [
    r"\bunlimited\b",
    r"\buncapped\b",
    r"\bperpetual\b",
    r"\birrevocable\b",
    r"\bsole discretion\b",
    r"\bwaive\b",
    r"\bwaiver\b",
    r"\bindemnif(y|ies|ication)\b",
    r"\bno liability\b",
    r"\bhold harmless\b",
]

def base_risk_from_clause_type(clause_type: str) -> float:
    if clause_type in HIGH_RISK_TYPES:
        return 0.8
    if clause_type in MEDIUM_RISK_TYPES:
        return 0.55
    if clause_type in LOW_RISK_TYPES:
        return 0.25
    # default for unknown / medium
    return 0.4


def keyword_risk_from_text(text: str) -> float:
    text_l = text.lower()
    hits = 0
    for pattern in RISKY_KEYWORDS:
        if re.search(pattern, text_l):
            hits += 1
    # each risky keyword adds 0.15 up to max 0.6
    return min(0.6, 0.15 * hits)


def calculate_risk(clause_type: str, text: str, confidence: float) -> float:
    """
    Combine:
      - risk from clause type
      - keyword-based risk from the text
      - uncertainty from model (1 - confidence)
    into a single score in [0, 1].
    """
    base = base_risk_from_clause_type(clause_type)
    kw_risk = keyword_risk_from_text(text)
    uncertainty = 1.0 - confidence  # low confidence => higher risk

    # Weighted combination (tweak weights if you like)
    risk = 0.6 * base + 0.25 * kw_risk + 0.15 * uncertainty

    # clamp to [0, 1]
    return round(max(0.0, min(1.0, risk)), 4)


# ---------- PREDICTION FUNCTION ----------

def predict_clause(text: str) -> dict:
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)
    confidence, pred_label_id = torch.max(probs, dim=1)

    confidence_val = confidence.item()
    clause_type = id2label[str(pred_label_id.item())]

    risk_score = calculate_risk(clause_type, text, confidence_val)

    return {
        "clause_type": clause_type,
        "risk_score": risk_score,
        "confidence": round(confidence_val, 4),
    }
