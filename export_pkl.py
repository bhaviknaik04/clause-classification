# export_pkl.py
import torch
from pathlib import Path
from transformers import AutoModelForSequenceClassification

# Path to your fine-tuned model directory
MODEL_DIR = Path("models/deberta_clause_type")

print("Loading fine-tuned model from:", MODEL_DIR)

# Load full HuggingFace model
model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)

# Move to CPU for maximum portability
model.cpu()

# Save entire model object as .pkl
OUTPUT_PKL = "clause_classifier_full.pkl"
torch.save(model, OUTPUT_PKL)

print("\nSaved full model to:", OUTPUT_PKL)
