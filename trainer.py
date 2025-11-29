from pathlib import Path
import json
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate

# ---------- PATHS ----------
DATA_DIR = Path("data")
MODEL_NAME = "microsoft/deberta-v3-small"
OUTPUT_DIR = Path("models/deberta_clause_type")

# ---------- LOAD DATA ----------
data_files = {
    "train": str(DATA_DIR / "train.csv"),
    "test": str(DATA_DIR / "test.csv"),
}
raw_datasets = load_dataset("csv", data_files=data_files)

# ---------- LOAD LABEL MAPS ----------
with open(DATA_DIR / "label2id.json", "r", encoding="utf-8") as f:
    label2id = json.load(f)

with open(DATA_DIR / "id2label.json", "r", encoding="utf-8") as f:
    id2label = json.load(f)

num_labels = len(label2id)
print("Num labels:", num_labels)

# ---------- TOKENIZER ----------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)


def tokenize_batch(batch):
    return tokenizer(
        batch["clause_text"],
        truncation=True,
        padding="max_length",
        max_length=256,
    )

tokenized_datasets = raw_datasets.map(tokenize_batch, batched=True)

# rename "label" column to "labels" for HF Trainer
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")

# set format for PyTorch
tokenized_datasets.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"],
)

train_dataset = tokenized_datasets["train"]
eval_dataset = tokenized_datasets["test"]

# ---------- MODEL ----------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label={int(k) if isinstance(k, str) else k: v for k, v in id2label.items()},
    label2id=label2id,
)

# ---------- METRICS ----------
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    results = {}
    results.update(accuracy_metric.compute(predictions=preds, references=labels))
    results["f1_macro"] = f1_metric.compute(
        predictions=preds, references=labels, average="macro"
    )["f1"]
    results["f1_micro"] = f1_metric.compute(
        predictions=preds, references=labels, average="micro"
    )["f1"]
    return results

# ---------- TRAINING ARGS ----------
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    learning_rate=3e-5,
    per_device_train_batch_size=8,      # CPU-friendly
    per_device_eval_batch_size=16,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    trainer.train()
    print("✅ Training finished.")
    print("📊 Eval metrics:", trainer.evaluate())

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("✅ Model saved to", OUTPUT_DIR)

