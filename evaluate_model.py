# evaluate_model.py
"""
Robust evaluation script that avoids common local-loading errors.

Behavior:
 - Looks for a local fine-tuned model under ./models/<name> (default: models/deberta_clause_type)
 - If local model weights are missing, searches nested folders and checkpoint-* dirs
 - If still missing, tries to fall back to downloading the base model from HF hub (only if internet is available)
 - Loads tokenizer from base model when local tokenizer files are absent (avoids tokenizer NoneType errors)
 - Performs batched inference, prints metrics, saves predictions + metrics to model_dir/eval_results
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Optional
import traceback

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging as hf_logging

# minimize HF logging clutter
hf_logging.set_verbosity_error()

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "deberta_clause_type"
DEFAULT_TEST_FILE = ROOT_DIR / "data" / "test.csv"
BASE_MODEL_NAME = "microsoft/deberta-v3-small"  # used for tokenizer or fallback model
BATCH_SIZE = 32
MAX_LENGTH = 256


def find_model_checkpoint_dir(model_dir: Path) -> Optional[Path]:
    """
    Return a directory that contains a valid model checkpoint file:
    pytorch_model.bin, model.safetensors, tf_model.h5, or a checkpoint-* dir
    Searches model_dir and nested subfolders one level deep and checkpoint-* recursively.
    """
    if not model_dir.exists():
        return None

    # direct files in model_dir
    for fname in ("pytorch_model.bin", "model.safetensors", "tf_model.h5"):
        if (model_dir / fname).exists():
            return model_dir

    # check nested folders (one-level)
    for sub in model_dir.iterdir():
        if not sub.is_dir():
            continue
        for fname in ("pytorch_model.bin", "model.safetensors", "tf_model.h5"):
            if (sub / fname).exists():
                return sub

    # look for checkpoint-* folders anywhere under model_dir (recursively)
    for chk in model_dir.rglob("checkpoint-*"):
        if chk.is_dir():
            for fname in ("pytorch_model.bin", "model.safetensors", "tf_model.h5"):
                if (chk / fname).exists():
                    return chk

    return None


def list_models_root_contents():
    """Return a textual listing of models/ contents to help debugging"""
    models_root = ROOT_DIR / "models"
    if not models_root.exists():
        return f"No {models_root} directory found."
    items = []
    for p in models_root.iterdir():
        if p.is_dir():
            items.append(f"{p.name}/ -> contains: {', '.join([i.name for i in p.iterdir()])}")
        else:
            items.append(f"{p.name}")
    if not items:
        return "<models folder is empty>"
    return "\n".join(items)


def try_load_model_local_or_fallback(model_dir: Path):
    """
    Try to find local checkpoint and load model from there.
    If no local checkpoint exists, attempt to download base model from HF hub (as fallback).
    Returns tuple: (model, used_model_dir (Path or str), fallback_used_bool)
    """
    checkpoint_dir = find_model_checkpoint_dir(model_dir)
    if checkpoint_dir:
        print(f"Found local checkpoint directory: {checkpoint_dir}")
        try:
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, local_files_only=True)
            return model, checkpoint_dir, False
        except Exception as e:
            print(f"Failed to load model from {checkpoint_dir} (exception below). Will attempt fallback.")
            traceback.print_exception(type(e), e, e.__traceback__)

    # no local checkpoint found or load failed: try to download base model from hub
    print("No usable local model checkpoint found under:", model_dir)
    print("Attempting to load base model from Hugging Face Hub as a fallback. (Requires internet.)")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL_NAME)
        print(f"Successfully downloaded base model '{BASE_MODEL_NAME}'. Note: this is NOT your fine-tuned model.")
        return model, BASE_MODEL_NAME, True
    except Exception as e:
        print("Failed to download base model from HF hub (no internet or other issue).")
        traceback.print_exception(type(e), e, e.__traceback__)
        return None, None, False


def load_tokenizer_prefer_local(model_dir: Path):
    """
    Try to load tokenizer from local model dir if tokenizer files exist,
    otherwise fall back to loading tokenizer from the base model on HF hub.
    """
    # check common tokenizer files locally
    local_ok = False
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "vocab.txt", "spiece.model"):
        if (model_dir / fname).exists():
            local_ok = True
            break

    if local_ok:
        try:
            print(f"Loading tokenizer from local model dir: {model_dir}")
            return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=False)
        except Exception as e:
            print("Local tokenizer load failed; falling back to base tokenizer.")
            traceback.print_exception(type(e), e, e.__traceback__)

    # fallback
    print(f"Loading tokenizer from base model '{BASE_MODEL_NAME}' (online).")
    return AutoTokenizer.from_pretrained(BASE_MODEL_NAME, use_fast=False)


def evaluate(model_dir: Path, test_csv: Path, batch_size: int = BATCH_SIZE, max_length: int = MAX_LENGTH):
    print("ROOT_DIR:", ROOT_DIR)
    print("Requested model dir:", model_dir)
    print("Test CSV:", test_csv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    if not test_csv.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_csv}")

    # find & load model (local preferred)
    model_obj, used_model_identifier, used_fallback = try_load_model_local_or_fallback(model_dir)
    if model_obj is None:
        # helpful diagnostics
        print("\nUnable to load a model. Diagnostics:")
        print("- models/ contents:\n", list_models_root_contents())
        print("- Ensure your fine-tuned model folder contains one of: pytorch_model.bin, model.safetensors, tf_model.h5")
        print("- If you only have a Trainer checkpoint (checkpoint-xxxx) make sure it contains pytorch_model.bin inside it.")
        print("\nIf you want me to help further, paste the output of `python -c \"import os; print(os.listdir(r'models'))\"` or `dir models`.\n")
        raise RuntimeError("No model could be loaded locally and fallback download failed.")

    # decide tokenizer load location: prefer local model_dir for tokenizer if available;
    # but if using hub fallback, just load tokenizer from base model online.
    tokenizer = load_tokenizer_prefer_local(model_dir)

    # if we used base hub model as fallback, it's already loaded as `model_obj`; otherwise load local model weights into object
    model = model_obj.to(device)
    model.eval()

    # load test CSV
    df = pd.read_csv(test_csv)
    # detect text column:
    if "text" in df.columns:
        texts = df["text"].astype(str).tolist()
    elif "clause_text" in df.columns:
        texts = df["clause_text"].astype(str).tolist()
    else:
        # detect any non-label column automatically
        text_cols = [c for c in df.columns if c.lower() not in ("label", "labels")]
        if len(text_cols) == 1:
            texts = df[text_cols[0]].astype(str).tolist()
            print(f"Auto-detected text column: {text_cols[0]}")
        else:
            raise ValueError("Test CSV must have a 'text' or 'clause_text' column (or exactly one non-label column).")

    if "label" in df.columns:
        labels = df["label"].astype(int).tolist()
    elif "labels" in df.columns:
        labels = df["labels"].astype(int).tolist()
    else:
        raise ValueError("Test CSV must have a 'label' column with integer label ids.")

    # inference
    print(f"Running inference on {len(texts)} samples (batch_size={batch_size}) ...")
    preds = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            padding="longest",
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
            batch_preds = torch.argmax(out.logits, dim=-1).cpu().tolist()
            preds.extend(batch_preds)

    # metrics
    acc = accuracy_score(labels, preds)
    clf_report = classification_report(labels, preds, digits=4)
    conf_mat = confusion_matrix(labels, preds)

    print("\n✅ Evaluation results")
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:\n")
    print(clf_report)
    print("Confusion Matrix:\n")
    print(conf_mat)

    # save outputs
    # if used_fallback==True, used_model_identifier is a string like BASE_MODEL_NAME; still save under model_dir for convenience
    save_dir = (model_dir if model_dir.exists() else ROOT_DIR / "models" / "eval_fallback")
    save_dir = save_dir / "eval_results"
    save_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame({"text": texts, "label": labels, "pred": preds})
    pred_df.to_csv(save_dir / "predictions.csv", index=False)
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy": float(acc)}, f, indent=2)

    print(f"\nSaved predictions and metrics to: {save_dir.resolve()}")

    if used_fallback:
        print("\nNOTE: You used a fallback (base HF) model, NOT your fine-tuned model.")
        print("If you intend to evaluate your fine-tuned model, make sure it is saved under:")
        print(f"  {model_dir}")
        print("and that it contains one of: pytorch_model.bin, model.safetensors, or tf_model.h5")
        print("You can list the files under models/ to inspect: \n", list_models_root_contents())


def parse_args_and_run():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL_DIR), help="Path to model folder (default: models/deberta_clause_type)")
    p.add_argument("--test", type=str, default=str(DEFAULT_TEST_FILE), help="Path to test CSV (default: data/test.csv)")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = p.parse_args()

    try:
        evaluate(Path(args.model), Path(args.test), batch_size=args.batch_size, max_length=args.max_length)
    except Exception as e:
        print("\nERROR during evaluation:")
        traceback.print_exception(type(e), e, e.__traceback__)
        sys.exit(1)


if __name__ == "__main__":
    parse_args_and_run()
