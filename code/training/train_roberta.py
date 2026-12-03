# train_roberta.py
# Model 2: fine-tuned RoBERTa-base (binary classifier, label 1 = AI).
# Trained on the train split until it converges: after every epoch the validation
# loss is checked, and training stops when it has not improved for PATIENCE epochs.
# The epoch with the lowest validation loss is kept.
# --robust also trains on the disguised training reviews (robust_train.csv), for RQ3.
# The test set is scored separately by code/testing/test_model.py.
#
# Run:    python code/training/train_roberta.py             -> results/roberta/
#         python code/training/train_roberta.py --robust    -> results/roberta_robust/
# Output: model/ (weights + tokenizer), validation_results.csv, training_log.csv

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import CLEANING_VERSION, check_dataset, check_robust_train, load_dataset
from utils.metrics import binary_metrics

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
ROBUST_PATH = os.path.join(root, "Data", "processed", "robust_train.csv")

MODEL_NAME = "roberta-base"
MAX_TOKENS = 512
BATCH_SIZE = 16
MAX_EPOCHS = 10      
PATIENCE = 2          # stop after this many epochs without a better validation loss
LEARNING_RATE = 2e-5
SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--robust", action="store_true", help="add the disguised training reviews")
args = parser.parse_args()
OUT_DIR = os.path.join(root, "results", "roberta_robust" if args.robust else "roberta")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

df = load_dataset(DATA_PATH)
check_dataset(df)
train = df[df.split == "train"]
val = df[df.split == "validation"]
if args.robust:
    extra = load_dataset(ROBUST_PATH)
    check_robust_train(extra, df)
    train = pd.concat([train, extra], ignore_index=True)
    print(f"robust training: added {len(extra):,} disguised AI reviews")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).cuda()


def batches(texts, labels=None, shuffle=False):
    """Yield tokenized batches. Padding is only up to the longest text in the batch."""
    order = np.random.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=MAX_TOKENS,
                        padding=True, return_tensors="pt").to("cuda")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[i] for i in idx]).cuda()
        yield enc


def predict(texts):
    """AI probability for every text."""
    model.eval()
    scores = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for enc in batches(texts):
            scores += torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
    return np.array(scores)


train_texts, train_labels = list(train.text), list(train.label)
val_texts = list(val.text)
truncated = np.mean([len(tokenizer(t).input_ids) > MAX_TOKENS for t in train_texts[:2000]])
print(f"training on {len(train_texts):,} reviews; {truncated:.1%} are longer than {MAX_TOKENS} tokens")

# class weights: equal total weight for human and AI (matters for --robust, 2x more AI)
counts = np.bincount(train_labels)
loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(train_labels) / (2 * counts),
                                                        dtype=torch.float).cuda())
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
steps = MAX_EPOCHS * ((len(train_texts) + BATCH_SIZE - 1) // BATCH_SIZE)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)


def log_loss(labels, scores):
    p = np.clip(np.asarray(scores), 1e-7, 1 - 1e-7)
    y = np.asarray(labels)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


best_loss, bad_epochs, history = float("inf"), 0, []
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    start, total_loss = time.time(), 0.0
    n_batches = (len(train_texts) + BATCH_SIZE - 1) // BATCH_SIZE
    for step, enc in enumerate(batches(train_texts, train_labels, shuffle=True), 1):
        labels = enc.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits
        loss = loss_fn(logits.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
        if step % 200 == 0 or step == n_batches:
            left = (time.time() - start) / step * (n_batches - step) / 60
            print(f"epoch {epoch} step {step}/{n_batches} loss {total_loss / step:.4f} "
                  f"({left:.0f} min left in epoch)", flush=True)

    val_scores = predict(val_texts)
    result = binary_metrics(val.label, val_scores)
    val_loss = log_loss(val.label, val_scores)
    history.append({"epoch": epoch, "train_loss": total_loss / n_batches, "val_loss": val_loss,
                    "val_accuracy": result["accuracy"], "val_f1": result["f1_ai"],
                    "val_false_alarms": result["human_false_positive_rate"]})
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "training_log.csv"), index=False)
    print(f"epoch {epoch}: train loss {total_loss / n_batches:.4f}, validation loss {val_loss:.4f}, "
          f"accuracy {result['accuracy']:.4f}, F1 {result['f1_ai']:.4f}, "
          f"humans wrongly flagged {result['human_false_positive_rate']:.4f}", flush=True)

    if val_loss < best_loss:
        best_loss, bad_epochs = val_loss, 0
        model.config.cleaning_version = CLEANING_VERSION
        model.save_pretrained(os.path.join(OUT_DIR, "model"))
        tokenizer.save_pretrained(os.path.join(OUT_DIR, "model"))
        pd.DataFrame([{"epoch": epoch, "val_loss": val_loss, **result}]).to_csv(
            os.path.join(OUT_DIR, "validation_results.csv"), index=False)
        print(f"  best so far, saved (epoch {epoch})", flush=True)
    else:
        bad_epochs += 1
        print(f"  no improvement ({bad_epochs}/{PATIENCE})", flush=True)
        if bad_epochs >= PATIENCE:
            print(f"converged: stopping after epoch {epoch}", flush=True)
            break

print(f"done, best validation loss {best_loss:.4f}, saved to {OUT_DIR}")
