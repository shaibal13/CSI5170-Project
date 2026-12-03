# models.py
# Load a trained model from results/<model>/ and score texts with it.
# The score is the probability that a text is AI-generated (0 = human, 1 = AI).
# Used by testing/test_model.py (whole test set) and testing/predict_review.py (one review).
#
# Only load model files you trained yourself: joblib files can run code when loaded.

import os
import sys

from utils.data_utils import CLEANING_VERSION

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = ["tfidf", "tfidf_robust", "roberta", "roberta_robust"]


def predict(model, texts):
    """AI score for every text, using the trained model results/<model>/."""
    folder = os.path.join(root, "results", model)
    if model.startswith("roberta"):
        return roberta_scores(folder, list(texts))
    return tfidf_scores(folder, list(texts))


def tfidf_scores(folder, texts):
    import joblib
    saved = joblib.load(os.path.join(folder, "model.joblib"))
    check_version(saved["cleaning_version"])
    return list(saved["pipeline"].predict_proba(texts)[:, 1])


def roberta_scores(folder, texts, batch_size=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.path.join(folder, "model")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    check_version(getattr(model.config, "cleaning_version", None))
    scores = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=512,
                            padding=True, return_tensors="pt").to("cuda")
            scores += torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
    return scores


def check_version(version):
    if version != CLEANING_VERSION:
        sys.exit("The model was trained with a different cleaning version; retrain it first.")
