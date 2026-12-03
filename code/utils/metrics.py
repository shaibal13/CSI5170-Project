"""Shared binary metrics; positive label means AI-origin or AI-assisted."""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def binary_metrics(labels, scores, threshold=0.5):
    predictions = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {"n": len(labels), "threshold": float(threshold),
            "accuracy": float(accuracy_score(labels, predictions)),
            "precision_ai": float(precision_score(labels, predictions, zero_division=0)),
            "recall_ai": float(recall_score(labels, predictions, zero_division=0)),
            "f1_ai": float(f1_score(labels, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "human_false_positive_rate": float(fp / (tn + fp)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
