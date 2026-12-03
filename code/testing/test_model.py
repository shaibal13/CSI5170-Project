# test_model.py
# Test a trained model on every version of the test set (Data/processed/test.csv).
#
# For each version: the share of reviews flagged as AI (score >= 0.5).
#   - on AI versions this is the detection rate   (higher = better)
#   - on human versions it is the false-alarm rate (lower = better)
# AI versions are scored together with the original human reviews, which gives
# accuracy, precision, F1, AUROC and the confusion matrix (TP, FP, FN, TN).
# Finally, the human reviews flagged as AI per year.
#
# Run:    python code/testing/test_model.py --model tfidf   (also: tfidf_robust, roberta, roberta_robust)
# Output: results/<model>/test_results.csv, results/<model>/human_by_year.csv

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import check_test_set, load_dataset
from utils.metrics import binary_metrics
from utils.models import MODELS, predict

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
TEST_PATH = os.path.join(root, "Data", "processed", "test.csv")
ORDER = ["human", "human_paraphrased", "ai", "mixed_75", "mixed_50", "mixed_25", "paraphrased"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="tfidf", choices=MODELS)
args = parser.parse_args()
OUT_DIR = os.path.join(root, "results", args.model)

test = load_dataset(TEST_PATH)
check_test_set(test, load_dataset(DATA_PATH), versions=ORDER)   # all 7 versions, from the current reviews.csv
# predict: load the trained model from results/<model>/ and get an AI score for every review
test["score_ai"] = predict(args.model, test.text)
test["flagged"] = test.score_ai >= 0.5
human = test[test.version == "human"]

rows = []
for version in [v for v in ORDER if v in set(test.version)]:
    part = test[test.version == version]
    row = {"test_set": version, "label": part.label.iloc[0], "n": len(part),
           "flagged_as_ai": part.flagged.mean(), "mean_ai_score": part.score_ai.mean()}
    if part.label.iloc[0] == 1:
        # AI version + the original human reviews
        both = pd.concat([human, part])
        m = binary_metrics(both.label, both.score_ai)
        for key in ["accuracy", "precision_ai", "f1_ai", "roc_auc", "tp", "fp", "fn", "tn"]:
            row[key] = m[key]
    else:
        # human version on its own: only false alarms (FP) and correct passes (TN)
        row["fp"] = int(part.flagged.sum())
        row["tn"] = int((~part.flagged).sum())
    rows.append(row)
results = pd.DataFrame(rows)
results.to_csv(os.path.join(OUT_DIR, "test_results.csv"), index=False)

by_year = human.groupby("year").agg(reviews=("flagged", "size"), flagged=("flagged", "sum"),
                                    flagged_rate=("flagged", "mean"),
                                    mean_ai_score=("score_ai", "mean"),
                                    score_over_0_1=("score_ai", lambda s: (s >= 0.1).mean()))
by_year.to_csv(os.path.join(OUT_DIR, "human_by_year.csv"))

pd.set_option("display.width", 200)
print(f"model: {args.model}")
print(results.round(4).to_string(index=False))
print("\nhuman test reviews flagged as AI, by year:")
print(by_year.round(4).to_string())
print(f"\nsaved to {OUT_DIR}")
