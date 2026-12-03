# train_tfidf.py
# Model 1: TF-IDF (word 1-2 grams + character 3-5 grams) + logistic regression.
# Trained on the train split; C is picked on the validation split.
# --robust also trains on the disguised training reviews (robust_train.csv), for RQ3.
# The test set is scored separately by code/testing/test_model.py.
#
# Run:    python code/training/train_tfidf.py             -> results/tfidf/
#         python code/training/train_tfidf.py --robust    -> results/tfidf_robust/
# Output: model.joblib, validation_results.csv, top_features.csv

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import CLEANING_VERSION, check_dataset, check_robust_train, load_dataset
from utils.metrics import binary_metrics

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
ROBUST_PATH = os.path.join(root, "Data", "processed", "robust_train.csv")

parser = argparse.ArgumentParser()
parser.add_argument("--robust", action="store_true", help="add the disguised training reviews")
args = parser.parse_args()
OUT_DIR = os.path.join(root, "results", "tfidf_robust" if args.robust else "tfidf")

df = load_dataset(DATA_PATH)
check_dataset(df)
train = df[df.split == "train"]
val = df[df.split == "validation"]
if args.robust:
    extra = load_dataset(ROBUST_PATH)
    check_robust_train(extra, df)
    train = pd.concat([train, extra], ignore_index=True)
    print(f"robust training: added {len(extra):,} disguised AI reviews")

# stop words are kept and there is no stemming: small words like "the" or
# "however" carry writing style, which is what we want to detect
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                             max_features=60000, dtype=np.float32)),
    ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                             sublinear_tf=True, max_features=60000, dtype=np.float32)),
])
print(f"fitting TF-IDF on {len(train):,} training reviews ...")
x_train = features.fit_transform(train.text)
x_val = features.transform(val.text)

best_model, best_f1 = None, -1
for c in [0.1, 1.0, 10.0]:
    # balanced: with --robust there are twice as many AI as human reviews
    model = LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=42,
                               class_weight="balanced")
    model.fit(x_train, train.label)
    f1 = binary_metrics(val.label, model.predict_proba(x_val)[:, 1])["f1_ai"]
    print(f"C={c}: validation F1 = {f1:.4f}")
    if f1 > best_f1:                       # on a tie the smaller C is kept
        best_model, best_f1 = model, f1
print(f"picked C={best_model.C}")

pipeline = Pipeline([("features", features), ("classifier", best_model)])
os.makedirs(OUT_DIR, exist_ok=True)
joblib.dump({"pipeline": pipeline, "cleaning_version": CLEANING_VERSION},
            os.path.join(OUT_DIR, "model.joblib"))

result = binary_metrics(val.label, pipeline.predict_proba(val.text)[:, 1])
pd.DataFrame([result]).to_csv(os.path.join(OUT_DIR, "validation_results.csv"), index=False)

# the 30 n-grams that push most toward human and toward AI
names = features.get_feature_names_out()
weights = best_model.coef_[0]
top = np.r_[np.argsort(weights)[:30], np.argsort(weights)[-30:][::-1]]
pd.DataFrame({"feature": names[top], "weight_toward_ai": weights[top].round(4)}).to_csv(
    os.path.join(OUT_DIR, "top_features.csv"), index=False)

print(f"validation: accuracy {result['accuracy']:.4f}, F1 {result['f1_ai']:.4f}, "
      f"AUROC {result['roc_auc']:.4f}, humans wrongly flagged {result['human_false_positive_rate']:.4f}")
print(f"saved model and results to {OUT_DIR}")
