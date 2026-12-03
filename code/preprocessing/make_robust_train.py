# make_robust_train.py
# Extra training data for robust training (RQ3). Only TRAIN papers are used.
# Every training AI review gets one disguise, picked at random:
#   mixed_75, mixed_50, mixed_25  (sentences swapped with the human review of the same paper)
#   paraphrased                   (rewritten with CoEdIT, needs the GPU)
# All of these keep label 1. The original training data is not changed.
#
# Run:    python code/preprocessing/make_robust_train.py     (GPU, about 10 minutes)
# Output: Data/processed/robust_train.csv  (paper_id, version, label, text)

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.make_test_set import mix
from preprocessing.rewrite_test_set import PARAPHRASE, rewrite_reviews
from utils.data_utils import check_robust_train, dataset_fingerprint, load_dataset

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
OUT_PATH = os.path.join(root, "Data", "processed", "robust_train.csv")

DISGUISES = ["mixed_75", "mixed_50", "mixed_25", "paraphrased"]
SEED = 42

df = load_dataset(DATA_PATH)
train = df[df.split == "train"]
pairs = train.pivot(index="paper_id", columns="label", values="text")   # 0 human, 1 AI

rng = np.random.default_rng(SEED)
pairs["version"] = rng.choice(DISGUISES, size=len(pairs))

rows = []
for paper_id, p in pairs[pairs.version != "paraphrased"].iterrows():
    share = int(p.version.split("_")[1]) / 100
    text, _ = mix(p[1], p[0], share, rng)
    rows.append([paper_id, p.version, 1, text])

to_paraphrase = pairs[pairs.version == "paraphrased"]
print(f"paraphrasing {len(to_paraphrase):,} training AI reviews ...", flush=True)
for paper_id, text in zip(to_paraphrase.index, rewrite_reviews(to_paraphrase[1], PARAPHRASE)):
    rows.append([paper_id, "paraphrased", 1, text])

robust = pd.DataFrame(rows, columns=["paper_id", "version", "label", "text"])
robust["built_from"] = dataset_fingerprint(df)
check_robust_train(robust, df)
robust.to_csv(OUT_PATH, index=False)
print(f"saved {len(robust):,} disguised training reviews to {OUT_PATH}")
print(robust.version.value_counts().to_string())
