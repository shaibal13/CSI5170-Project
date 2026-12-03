# make_test_set.py
# Build the full test set from the test papers in reviews.csv.
#   human     human test reviews                                      (label 0)
#   ai        original AI test reviews                                (label 1)
#   mixed_75  AI review where 25% of the sentences are swapped for
#             sentences from the human review of the same paper       (label 1)
#   mixed_50  50% of the sentences swapped                            (label 1)
#   mixed_25  75% of the sentences swapped                            (label 1)
# The paraphrased versions are added afterwards by rewrite_test_set.py.
# test.csv is always built from scratch, so old paraphrases are never carried over.
#
# Run:    python code/preprocessing/make_test_set.py
# Output: Data/processed/test.csv  (paper_id, year, version, label, ai_share, text)

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import check_test_set, dataset_fingerprint, load_dataset

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
OUT_PATH = os.path.join(root, "Data", "processed", "test.csv")

MIX_SHARES = [0.75, 0.50, 0.25]   # share of sentences that stay AI-written
SEED = 42                         # fixed, so every run gives the same test set


def split_sentences(text):
    # split after . ! or ? when the next word starts with a capital letter
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)


def mix(ai_text, human_text, ai_share, rng):
    """Replace some AI sentences (random spots) with human sentences (in their order).
    Returns the mixed text and the real share of AI words in it."""
    ai = split_sentences(ai_text)
    human = split_sentences(human_text)
    n_replace = min(round(len(ai) * (1 - ai_share)), len(human))
    spots = sorted(rng.choice(len(ai), n_replace, replace=False))

    sentences, is_ai = list(ai), [True] * len(ai)
    for spot, sentence in zip(spots, human):
        sentences[spot] = sentence
        is_ai[spot] = False

    ai_words = sum(len(s.split()) for s, a in zip(sentences, is_ai) if a)
    all_words = sum(len(s.split()) for s in sentences)
    return " ".join(sentences), ai_words / all_words


def make_test_set(df, seed=SEED):
    test = df[df.split == "test"]
    pairs = test.pivot(index="paper_id", columns="label", values="text")   # 0 human, 1 AI
    year = test.groupby("paper_id").year.first()
    rows = [[p, year[p], "human", 0, 0.0, t] for p, t in pairs[0].items()]
    rows += [[p, year[p], "ai", 1, 1.0, t] for p, t in pairs[1].items()]

    rng = np.random.default_rng(seed)
    for share in MIX_SHARES:
        for paper_id, texts in pairs.iterrows():
            text, real_share = mix(texts[1], texts[0], share, rng)
            rows.append([paper_id, year[paper_id], f"mixed_{int(share * 100)}", 1,
                         round(real_share, 3), text])
    test_set = pd.DataFrame(rows, columns=["paper_id", "year", "version", "label", "ai_share", "text"])
    test_set["built_from"] = dataset_fingerprint(df)
    return test_set


if __name__ == "__main__":
    df = load_dataset(DATA_PATH)
    test_set = make_test_set(df)
    check_test_set(test_set, df)
    test_set.to_csv(OUT_PATH, index=False)
    print(f"saved {len(test_set):,} test reviews to {OUT_PATH}")
    print("next: run rewrite_test_set.py to add the paraphrased versions")
    print(test_set.groupby("version", sort=False).ai_share.agg(["size", "mean"]).round(3).to_string())
