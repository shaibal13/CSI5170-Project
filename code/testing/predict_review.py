# predict_review.py
# Score one review (a .txt file) with any trained model.
# The review is cleaned and cut to 300 words, exactly like the training data.
#
# Run:  python code/testing/predict_review.py review.txt                  (TF-IDF)
#       python code/testing/predict_review.py review.txt --model roberta  (also: tfidf_robust, roberta_robust)

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import WINDOW_WORDS, clean_text
from utils.models import MODELS, predict

parser = argparse.ArgumentParser()
parser.add_argument("text_file")
parser.add_argument("--model", default="tfidf", choices=MODELS)
args = parser.parse_args()

with open(args.text_file, encoding="utf-8") as f:
    words = clean_text(f.read()).split()
if len(words) < WINDOW_WORDS:
    sys.exit(f"The review has {len(words)} words after cleaning; at least {WINDOW_WORDS} are needed.")

score = predict(args.model, [" ".join(words[:WINDOW_WORDS])])[0]
print(f"model: {args.model}")
print(f"AI score: {score:.3f} -> {'AI-generated' if score >= 0.5 else 'human-written'}")
print("(an experimental classifier score, not proof of who wrote the review)")
