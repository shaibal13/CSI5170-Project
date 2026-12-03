# clean_data.py
# Build the training dataset from the raw Gen-Review database.
#   - human reviews (label 0) and GPT neutral reviews (label 1), years 2018-2025
#   - same cleaning for both, then cut to the first 300 words
#   - one human + one AI review per paper
#   - split by paper into train / validation / test (70 / 15 / 15)
#
# Run:    python code/preprocessing/clean_data.py
# Output: Data/processed/reviews.csv  (paper_id, year, label, split, text)

import os
import sqlite3
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_utils import TEXT_COLUMNS, WINDOW_WORDS, check_dataset, clean_text

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(root, "Data", "raw", "gen_review.db")
OUT_PATH = os.path.join(root, "Data", "processed", "reviews.csv")

AI_MODEL = "openai-gpt4"
AI_TYPE = "neutral"
SEED = 42


def cut_window(raw):
    """Clean the text and return its first 300 words, or None if it is too short."""
    words = clean_text(raw).split()
    if len(words) < WINDOW_WORDS:
        return None
    return " ".join(words[:WINDOW_WORDS])


def build_dataset(db_path=DB_PATH, out_path=OUT_PATH, start_year=2018, end_year=2025):
    # open read-only so the raw database can never be changed
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = []

    human_sql = f"""SELECT r.paper_id, s.when_submitted, {', '.join('r.' + c for c in TEXT_COLUMNS)}
                    FROM REVIEW r JOIN SUBMISSION s ON s.id = r.paper_id
                    WHERE s.when_submitted BETWEEN ? AND ?
                    ORDER BY r.paper_id, r.reviewer_id"""
    for paper_id, year, *fields in con.execute(human_sql, (start_year, end_year)):
        raw = "\n\n".join(f.strip() for f in fields if f and f.strip())
        text = cut_window(raw)
        if text:
            rows.append([paper_id, year, 0, text])

    ai_sql = """SELECT g.paper_id, s.when_submitted, g.generated
                FROM GENAI_REVIEW g JOIN SUBMISSION s ON s.id = g.paper_id
                WHERE s.when_submitted BETWEEN ? AND ? AND g.model = ? AND g.type = ?
                ORDER BY g.paper_id"""
    for paper_id, year, raw in con.execute(ai_sql, (start_year, end_year, AI_MODEL, AI_TYPE)):
        text = cut_window(raw or "")
        if text:
            rows.append([paper_id, year, 1, text])
    con.close()

    df = pd.DataFrame(rows, columns=["paper_id", "year", "label", "text"])
    print(f"reviews with >= {WINDOW_WORDS} cleaned words: "
          f"human {(df.label == 0).sum():,}, AI {(df.label == 1).sum():,}")

    # drop every copy of a repeated text
    df = df[~df.text.duplicated(keep=False)]

    # one random human and one AI review per paper, keep papers that have both
    df = df.sample(frac=1, random_state=SEED).drop_duplicates(["paper_id", "label"])
    both = df.groupby("paper_id").label.nunique() == 2
    df = df[df.paper_id.isin(both[both].index)]

    # split the papers (not the reviews), keeping the same year mix in each split
    papers = df[["paper_id", "year"]].drop_duplicates().sort_values("paper_id")
    train, rest = train_test_split(papers, test_size=0.30, random_state=SEED, stratify=papers.year)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest.year)
    split_of = {}
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        split_of.update(dict.fromkeys(part.paper_id, name))
    df["split"] = df.paper_id.map(split_of)

    df = df.sort_values(["split", "paper_id", "label"])[["paper_id", "year", "label", "split", "text"]]
    check_dataset(df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"saved {len(df):,} reviews from {len(papers):,} papers to {out_path}")
    print(pd.crosstab(df.year, df.split, margins=True, margins_name="total").to_string())
    print("if reviews.csv changed, rebuild test.csv and robust_train.csv too (see README)")
    return df


if __name__ == "__main__":
    build_dataset()
