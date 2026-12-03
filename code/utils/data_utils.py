# data_utils.py
# Shared helpers: clean a review text, and load / check the processed data files.

import hashlib
import html
import re
import unicodedata

import pandas as pd

WINDOW_WORDS = 300      # every review is cut to its first 300 cleaned words
CLEANING_VERSION = 2    # change this when clean_text changes (utils/models.py checks it)

# the ICLR review form changed over the years, so the human text is in these columns
TEXT_COLUMNS = ["summary", "strength", "weaknesses", "questions", "main_review",
                "summary_of_the_review", "clarity_quality_novelty_and_reproducibility"]

# a line that is only one of these titles is removed (mostly the AI review template)
HEADINGS = {
    "summary", "summary of the paper", "paper summary", "main review", "review",
    "summary of the review", "strength", "strengths", "weaknesses", "questions",
    "strengths and weaknesses", "soundness", "novelty", "clarity", "significance",
    "presentation", "contribution", "overall rating", "rating", "confidence",
    "correctness", "technical novelty and significance",
    "empirical novelty and significance", "clarity quality novelty and reproducibility",
    "overall assessment", "overall evaluation", "recommendation", "conclusion",
}

# curly quotes and long dashes become plain ones; zero-width space and BOM are dropped
CHAR_FIX = str.maketrans({
    chr(0x2018): "'", chr(0x2019): "'",     # ‘ ’
    chr(0x201C): '"', chr(0x201D): '"',     # “ ”
    chr(0x2013): "-", chr(0x2014): "-",     # – —
    chr(0x200B): "", chr(0xFEFF): "",       # invisible characters
})


def clean_text(text):
    """Clean one review. Human and AI reviews go through exactly the same steps."""
    text = fix_characters(text)
    text = remove_citations(text)
    text = remove_links(text)
    text = remove_math(text)
    text = remove_markdown(text)
    lines = [clean_line(line) for line in text.splitlines()]
    return " ".join(" ".join(lines).split())


def fix_characters(text):
    # "&amp;" -> "&", odd unicode forms -> normal letters, curly quotes -> straight
    text = unicodedata.normalize("NFKC", html.unescape(str(text)))
    return text.translate(CHAR_FIX)


def remove_citations(text):
    # [1], [2, 3], [a] ... only human reviews cite like this, so it would give the
    # label away. "(?!\()" skips markdown links like [text](url).
    return re.sub(r"\[\s*\w{1,3}(?:\s*[,;-]\s*\w{1,3})*\s*\](?!\()", " ", text)


def remove_links(text):
    text = re.sub(r"!?\[([^\]\n]*)\]\(https?://[^\s)]+\)", r"\1 ", text)   # keep link text
    return re.sub(r"(?:https?://|www\.)[^\s<>]+", " ", text)


def remove_math(text):
    # $$...$$, \[...\], \(...\) and $x$. For $x$ there must be no space right after
    # the first $ or before the last one, so "$5 per run and $10" is kept.
    for pattern in [r"\$\$.*?\$\$", r"\\\[.*?\\\]", r"\\\(.*?\\\)",
                    r"(?<!\\)\$(?=\S)[^$\n]*?\S(?<!\\)\$"]:
        text = re.sub(pattern, " ", text, flags=re.DOTALL)
    return text


def remove_markdown(text):
    text = re.sub(r"(?m)^\s*```[^\n]*$", "", text)                         # ``` code fences
    text = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m[1] or m[2] or "", text)  # bold
    text = re.sub(r"(?<!\w)[*_]([^\n*_]+)[*_](?!\w)", r"\1", text)          # italic
    return text.replace("`", "")


def clean_line(line):
    """Clean one line. Returns "" when the whole line should go."""
    line = re.sub(r"^\s*(#{1,6}|>)\s*", "", line).strip()    # "### Title", "> quote"

    if re.fullmatch(r"([-*_]\s*){3,}", line):                 # "---" divider
        return ""
    if line.startswith("|"):                                  # markdown table row
        if re.fullmatch(r"[\s|:-]+", line):                   # "|---|---|"
            return ""
        line = " ".join(cell.strip() for cell in line.split("|") if cell.strip())

    line = re.sub(r"^([-*+•]|\d+[.)])\s+", "", line)          # "- item", "1. item"

    if line.strip(" :#\t").casefold() in HEADINGS:            # "Strengths:"
        return ""
    if re.match(r"(overall\s+)?(rating|confidence|recommendation)\s*:\s*\d", line, re.I):
        return ""                                             # "Rating: 8 ..."

    title, colon, rest = line.partition(":")                  # "Summary: The paper ..."
    if colon and title.strip().casefold() in HEADINGS:
        line = rest.strip()
    return line


def load_dataset(path):
    # keep_default_na=False so a paper id like "NA" is not read as missing
    return pd.read_csv(path, dtype={"paper_id": str}, keep_default_na=False)


def check_dataset(df):
    """Stop with an error if the dataset breaks one of the basic rules."""
    if df.groupby("paper_id").split.nunique().max() != 1:
        raise ValueError("Paper leakage: a paper is in more than one split")
    per_paper = df.groupby("paper_id").label.agg(["size", "sum"])
    if not ((per_paper["size"] == 2) & (per_paper["sum"] == 1)).all():
        raise ValueError("Each paper needs exactly one human and one AI review")
    if df.text.duplicated().any():
        raise ValueError("Duplicate review texts")
    if not df.text.str.split().str.len().eq(WINDOW_WORDS).all():
        raise ValueError(f"Every text must have exactly {WINDOW_WORDS} words")


# test.csv and robust_train.csv are made from reviews.csv. Each of their rows stores a
# fingerprint of the reviews.csv it was made from (column "built_from"). If reviews.csv
# changes (other years, split or cleaning), the old files no longer match and the
# checks below stop with an error instead of silently using stale reviews.

def dataset_fingerprint(df):
    text = df[["paper_id", "year", "label", "split", "text"]].to_csv(index=False)
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def check_built_from(part, df, name):
    if set(part.built_from) != {dataset_fingerprint(df)}:
        raise ValueError(f"{name} was made from an older reviews.csv; rebuild it (see README)")


def check_test_set(test, df, versions=()):
    """Every version in test.csv has exactly one row for every current test paper."""
    check_built_from(test, df, "test.csv")
    papers = set(df.paper_id[df.split == "test"])
    for version, part in test.groupby("version"):
        if part.paper_id.duplicated().any() or set(part.paper_id) != papers:
            raise ValueError(f"test.csv: '{version}' does not have exactly one row per test paper")
    missing = set(versions) - set(test.version)
    if missing:
        raise ValueError(f"test.csv is missing these versions: {sorted(missing)}")
    if (test.text.str.strip() == "").any():
        raise ValueError("test.csv has empty texts")


def check_robust_train(robust, df):
    """robust_train.csv has exactly one disguised AI review for every current training paper."""
    check_built_from(robust, df, "robust_train.csv")
    papers = set(df.paper_id[df.split == "train"])
    if not set(robust.paper_id) <= papers:
        raise ValueError("robust_train.csv has papers that are not in the current train split")
    if robust.paper_id.duplicated().any() or set(robust.paper_id) != papers:
        raise ValueError("robust_train.csv needs exactly one row per training paper")
    if not (robust.label == 1).all():
        raise ValueError("robust_train.csv rows must all be AI (label 1)")
    if (robust.text.str.strip() == "").any():
        raise ValueError("robust_train.csv has empty texts")
