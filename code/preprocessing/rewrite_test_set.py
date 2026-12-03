#The rewriting model is CoEdIT FOR TEXT EDITING (grammarly/coedit-large), a seq2seq model trained to rewrite text given an instruction. It is used to create two new versions of the test set:
# (grammarly/coedit-large), a text-editing model, used one sentence at a time:
#   paraphrased        the AI review, paraphrased        (label 1)  can the detector still catch it?
#   human_paraphrased  the human review, paraphrased     (label 0)  control: does it flag the paraphraser itself?
# For human_paraphrased the "right" label is debatable, so we report how many get flagged.
#
# python code/preprocessing/rewrite_test_set.py 
# Output: adds these versions to Data/processed/test.csv (run make_test_set.py first)

import os
import sys
import time

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.make_test_set import split_sentences
from utils.data_utils import check_test_set, clean_text, load_dataset

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(root, "Data", "processed", "reviews.csv")
TEST_PATH = os.path.join(root, "Data", "processed", "test.csv")
MODEL_NAME = "grammarly/coedit-large"
BATCH_SIZE = 64      # bigger batches of long sentences filled the 16 GB GPU and slowed to a crawl
PARAPHRASE = "Paraphrase the sentence: "
REWRITES = {"paraphrased": "ai", "human_paraphrased": "human"}

_model = None


def load_model():
    global _model
    if _model is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).cuda().eval()
        _model = (tokenizer, model)
    return _model


def rewrite_sentences(sentences, instruction):
    """Rewrite a list of sentences. Greedy decoding, so the output is always the same."""
    tokenizer, model = load_model()
    # sort by length so each batch has similar lengths (much less padding, faster)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    output = [""] * len(sentences)
    start = time.time()
    for b in range(0, len(order), BATCH_SIZE):
        idx = order[b:b + BATCH_SIZE]
        batch = tokenizer([instruction + sentences[i] for i in idx], return_tensors="pt",
                          padding=True, truncation=True, max_length=256).to("cuda")

        limit = min(256, int(batch["input_ids"].shape[1] * 1.5) + 10)
        with torch.no_grad():
            out = model.generate(**batch, max_new_tokens=limit, num_beams=1, do_sample=False)
        for i, text in zip(idx, tokenizer.batch_decode(out, skip_special_tokens=True)):
            output[i] = text
        if (b // BATCH_SIZE) % 50 == 0:
            done = b + len(idx)
            print(f"  {done:,}/{len(order):,} sentences, {done / (time.time() - start):.0f}/s", flush=True)
    return output


def rewrite_reviews(texts, instruction):
    """Rewrite whole reviews sentence by sentence, then clean them like all other text."""
    sentence_lists = [split_sentences(t) for t in texts]
    rewritten = iter(rewrite_sentences([s for sents in sentence_lists for s in sents], instruction))
    # clean each sentence on its own: a sentence like "Overall rating: 7/10." is removed
    # as a rating line, and must not take the rest of the review with it
    reviews = []
    for sents in sentence_lists:
        cleaned = [clean_text(next(rewritten)) for _ in sents]
        reviews.append(" ".join(s for s in cleaned if s))
    return reviews


if __name__ == "__main__":
    df = load_dataset(DATA_PATH)
    test = load_dataset(TEST_PATH)
    # stops if test.csv was made from an older reviews.csv (then run make_test_set.py again),
    # so a version is only skipped when it really belongs to the current test papers
    check_test_set(test, df, versions=["human", "ai"])
    for version, source in REWRITES.items():
        if version in set(test.version):
            print(f"{version}: already in test.csv, skipped", flush=True)
            continue
        print(f"{version}: rewriting the '{source}' reviews ...", flush=True)
        base = test[test.version == source]
        new = base.assign(version=version, text=rewrite_reviews(base.text, PARAPHRASE))
        test = pd.concat([test[test.version != version], new], ignore_index=True)
        check_test_set(test, df)
        test.to_csv(TEST_PATH, index=False)       # save after each version
        print(f"  saved {len(new):,} '{version}' reviews", flush=True)
