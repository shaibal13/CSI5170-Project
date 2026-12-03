# CSI5170-Project
This project is developed under the CSI5170 course

# How to run the code

## 1. Get the code and data

Everything (code and data) is in this GitHub repository. The raw database (`Data/raw/gen_review.db`, about 1.6 GB) is stored with Git LFS, so install Git LFS (https://git-lfs.com) and pull it after cloning:

```
git lfs install
git clone https://github.com/shaibal13/CSI5170-Project.git
cd CSI5170-Project
git lfs pull
```

If `Data/raw/gen_review.db` is only a few hundred bytes, the LFS file was not downloaded; run `git lfs pull` again.

Run every command from this folder. Every script finds its paths from its own location, and the folders `Data/processed/`, `results/` and `data_stats/` are created by the scripts if they do not exist.

## 2. Install

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10. For the GPU steps, install the CUDA build of PyTorch from https://pytorch.org.
We used one NVIDIA RTX 5070 Ti (16 GB).

## 3. Run step by step

| Step | Command | Output | GPU |
|---|---|---|---|
| 1. Data exploration | `python code/data_exploration/explore_dataset.py` | `data_stats/` (report, tables, figures) | no |
| 2. Preprocessing | `python code/preprocessing/clean_data.py` | `Data/processed/reviews.csv` | no |
| 3. Test set (human, ai, mixed) | `python code/preprocessing/make_test_set.py` | `Data/processed/test.csv` | no |
| 4. Paraphrased test versions | `python code/preprocessing/rewrite_test_set.py` | adds `paraphrased`, `human_paraphrased` to `test.csv` | yes |
| 5. Robust training data | `python code/preprocessing/make_robust_train.py` | `Data/processed/robust_train.csv` | yes |
| 6. TF-IDF | `python code/training/train_tfidf.py` and `... --robust` | `results/tfidf/`, `results/tfidf_robust/` | no |
| 7. RoBERTa | `python code/training/train_roberta.py` and `... --robust` | `results/roberta/`, `results/roberta_robust/` | yes |
| 8. Test a model | `python code/testing/test_model.py --model tfidf` | `results/<model>/test_results.csv`, `human_by_year.csv` | RoBERTa only |
| 9. Score one review | `python code/testing/predict_review.py review.txt --model roberta` | AI score printed | RoBERTa only |

`--model` can be `tfidf`, `tfidf_robust`, `roberta` or `roberta_robust`.

Order matters:
- Run step 3 before step 4. Step 3 rebuilds `test.csv` from scratch, so re-running it removes the paraphrased versions until step 4 runs again.
- Steps 4 and 5 need `reviews.csv` from step 2. If you rerun step 2, rerun steps 3 to 8, because the scripts check that the test set and robust data were built from the current `reviews.csv`.
- The `--robust` models need `robust_train.csv` from step 5.
- `test_model.py` needs all seven test versions (steps 3 and 4) and the trained model.

## 4. Notes

- The random seed is 42 everywhere, so the same data gives the same splits and test set.
- Only load model files you trained yourself: `model.joblib` files can run code when loaded.

