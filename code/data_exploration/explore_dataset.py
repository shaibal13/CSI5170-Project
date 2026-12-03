# explore_dataset.py
# Overall statistics of the Gen-Review dataset (all years, all models).
#
# Run:  python code/data_exploration/explore_dataset.py   (from the project folder)
# Output: data_stats/report.txt, data_stats/tables/*.csv, data_stats/figures/*.png

import os
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# paths are based on where this file is, so it works from any folder
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
db_path = os.path.join(root, "Data", "raw", "gen_review.db")
out_dir = os.path.join(root, "data_stats")
table_dir = os.path.join(out_dir, "tables")
fig_dir = os.path.join(out_dir, "figures")
os.makedirs(table_dir, exist_ok=True)
os.makedirs(fig_dir, exist_ok=True)

# ChatGPT came out Nov 30, 2022 -> human reviews up to 2022 are surely human
CHATGPT_YEAR = 2023

# review form changed over years, the text is spread in these columns
text_cols = ["summary", "strength", "weaknesses", "questions", "main_review",
             "summary_of_the_review", "clarity_quality_novelty_and_reproducibility"]

# simple patterns to see formatting differences between human and AI text
patterns = {
    "heading (#)": r"(?m)^\s*#{1,6}\s",
    "bold (**)": r"\*\*[^*\n]+\*\*",
    "bullet list": r"(?m)^\s*[-*•]\s+",
    "numbered list": r"(?m)^\s*\d+[.)]\s+",
    "latex math": r"\$[^$\n]+\$",
    "url / link": r"https?://",
}

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)

report = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    report.append(line)


def heading(name):
    log("\n" + "=" * 75)
    log(name)
    log("=" * 75)


def word_count(s):
    return s.fillna("").str.split().str.len()


def marker_flags(texts):
    # returns a dataframe of True/False, one column per pattern
    flags = {}
    for name, p in patterns.items():
        flags[name] = texts.str.contains(p, regex=True)
    return pd.DataFrame(flags)


def length_table(df, group):
    t = df.groupby(group)["words"].describe(percentiles=[.05, .5, .95])
    t = t[["count", "mean", "std", "min", "5%", "50%", "95%", "max"]]
    t.columns = ["count", "mean", "std", "min", "p5", "median", "p95", "max"]
    return t.round(1)


con = sqlite3.connect(db_path)

# 
heading(" TABLES")
for t in ["SUBMISSION", "REVIEW", "GENAI_REVIEW"]:
    n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    cols = [c[1] for c in con.execute(f"PRAGMA table_info({t})")]
    log(f"{t:<13} {n:>8,} rows | {len(cols)} columns: {', '.join(cols)}")

# 
heading(" PAPERS (SUBMISSION)")
papers = pd.read_sql("SELECT id, when_submitted AS year, decision, primary_area FROM SUBMISSION", con)

papers["outcome"] = "Other"
papers.loc[papers.decision.str.contains("accept", case=False, na=False), "outcome"] = "Accept"
papers.loc[papers.decision.str.contains("reject", case=False, na=False), "outcome"] = "Reject"
papers.loc[papers.decision.str.contains("withdrawn", case=False, na=False), "outcome"] = "Withdrawn"

paper_year = pd.crosstab(papers.year, papers.outcome, margins=True, margins_name="Total")
paper_year["accept_rate_%"] = (100 * paper_year["Accept"] / paper_year["Total"]).round(1)
log("Papers per year and outcome:")
log(paper_year.to_string())

log("\nRaw decision labels (they are written differently over years):")
log(papers.decision.value_counts(dropna=False).to_string())

area = papers.primary_area.replace("", np.nan)
log(f"\nprimary_area filled for {area.notna().sum():,} papers "
    f"(years: {sorted(int(y) for y in papers[area.notna()].year.unique())})")
log("Top 10 primary areas:")
log(area.value_counts().head(10).to_string())

# 
heading(" HUMAN REVIEWS (REVIEW)")

# which text columns are filled in which year
fill_sql = ", ".join(f"ROUND(AVG(TRIM(r.{c}) <> ''), 2) AS {c}" for c in text_cols)
fill = pd.read_sql(f"""SELECT s.when_submitted AS year, {fill_sql}
                       FROM REVIEW r JOIN SUBMISSION s ON s.id = r.paper_id
                       GROUP BY year""", con).set_index("year")
log("Fraction of reviews where each text column is filled (form changed over years):")
log(fill.T.to_string())

# the review table is big, so read in chunks and only keep the numbers
human_parts = []
query = f"""SELECT r.paper_id, s.when_submitted AS year, r.rating, r.confidence,
                   r.binocular_score, {', '.join('r.' + c for c in text_cols)}
            FROM REVIEW r JOIN SUBMISSION s ON s.id = r.paper_id"""
for chunk in pd.read_sql(query, con, chunksize=20000):
    text = chunk[text_cols].fillna("").apply(
        lambda row: "\n\n".join(x.strip() for x in row if x.strip()), axis=1)
    small = chunk[["paper_id", "year", "rating", "confidence", "binocular_score"]].copy()
    small["words"] = word_count(text)
    small["chars"] = text.str.len()
    small["is_empty"] = text.str.strip() == ""
    small["text_hash"] = text.map(hash)
    small = pd.concat([small, marker_flags(text)], axis=1)
    human_parts.append(small)
human = pd.concat(human_parts, ignore_index=True)
human["period"] = np.where(human.year < CHATGPT_YEAR, "2018-2022 (pre-ChatGPT)", "2023-2025 (post-ChatGPT)")

per_year = human.groupby("year").agg(reviews=("paper_id", "size"),
                                     papers=("paper_id", "nunique"),
                                     empty_text=("is_empty", "sum"))
per_year["reviews_per_paper"] = (per_year.reviews / per_year.papers).round(2)
log("\nHuman reviews per year:")
log(per_year.to_string())
log(f"\nTotal human reviews: {len(human):,} on {human.paper_id.nunique():,} papers")
log(f"Empty text: {human.is_empty.sum():,}   "
    f"duplicate text (not empty): {human[~human.is_empty].text_hash.duplicated().sum():,}")

ok = human[~human.is_empty]
log("\nHuman review length in words, per year (empty reviews removed):")
log(length_table(ok, "year").to_string())
log("\nHuman review length per period:")
log(length_table(ok, "period").to_string())

log("\nBinoculars score of human reviews per year (lower = looks more AI-like):")
log(human.groupby("year").binocular_score.describe().round(3).to_string())

# rating looks like "6: Marginally above ..." -> take the number
human["rating_num"] = pd.to_numeric(human.rating.str.extract(r"^\s*(\d+)")[0], errors="coerce")
log("\nHuman rating (number part) per year:")
log(human.groupby("year").rating_num.describe().round(2).to_string())

# 
heading(" AI REVIEWS (GENAI_REVIEW)")

ai_parts = []
query = """SELECT g.paper_id, g.model, g.type, g.rating, g.suspect_score, g.generated,
                  s.when_submitted AS year
           FROM GENAI_REVIEW g JOIN SUBMISSION s ON s.id = g.paper_id"""
for chunk in pd.read_sql(query, con, chunksize=20000):
    text = chunk.generated.fillna("")
    small = chunk.drop(columns="generated").copy()
    small["words"] = word_count(text)
    small["chars"] = text.str.len()
    small["is_empty"] = text.str.strip() == ""
    small["text_hash"] = text.map(hash)
    small = pd.concat([small, marker_flags(text)], axis=1)
    ai_parts.append(small)
ai = pd.concat(ai_parts, ignore_index=True)
ai["suspect_score"] = pd.to_numeric(ai.suspect_score, errors="coerce")

log("AI reviews per model and prompt type:")
log(ai.groupby(["model", "type"]).size().to_string())
log(f"\nTotal AI reviews: {len(ai):,} on {ai.paper_id.nunique():,} papers")
log(f"Empty text: {ai.is_empty.sum():,}   duplicate text: {ai.text_hash.duplicated().sum():,}")

log("\nAI reviews per year:")
log(pd.crosstab(ai.year, [ai.model, ai.type], margins=True, margins_name="Total").to_string())

log("\nAI review length in words, per model and type:")
log(length_table(ai, ["model", "type"]).to_string())

log("\nAI rating labels per model and type:")
log(pd.crosstab(ai.rating, [ai.model, ai.type]).to_string())

log("\nsuspect_score: how many rows have it")
log(ai.groupby(["model", "type"]).suspect_score.agg(["count", "mean", "min", "max"]).round(3).to_string())

# 
heading(" HUMAN vs AI COVERAGE PER PAPER")

h_papers = set(human[~human.is_empty].paper_id)
rows = []
for year, g in papers.groupby("year"):
    ids = set(g.id)
    row = {"year": year, "papers": len(ids), "with_human": len(ids & h_papers)}
    for m in sorted(ai.model.unique()):
        m_ids = set(ai[ai.model == m].paper_id)
        row[f"with_{m}"] = len(ids & m_ids)
        row[f"human_and_{m}"] = len(ids & m_ids & h_papers)
    rows.append(row)
cover = pd.DataFrame(rows).set_index("year")
cover.loc["Total"] = cover.sum()
log("Number of papers that have human and/or AI reviews:")
log(cover.T.to_string())

# 
heading(" OVERALL SUMMARY")

summary = pd.DataFrame([
    ["Human", "2018-2022", (ok.year < CHATGPT_YEAR).sum(), ok[ok.year < CHATGPT_YEAR].words.median()],
    ["Human", "2023-2025", (ok.year >= CHATGPT_YEAR).sum(), ok[ok.year >= CHATGPT_YEAR].words.median()],
] + [
    ["AI " + m, "2018-2025", len(g), g.words.median()] for m, g in ai.groupby("model")
], columns=["source", "years", "reviews", "median_words"])
log(summary.to_string(index=False))
log(f"\nAll reviews: {len(ok) + len(ai):,}  (human {len(ok):,}, AI {len(ai):,}) "
    f"on {papers.shape[0]:,} papers")
log("Note: human reviews after 2022 may contain some LLM text, so their label is less certain.")

# 
heading(" FORMATTING MARKERS (% of reviews that contain them)")

marker_names = list(patterns)
groups = {
    "Human 2018-2022": ok[ok.year < CHATGPT_YEAR],
    "Human 2023-2025": ok[ok.year >= CHATGPT_YEAR],
}
for m, g in ai.groupby("model"):
    groups["AI " + m] = g
marker_table = pd.DataFrame({k: (100 * v[marker_names].mean()).round(1) for k, v in groups.items()})
log(marker_table.to_string())
log("\nAI text uses markdown much more -> must be cleaned, otherwise the model learns formatting.")

# save the main tables as csv 
paper_year.to_csv(f"{table_dir}/papers_per_year.csv")
per_year.to_csv(f"{table_dir}/human_reviews_per_year.csv")
length_table(ok, "year").to_csv(f"{table_dir}/human_length_per_year.csv")
length_table(ai, ["model", "type"]).to_csv(f"{table_dir}/ai_length_per_model.csv")
cover.to_csv(f"{table_dir}/coverage_per_year.csv")
marker_table.to_csv(f"{table_dir}/formatting_markers.csv")
summary.to_csv(f"{table_dir}/overall_summary.csv", index=False)

# 
# visulizsation
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
LIGHT_BLUE = "#86b6ef"   # human 2023-2025 (lighter shade of the human blue)
GRAY = "#a8a7a0"
GRID, INK = "#e4e3df", "#52514e"
model_color = {"openai-gpt4": ORANGE, "claude-sonnet-4.6": AQUA, "gemini-2.5-flash": YELLOW}


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


#  reviews per year, human vs every AI model
years = sorted(papers.year.unique())
sources = [
    ("Human", ok, BLUE),
    ("AI openai-gpt4 (3 types)", ai[ai.model == "openai-gpt4"], ORANGE),
    ("AI claude-sonnet-4.6", ai[ai.model == "claude-sonnet-4.6"], AQUA),
    ("AI gemini-2.5-flash", ai[ai.model == "gemini-2.5-flash"], YELLOW),
]
x = np.arange(len(years))
w = 0.2
fig, ax = plt.subplots(figsize=(11, 5))
for i, (name, df, color) in enumerate(sources):
    counts = df.groupby("year").size().reindex(years, fill_value=0)
    pos = x + (i - 1.5) * (w + 0.01)
    ax.bar(pos, counts, w, color=color, label=name)
    # claude and gemini are tiny (100 per year), so write the number on top
    if counts.max() < 1000:
        for p, c in zip(pos, counts):
            ax.text(p, c + 300, str(c), ha="center", va="bottom", fontsize=7, color=INK, rotation=90)
top = ok.groupby("year").size().max()
ax.axvline(x[years.index(CHATGPT_YEAR)] - 0.5, color=INK, linestyle="--", linewidth=1)
ax.text(x[years.index(CHATGPT_YEAR)] - 0.45, top * 0.95, "ChatGPT released", color=INK, fontsize=9)
ax.set_xticks(x, years)
ax.set_ylabel("reviews")
ax.set_title("Reviews per year by source")
ax.legend(frameon=False, loc="upper left")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/reviews_per_year.png", dpi=130)

##length per source (box plot)
box_data = {
    "Human\n2018-22": ok[ok.year < CHATGPT_YEAR].words,
    "Human\n2023-25": ok[ok.year >= CHATGPT_YEAR].words,
}
for t in ["neutral", "positive", "negative"]:
    box_data[f"GPT\n{t}"] = ai[(ai.model == "openai-gpt4") & (ai.type == t)].words
box_data["Claude\nneutral"] = ai[ai.model == "claude-sonnet-4.6"].words
box_data["Gemini\nneutral"] = ai[ai.model == "gemini-2.5-flash"].words
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.boxplot(list(box_data.values()), showfliers=False, widths=0.5, patch_artist=True,
           boxprops=dict(facecolor="#cde2fb", color=BLUE),
           medianprops=dict(color=BLUE, linewidth=2),
           whiskerprops=dict(color=INK), capprops=dict(color=INK))
ax.set_xticks(range(1, len(box_data) + 1), list(box_data))
ax.set_ylabel("words per review")
ax.set_title("Review length by source (outliers hidden)")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/length_by_source.png", dpi=130)

#formatting markers, same 5 groups as formatting_markers.csv
group_colors = [BLUE, LIGHT_BLUE, AQUA, YELLOW, ORANGE]
fig, ax = plt.subplots(figsize=(10, 6.5))
y = np.arange(len(marker_names))
h = 0.16
for j, (col, color) in enumerate(zip(marker_table.columns, group_colors)):
    pos = y + (j - 2) * (h + 0.005)
    vals = marker_table[col]
    ax.barh(pos, vals, h, color=color, label=col)
    for p, v in zip(pos, vals):
        ax.text(v + 0.8, p, f"{v:.0f}%", va="center", fontsize=7, color=INK)
ax.set_yticks(y, marker_names)
ax.invert_yaxis()
ax.set_xlim(0, 110)
ax.set_xlabel("% of reviews")
ax.set_title("Formatting markers by source")
ax.legend(frameon=False, loc="lower right", fontsize=8)
clean_axes(ax)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.8)
fig.tight_layout()
fig.savefig(f"{fig_dir}/formatting_markers.png", dpi=130)

# papers per year, stacked by outcome (papers_per_year.csv)
py = paper_year.drop(index="Total")
fig, ax = plt.subplots(figsize=(10, 4.8))
bottom = np.zeros(len(py))
for col, color in [("Accept", BLUE), ("Reject", ORANGE), ("Withdrawn", YELLOW), ("Other", GRAY)]:
    ax.bar(py.index.astype(str), py[col], 0.6, bottom=bottom, color=color, label=col,
           edgecolor="white", linewidth=1.5)
    bottom += py[col].values
for i, (tot, rate) in enumerate(zip(py.Total, py["accept_rate_%"])):
    ax.text(i, tot + 150, f"{tot:,}\n({rate:.0f}% accepted)", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_ylim(0, py.Total.max() * 1.15)
ax.set_ylabel("papers")
ax.set_title("Papers per year by decision")
ax.legend(frameon=False, loc="upper left")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/papers_per_year.png", dpi=130)

# human reviews per year, with empty ones (human_reviews_per_year.csv)
fig, ax = plt.subplots(figsize=(10, 4.8))
yrs = per_year.index.astype(str)
with_text = per_year.reviews - per_year.empty_text
ax.bar(yrs, with_text, 0.6, color=BLUE, label="with text")
ax.bar(yrs, per_year.empty_text, 0.6, bottom=with_text, color=GRAY, label="empty (no text)",
       edgecolor="white", linewidth=1.5)
for i, (n, rpp) in enumerate(zip(per_year.reviews, per_year.reviews_per_paper)):
    ax.text(i, n + 400, f"{n:,}\n{rpp} per paper", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_ylim(0, per_year.reviews.max() * 1.15)
ax.set_ylabel("human reviews")
ax.set_title("Human reviews per year")
ax.legend(frameon=False, loc="upper left")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/human_reviews_per_year.png", dpi=130)

# human review length per year (human_length_per_year.csv)
hl = length_table(ok, "year")
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.fill_between(hl.index, hl.p5, hl.p95, color=BLUE, alpha=0.15, linewidth=0, label="5th-95th percentile")
ax.plot(hl.index, hl["median"], color=BLUE, linewidth=2, marker="o", markersize=7, label="median")
for yr, m in zip(hl.index, hl["median"]):
    ax.text(yr, m + 25, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.axvline(CHATGPT_YEAR - 0.5, color=INK, linestyle="--", linewidth=1)
ax.text(CHATGPT_YEAR - 0.45, hl.p95.max() * 0.97, "ChatGPT released", color=INK, fontsize=9)
ax.set_xticks(hl.index)
ax.set_ylim(0, hl.p95.max() * 1.05)
ax.set_ylabel("words per review")
ax.set_title("Human review length per year (empty reviews removed)")
ax.legend(frameon=False, loc="upper left")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/human_length_per_year.png", dpi=130)

# AI review length per model and type (ai_length_per_model.csv)
al = length_table(ai, ["model", "type"])
fig, ax = plt.subplots(figsize=(10, 4.5))
for i, ((model, typ), row) in enumerate(al.iterrows()):
    c = model_color[model]
    ax.plot([row.p5, row.p95], [i, i], color=c, linewidth=2)
    ax.plot(row["median"], i, "o", color=c, markersize=9, markeredgecolor="white", markeredgewidth=2)
    ax.text(row.p95 + 15, i, f"median {row['median']:.0f}  (n={row['count']:,.0f})",
            va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(al)), [f"{m} / {t}" for m, t in al.index])
ax.invert_yaxis()
ax.set_xlim(0, al.p95.max() * 1.35)
ax.set_xlabel("words per review (dot = median, line = 5th-95th percentile)")
ax.set_title("AI review length per model and prompt type")
clean_axes(ax)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.8)
fig.tight_layout()
fig.savefig(f"{fig_dir}/ai_length_per_model.png", dpi=130)

# coverage per year (coverage_per_year.csv)
cv = cover.drop(index="Total")
fig, ax = plt.subplots(figsize=(10, 4.8))
x = np.arange(len(cv))
w = 0.27
bars = [("papers", "all papers", GRAY),
        ("with_human", "with human reviews", BLUE),
        ("human_and_openai-gpt4", "with human + GPT reviews", ORANGE)]
for i, (col, label, color) in enumerate(bars):
    ax.bar(x + (i - 1) * (w + 0.01), cv[col], w, color=color, label=label)
ax.set_xticks(x, cv.index.astype(str))
ax.set_ylabel("papers")
ax.set_title("Papers with human and AI reviews per year\n"
             "(Claude and Gemini: 100 papers per year each, all with human reviews)")
ax.legend(frameon=False, loc="upper left")
clean_axes(ax)
fig.tight_layout()
fig.savefig(f"{fig_dir}/coverage_per_year.png", dpi=130)

# overall summary: number of reviews and median words per source (two panels)
names = [s.replace("AI ", "AI\n") + "\n" + y for s, y in zip(summary.source, summary.years)]
colors = [BLUE, LIGHT_BLUE, AQUA, YELLOW, ORANGE]   # same colour per source as the other plots
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
panels = [("reviews", "Number of reviews", "{:,.0f}"),
          ("median_words", "Median words per review", "{:,.0f}")]
for ax, (col, title, fmt) in zip(axes, panels):
    vals = summary[col]
    ax.bar(range(len(vals)), vals, 0.6, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + vals.max() * 0.01, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(vals)), names, fontsize=8)
    ax.set_title(title)
    ax.set_ylim(0, vals.max() * 1.12)
    clean_axes(ax)
fig.suptitle("Overall summary by source")
fig.tight_layout()
fig.savefig(f"{fig_dir}/overall_summary.png", dpi=130)

con.close()

with open(f"{out_dir}/report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print(f"\nSaved report, csv tables and plots in {out_dir}/")
