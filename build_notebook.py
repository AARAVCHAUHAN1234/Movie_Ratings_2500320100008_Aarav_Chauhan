"""Scratch builder: assembles the analysis notebook, executes it, and fills the insights with verified numbers."""
import json
import pprint
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

# Folder that contains data/clean: first command-line argument, else the folder holding this script
DATA_ROOT = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent).resolve()
OUT_PATH = DATA_ROOT / "movie_box_office_analysis.ipynb"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n"))


# ----------------------------------------------------------------------------------------------
# Insights / recommendations text (numbers come from the verified fact sheet F)
# ----------------------------------------------------------------------------------------------
def insights_md(F):
    d2 = lambda x: f"{x:.2f}"
    yn = lambda ok: "Yes" if ok else "No"
    met_data = F["ready_pct"] >= 95
    met_link = max(float(F["pearson_p"]), float(F["spearman_p"])) < 0.05
    met_model = max(F["linear_r2"], F["rf_r2"]) >= 0.60
    missed = [name for name, ok in [("data completeness", met_data), ("correlation significance", met_link),
                                    ("model R-squared", met_model)] if not ok]
    target_note = ("Targets missed: " + ", ".join(missed) + " (see sections 3, 6 and 11)."
                   if missed else "All numeric targets were met.")
    model_note = ("" if met_model else
                  f"- The model misses the R-squared target. Revenue is heavily skewed (skewness {F['revenue_skew']}) "
                  "and the data hold no marketing spend, franchise or star-power information, which are likely reasons.")
    return f"""
## 13. Insights

**Scorecard against the project objectives**

| # | Objective | Target | Result on this data | Met? |
|---|---|---|---|---|
| 1 | Clean, complete data | at least 95% of movies with every key field | **{F['ready_pct']}%** ({F['n_ready']:,} of {F['n_cleaned']:,}) | {yn(met_data)} |
| 2 | Rating vs revenue relationship | Pearson and Spearman, p < 0.05 | r = **{d2(F['pearson_rating_roi'])}**, rho = **{d2(F['spearman_rating_roi'])}**, p = {F['pearson_p']} | {yn(met_link)} |
| 3 | Rank the drivers of revenue | ranked list | {F['driver_ranking']} (section 11) | Yes |
| 4 | Baseline revenue model | R-squared of at least 0.60 on a held-out test set | Linear Regression **{d2(F['linear_r2'])}**, Random Forest **{d2(F['rf_r2'])}** | {yn(met_model)} |

**What the data say about the five business questions**

1. **Do higher-rated movies earn more? Yes, moderately.** Rating correlates with ROI at r = {d2(F['pearson_rating_roi'])}. Each extra rating point goes with about **{F['pct_per_rating_point']}% more revenue** at the same budget. Movies rated below 5 average an ROI of **{d2(F['band_lt5_roi'])}** and lose money **{F['band_lt5_loss']}%** of the time. Movies rated 8 or above average **{d2(F['band_ge8_roi'])}** and lose money only **{F['band_ge8_loss']}%** of the time. The premium holds in every studio type: major studios earn an ROI of {d2(F['major_high_roi'])} with a rating of 7 or more versus {d2(F['major_low_roi'])} below 7, and indie studios {d2(F['indie_high_roi'])} versus {d2(F['indie_low_roi'])}.
2. **Genre.** **{F['best_genre']}** has the best ROI ({d2(F['best_genre_roi'])}) and one of the lowest loss rates ({F['best_genre_loss']}%). **{F['worst_genre']}** has the lowest ROI ({d2(F['worst_genre_roi'])}). **{F['riskiest_genre']}** is the riskiest genre, with **{F['riskiest_genre_loss']}%** of its movies losing money against an average genre rate of {F['avg_genre_loss']}%.
3. **Release timing matters.** Summer (May to July) averages an ROI of **{d2(F['summer_roi'])}** and the holiday period (November and December) **{d2(F['holiday_roi'])}**, against **{d2(F['other_roi'])}** for the other months. That is about {F['summer_vs_other_pct']}% higher for summer. Loss rates follow: {F['summer_loss']}% in summer and {F['holiday_loss']}% in the holidays, versus {F['other_loss']}% otherwise. The best single month is **{F['best_month']}** ({d2(F['best_month_roi'])}) and the weakest is **{F['worst_month']}** ({d2(F['worst_month_roi'])}).
4. **Budget level.** ROI is highest in the **{F['peak_band']}** band ({d2(F['peak_band_roi'])}). The next two bands up are lower ({d2(F['band_100_200_roi'])} for 100M-200M and {d2(F['band_200_roi'])} for 200M and above). The 200M-and-above band has the highest loss rate ({F['band_200_loss']}%), but it holds only {F['band_200_n']} movies. Treat the exact cut-off as indicative, because the pattern between the lower bands is uneven.
5. **Who delivers consistently?** A director's *ratings* are a stable trait (first-half versus second-half career correlation r = **{d2(F['rating_persistence_r'])}** across {F['n_directors']} directors with 8 or more films), but their *ROI* is much less so (r = **{d2(F['roi_persistence_r'])}**). Past ROI is therefore a weak guide to the next film. At studio level, major studios have the best ROI ({d2(F['major_roi'])}) and the lowest loss rate ({F['major_loss']}%), while mid-size studios have the highest loss rate ({F['mid_loss']}%).

**What drives revenue.** Budget dominates: it accounts for **{F['budget_importance_pct']}%** of the total permutation importance in the Random Forest, against {F['rating_importance_pct']}% for audience rating. Budget explains most of revenue's size; rating, season and genre explain the *return on* that budget.

**Read these numbers with care**

- The data are **synthetic** (generated with seed 42). The patterns above (rating premium, summer boost, genre differences) were built into the generator, so they show the method works, not what is true of the real film industry. Rerun the notebook on real IMDb or TMDB data before drawing real conclusions.
- Correlation is not causation, and multi-genre movies are counted once in each of their genres.
- Only {F['ready_pct']}% of movies have every key field, so all results describe that subset. {target_note}
{model_note}
"""


def recommendations_md(F):
    d2 = lambda x: f"{x:.2f}"
    return f"""
## 14. Recommendations

1. **Back quality, not just budget.** A rating point is worth about {F['pct_per_rating_point']}% more revenue at the same budget, and films rated 8 or above lose money only {F['band_ge8_loss']}% of the time versus {F['band_lt5_loss']}% below 5. Put development money into script and director quality, and track audience-rating forecasts at greenlight.
2. **Hire directors for their rating record.** Directors' ratings carry over from early to late career (r = {d2(F['rating_persistence_r'])}); their ROI mostly does not (r = {d2(F['roi_persistence_r'])}). Use rating history as the main hiring signal and treat a director's past ROI as weak evidence.
3. **Schedule releases for May to July and November to December.** ROI is {d2(F['summer_roi'])} and {d2(F['holiday_roi'])} in those windows versus {d2(F['other_roi'])} otherwise. Avoid placing expensive films in {F['worst_month']} ({d2(F['worst_month_roi'])}) and the other weak months.
4. **Build the slate around genre economics.** Favour {F['best_genre']} (ROI {d2(F['best_genre_roi'])}, {F['best_genre_loss']}% loss rate) as a low-cost, high-return anchor. Keep {F['riskiest_genre']} projects on tighter budgets, since {F['riskiest_genre_loss']}% of them lose money.
5. **Apply a higher bar to mega-budgets.** ROI peaks in the {F['peak_band']} band ({d2(F['peak_band_roi'])}) and the 200M-and-above band loses money in {F['band_200_loss']}% of cases. Bigger budgets buy bigger revenue (budget is {F['budget_importance_pct']}% of model importance) but not better returns, so require stronger rating and timing evidence above that level.
6. **Mid-size studios should hedge.** They show the highest loss rate ({F['mid_loss']}% versus {F['major_loss']}% for majors). Spread risk across more mid-budget films instead of a few large bets.
7. **Close the data gaps before the next iteration.** Raise completeness from {F['ready_pct']}% toward the 95% target by recovering missing budget ({F['missing_budget_pct']}% of rows) and revenue ({F['missing_revenue_pct']}%). Add marketing spend, franchise and cast-popularity features to lift the model from R-squared {d2(F['linear_r2'])} toward 0.60.
"""


# ----------------------------------------------------------------------------------------------
# Notebook cells
# ----------------------------------------------------------------------------------------------
def build_cells(F=None):
    cells = []
    add = cells.append

    add(md("""
# Movie Ratings and Box-Office Analysis

**Problem.** Film studios invest tens of millions of dollars in each release, yet it is hard to predict whether a movie will earn well at the box office or be well received. This notebook measures how ratings, budget, genre, release timing and the people involved relate to revenue and profitability, and finds the patterns that separate strong performers from weak ones.

**Objectives (from the synopsis)**
1. Prepare a clean dataset with at least 95% of records complete in the key fields.
2. Quantify the rating-to-revenue relationship (Pearson and Spearman, p < 0.05).
3. Rank the main drivers of revenue.
4. Build a baseline revenue model with R-squared of at least 0.60 on a held-out test set.

**Business questions**
- **BQ1** Do higher-rated movies earn more?
- **BQ2** Which genres give the best return on investment, and which are riskiest?
- **BQ3** How does release timing affect performance?
- **BQ4** At what budget level do returns start to diminish?
- **BQ5** Which directors, actors and studios deliver consistently?

**Data and how to run.** The notebook reads the cleaned CSVs in `data/clean/` produced by `clean_movie_data.py`. The data are *synthetic* (generated by `generate_movie_data.py`, seed 42). Run all cells from top to bottom; it needs `pandas`, `numpy`, `matplotlib`, `scipy` and `scikit-learn`. In this notebook, **ROI = (revenue - budget) / budget**, so an ROI of 1.0 means revenue was double the budget.
"""))

    # ---- 1 setup --------------------------------------------------------------------------
    add(md("""
## 1. Setup

**What:** import the libraries, locate the project folder, and set one plotting style.
**Why:** keeping all imports and settings in one cell makes the notebook easy to rerun, and the folder check lets it work whether it is saved in the project root or in a `notebooks/` sub-folder.
"""))
    add(code(r'''
import calendar
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path.cwd()
if not (ROOT / "data" / "clean").exists() and (ROOT.parent / "data" / "clean").exists():
    ROOT = ROOT.parent                       # notebook saved in a sub-folder such as notebooks/
CLEAN_DIR = ROOT / "data" / "clean"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
assert CLEAN_DIR.exists(), "data/clean not found - run clean_movie_data.py first"

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, RED, GREEN = "#2f6f9f", "#9aa5b1", "#c0392b", "#2e8b57"
RANDOM_STATE = 42                            # fixed so the train/test split and model are repeatable
print("Project root:", ROOT)
'''))

    # ---- 2 load ---------------------------------------------------------------------------
    add(md("""
## 2. Load the cleaned data

**What:** read the five cleaned tables and print their sizes.
**Why:** confirming the row counts right after loading catches a missing or stale file before any analysis is built on it.
"""))
    add(code(r'''
movies = pd.read_csv(CLEAN_DIR / "movies.csv", parse_dates=["release_date"])
studios = pd.read_csv(CLEAN_DIR / "studios.csv")
directors = pd.read_csv(CLEAN_DIR / "directors.csv")
actors = pd.read_csv(CLEAN_DIR / "actors.csv")
cast = pd.read_csv(CLEAN_DIR / "movie_cast.csv")

for name, df in [("movies", movies), ("studios", studios), ("directors", directors),
                 ("actors", actors), ("movie_cast", cast)]:
    print(f"{name:<12}{df.shape[0]:>8,} rows  {df.shape[1]:>2} columns")
movies.head()
'''))

    # ---- 3 data quality -------------------------------------------------------------------
    add(md("""
## 3. Data quality snapshot (Objective 1)

**What:** measure how complete the five key fields are, how many movies are fully usable (`analysis_ready`), and what the cleaning step fixed or removed.
**Why:** every result below depends on which rows are usable, so the reader should see the completeness number first. This also tests the 95% completeness target.
"""))
    add(code(r'''
key_cols = ["budget", "revenue", "audience_rating", "genre", "release_date"]
completeness = pd.DataFrame({"missing_rows": movies[key_cols].isna().sum(),
                             "missing_pct": (movies[key_cols].isna().mean() * 100).round(1)})
display(completeness)

n_all = len(movies)
n_ready = int(movies["analysis_ready"].sum())
print(f"\nMovies with every key field: {n_ready:,} of {n_all:,} = {n_ready / n_all:.1%}  (target: 95%)")

log = pd.read_csv(CLEAN_DIR / "data_quality_log.csv")
print(f"\nThe cleaning step logged {len(log)} rules. Largest by rows affected:")
display(log.sort_values("rows_affected", ascending=False).head(8)[["issue", "rows_affected"]])

removed_dir = CLEAN_DIR / "removed_rows"
removed = {p.stem: len(pd.read_csv(p)) for p in sorted(removed_dir.glob("*.csv"))} if removed_dir.exists() else {}
print("Rows removed during cleaning (all saved in data/clean/removed_rows/):")
display(pd.Series(removed, name="rows_removed").to_frame())
'''))

    # ---- 4 analysis set -------------------------------------------------------------------
    add(md("""
## 4. Build the analysis dataset

**What:** keep only `analysis_ready` movies, add profit, ROI, a loss flag, release month and season, budget band and studio type, and create a genre-per-row copy. A small helper summarises any segment the same way.
**Why:** one consistent set of definitions keeps every later table comparable. Missing values are never filled in, so the analysis uses only observed values. The genre-per-row copy lets multi-genre movies count in each of their genres (BQ2).
"""))
    add(code(r'''
ready = movies[movies["analysis_ready"]].copy()
ready = ready.merge(studios[["studio_id", "studio_type", "country"]].rename(columns={"country": "studio_country"}),
                    on="studio_id", how="left")
ready["studio_type"] = ready["studio_type"].fillna("Unknown")

ready["profit"] = ready["revenue"] - ready["budget"]
ready["roi"] = ready["profit"] / ready["budget"]
ready["loss_making"] = ready["profit"] < 0
ready["profitable"] = ready["profit"] > 0
ready["release_month"] = ready["release_date"].dt.month
ready["release_season"] = np.select([ready["release_month"].isin([5, 6, 7]), ready["release_month"].isin([11, 12])],
                                    ["Summer", "Holiday"], default="Other")
BUDGET_LABELS = ["under 10M", "10M-25M", "25M-50M", "50M-100M", "100M-200M", "200M and above"]
ready["budget_band"] = pd.cut(ready["budget"], bins=[0, 10e6, 25e6, 50e6, 100e6, 200e6, np.inf],
                              labels=BUDGET_LABELS, right=False)
ready["primary_genre"] = ready["genre"].str.split("|").str[0]
exploded = ready.assign(genre=ready["genre"].str.split("|")).explode("genre")     # one row per movie-genre


def segment_table(df, by):
    """Movies, average revenue, ROI and loss-making share for each value of `by`."""
    g = df.groupby(by, observed=True)
    return pd.DataFrame({"movies": g.size(),
                         "avg_revenue_m": g["revenue"].mean() / 1e6,
                         "avg_roi": g["roi"].mean(),
                         "median_roi": g["roi"].median(),
                         "pct_loss_making": g["loss_making"].mean() * 100})


assert ready[key_cols].notna().all().all() and (ready["budget"] > 0).all() and (ready["revenue"] > 0).all()
print(f"Analysis dataset: {len(ready):,} movies, {len(exploded):,} movie-genre rows")
ready[["title", "release_date", "genre", "budget", "revenue", "audience_rating", "roi", "release_season", "budget_band"]].head()
'''))

    # ---- 5 descriptive --------------------------------------------------------------------
    add(md("""
## 5. Describe the main measures

**What:** summary statistics and distributions for budget, revenue, ROI and audience rating.
**Why:** money measures are usually heavily skewed, which decides whether to report means or medians and whether to use a log scale. Knowing the shape first prevents a few blockbusters from misleading later averages.
"""))
    add(code(r'''
cols = ["budget", "revenue", "roi", "audience_rating"]
summary = ready[cols].describe(percentiles=[0.5]).T
summary["skew"] = ready[cols].skew()
display(summary.round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(np.log10(ready["revenue"]), bins=40, color=BLUE)
ax[0].set_title("Revenue is heavily right-skewed")
ax[0].set_xlabel("log10(revenue in USD)")
ax[0].set_ylabel("Number of movies")
ax[1].hist(ready["roi"].clip(upper=8), bins=40, color=BLUE)
ax[1].axvline(0, color=RED, linestyle="--", label="Break-even (ROI = 0)")
ax[1].set_title("ROI per movie (values above 8 shown at 8)")
ax[1].set_xlabel("ROI  [(revenue - budget) / budget]")
ax[1].set_ylabel("Number of movies")
ax[1].legend()
plt.tight_layout()
plt.show()
'''))

    # ---- BQ1 ------------------------------------------------------------------------------
    add(md("""
## 6. BQ1 - Do higher-rated movies earn more? (Objective 2)

**What:** test the link between audience rating and returns with Pearson and Spearman correlations, and estimate the revenue gain per rating point.
**Why:** Pearson measures a straight-line link and Spearman a rank-based one that is robust to outliers, so using both shows whether the result depends on extreme values. The regression on the log of revenue-to-budget gives an interpretable "percent more revenue per rating point at the same budget".
"""))
    add(code(r'''
rows = []
for label, target in [("rating vs ROI", ready["roi"]), ("rating vs revenue", ready["revenue"])]:
    pr, pp = stats.pearsonr(ready["audience_rating"], target)
    sr, sp = stats.spearmanr(ready["audience_rating"], target)
    rows.append({"pair": label, "pearson_r": round(pr, 3), "pearson_p": f"{pp:.1e}",
                 "spearman_rho": round(sr, 3), "spearman_p": f"{sp:.1e}"})
corr = pd.DataFrame(rows)
display(corr)

fit = stats.linregress(ready["audience_rating"], np.log(ready["revenue"] / ready["budget"]))
pct_per_point = (np.exp(fit.slope) - 1) * 100
print(f"\nEach extra rating point goes with about {pct_per_point:.1f}% more revenue at the same budget "
      f"(slope = {fit.slope:.3f} on the log scale, p = {fit.pvalue:.1e}).")
'''))
    add(md("""
**What:** group movies into rating bands and compare ROI and the share of loss-making movies in each band.
**Why:** a correlation coefficient is hard to act on; bands show the practical difference between a weakly and a strongly rated film.
"""))
    add(code(r'''
RATING_LABELS = ["below 5", "5-5.9", "6-6.9", "7-7.9", "8 and above"]
ready["rating_band"] = pd.cut(ready["audience_rating"], bins=[0, 5, 6, 7, 8, 10.01], labels=RATING_LABELS, right=False)
bands = segment_table(ready, "rating_band")
display(bands.round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(bands.index.astype(str), bands["avg_roi"], color=BLUE)
ax[0].set_title("Average ROI by audience-rating band")
ax[0].set_xlabel("Audience rating")
ax[0].set_ylabel("Average ROI")
ax[1].bar(bands.index.astype(str), bands["pct_loss_making"], color=RED)
ax[1].set_title("Loss-making movies by audience-rating band")
ax[1].set_xlabel("Audience rating")
ax[1].set_ylabel("Loss-making movies (% of band)")
plt.tight_layout()
plt.show()
'''))
    add(md("""
**What:** repeat the comparison separately for major, mid-size and indie studios, splitting movies at a rating of 7.
**Why:** a pattern that appears only because of one type of studio (for example, big studios making both better and bigger films) would be misleading; checking within each studio type tests that.
"""))
    add(code(r'''
known = ready[ready["studio_type"] != "Unknown"].copy()
known["rating_group"] = np.where(known["audience_rating"] >= 7, "rating 7 and above", "rating under 7")
roi_by_group = known.pivot_table(index="studio_type", columns="rating_group", values="roi", aggfunc="mean")
counts = known.pivot_table(index="studio_type", columns="rating_group", values="roi", aggfunc="size")
display(roi_by_group.round(2))
display(counts.rename(columns=lambda c: c + " (movies)"))

ax = roi_by_group.loc[["Major", "Mid", "Indie"]].plot(kind="bar", figsize=(8, 4), color=[BLUE, GREY], rot=0)
ax.set_title("Average ROI by studio type and rating group")
ax.set_xlabel("Studio type")
ax.set_ylabel("Average ROI")
plt.tight_layout()
plt.show()

stype_tbl = segment_table(known, "studio_type")
display(stype_tbl.round(2))
'''))

    # ---- BQ2 ------------------------------------------------------------------------------
    add(md("""
## 7. BQ2 - Which genres give the best ROI, and which are riskiest?

**What:** average ROI and loss-making share per genre, with each genre labelled higher, average or lower risk relative to the average genre.
**Why:** ROI alone can hide risk, since a genre may have a good average because of a few big hits. The loss-making share shows how often a project actually loses money. Labels are relative (25% above or below the average genre) so they still separate genres on any dataset.
"""))
    add(code(r'''
genre_tbl = segment_table(exploded, "genre").sort_values("avg_roi", ascending=False)
avg_genre_loss = genre_tbl["pct_loss_making"].mean()
genre_tbl["risk"] = np.select([genre_tbl["pct_loss_making"] > 1.25 * avg_genre_loss,
                               genre_tbl["pct_loss_making"] < 0.75 * avg_genre_loss],
                              ["Higher risk", "Lower risk"], default="Average risk")
display(genre_tbl.round(2))

plot = genre_tbl.sort_values("avg_roi")
colours = plot["risk"].map({"Higher risk": RED, "Lower risk": GREEN, "Average risk": BLUE})
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(plot.index, plot["avg_roi"], color=colours)
ax.set_title("Average ROI by genre (colour = loss-making risk)")
ax.set_xlabel("Average ROI")
ax.set_ylabel("Genre")
ax.text(0.99, 0.02, "red = higher risk, green = lower risk, blue = average", transform=ax.transAxes,
        ha="right", fontsize=8, color="#444444")
plt.tight_layout()
plt.show()
'''))

    # ---- BQ3 ------------------------------------------------------------------------------
    add(md("""
## 8. BQ3 - How does release timing affect performance?

**What:** ROI and loss-making share by release month, then grouped into Summer (May to July), Holiday (November and December) and Other.
**Why:** months show the detailed shape of the seasonal pattern, while the three seasons give a simple, actionable summary with larger samples in each group.
"""))
    add(code(r'''
month_tbl = segment_table(ready, "release_month")
month_tbl.insert(0, "month", [calendar.month_abbr[m] for m in month_tbl.index])
season_tbl = segment_table(ready, "release_season").loc[["Summer", "Holiday", "Other"]]
display(month_tbl.round(2))
display(season_tbl.round(2))

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(month_tbl["month"], month_tbl["avg_roi"], marker="o", color=BLUE, linewidth=2)
ax.axhline(ready["roi"].mean(), color=GREY, linestyle="--", label="All-month average")
ax.set_title("Average ROI by release month (all years pooled)")
ax.set_xlabel("Release month")
ax.set_ylabel("Average ROI")
ax.legend()
plt.tight_layout()
plt.show()
'''))

    # ---- BQ4 ------------------------------------------------------------------------------
    add(md("""
## 9. BQ4 - At what budget level do returns start to diminish?

**What:** ROI, the change in ROI from the previous band, and the loss-making share for six budget bands.
**Why:** bigger budgets always produce bigger revenue, so the useful question is whether *return per dollar* keeps rising. Comparing ROI across bands shows where extra spending stops paying off. A single dip can be noise, so look for the band after which ROI stays below its peak.
"""))
    add(code(r'''
band_tbl = segment_table(ready, "budget_band")
band_tbl["roi_change_vs_prev_band"] = band_tbl["avg_roi"].diff()
band_tbl["roi_gap_to_best_band"] = band_tbl["avg_roi"] - band_tbl["avg_roi"].max()
display(band_tbl.round(2))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].bar(band_tbl.index.astype(str), band_tbl["avg_roi"], color=BLUE)
ax[0].set_title("Average ROI by budget band")
ax[0].set_xlabel("Production budget (USD)")
ax[0].set_ylabel("Average ROI")
ax[0].tick_params(axis="x", rotation=30)
colours = [RED if v == band_tbl["pct_loss_making"].max() else BLUE for v in band_tbl["pct_loss_making"]]
ax[1].bar(band_tbl.index.astype(str), band_tbl["pct_loss_making"], color=colours)
ax[1].axhline(ready["loss_making"].mean() * 100, color=GREY, linestyle="--", label="Overall rate")
ax[1].set_title("Loss-making movies by budget band")
ax[1].set_xlabel("Production budget (USD)")
ax[1].set_ylabel("Loss-making movies (% of band)")
ax[1].tick_params(axis="x", rotation=30)
ax[1].legend()
plt.tight_layout()
plt.show()
'''))

    # ---- BQ5 ------------------------------------------------------------------------------
    add(md("""
## 10. BQ5 - Which directors, studios and actors deliver consistently?

**What:** leaderboards of directors (8 or more films), studios, and actors (12 or more films), ranked by average ROI with profitable share and average rating alongside.
**Why:** a minimum number of films stops one lucky release from topping the table. Showing the profitable share next to ROI separates steady performers from people with one huge hit.
"""))
    add(code(r'''
def leaderboard(df, key, min_movies):
    out = df.groupby(key).agg(movies=("roi", "size"), avg_roi=("roi", "mean"), avg_rating=("audience_rating", "mean"),
                              pct_profitable=("profitable", lambda s: s.mean() * 100))
    return out[out["movies"] >= min_movies].sort_values("avg_roi", ascending=False).reset_index()


dir_df = ready.dropna(subset=["director_id"]).assign(director_id=lambda d: d["director_id"].astype(int))
dir_tbl = leaderboard(dir_df, "director_id", 8).merge(directors[["director_id", "director_name", "country"]], on="director_id")
print(f"Directors with 8+ films: {len(dir_tbl)}. Top 10 by average ROI:")
display(dir_tbl.head(10)[["director_name", "country", "movies", "avg_roi", "avg_rating", "pct_profitable"]].round(2))
'''))
    add(md("""
**What:** rank studios (20 or more films) and actors (12 or more films) by average ROI.
**Why:** this completes BQ5. The minimum film counts keep small samples from topping the tables.
"""))
    add(code(r'''
studio_df = ready.dropna(subset=["studio_id"]).assign(studio_id=lambda d: d["studio_id"].astype(int))
studio_tbl = leaderboard(studio_df, "studio_id", 20).merge(studios[["studio_id", "studio_name", "studio_type"]], on="studio_id")
print("Top 10 studios by average ROI (20+ films):")
display(studio_tbl.head(10)[["studio_name", "studio_type", "movies", "avg_roi", "avg_rating", "pct_profitable"]].round(2))

actor_df = ready[["movie_id", "roi", "audience_rating", "profitable"]].merge(cast[["movie_id", "actor_id"]], on="movie_id")
actor_tbl = leaderboard(actor_df, "actor_id", 12).merge(actors[["actor_id", "actor_name"]], on="actor_id")
print("\nTop 10 actors by average ROI (12+ films):")
display(actor_tbl.head(10)[["actor_name", "movies", "avg_roi", "avg_rating", "pct_profitable"]].round(2))
'''))
    add(md("""
**What:** test whether directors are really consistent by splitting each director's films (8 or more) into an earlier half and a later half, then correlating the two halves for ROI and for audience rating.
**Why:** a leaderboard only shows past results. If a director's early ROI does not predict their later ROI, being at the top of the table is mostly luck. This is a direct test of the word "consistently" in BQ5.
"""))
    add(code(r'''
rows = []
for did, g in dir_df.sort_values("release_date").groupby("director_id"):
    if len(g) >= 8:
        half = len(g) // 2
        rows.append({"roi_early": g["roi"].iloc[:half].mean(), "roi_late": g["roi"].iloc[half:].mean(),
                     "rating_early": g["audience_rating"].iloc[:half].mean(),
                     "rating_late": g["audience_rating"].iloc[half:].mean()})
persist = pd.DataFrame(rows)
r_roi, p_roi = stats.pearsonr(persist["roi_early"], persist["roi_late"])
r_rating, p_rating = stats.pearsonr(persist["rating_early"], persist["rating_late"])
print(f"{len(persist)} directors with 8+ films")
print(f"ROI, early vs late career:    r = {r_roi:.2f} (p = {p_roi:.1e})")
print(f"Rating, early vs late career: r = {r_rating:.2f} (p = {p_rating:.1e})")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(persist["roi_early"], persist["roi_late"], s=18, color=BLUE, alpha=0.7)
ax[0].set_title(f"Director ROI: early vs late career (r = {r_roi:.2f})")
ax[0].set_xlabel("Average ROI, earlier films")
ax[0].set_ylabel("Average ROI, later films")
ax[1].scatter(persist["rating_early"], persist["rating_late"], s=18, color=GREEN, alpha=0.7)
ax[1].set_title(f"Director rating: early vs late career (r = {r_rating:.2f})")
ax[1].set_xlabel("Average rating, earlier films")
ax[1].set_ylabel("Average rating, later films")
plt.tight_layout()
plt.show()
'''))

    # ---- model ----------------------------------------------------------------------------
    add(md("""
## 11. Revenue drivers and baseline model (Objectives 3 and 4)

**What:** predict revenue (USD millions) from budget, audience rating, primary genre, release season and studio type. Train a Linear Regression and a Random Forest on 80% of the movies and score both on the held-out 20%, next to a "predict the average" baseline.
**Why:** a model shows how much of revenue these known factors can explain, and the held-out test set shows how it would do on movies it has not seen. Vote count and critic score are left out on purpose: vote count is only known after release, and critic score is missing for many movies. Studio type and genre are turned into 0/1 columns so the models can use them.
"""))
    add(code(r'''
ready["budget_m"] = ready["budget"] / 1e6
ready["revenue_m"] = ready["revenue"] / 1e6
NUM, CAT = ["budget_m", "audience_rating"], ["primary_genre", "release_season", "studio_type"]
X, y = ready[NUM + CAT], ready["revenue_m"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def make_pipeline(estimator):
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    return Pipeline([("prep", prep), ("model", estimator)])


models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                                 random_state=RANDOM_STATE, n_jobs=-1)}
fitted, rows = {}, []
baseline = np.full(len(y_test), y_train.mean())
rows.append({"model": "Predict the average (baseline)", "R2": r2_score(y_test, baseline),
             "RMSE_usd_m": mean_squared_error(y_test, baseline) ** 0.5,
             "MAE_usd_m": mean_absolute_error(y_test, baseline)})
for name, est in models.items():
    fitted[name] = make_pipeline(est).fit(X_train, y_train)
    pred = fitted[name].predict(X_test)
    rows.append({"model": name, "R2": r2_score(y_test, pred), "RMSE_usd_m": mean_squared_error(y_test, pred) ** 0.5,
                 "MAE_usd_m": mean_absolute_error(y_test, pred)})
results = pd.DataFrame(rows).set_index("model")
display(results.round(3))
print(f"Train rows: {len(X_train):,} | test rows: {len(X_test):,} | target R2 >= 0.60")
'''))
    add(md("""
**What:** rank the drivers with permutation importance: shuffle one input at a time in the test set and measure how much the Random Forest's R-squared drops.
**Why:** it answers "which factor does the model depend on most?" directly, in R-squared terms, and works the same for numbers and categories (genre, season and studio type are each measured as a whole).
"""))
    add(code(r'''
perm = permutation_importance(fitted["Random Forest"], X_test, y_test, n_repeats=10,
                              random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
imp_share = (imp / imp.sum() * 100).round(1)
display(pd.DataFrame({"r2_drop": imp.round(3), "share_of_total_%": imp_share}))

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(imp.index[::-1], imp.values[::-1], color=BLUE)
ax.set_title("What drives revenue? Permutation importance (Random Forest)")
ax.set_xlabel("Drop in R-squared when the input is shuffled")
ax.set_ylabel("Input")
plt.tight_layout()
plt.show()
'''))

    # ---- fact sheet ----------------------------------------------------------------------
    add(md("""
## 12. Fact sheet: the numbers quoted in the insights

**What:** collect every number that the insights and recommendations below quote into one table, save it to `reports/notebook_facts.json`, and check it against the values written in the text.
**Why:** insight text is typed by hand, so it can go stale if the data change (for example after regenerating with a different seed). This cell prints a warning listing any quoted number that no longer matches, so you know exactly what to update.
"""))
    fact_cell = r'''
def pick(tbl, col, largest=True):
    return tbl[col].idxmax() if largest else tbl[col].idxmin()


best_genre, worst_genre = pick(genre_tbl, "avg_roi"), pick(genre_tbl, "avg_roi", largest=False)
riskiest_genre = pick(genre_tbl, "pct_loss_making")
best_month = pick(month_tbl, "avg_roi")
worst_month = pick(month_tbl, "avg_roi", largest=False)
peak_band = pick(band_tbl, "avg_roi")
lin, rf = results.loc["Linear Regression"], results.loc["Random Forest"]
pearson_roi = corr.loc[0, "pearson_r"]

facts = {
    "n_cleaned": int(n_all), "n_ready": int(n_ready), "ready_pct": round(n_ready / n_all * 100, 1),
    "missing_budget_pct": float(completeness.loc["budget", "missing_pct"]),
    "missing_revenue_pct": float(completeness.loc["revenue", "missing_pct"]),
    "revenue_skew": round(float(summary.loc["revenue", "skew"]), 1),
    "pearson_rating_roi": round(float(pearson_roi), 2),
    "spearman_rating_roi": round(float(corr.loc[0, "spearman_rho"]), 2),
    "pearson_p": corr.loc[0, "pearson_p"],
    "spearman_p": corr.loc[0, "spearman_p"],
    "driver_ranking": " > ".join(imp.index),
    "pct_per_rating_point": round(float(pct_per_point), 1),
    "band_lt5_roi": round(float(bands.loc["below 5", "avg_roi"]), 2),
    "band_ge8_roi": round(float(bands.loc["8 and above", "avg_roi"]), 2),
    "band_lt5_loss": round(float(bands.loc["below 5", "pct_loss_making"]), 1),
    "band_ge8_loss": round(float(bands.loc["8 and above", "pct_loss_making"]), 1),
    "major_high_roi": round(float(roi_by_group.loc["Major", "rating 7 and above"]), 2),
    "major_low_roi": round(float(roi_by_group.loc["Major", "rating under 7"]), 2),
    "indie_high_roi": round(float(roi_by_group.loc["Indie", "rating 7 and above"]), 2),
    "indie_low_roi": round(float(roi_by_group.loc["Indie", "rating under 7"]), 2),
    "best_genre": best_genre, "best_genre_roi": round(float(genre_tbl.loc[best_genre, "avg_roi"]), 2),
    "best_genre_loss": round(float(genre_tbl.loc[best_genre, "pct_loss_making"]), 1),
    "worst_genre": worst_genre, "worst_genre_roi": round(float(genre_tbl.loc[worst_genre, "avg_roi"]), 2),
    "riskiest_genre": riskiest_genre,
    "riskiest_genre_loss": round(float(genre_tbl.loc[riskiest_genre, "pct_loss_making"]), 1),
    "avg_genre_loss": round(float(avg_genre_loss), 1),
    "summer_roi": round(float(season_tbl.loc["Summer", "avg_roi"]), 2),
    "holiday_roi": round(float(season_tbl.loc["Holiday", "avg_roi"]), 2),
    "other_roi": round(float(season_tbl.loc["Other", "avg_roi"]), 2),
    "summer_vs_other_pct": round(float((season_tbl.loc["Summer", "avg_roi"] / season_tbl.loc["Other", "avg_roi"] - 1) * 100)),
    "summer_loss": round(float(season_tbl.loc["Summer", "pct_loss_making"]), 1),
    "holiday_loss": round(float(season_tbl.loc["Holiday", "pct_loss_making"]), 1),
    "other_loss": round(float(season_tbl.loc["Other", "pct_loss_making"]), 1),
    "best_month": calendar.month_name[int(best_month)], "best_month_roi": round(float(month_tbl.loc[best_month, "avg_roi"]), 2),
    "worst_month": calendar.month_name[int(worst_month)], "worst_month_roi": round(float(month_tbl.loc[worst_month, "avg_roi"]), 2),
    "peak_band": str(peak_band), "peak_band_roi": round(float(band_tbl.loc[peak_band, "avg_roi"]), 2),
    "band_100_200_roi": round(float(band_tbl.loc["100M-200M", "avg_roi"]), 2),
    "band_200_roi": round(float(band_tbl.loc["200M and above", "avg_roi"]), 2),
    "band_200_loss": round(float(band_tbl.loc["200M and above", "pct_loss_making"]), 1),
    "band_200_n": int(band_tbl.loc["200M and above", "movies"]),
    "n_directors": int(len(persist)),
    "roi_persistence_r": round(float(r_roi), 2), "rating_persistence_r": round(float(r_rating), 2),
    "major_roi": round(float(stype_tbl.loc["Major", "avg_roi"]), 2),
    "major_loss": round(float(stype_tbl.loc["Major", "pct_loss_making"]), 1),
    "mid_loss": round(float(stype_tbl.loc["Mid", "pct_loss_making"]), 1),
    "linear_r2": round(float(lin["R2"]), 2), "rf_r2": round(float(rf["R2"]), 2),
    "budget_importance_pct": float(imp_share["budget_m"]), "rating_importance_pct": float(imp_share["audience_rating"]),
}

print(f"{'fact':<26}value")
for k, v in facts.items():
    print(f"{k:<26}{v}")
(REPORT_DIR / "notebook_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")

EXPECTED = __EXPECTED__      # the numbers typed into the insights and recommendations below
if EXPECTED:
    bad = {k: (EXPECTED[k], facts.get(k)) for k in EXPECTED if EXPECTED[k] != facts.get(k)}
    if bad:
        print("\nWARNING - these numbers in the text below no longer match your data. Update them:")
        for k, (typed, now) in bad.items():
            print(f"  {k}: text says {typed}, data now gives {now}")
    else:
        print(f"\nOK - all {len(EXPECTED)} numbers quoted in the insights match this data.")
'''
    expected_literal = "{}" if F is None else pprint.pformat(F, width=100, sort_dicts=False)
    add(code(fact_cell.replace("__EXPECTED__", expected_literal)))

    # ---- insights & recommendations -------------------------------------------------------
    add(md(insights_md(F) if F else "## 13. Insights\n\n(placeholder)"))
    add(md(recommendations_md(F) if F else "## 14. Recommendations\n\n(placeholder)"))
    return cells


def new_notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def execute(nb):
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(DATA_ROOT)}}).execute()
    return nb


def main():
    # pass 1: run the analysis with placeholder text, read the verified numbers
    nb1 = execute(new_notebook(build_cells(None)))
    F = json.loads((DATA_ROOT / "reports" / "notebook_facts.json").read_text())
    print("Facts captured:", len(F))
    # pass 2: write the final text from those numbers and run again so outputs are embedded
    nb2 = execute(new_notebook(build_cells(F)))
    nbf.write(nb2, OUT_PATH)
    print("Wrote", OUT_PATH)


if __name__ == "__main__":
    sys.exit(main())