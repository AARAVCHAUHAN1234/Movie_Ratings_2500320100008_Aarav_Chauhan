#!/usr/bin/env python3
"""
KPIs and charts: Movie Ratings and Box-Office Analysis
=======================================================
Reads  data/clean/movies.csv, data/clean/studios.csv     (output of clean_movie_data.py)
Writes reports/kpis.json
       reports/charts/01_monthly_trend.png
       reports/charts/02_by_region.png
       reports/charts/03_by_category.png
       reports/charts/04_problem_area.png

Run:  python compute_kpis_and_charts.py        (requires pandas, numpy, matplotlib)

ASSUMPTIONS (the KPI list in the request was left as a placeholder, so these are my choices)
  A1. KPIs chosen: the project objectives and business questions - volume, money, profitability,
      ratings, rating-vs-return correlation, best/worst segments, and data completeness.
  A2. Scope: money, ratings and segment KPIs use only rows flagged analysis_ready = True
      (budget, revenue, rating, genre and release date all present). Completeness KPIs use ALL
      cleaned rows. Rows are never imputed.
  A3. ROI = (revenue - budget) / budget.  Profit = revenue - budget.  All values are nominal USD
      (no inflation adjustment).
  A4. Profitable = profit > 0.  Loss-making = profit < 0.  An exact break-even counts as neither,
      so the two percentages can add to slightly less than 100.
  A5. "Portfolio ROI" weights big films more (total profit / total budget); "average ROI" treats
      every film equally. Both are reported.
  A6. "Region" = studio country (the data has no sales-region column). Studio is taken from
      movies.studio_id; movies whose studio is unknown are excluded from that chart.
  A7. "Category" = genre. Movies with several genres are counted once in EACH of their genres.
  A8. "Monthly trend" = calendar-month seasonality (Jan..Dec, all years pooled). With only about
      12 films per year-month, a month-by-month time series would be too noisy to read.
  A9. "Problem area" = loss-making films, shown by budget band, because losses are what a studio
      most wants to avoid. The worst band is highlighted in red.
  A10. Budget bands match sql/queries.sql (q5): <10M, 10-25M, 25-50M, 50-100M, 100-200M, 200M+.
  A11. p-values for the correlations are added only if scipy is installed; otherwise they are null.
"""
import calendar
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLEAN_DIR = Path("data") / "clean"
REPORT_DIR = Path("reports")
CHART_DIR = REPORT_DIR / "charts"
KPI_FILE = REPORT_DIR / "kpis.json"

BUDGET_BINS = [0, 10e6, 25e6, 50e6, 100e6, 200e6, np.inf]
BUDGET_LABELS = ["under 10M", "10M-25M", "25M-50M", "50M-100M", "100M-200M", "200M and above"]

BLUE, GREY, RED = "#2f6f9f", "#9aa5b1", "#c0392b"


# --------------------------------------------------------------------------
# Load and prepare
# --------------------------------------------------------------------------
def load_data():
    for name in ("movies.csv", "studios.csv"):
        if not (CLEAN_DIR / name).exists():
            raise SystemExit(f"{CLEAN_DIR / name} not found - run clean_movie_data.py first.")
    movies = pd.read_csv(CLEAN_DIR / "movies.csv", parse_dates=["release_date"])
    studios = pd.read_csv(CLEAN_DIR / "studios.csv")[["studio_id", "country"]]
    movies = movies.merge(studios.rename(columns={"country": "studio_country"}), on="studio_id", how="left")

    ready = movies[movies["analysis_ready"]].copy()
    if ready.empty:
        raise SystemExit("No analysis_ready rows found - nothing to compute.")
    ready["profit"] = ready["revenue"] - ready["budget"]
    ready["roi"] = ready["profit"] / ready["budget"]
    ready["loss_making"] = ready["profit"] < 0
    ready["profitable"] = ready["profit"] > 0
    ready["release_month"] = ready["release_date"].dt.month
    ready["budget_band"] = pd.cut(ready["budget"], bins=BUDGET_BINS, labels=BUDGET_LABELS, right=False)
    return movies, ready


def segment_table(df, by):
    """Movies, average ROI and loss-making % for each value of `by`."""
    g = df.groupby(by, observed=True)
    return pd.DataFrame({
        "movies": g.size(),
        "avg_roi": g["roi"].mean(),
        "pct_loss_making": g["loss_making"].mean() * 100,
    })


def genre_table(ready):
    exploded = ready.assign(genre=ready["genre"].str.split("|")).explode("genre")   # A7
    return segment_table(exploded, "genre")


# --------------------------------------------------------------------------
# KPIs
# --------------------------------------------------------------------------
def correlation_kpis(ready):
    out = {
        "rating_vs_roi_pearson": ready["audience_rating"].corr(ready["roi"]),
        # Spearman = Pearson on ranks; done by hand because pandas' method="spearman" needs scipy in some versions
        "rating_vs_roi_spearman": ready["audience_rating"].rank().corr(ready["roi"].rank()),
        "rating_vs_revenue_pearson": ready["audience_rating"].corr(ready["revenue"]),
        "rating_vs_roi_pearson_p_value": None,
        "rating_vs_roi_spearman_p_value": None,
    }
    try:                                                    # A11
        from scipy import stats
        out["rating_vs_roi_pearson_p_value"] = stats.pearsonr(ready["audience_rating"], ready["roi"])[1]
        out["rating_vs_roi_spearman_p_value"] = stats.spearmanr(ready["audience_rating"], ready["roi"])[1]
    except ImportError:
        pass
    return out


def pick(table, column, best=True):
    """Name and numbers of the top (or bottom) row of a segment table."""
    row = table.sort_values(column, ascending=not best).iloc[0]
    return {"name": str(table.sort_values(column, ascending=not best).index[0]),
            "movies": int(row["movies"]),
            "avg_roi": round(float(row["avg_roi"]), 2),
            "pct_loss_making": round(float(row["pct_loss_making"]), 1)}


def compute_kpis(movies, ready):
    n_all, n_ready = len(movies), len(ready)
    total_budget, total_revenue = ready["budget"].sum(), ready["revenue"].sum()
    by_genre = genre_table(ready)
    by_month = segment_table(ready, "release_month")
    by_country = segment_table(ready.dropna(subset=["studio_country"]), "studio_country")
    by_band = segment_table(ready, "budget_band")

    best_month = pick(by_month, "avg_roi")
    best_month["name"] = calendar.month_name[int(best_month["name"])]

    return {
        "scope": {
            "cleaned_movies": n_all,
            "analysis_ready_movies": n_ready,
            "analysis_ready_pct": round(100 * n_ready / n_all, 1),
        },
        "financial": {
            "total_budget_usd": int(total_budget),
            "total_revenue_usd": int(total_revenue),
            "total_profit_usd": int(total_revenue - total_budget),
            "portfolio_roi": round((total_revenue - total_budget) / total_budget, 3),     # A5
            "average_roi_per_movie": round(ready["roi"].mean(), 3),
            "median_roi_per_movie": round(ready["roi"].median(), 3),
            "average_budget_usd": int(round(ready["budget"].mean())),
            "average_revenue_usd": int(round(ready["revenue"].mean())),
        },
        "performance": {
            "pct_profitable_movies": round(100 * ready["profitable"].mean(), 1),
            "pct_loss_making_movies": round(100 * ready["loss_making"].mean(), 1),
            "average_audience_rating": round(ready["audience_rating"].mean(), 2),
            "average_critic_rating": round(ready["critic_rating"].mean(), 1),
        },
        # correlations rounded to 4 decimals; p-values kept at full precision (rounding would turn tiny ones into 0.0)
        "rating_vs_return": {k: (None if v is None or pd.isna(v)
                                 else float(v) if k.endswith("p_value") else round(float(v), 4))
                             for k, v in correlation_kpis(ready).items()},
        "highlights": {
            "best_genre_by_avg_roi": pick(by_genre, "avg_roi"),
            "riskiest_genre_by_loss_rate": pick(by_genre, "pct_loss_making"),
            "best_release_month_by_avg_roi": best_month,
            "best_studio_country_by_avg_roi": pick(by_country, "avg_roi"),
            "budget_band_with_highest_loss_rate": pick(by_band, "pct_loss_making"),
        },
        "data_completeness_missing_pct": {                                                # A2
            col: round(100 * movies[col].isna().mean(), 1)
            for col in ["budget", "revenue", "audience_rating", "genre", "release_date"]
        },
    }


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def save(fig, filename):
    fig.tight_layout()
    fig.savefig(CHART_DIR / filename, dpi=150)
    plt.close(fig)


def chart_monthly_trend(ready):
    t = segment_table(ready, "release_month").reindex(range(1, 13))
    avg_all = ready["roi"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, 13), t["avg_roi"], marker="o", color=BLUE, linewidth=2, label="Average ROI")
    ax.axhline(avg_all, color=GREY, linestyle="--", label=f"All-month average ({avg_all:.2f})")
    peak = int(t["avg_roi"].idxmax())
    ax.annotate(f"Peak: {calendar.month_abbr[peak]} ({t.loc[peak, 'avg_roi']:.2f})",
                xy=(peak, t.loc[peak, "avg_roi"]), xytext=(0, 12), textcoords="offset points",
                ha="center", color=BLUE)
    ax.set_ylim(t["avg_roi"].min() * 0.9, t["avg_roi"].max() * 1.12)       # headroom for the peak label
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([calendar.month_abbr[m] for m in range(1, 13)])
    ax.set_title("Average ROI by Release Month (all years pooled)")
    ax.set_xlabel("Release month")
    ax.set_ylabel("Average ROI  [(revenue - budget) / budget]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    save(fig, "01_monthly_trend.png")


def horizontal_bars(table, title, xlabel, ylabel, filename):
    t = table.sort_values("avg_roi")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.42 * len(t) + 1.5)))
    bars = ax.barh([str(i) for i in t.index], t["avg_roi"], color=BLUE)
    for bar, n in zip(bars, t["movies"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"n={n}",
                va="center", fontsize=8, color="#444444")
    ax.set_xlim(0, t["avg_roi"].max() * 1.15)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", alpha=0.3)
    save(fig, filename)


def chart_problem_area(ready):
    t = segment_table(ready, "budget_band")
    overall = 100 * ready["loss_making"].mean()
    colours = [RED if v == t["pct_loss_making"].max() else BLUE for v in t["pct_loss_making"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([str(i) for i in t.index], t["pct_loss_making"], color=colours)
    for bar, n in zip(bars, t["movies"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2, f"{bar.get_height():.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=8)
    ax.axhline(overall, color=GREY, linestyle="--", label=f"Overall loss-making rate ({overall:.1f}%)")
    ax.set_ylim(0, t["pct_loss_making"].max() * 1.3)
    ax.set_title("Problem Area: Share of Loss-Making Movies by Budget Band")
    ax.set_xlabel("Production budget band (USD)")
    ax.set_ylabel("Loss-making movies (% of band)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    save(fig, "04_problem_area.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    movies, ready = load_data()

    kpis = compute_kpis(movies, ready)
    KPI_FILE.write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    chart_monthly_trend(ready)
    horizontal_bars(segment_table(ready.dropna(subset=["studio_country"]), "studio_country"),
                    "Average ROI by Region (studio country)", "Average ROI  [(revenue - budget) / budget]",
                    "Studio country", "02_by_region.png")
    horizontal_bars(genre_table(ready), "Average ROI by Genre",
                    "Average ROI  [(revenue - budget) / budget]", "Genre", "03_by_category.png")
    chart_problem_area(ready)

    f, p, h = kpis["financial"], kpis["performance"], kpis["highlights"]
    print(f"Movies: {kpis['scope']['analysis_ready_movies']:,} analysis-ready of {kpis['scope']['cleaned_movies']:,}")
    print(f"Portfolio ROI {f['portfolio_roi']:.2f} | profitable {p['pct_profitable_movies']}% | "
          f"loss-making {p['pct_loss_making_movies']}%")
    print(f"Best genre: {h['best_genre_by_avg_roi']['name']} | best month: {h['best_release_month_by_avg_roi']['name']} | "
          f"highest-loss budget band: {h['budget_band_with_highest_loss_rate']['name']}")
    print(f"\nWrote {KPI_FILE} and 4 charts in {CHART_DIR}/")


if __name__ == "__main__":
    main()
