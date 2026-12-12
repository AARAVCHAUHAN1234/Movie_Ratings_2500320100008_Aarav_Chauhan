"""Movie Ratings and Box-Office dashboard. Run: streamlit run streamlit_app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
# Works whether this file is in the repository root or in app/
CLEAN_DIR = next((d / "data" / "clean" for d in (HERE, HERE.parent) if (d / "data" / "clean" / "movies.csv").exists()),
                 None)
BUDGET_LABELS = ["under 10M", "10M-25M", "25M-50M", "50M-100M", "100M-200M", "200M and above"]

st.set_page_config(page_title="Movie Box-Office Dashboard", layout="wide")


@st.cache_data
def load_data():
    movies = pd.read_csv(CLEAN_DIR / "movies.csv", parse_dates=["release_date"])
    studios = pd.read_csv(CLEAN_DIR / "studios.csv")
    df = movies[movies["analysis_ready"]].merge(studios[["studio_id", "studio_type"]], on="studio_id", how="left")
    df["studio_type"] = df["studio_type"].fillna("Unknown")
    df["year"] = df["release_date"].dt.year
    df["roi"] = (df["revenue"] - df["budget"]) / df["budget"]
    df["loss_making"] = df["revenue"] < df["budget"]
    df["budget_band"] = pd.cut(df["budget"], bins=[0, 10e6, 25e6, 50e6, 100e6, 200e6, np.inf],
                               labels=BUDGET_LABELS, right=False)
    df["genre_list"] = df["genre"].str.split("|")
    return df


if CLEAN_DIR is None:
    st.error("data/clean/movies.csv not found. Add the data/clean folder to the repository.")
    st.stop()

df = load_data()
st.title("Movie Ratings and Box-Office Analysis")

# ---- sidebar filters ----
st.sidebar.header("Filters")
first, last = int(df["year"].min()), int(df["year"].max())
years = st.sidebar.slider("Release year", first, last, (first, last)) if first < last else (first, last)
all_genres = sorted(df["genre_list"].explode().unique())
genres = st.sidebar.multiselect("Genre", all_genres, placeholder="All genres")
studio_types = st.sidebar.multiselect("Studio type", sorted(df["studio_type"].unique()), placeholder="All studio types")
rating = st.sidebar.slider("Audience rating", 0.0, 10.0, (0.0, 10.0), 0.5)

view = df[df["year"].between(*years) & df["audience_rating"].between(*rating)]
if genres:
    view = view[view["genre_list"].apply(lambda g: bool(set(g) & set(genres)))]
if studio_types:
    view = view[view["studio_type"].isin(studio_types)]

if view.empty:
    st.warning("No movies match these filters. Widen your selection.")
    st.stop()

# ---- KPI tiles ----
k1, k2, k3, k4 = st.columns(4)
k1.metric("Movies", f"{len(view):,}")
k2.metric("Total revenue", f"${view['revenue'].sum() / 1e9:,.2f}B")
k3.metric("Average ROI", f"{view['roi'].mean():.2f}")
k4.metric("Loss-making movies", f"{view['loss_making'].mean():.1%}")

MIN_GROUP = 20  # groups smaller than this are too noisy to compare
RATING_LABELS = ["below 5", "5-5.9", "6-6.9", "7-7.9", "8 and above"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def summarise(data, by):
    g = data.groupby(by, observed=True)
    return pd.DataFrame({"movies": g.size(), "avg_revenue_m": g["revenue"].mean() / 1e6, "avg_roi": g["roi"].mean(),
                         "median_roi": g["roi"].median(), "loss_pct": g["loss_making"].mean() * 100})


def bar(series, order, x_label, y_label):
    series = series.copy()
    series.index = pd.CategoricalIndex(series.index.astype(str), categories=order, ordered=True)
    st.bar_chart(series.sort_index(), x_label=x_label, y_label=y_label)


def compare(table, noun):
    """Best, weakest and riskiest group, using only groups with enough movies."""
    t = table[table["movies"] >= MIN_GROUP]
    if len(t) < 2:
        st.info(f"Too few movies per {noun} to compare. Widen the filters.")
        return
    best, worst, risky = t["avg_roi"].idxmax(), t["avg_roi"].idxmin(), t["loss_pct"].idxmax()
    st.markdown(
        f"- **Best {noun}:** {best}, average ROI {t.loc[best, 'avg_roi']:.2f} (median {t.loc[best, 'median_roi']:.2f}, "
        f"{t.loc[best, 'movies']:,} movies)\n"
        f"- **Weakest {noun}:** {worst}, average ROI {t.loc[worst, 'avg_roi']:.2f}\n"
        f"- **Riskiest {noun}:** {risky}, {t.loc[risky, 'loss_pct']:.1f}% of its movies lose money")


def show(table):
    st.dataframe(table.round(2), width="stretch")


overview, ratings, genre_tab, timing, budget, studio_tab = st.tabs(
    ["Overview", "Ratings", "Genres", "Release timing", "Budget", "Studios"])

with overview:
    top10 = view["revenue"].nlargest(max(1, len(view) // 10)).sum() / view["revenue"].sum() * 100
    st.markdown(
        f"- The typical (median) movie returns an ROI of **{view['roi'].median():.2f}**, while the average is "
        f"**{view['roi'].mean():.2f}**. A higher average means a few big hits pull it up.\n"
        f"- The top 10% of movies by revenue earn **{top10:.1f}%** of all revenue.\n"
        f"- Median budget is **${view['budget'].median() / 1e6:,.1f}M** and median revenue "
        f"**${view['revenue'].median() / 1e6:,.1f}M**.")
    yearly = view.groupby("year")["revenue"].sum() / 1e6
    yearly.index = yearly.index.astype(str)
    st.subheader("Total revenue by release year (USD millions)")
    st.line_chart(yearly, x_label="Release year", y_label="Revenue (USD M)")
    st.subheader("Top 10 movies by revenue")
    st.dataframe(view.nlargest(10, "revenue")[["title", "year", "genre", "budget", "revenue", "roi", "audience_rating"]],
                 hide_index=True, width="stretch")
    st.download_button("Download filtered movies (CSV)", view.drop(columns="genre_list").to_csv(index=False),
                       "filtered_movies.csv", "text/csv")

with ratings:
    banded = view.assign(band=pd.cut(view["audience_rating"], [0, 5, 6, 7, 8, 10.01], labels=RATING_LABELS, right=False))
    table = summarise(banded, "band")
    if len(view) >= MIN_GROUP and view["audience_rating"].nunique() > 1:
        pearson = view["audience_rating"].corr(view["roi"])
        spearman = view["audience_rating"].rank().corr(view["roi"].rank())
        size = "little or no" if abs(pearson) < 0.1 else "a weak" if abs(pearson) < 0.3 else \
               "a moderate" if abs(pearson) < 0.5 else "a strong"
        st.markdown(f"There is **{size}** linear link between rating and ROI here (Pearson {pearson:.2f}, "
                    f"Spearman {spearman:.2f}). This is a correlation, not proof that ratings cause returns.")
    compare(table, "rating band")
    bar(table["avg_roi"], RATING_LABELS, "Audience rating", "Average ROI")
    show(table)
    st.subheader("Rating against ROI (ROI capped at 8)")
    st.scatter_chart(view.assign(roi_capped=view["roi"].clip(upper=8)), x="audience_rating", y="roi_capped",
                     x_label="Audience rating", y_label="ROI")

with genre_tab:
    exploded = view.explode("genre_list")
    if genres:
        exploded = exploded[exploded["genre_list"].isin(genres)]
    table = summarise(exploded, "genre_list").sort_values("avg_roi", ascending=False)
    compare(table, "genre")
    st.subheader("Average ROI by genre")
    st.bar_chart(table["avg_roi"], x_label="Genre", y_label="Average ROI")
    st.subheader("Loss-making movies by genre (%)")
    st.bar_chart(table["loss_pct"], x_label="Genre", y_label="Loss-making (%)")
    show(table)
    st.caption("A movie with several genres is counted once in each.")

with timing:
    table = summarise(view, view["release_date"].dt.month.map(lambda m: MONTHS[m - 1]))
    table = table.reindex([m for m in MONTHS if m in table.index])
    compare(table, "release month")
    bar(table["avg_roi"], MONTHS, "Release month", "Average ROI")
    show(table)
    season = view["release_date"].dt.month.map(
        lambda m: "Summer (May-Jul)" if m in (5, 6, 7) else "Holiday (Nov-Dec)" if m in (11, 12) else "Other")
    st.subheader("By season")
    show(summarise(view, season))

with budget:
    table = summarise(view, "budget_band")
    compare(table, "budget band")
    st.subheader("Average ROI by budget band")
    bar(table["avg_roi"], BUDGET_LABELS, "Budget (USD)", "Average ROI")
    st.subheader("Loss-making movies by budget band (%)")
    bar(table["loss_pct"], BUDGET_LABELS, "Budget (USD)", "Loss-making (%)")
    show(table)
    st.subheader("Budget against revenue (log10 scale)")
    st.scatter_chart(pd.DataFrame({"budget": np.log10(view["budget"]), "revenue": np.log10(view["revenue"])}),
                     x="budget", y="revenue", x_label="log10 budget", y_label="log10 revenue")

with studio_tab:
    table = summarise(view, "studio_type")
    compare(table, "studio type")
    st.bar_chart(table["avg_roi"], x_label="Studio type", y_label="Average ROI")
    show(table)

st.caption("Data source: synthetic movie dataset (generate_movie_data.py, seed 42), cleaned files "
           "data/clean/movies.csv and studios.csv. ROI = (revenue - budget) / budget. "
           f"Comparisons skip groups with fewer than {MIN_GROUP} movies.")