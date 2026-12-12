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

# ---- charts ----
st.subheader("Total revenue by release year (USD millions)")
yearly = view.groupby("year")["revenue"].sum() / 1e6
yearly.index = yearly.index.astype(str)
st.line_chart(yearly, x_label="Release year", y_label="Revenue (USD M)")

left, right = st.columns(2)
with left:
    st.subheader("Average ROI by genre")
    by_genre = view.explode("genre_list")
    if genres:
        by_genre = by_genre[by_genre["genre_list"].isin(genres)]
    st.bar_chart(by_genre.groupby("genre_list")["roi"].mean(), x_label="Genre", y_label="Average ROI")
with right:
    st.subheader("Loss-making movies by budget band (%)")
    loss = view.groupby("budget_band", observed=False)["loss_making"].mean() * 100
    loss.index = pd.CategoricalIndex(loss.index, categories=BUDGET_LABELS, ordered=True)
    st.bar_chart(loss, x_label="Budget (USD)", y_label="Loss-making (%)")

st.caption("Data source: synthetic movie dataset (generate_movie_data.py, seed 42), cleaned files "
           "data/clean/movies.csv and studios.csv. ROI = (revenue - budget) / budget.")