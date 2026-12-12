#!/usr/bin/env python3
"""
Load the cleaned CSVs into the SQLite star schema.
===================================================
Reads  data/clean/{movies,directors,studios,actors,movie_cast}.csv
       star_schema_sqlite.sql      (same folder as this script, or the current folder)
Writes movies.db

Every run DROPS and RECREATES all star-schema tables first (the .sql file does this),
so it is safe to re-run after you change the cleaning rules.

Run:  python load_star_schema.py        (requires pandas)
"""
import sqlite3
from pathlib import Path

import pandas as pd

CLEAN_DIR = Path("data") / "clean"
DB_PATH = Path("movies.db")
SCHEMA = next((p for p in (Path("star_schema_sqlite.sql"), Path(__file__).with_name("star_schema_sqlite.sql"))
               if p.exists()), None)

UNKNOWN = 0   # key of the "Unknown" member in dim_date / dim_director / dim_studio / dim_language


def none_if_na(v):
    return None if pd.isna(v) else v


def int_or_none(v):
    return None if pd.isna(v) else int(v)


def season_of(month):
    return "Summer" if month in (5, 6, 7) else "Holiday" if month in (11, 12) else "Other"


def load_dim_date(con, movies):
    """One row per calendar day from the first to the last release year found in the data."""
    years = pd.to_datetime(movies["release_date"], errors="coerce").dt.year.dropna()
    days = pd.date_range(f"{int(years.min())}-01-01", f"{int(years.max())}-12-31")
    con.executemany(
        "INSERT INTO dim_date VALUES (?,?,?,?,?,?,?)",
        [(int(d.strftime("%Y%m%d")), d.strftime("%Y-%m-%d"), d.year, (d.month - 1) // 3 + 1,
          d.month, d.strftime("%B"), season_of(d.month)) for d in days])


def load_simple_dims(con, directors, studios, actors, movies):
    """Insert the dimensions and return {natural id / name: surrogate key} look-ups."""
    dir_key = {int(r.director_id): i for i, r in enumerate(directors.itertuples(), 1)}
    con.executemany(
        "INSERT INTO dim_director VALUES (?,?,?,?,?)",
        [(dir_key[int(r.director_id)], int(r.director_id), r.director_name,
          none_if_na(r.country), int_or_none(r.debut_year)) for r in directors.itertuples()])

    stu_key = {int(r.studio_id): i for i, r in enumerate(studios.itertuples(), 1)}
    con.executemany(
        "INSERT INTO dim_studio VALUES (?,?,?,?,?,?)",
        [(stu_key[int(r.studio_id)], int(r.studio_id), r.studio_name, none_if_na(r.studio_type),
          none_if_na(r.country), int_or_none(r.founded_year)) for r in studios.itertuples()])

    act_key = {int(r.actor_id): i for i, r in enumerate(actors.itertuples(), 1)}
    con.executemany(
        "INSERT INTO dim_actor VALUES (?,?,?,?)",
        [(act_key[int(r.actor_id)], int(r.actor_id), r.actor_name, int_or_none(r.birth_year))
         for r in actors.itertuples()])

    languages = sorted(movies["language"].dropna().unique())
    lang_key = {name: i for i, name in enumerate(languages, 1)}
    con.executemany("INSERT INTO dim_language VALUES (?,?)", [(k, n) for n, k in lang_key.items()])

    genres = sorted({g for v in movies["genre"].dropna() for g in v.split("|")})
    genre_key = {name: i for i, name in enumerate(genres, 1)}
    con.executemany("INSERT INTO dim_genre VALUES (?,?)", [(k, n) for n, k in genre_key.items()])
    return dir_key, stu_key, act_key, lang_key, genre_key


def load_facts(con, movies, cast, keys):
    dir_key, stu_key, act_key, lang_key, genre_key = keys

    def date_key(v):
        return UNKNOWN if pd.isna(v) else int(v.replace("-", ""))

    con.executemany(
        "INSERT INTO fact_movie_performance VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(int(r.movie_id), r.title, date_key(r.release_date),
          UNKNOWN if pd.isna(r.director_id) else dir_key[int(r.director_id)],
          UNKNOWN if pd.isna(r.studio_id) else stu_key[int(r.studio_id)],
          UNKNOWN if pd.isna(r.language) else lang_key[r.language],
          int_or_none(r.budget), int_or_none(r.revenue), none_if_na(r.audience_rating),
          int_or_none(r.critic_rating), int_or_none(r.vote_count), int_or_none(r.runtime_min),
          int(bool(r.analysis_ready))) for r in movies.itertuples()])

    con.executemany(
        "INSERT INTO bridge_movie_genre VALUES (?,?,?)",
        [(int(r.movie_id), genre_key[g], pos) for r in movies.itertuples() if pd.notna(r.genre)
         for pos, g in enumerate(r.genre.split("|"), 1)])

    con.executemany(
        "INSERT INTO bridge_movie_cast VALUES (?,?,?)",
        [(int(r.movie_id), act_key[int(r.actor_id)], int_or_none(r.billing_order)) for r in cast.itertuples()])


def main():
    if SCHEMA is None:
        raise SystemExit("star_schema_sqlite.sql not found - put it next to this script.")
    if not (CLEAN_DIR / "movies.csv").exists():
        raise SystemExit("data/clean/movies.csv not found - run clean_movie_data.py first.")

    movies = pd.read_csv(CLEAN_DIR / "movies.csv")
    directors = pd.read_csv(CLEAN_DIR / "directors.csv")
    studios = pd.read_csv(CLEAN_DIR / "studios.csv")
    actors = pd.read_csv(CLEAN_DIR / "actors.csv")
    cast = pd.read_csv(CLEAN_DIR / "movie_cast.csv")

    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA.read_text(encoding="utf-8"))      # drops + recreates every table
    con.execute("PRAGMA foreign_keys = ON")
    try:
        load_dim_date(con, movies)
        keys = load_simple_dims(con, directors, studios, actors, movies)
        load_facts(con, movies, cast, keys)
        con.commit()
    except Exception:
        con.rollback()
        raise

    print(f"{'table':<26}{'rows':>9}")
    for t in ["dim_date", "dim_director", "dim_studio", "dim_language", "dim_genre", "dim_actor",
              "fact_movie_performance", "bridge_movie_genre", "bridge_movie_cast"]:
        print(f"{t:<26}{con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>9,}")
    violations = con.execute("PRAGMA foreign_key_check").fetchall()
    print(f"\nforeign key violations: {len(violations)}")
    print("Unknown-member rows are counted above (key 0 in date, director, studio, language).")
    con.close()
    print(f"Database written to {DB_PATH.resolve()}")


if __name__ == "__main__":
    main()
