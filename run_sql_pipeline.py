#!/usr/bin/env python3
"""
SQL pipeline: build the database, load the cleaned CSVs, run every query, save each result.
===========================================================================================
1. Creates movies.db from sql/schema.sql  (an old movies.db is deleted first)
2. Loads data/clean/*.csv into the star schema
3. Runs EVERY query in sql/queries.sql and saves each result to output/query_results/<name>.csv

Query file rules (see the header of sql/queries.sql):
    -- name: q1_something        <- marker line, becomes the CSV file name
    SELECT ... ;                 <- one SELECT / WITH statement per marker

Only SELECT / WITH statements are executed; anything else in queries.sql is skipped with a warning.
A failing query is reported and the others still run; the script exits with code 1 if any failed.

Run:  python run_sql_pipeline.py          (requires pandas)
"""
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

SCHEMA_FILE = Path("sql") / "schema.sql"
QUERY_FILE = Path("sql") / "queries.sql"
CLEAN_DIR = Path("data") / "clean"
DB_PATH = Path("movies.db")
OUT_DIR = Path("output") / "query_results"

UNKNOWN = 0   # key of the "Unknown" member in dim_date / dim_director / dim_studio / dim_language


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def none_if_na(v):
    return None if pd.isna(v) else v


def int_or_none(v):
    return None if pd.isna(v) else int(v)


def season_of(month):
    return "Summer" if month in (5, 6, 7) else "Holiday" if month in (11, 12) else "Other"


# --------------------------------------------------------------------------
# Step 1-2: build the database and load the data
# --------------------------------------------------------------------------
def load_dim_date(con, movies):
    """One row per calendar day from the first to the last release year found in the data."""
    years = pd.to_datetime(movies["release_date"], errors="coerce").dt.year.dropna()
    days = pd.date_range(f"{int(years.min())}-01-01", f"{int(years.max())}-12-31")
    con.executemany(
        "INSERT INTO dim_date VALUES (?,?,?,?,?,?,?)",
        [(int(d.strftime("%Y%m%d")), d.strftime("%Y-%m-%d"), d.year, (d.month - 1) // 3 + 1,
          d.month, d.strftime("%B"), season_of(d.month)) for d in days])


def load_dimensions(con, directors, studios, actors, movies):
    """Insert the dimensions; return {natural id or name: surrogate key} look-ups."""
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

    lang_key = {n: i for i, n in enumerate(sorted(movies["language"].dropna().unique()), 1)}
    con.executemany("INSERT INTO dim_language VALUES (?,?)", [(k, n) for n, k in lang_key.items()])

    genres = sorted({g for v in movies["genre"].dropna() for g in v.split("|")})
    genre_key = {n: i for i, n in enumerate(genres, 1)}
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


def build_database():
    for path in (SCHEMA_FILE, CLEAN_DIR / "movies.csv"):
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run clean_movie_data.py first and keep sql/schema.sql in place.")

    movies = pd.read_csv(CLEAN_DIR / "movies.csv")
    directors = pd.read_csv(CLEAN_DIR / "directors.csv")
    studios = pd.read_csv(CLEAN_DIR / "studios.csv")
    actors = pd.read_csv(CLEAN_DIR / "actors.csv")
    cast = pd.read_csv(CLEAN_DIR / "movie_cast.csv")

    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))
    con.execute("PRAGMA foreign_keys = ON")
    try:
        load_dim_date(con, movies)
        keys = load_dimensions(con, directors, studios, actors, movies)
        load_facts(con, movies, cast, keys)
        con.commit()
    except Exception:
        con.rollback()
        raise

    violations = con.execute("PRAGMA foreign_key_check").fetchall()
    n_fact = con.execute("SELECT COUNT(*) FROM fact_movie_performance").fetchone()[0]
    print(f"Database built: {DB_PATH}  ({n_fact:,} movies, {len(violations)} foreign-key violations)")
    return con


# --------------------------------------------------------------------------
# Step 3: run every query in queries.sql
# --------------------------------------------------------------------------
def parse_queries(text):
    """Split the file at '-- name: xxx' marker lines -> list of (name, sql)."""
    markers = list(re.finditer(r"^--\s*name:\s*(\w+)\s*$", text, flags=re.MULTILINE))
    queries = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        queries.append((m.group(1), text[m.end():end].strip()))
    return queries


def first_keyword(sql):
    no_comments = "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--"))
    return no_comments.strip().split(None, 1)[0].upper() if no_comments.strip() else ""


def run_queries(con):
    if not QUERY_FILE.exists():
        raise SystemExit(f"Missing {QUERY_FILE}.")
    queries = parse_queries(QUERY_FILE.read_text(encoding="utf-8"))
    if not queries:
        raise SystemExit("No '-- name: ...' markers found in sql/queries.sql.")

    names = [n for n, _ in queries]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f"Duplicate query names (each CSV needs a unique name): {sorted(dupes)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.csv"):        # remove results of an earlier run
        old.unlink()

    failed = 0
    print(f"\nRunning {len(queries)} queries from {QUERY_FILE}:")
    for name, sql in queries:
        if first_keyword(sql) not in ("SELECT", "WITH"):
            print(f"  SKIPPED  {name}: not a SELECT/WITH statement")
            failed += 1
            continue
        try:
            result = pd.read_sql_query(sql, con)
        except Exception as exc:                 # keep going, report at the end
            print(f"  FAILED   {name}: {exc}")
            failed += 1
            continue
        out = OUT_DIR / f"{name}.csv"
        result.to_csv(out, index=False, encoding="utf-8")
        print(f"  OK       {name:<34}{len(result):>5} rows x {result.shape[1]:>2} cols  ->  {out}")
    return failed


def main():
    con = build_database()
    failed = run_queries(con)
    con.close()
    if failed:
        print(f"\n{failed} query(ies) did not produce a CSV. See messages above.")
        sys.exit(1)
    print(f"\nAll queries finished. Results are in {OUT_DIR}/")


if __name__ == "__main__":
    main()
