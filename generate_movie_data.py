#!/usr/bin/env python3
"""
Synthetic data generator: Movie Ratings and Box-Office Analysis
================================================================
Builds a realistic, relational movie dataset and then deliberately injects
data-quality problems (duplicates, missing values, invalid values,
inconsistent text/formats) so the cleaning step of the project has real work.

Run:    python generate_movie_data.py
Output: data/raw/movies.csv, directors.csv, studios.csv, actors.csv, movie_cast.csv
        data/meta/injected_issues_summary.csv   (answer key for your cleaning log)

Everything is driven by one seeded generator (SEED), so every run produces
byte-identical files. Requires: numpy, pandas.

Hidden "ground truth" built into the clean data (so your analysis finds something):
  * higher audience ratings -> higher revenue-to-budget ratio
  * Horror/Animation/Sci-Fi/Adventure give better ROI; Drama/Documentary worse
  * summer (May-Jul) and holiday (Nov-Dec) releases earn more; Jan/Feb/Sep less
  * returns diminish for budgets above roughly $80M
  * major studios spend more and earn slightly better ratios
  * better directors get higher ratings; star power lifts revenue
"""
import os

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
N_MOVIES = 5000
N_DIRECTORS = 600
N_ACTORS = 1500
CAST_PER_MOVIE = 3
START_YEAR, END_YEAR = 2000, 2025

RAW_DIR = os.path.join("data", "raw")
META_DIR = os.path.join("data", "meta")

# genre: (median budget in USD millions, log-ROI offset, rating offset, share of movies)
GENRES = {
    "Action": (45, 0.15, -0.1, 0.12),
    "Adventure": (60, 0.25, 0.0, 0.06),
    "Animation": (70, 0.35, 0.3, 0.04),
    "Comedy": (25, 0.10, -0.1, 0.16),
    "Crime": (22, 0.00, 0.1, 0.05),
    "Documentary": (3, -0.15, 0.5, 0.01),
    "Drama": (18, -0.15, 0.3, 0.18),
    "Family": (40, 0.20, 0.0, 0.03),
    "Fantasy": (55, 0.20, 0.0, 0.03),
    "Horror": (10, 0.45, -0.3, 0.07),
    "Mystery": (20, 0.05, 0.1, 0.03),
    "Romance": (15, 0.00, 0.0, 0.07),
    "Sci-Fi": (65, 0.20, 0.0, 0.06),
    "Thriller": (28, 0.05, 0.0, 0.09),
}

MONTH_WEIGHT = [0.06, 0.06, 0.08, 0.08, 0.09, 0.10, 0.10, 0.08, 0.06, 0.08, 0.10, 0.11]
MONTH_ROI = {1: -0.12, 2: -0.08, 3: 0.0, 4: 0.0, 5: 0.15, 6: 0.20, 7: 0.18,
             8: 0.0, 9: -0.12, 10: 0.0, 11: 0.12, 12: 0.18}

TIER_BUDGET = {"Major": 1.7, "Mid": 1.0, "Indie": 0.45}

LANGUAGES = ["English", "Hindi", "Spanish", "French", "Korean", "Japanese", "German", "Mandarin"]
LANG_P = [0.72, 0.08, 0.05, 0.04, 0.03, 0.03, 0.02, 0.03]
LANG_CODE = {"English": "en", "Hindi": "hi", "Spanish": "es", "French": "fr",
             "Korean": "ko", "Japanese": "ja", "German": "de", "Mandarin": "zh"}

COUNTRIES = ["United States", "United Kingdom", "India", "France", "Canada",
             "South Korea", "Japan", "Germany", "Australia", "Spain"]
COUNTRY_P = [0.45, 0.12, 0.12, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03]

FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Sofia", "Rohan", "Elena", "Noah", "Priya", "Lucas", "Amara",
    "Kenji", "Isabel", "Omar", "Chloe", "Arjun", "Hana", "Mateo", "Zara", "Ethan", "Leila",
    "Dev", "Nora", "Felix", "Anika", "Oliver", "Mei", "Tariq", "Clara", "Ishaan", "Julia",
    "Samir", "Lena", "Victor", "Naomi", "Karan", "Alice", "Diego", "Riya", "Henry", "Yuki",
    "Ravi", "Eva", "Jonas", "Tara", "Marco", "Ines", "Kabir", "Ruth", "Adam", "Sana",
]
LAST_NAMES = [
    "Sharma", "Mercer", "Okafor", "Tanaka", "Silva", "Novak", "Rao", "Hughes", "Costa", "Kim",
    "Verma", "Bennett", "Haddad", "Lindqvist", "Mehta", "Reyes", "Fischer", "Nair", "Walker", "Ito",
    "Kapoor", "Dubois", "Ahmed", "Morgan", "Iyer", "Rossi", "Park", "Gupta", "Larsen", "Santos",
    "Khan", "Hayes", "Petrov", "Joshi", "Moreau", "Cohen", "Bose", "Navarro", "Clarke", "Singh",
    "Weber", "Das", "Ortiz", "Yamada", "Patel", "Brooks", "Roy", "Lopez", "Chen", "Malik",
]
TITLE_ADJ = [
    "Silent", "Broken", "Crimson", "Hidden", "Last", "Golden", "Midnight", "Wild", "Fallen", "Burning",
    "Frozen", "Lost", "Secret", "Distant", "Savage", "Hollow", "Electric", "Quiet", "Final", "Endless",
    "Rising", "Shattered", "Velvet", "Iron", "Pale", "Restless", "Bitter", "Neon", "Forgotten", "Ghost",
]
TITLE_NOUN = [
    "Harbor", "Kingdom", "River", "Echo", "Garden", "Empire", "Horizon", "Letter", "Storm", "Mirror",
    "Island", "Promise", "Highway", "Shadow", "Crown", "Signal", "Orchard", "Frontier", "Voyage", "Lantern",
    "Season", "Tower", "Memory", "Runner", "Valley", "Bridge", "Whisper", "Engine", "Harvest", "Compass",
    "Ocean", "Verdict", "Canyon", "Station", "Fortune", "Meadow", "Archive", "Rebellion", "Summit", "Carnival",
]
STUDIO_PREFIX = ["Apex", "Northlight", "Silverline", "Redwood", "Blue Harbor",
                 "Granite Peak", "Golden Ridge", "Meridian", "Ironwood", "Starfall"]
STUDIO_SUFFIX = ["Pictures", "Studios", "Films", "Entertainment"]

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
issues = []   # (table, column, issue, rows_affected)
used = {}     # (table, column) -> row positions already modified (no double-hits)


def norm(weights):
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def make_names(n):
    picks = rng.choice(len(FIRST_NAMES) * len(LAST_NAMES), size=n, replace=False)
    return [f"{FIRST_NAMES[p // len(LAST_NAMES)]} {LAST_NAMES[p % len(LAST_NAMES)]}" for p in picks]


def make_titles(years):
    titles, seen = [], set()
    for y in years:
        while True:
            adj = TITLE_ADJ[rng.integers(len(TITLE_ADJ))]
            noun = TITLE_NOUN[rng.integers(len(TITLE_NOUN))]
            noun2 = TITLE_NOUN[rng.integers(len(TITLE_NOUN))]
            pattern = rng.integers(3)
            if pattern == 0:
                t = f"The {adj} {noun}"
            elif pattern == 1:
                t = f"{adj} {noun}"
            else:
                t = f"{noun} of {noun2}"
            if (t, y) not in seen:      # (title, year) is unique in the clean data
                seen.add((t, y))
                titles.append(t)
                break
    return titles


# --------------------------------------------------------------------------
# 1. Clean data with built-in relationships
# --------------------------------------------------------------------------
def build_clean_tables():
    # ---- people -----------------------------------------------------------
    names = make_names(N_DIRECTORS + N_ACTORS)
    directors = pd.DataFrame({
        "director_id": np.arange(1, N_DIRECTORS + 1),
        "director_name": names[:N_DIRECTORS],
        "country": rng.choice(COUNTRIES, size=N_DIRECTORS, p=norm(COUNTRY_P)),
        "debut_year": rng.integers(1985, 2021, N_DIRECTORS),
    })
    dir_skill = rng.normal(0, 1, N_DIRECTORS)
    dir_p = norm(rng.lognormal(0, 0.9, N_DIRECTORS))

    actors = pd.DataFrame({
        "actor_id": np.arange(1, N_ACTORS + 1),
        "actor_name": names[N_DIRECTORS:],
        "birth_year": rng.integers(1950, 2005, N_ACTORS),
    })
    star_power = rng.normal(0, 1, N_ACTORS)
    actor_p = norm(np.exp(0.9 * star_power))      # stars get cast more often

    # ---- studios ----------------------------------------------------------
    combos = [f"{p} {s}" for p in STUDIO_PREFIX for s in STUDIO_SUFFIX]
    studio_names = [combos[i] for i in rng.permutation(len(combos))]
    n_studios = len(studio_names)
    studio_type = np.array(["Major"] * 6 + ["Mid"] * 14 + ["Indie"] * 20)
    studios = pd.DataFrame({
        "studio_id": np.arange(1, n_studios + 1),
        "studio_name": studio_names,
        "studio_type": studio_type,
        "country": rng.choice(COUNTRIES, size=n_studios, p=norm(COUNTRY_P)),
        "founded_year": rng.integers(1920, 2016, n_studios),
    })
    studio_p = norm(np.where(studio_type == "Major", 10, np.where(studio_type == "Mid", 3, 1)))

    # ---- movies -----------------------------------------------------------
    n = N_MOVIES
    genre_names = list(GENRES)
    genre_p = norm([GENRES[g][3] for g in genre_names])
    genre_lists = []
    for _ in range(n):
        k = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))
        genre_lists.append([str(g) for g in rng.choice(genre_names, size=k, replace=False, p=genre_p)])
    primary = np.array([g[0] for g in genre_lists])

    studio_idx = rng.choice(n_studios, size=n, p=studio_p)
    director_idx = rng.choice(N_DIRECTORS, size=n, p=dir_p)
    cast_idx = np.array([rng.choice(N_ACTORS, size=CAST_PER_MOVIE, replace=False, p=actor_p)
                         for _ in range(n)])

    years = rng.integers(START_YEAR, END_YEAR + 1, n)
    months = rng.choice(np.arange(1, 13), size=n, p=norm(MONTH_WEIGHT))
    days = rng.integers(1, 29, n)
    release = pd.to_datetime(pd.DataFrame({"year": years, "month": months, "day": days}))

    median_budget = np.array([GENRES[g][0] for g in primary]) * 1e6
    tier_mult = np.array([TIER_BUDGET[t] for t in studio_type[studio_idx]])
    budget = median_budget * tier_mult * np.exp(rng.normal(0, 0.6, n))
    budget = np.round(np.clip(budget, 150_000, 400_000_000), -4).astype(np.int64)

    roi_offset = np.array([np.mean([GENRES[g][1] for g in gl]) for gl in genre_lists])
    rating_offset = np.array([np.mean([GENRES[g][2] for g in gl]) for gl in genre_lists])

    rating = np.clip(6.2 + 0.45 * dir_skill[director_idx] + rating_offset + rng.normal(0, 0.8, n), 1.5, 9.8)
    rating = np.round(rating, 1)
    critic = np.clip(np.round(10 * rating + rng.normal(0, 9, n)), 5, 99).astype(np.int64)

    star = star_power[cast_idx].mean(axis=1)
    month_effect = np.array([MONTH_ROI[m] for m in months])
    log_ratio = (0.40 + roi_offset + 0.22 * (rating - 6.2) + month_effect + 0.12 * star
                 + 0.15 * (studio_type[studio_idx] == "Major")
                 - 0.20 * np.maximum(0, np.log(budget / 80e6))     # diminishing returns
                 + rng.normal(0, 0.55, n))
    revenue = np.maximum(10_000, np.round(budget * np.exp(log_ratio), -4)).astype(np.int64)

    votes = np.clip(np.exp(rng.normal(8.0 + 0.25 * np.log(budget / 1e6), 1.0)), 25, 800_000).astype(np.int64)
    runtime = np.clip(rng.normal(108, 16, n) - np.where(primary == "Documentary", 15, 0), 70, 200)
    runtime = np.round(runtime).astype(np.int64)
    language = rng.choice(LANGUAGES, size=n, p=norm(LANG_P))

    movies = pd.DataFrame({
        "movie_id": np.arange(1, n + 1),
        "title": make_titles(years),
        "release_date": release.dt.strftime("%Y-%m-%d").to_numpy(),
        "genre": ["|".join(g) for g in genre_lists],
        "budget": budget,
        "revenue": revenue,
        "audience_rating": rating,
        "critic_rating": critic,
        "vote_count": votes,
        "runtime_min": runtime,
        "language": language,
        "director_id": director_idx + 1,
        "studio_id": studio_idx + 1,
    })
    movie_cast = pd.DataFrame({
        "movie_id": np.repeat(movies["movie_id"].to_numpy(), CAST_PER_MOVIE),
        "actor_id": cast_idx.ravel() + 1,
        "billing_order": np.tile(np.arange(1, CAST_PER_MOVIE + 1), n),
    })
    return {"movies": movies, "directors": directors, "studios": studios,
            "actors": actors, "movie_cast": movie_cast}


# --------------------------------------------------------------------------
# 2. Data-quality problem injection
# --------------------------------------------------------------------------
def eligible(df, table, col, mask=None):
    """Row positions that still hold an untouched, non-null value in `col`."""
    ok = df[col].notna().to_numpy(copy=True)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    taken = used.setdefault((table, col), set())
    if taken:
        ok[list(taken)] = False
    return np.flatnonzero(ok)


def inject(df, table, col, issue, frac, fn, mask=None):
    """Modify ~frac of the table's rows in `col` using fn(values, positions) -> new values."""
    pool = eligible(df, table, col, mask)
    n = min(int(round(frac * len(df))), len(pool))
    if n == 0:
        return
    idx = rng.choice(pool, size=n, replace=False)
    used[(table, col)].update(idx.tolist())
    new_vals = list(fn(df.loc[idx, col], idx))
    df.loc[idx, col] = pd.Series(new_vals, index=idx, dtype=object)
    issues.append((table, col, issue, n))


def add_exact_duplicates(df, table, frac):
    n = int(round(frac * len(df)))
    dup = df.iloc[rng.choice(len(df), size=n, replace=False)]
    issues.append((table, "(whole row)", "exact duplicate rows", n))
    return pd.concat([df, dup], ignore_index=True)


def shuffle(df):
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def missing(idx_values, idx):
    return [np.nan] * len(idx)


def country_variant(s, idx):
    out = []
    for v in s:
        if v == "United States":
            out.append(str(rng.choice(["USA", "U.S.", "us", "United States "])))
        else:
            out.append(str(rng.choice([v.upper(), v.lower(), v + " "])))
    return out


def messy_name(s, idx):
    return [f" {v} " if rng.random() < 0.5 else v.upper() for v in s]


def corrupt_movies(movies):
    t = "movies"
    df = movies.astype(object)

    # ---- invalid values ---------------------------------------------------
    inject(df, t, "budget", "zero budget", 0.010, lambda s, i: [0] * len(i))
    inject(df, t, "budget", "negative budget", 0.003, lambda s, i: [-int(v) for v in s])
    inject(df, t, "revenue", "zero revenue", 0.020, lambda s, i: [0] * len(i))
    inject(df, t, "revenue", "negative revenue", 0.003, lambda s, i: [-int(v) for v in s])
    inject(df, t, "audience_rating", "rating on wrong scale (>10, i.e. x10)", 0.005,
           lambda s, i: [round(float(v) * 10, 1) for v in s])
    inject(df, t, "audience_rating", "negative rating (-1 sentinel)", 0.002,
           lambda s, i: [-1.0] * len(i))
    inject(df, t, "release_date", "future release date (2031-2099)", 0.003,
           lambda s, i: [f"{int(rng.integers(2031, 2100))}-{v[5:]}" for v in s])
    inject(df, t, "release_date", "impossible calendar date", 0.003,
           lambda s, i: [f"{v[:4]}-02-30" if rng.random() < 0.5 else f"{v[:4]}-13-{v[8:]}" for v in s])
    inject(df, t, "runtime_min", "implausible runtime (0, 650 or 999)", 0.004,
           lambda s, i: [int(rng.choice([0, 650, 999])) for _ in i])
    inject(df, t, "vote_count", "negative vote count", 0.002, lambda s, i: [-int(v) for v in s])
    inject(df, t, "director_id", "orphan foreign key (no such director)", 0.008,
           lambda s, i: [int(rng.integers(N_DIRECTORS + 1, 1000)) for _ in i])

    # ---- inconsistent types / formats -------------------------------------
    inject(df, t, "budget", "placeholder text (N/A, unknown, -)", 0.010,
           lambda s, i: [str(rng.choice(["N/A", "unknown", "-"])) for _ in i])
    inject(df, t, "budget", "currency string, e.g. $12,500,000", 0.030,
           lambda s, i: [f"${int(v):,}" for v in s])
    inject(df, t, "budget", "shorthand millions, e.g. 12.5M", 0.010,
           lambda s, i: [f"{int(v) / 1e6:.1f}M" for v in s])
    inject(df, t, "revenue", "placeholder text (-, TBD)", 0.005,
           lambda s, i: [str(rng.choice(["-", "TBD"])) for _ in i])
    inject(df, t, "revenue", "currency string, e.g. $98,000,000", 0.030,
           lambda s, i: [f"${int(v):,}" for v in s])
    inject(df, t, "release_date", "date format DD/MM/YYYY", 0.080,
           lambda s, i: [pd.Timestamp(v).strftime("%d/%m/%Y") for v in s])
    inject(df, t, "release_date", "date format 'Mar 05, 2019'", 0.040,
           lambda s, i: [pd.Timestamp(v).strftime("%b %d, %Y") for v in s])

    # ---- inconsistent text --------------------------------------------------
    sci_fi = df["genre"].astype(str).str.contains("Sci-Fi", regex=False).to_numpy()
    inject(df, t, "genre", "Sci-Fi spelled 'Science Fiction' or 'SciFi'", 0.040,
           lambda s, i: [v.replace("Sci-Fi", str(rng.choice(["Science Fiction", "SciFi"]))) for v in s],
           mask=sci_fi)
    multi = df["genre"].astype(str).str.contains("|", regex=False).to_numpy()
    inject(df, t, "genre", "different separator (comma, slash, semicolon)", 0.050,
           lambda s, i: [v.replace("|", str(rng.choice([", ", "/", "; "]))) for v in s], mask=multi)
    inject(df, t, "genre", "inconsistent casing (lower/UPPER)", 0.060,
           lambda s, i: [v.lower() if rng.random() < 0.5 else v.upper() for v in s])
    inject(df, t, "genre", "leading/trailing spaces", 0.030, lambda s, i: [f"  {v} " for v in s])
    inject(df, t, "language", "language codes / casing / spaces (en, ENGLISH, 'english ')", 0.070,
           lambda s, i: [str(rng.choice([LANG_CODE[v], v.upper(), v.lower() + " "])) for v in s])
    inject(df, t, "title", "leading/trailing spaces", 0.020, lambda s, i: [f" {v} " for v in s])
    inject(df, t, "title", "ALL CAPS or all lowercase", 0.020,
           lambda s, i: [v.upper() if rng.random() < 0.5 else v.lower() for v in s])

    # ---- missing values (blank cells) ---------------------------------------
    for col, frac in [("budget", 0.08), ("revenue", 0.05), ("audience_rating", 0.03),
                      ("genre", 0.02), ("release_date", 0.01), ("runtime_min", 0.03),
                      ("vote_count", 0.02), ("language", 0.02), ("studio_id", 0.015)]:
        inject(df, t, col, "missing value", frac, missing)
    inject(df, t, "critic_rating", "missing value (optional field, high rate)", 0.25, missing)

    # ---- duplicates ---------------------------------------------------------
    df = add_exact_duplicates(df, t, 0.03)
    n_near = int(round(0.01 * N_MOVIES))
    near = df.iloc[rng.choice(N_MOVIES, size=n_near, replace=False)].copy()
    near["movie_id"] = np.arange(N_MOVIES + 1, N_MOVIES + 1 + n_near)     # new id, same movie
    near["title"] = [v.upper() if rng.random() < 0.5 else f" {v} " for v in near["title"]]
    issues.append((t, "title/movie_id", "near-duplicate movies (same movie, new id, altered title)", n_near))
    df = pd.concat([df, near], ignore_index=True)
    return shuffle(df)


def corrupt_directors(directors):
    t = "directors"
    df = directors.astype(object)
    inject(df, t, "debut_year", "implausible debut year (1850 or 2040)", 0.010,
           lambda s, i: [int(rng.choice([1850, 2040])) for _ in i])
    inject(df, t, "director_name", "extra spaces / UPPER CASE", 0.030, messy_name)
    inject(df, t, "country", "inconsistent country spelling", 0.100, country_variant)
    inject(df, t, "country", "missing value", 0.030, missing)
    df = add_exact_duplicates(df, t, 0.01)
    return shuffle(df)


def corrupt_studios(studios):
    t = "studios"
    df = studios.astype(object)
    inject(df, t, "studio_name", "extra spaces / UPPER CASE", 0.100, messy_name)
    inject(df, t, "country", "inconsistent country spelling", 0.100, country_variant)
    inject(df, t, "founded_year", "missing value", 0.050, missing)
    return df


def corrupt_actors(actors):
    t = "actors"
    df = actors.astype(object)
    inject(df, t, "birth_year", "implausible birth year (1800 or 2030)", 0.005,
           lambda s, i: [int(rng.choice([1800, 2030])) for _ in i])
    inject(df, t, "actor_name", "extra spaces / UPPER CASE", 0.030, messy_name)
    inject(df, t, "birth_year", "missing value", 0.040, missing)
    return df


def corrupt_movie_cast(cast):
    t = "movie_cast"
    df = cast.astype(object)
    inject(df, t, "billing_order", "invalid billing order (0 or 9)", 0.005,
           lambda s, i: [int(rng.choice([0, 9])) for _ in i])
    inject(df, t, "actor_id", "orphan foreign key (no such actor)", 0.005,
           lambda s, i: [int(rng.integers(N_ACTORS + 1, 2000)) for _ in i])
    df = add_exact_duplicates(df, t, 0.01)
    return shuffle(df)


# --------------------------------------------------------------------------
# 3. Write files
# --------------------------------------------------------------------------
def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    clean = build_clean_tables()
    raw = {
        "movies": corrupt_movies(clean["movies"]),
        "directors": corrupt_directors(clean["directors"]),
        "studios": corrupt_studios(clean["studios"]),
        "actors": corrupt_actors(clean["actors"]),
        "movie_cast": corrupt_movie_cast(clean["movie_cast"]),
    }
    for name, df in raw.items():
        df.to_csv(os.path.join(RAW_DIR, f"{name}.csv"), index=False, encoding="utf-8")
        print(f"{name + '.csv':<16}{len(df):>8,} rows  {df.shape[1]:>2} columns")

    summary = pd.DataFrame(issues, columns=["table", "column", "issue", "rows_affected"])
    summary.to_csv(os.path.join(META_DIR, "injected_issues_summary.csv"), index=False)
    print(f"\nWrote {len(summary)} injected-issue records to "
          f"{os.path.join(META_DIR, 'injected_issues_summary.csv')} (seed={SEED})")


if __name__ == "__main__":
    main()
