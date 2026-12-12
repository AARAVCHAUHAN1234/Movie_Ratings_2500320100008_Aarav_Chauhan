#!/usr/bin/env python3
"""
Data cleaning pipeline: Movie Ratings and Box-Office Analysis
==============================================================
Reads  data/raw/{directors,studios,actors,movies,movie_cast}.csv
Writes data/clean/<same five files>
       data/clean/data_quality_log.csv        (issue, rule_applied, rows_affected)
       data/clean/removed_rows/*.csv          (every row taken out, with the reason in the file name)

Design rules
  * No silent drops. A row is only removed for one of four reasons (exact duplicate,
    near-duplicate, duplicate/missing primary key, orphan row in the cast table).
    Each removal is logged AND the removed rows are saved to data/clean/removed_rows/.
    At the end the script checks: rows in = rows kept + rows removed, for every table.
  * Bad VALUES are set to NULL (blank) and the row is kept. Nothing is imputed.
  * rows_affected counts rows touched by that rule at the moment it runs. One row can
    appear under more than one rule (e.g. a title with spaces AND all caps).
  * Fully deterministic: no randomness, same input -> same output.

Run:  python clean_movie_data.py        (requires pandas, numpy)
"""
import os
import re

import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
REMOVED_DIR = os.path.join(CLEAN_DIR, "removed_rows")

TODAY = pd.Timestamp.today().normalize()
MIN_RELEASE = pd.Timestamp("1900-01-01")

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
          "Family", "Fantasy", "Horror", "Mystery", "Romance", "Sci-Fi", "Thriller"]
GENRE_SYNONYMS = {"science fiction": "Sci-Fi", "scifi": "Sci-Fi", "sci fi": "Sci-Fi"}
GENRE_CANON = {g.lower(): g for g in GENRES}
GENRE_CANON.update(GENRE_SYNONYMS)

LANG_CODE = {"English": "en", "Hindi": "hi", "Spanish": "es", "French": "fr",
             "Korean": "ko", "Japanese": "ja", "German": "de", "Mandarin": "zh"}
LANG_CODES = set(LANG_CODE.values())
LANG_BY_KEY = {name.lower(): name for name in LANG_CODE}
LANG_BY_KEY.update({code: name for name, code in LANG_CODE.items()})

COUNTRIES = ["United States", "United Kingdom", "India", "France", "Canada",
             "South Korea", "Japan", "Germany", "Australia", "Spain"]
COUNTRY_BY_KEY = {c.lower(): c for c in COUNTRIES}
COUNTRY_BY_KEY.update({"usa": "United States", "u.s.": "United States", "us": "United States",
                       "u.s.a.": "United States", "uk": "United Kingdom"})

STUDIO_TYPES = {"major": "Major", "mid": "Mid", "indie": "Indie"}
PLACEHOLDERS = {"n/a", "na", "unknown", "-", "tbd", "none", "null", "?"}

log = []        # (issue, rule_applied, rows_affected)
removed = []    # (table, reason_slug, DataFrame of removed rows)


# --------------------------------------------------------------------------
# Logging and row-removal helpers
# --------------------------------------------------------------------------
def record(issue, rule, n, always=True):
    n = int(n)
    if n or always:
        log.append((issue, rule, n))


def remove_rows(df, mask, table, slug, issue, rule):
    """Take rows out of df, log them, and save them so nothing disappears silently."""
    mask = pd.Series(mask, index=df.index).astype(bool)
    record(issue, rule, mask.sum())
    if mask.any():
        removed.append((table, slug, df[mask].copy()))
    return df[~mask].reset_index(drop=True)


def drop_exact_duplicates(df, t):
    return remove_rows(
        df, df.duplicated(keep="first"), t, "exact_duplicates", f"{t}: exact duplicate rows",
        "Removed repeat copies of fully identical rows (kept the first); removed rows saved to removed_rows/.")


def check_primary_key(df, t, col):
    """Key must be a whole number and unique; the lowest-position row wins on a clash."""
    num = pd.to_numeric(df[col], errors="coerce")
    df = remove_rows(
        df, num.isna(), t, "missing_key", f"{t}.{col}: missing or non-numeric ID",
        "Removed (a row with no usable ID cannot be linked to other tables); saved to removed_rows/.")
    df[col] = pd.to_numeric(df[col]).astype("Int64")
    df = df.sort_values(col, kind="stable").reset_index(drop=True)
    return remove_rows(
        df, df[col].duplicated(keep="first"), t, "duplicate_key", f"{t}.{col}: same ID on different rows",
        "Kept the first row for each ID, removed the rest; saved to removed_rows/.")


def strip_text(df, t, col):
    s = df[col]
    changed = s.notna() & (s != s.str.strip())
    record(f"{t}.{col}: leading/trailing spaces", "Trimmed spaces from both ends of the text.", changed.sum())
    df[col] = s.str.strip().replace("", np.nan)


def to_int_range(df, t, col, lo, hi, label):
    """Read as a whole number; values that are non-numeric or outside lo..hi become NULL."""
    num = pd.to_numeric(df[col], errors="coerce")
    nonnum = df[col].notna() & num.isna()
    bad = num.notna() & ((num < lo) | (num > hi))
    record(f"{t}.{col}: non-numeric text", "Set to NULL (cannot be read as a number); row kept.",
           nonnum.sum(), always=False)
    record(f"{t}.{col}: {label}", f"Set to NULL (valid range is {lo}-{hi}); row kept.", bad.sum())
    num[bad] = np.nan
    df[col] = num.round().astype("Int64")


def smart_title(text):
    return re.sub(r"\bOf\b", "of", text.title())


# --------------------------------------------------------------------------
# Column-specific cleaners
# --------------------------------------------------------------------------
def clean_person_or_company_name(df, t, col):
    strip_text(df, t, col)
    s = df[col]
    caps = s.notna() & (s == s.str.upper()) & (s != s.str.lower())
    df.loc[caps, col] = s[caps].str.title()
    record(f"{t}.{col}: ALL CAPS text", "Converted to Title Case.", caps.sum())


def clean_country(df, t):
    strip_text(df, t, "country")
    raw = df["country"]
    mapped = raw.str.lower().map(COUNTRY_BY_KEY)
    changed = raw.notna() & mapped.notna() & (raw != mapped)
    unknown = raw.notna() & mapped.isna()
    record(f"{t}.country: inconsistent spelling/casing (USA, U.S., us, UK ...)",
           "Mapped to one standard country name.", changed.sum())
    record(f"{t}.country: unrecognised country", "Left unchanged for manual review.", unknown.sum(), always=False)
    df["country"] = mapped.where(mapped.notna(), raw)


def clean_money(df, t, col):
    s = df[col]
    txt = s.str.strip()
    placeholder = txt.str.lower().isin(PLACEHOLDERS)
    cur = txt.str.match(r"^\$\s?[\d,]+(?:\.\d+)?$", na=False)
    mil = txt.str.match(r"^\d+(?:\.\d+)?\s?[Mm]$", na=False)
    num = pd.to_numeric(txt.where(~(placeholder | cur | mil)), errors="coerce")
    num[cur] = pd.to_numeric(txt[cur].str.replace(r"[$,\s]", "", regex=True), errors="coerce")
    num[mil] = pd.to_numeric(txt[mil].str.replace(r"[Mm\s]", "", regex=True), errors="coerce") * 1_000_000
    unreadable = s.notna() & ~placeholder & num.isna()
    zero, neg = num == 0, num < 0
    record(f"{t}.{col}: placeholder text (N/A, unknown, -, TBD)", "Set to NULL; row kept.", placeholder.sum())
    record(f"{t}.{col}: currency string like $12,500,000", "Stripped $ and commas and stored as a whole number.", cur.sum())
    record(f"{t}.{col}: shorthand like 12.5M", "Converted to full amount (x 1,000,000); precision is limited to the shorthand.", mil.sum())
    record(f"{t}.{col}: unreadable text", "Set to NULL; row kept.", unreadable.sum(), always=False)
    record(f"{t}.{col}: zero value", "Set to NULL (a zero amount is treated as unknown, not a real value); row kept.", zero.sum())
    record(f"{t}.{col}: negative value", "Set to NULL (cannot tell whether it is a sign error); row kept.", neg.sum())
    num[zero | neg] = np.nan
    df[col] = num.round().astype("Int64")


def clean_release_date(df, t):
    """Parse the three formats found in the data; returns (raw text, parsed dates)."""
    raw = df["release_date"].copy()
    iso = raw.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    dmy = raw.str.match(r"^\d{2}/\d{2}/\d{4}$", na=False)
    mon = raw.str.match(r"^[A-Za-z]{3} \d{1,2}, \d{4}$", na=False)
    parsed = (pd.to_datetime(raw.where(iso), format="%Y-%m-%d", errors="coerce")
              .fillna(pd.to_datetime(raw.where(dmy), format="%d/%m/%Y", errors="coerce"))
              .fillna(pd.to_datetime(raw.where(mon), format="%b %d, %Y", errors="coerce")))
    recognised = iso | dmy | mon
    record(f"{t}.release_date: format DD/MM/YYYY", "Converted to YYYY-MM-DD (day-first assumed).", (dmy & parsed.notna()).sum())
    record(f"{t}.release_date: format like 'Mar 05, 2019'", "Converted to YYYY-MM-DD.", (mon & parsed.notna()).sum())
    record(f"{t}.release_date: impossible calendar date (e.g. 30 Feb, month 13)",
           "Set to NULL; row kept.", (recognised & parsed.isna()).sum())
    record(f"{t}.release_date: unrecognised format", "Set to NULL; row kept.",
           (raw.notna() & ~recognised).sum(), always=False)
    future = parsed.notna() & (parsed > TODAY)
    old = parsed.notna() & (parsed < MIN_RELEASE)
    record(f"{t}.release_date: date in the future", "Set to NULL (a release cannot be after today); row kept.", future.sum())
    record(f"{t}.release_date: date before 1900", "Set to NULL; row kept.", old.sum(), always=False)
    parsed[future | old] = pd.NaT
    df["release_date"] = parsed.dt.strftime("%Y-%m-%d")
    return raw, parsed


def clean_genre(df, t):
    raw = df["genre"]
    sep = raw.notna() & raw.str.contains(r"[,/;]", regex=True, na=False)
    new_vals, syn, case, unk = [], [], [], []
    for v in raw:
        if pd.isna(v):
            new_vals.append(np.nan); syn.append(False); case.append(False); unk.append(False)
            continue
        out, is_syn, is_case, is_unk = [], False, False, False
        for tk in (x.strip() for x in re.split(r"[|,/;]", v)):
            if not tk:
                continue
            key = tk.lower()
            if key not in GENRE_CANON:
                is_unk = True
                continue
            canon = GENRE_CANON[key]
            if key in GENRE_SYNONYMS:
                is_syn = True
            elif tk != canon:
                is_case = True
            if canon not in out:
                out.append(canon)
        new_vals.append("|".join(out) if out else np.nan)
        syn.append(is_syn); case.append(is_case); unk.append(is_unk)
    record(f"{t}.genre: separator other than '|' (comma, slash, semicolon)", "Replaced with '|'.", sum(sep))
    record(f"{t}.genre: 'Science Fiction' / 'SciFi' spelling", "Standardised to 'Sci-Fi'.", sum(syn))
    record(f"{t}.genre: inconsistent casing (lower/UPPER)", "Standardised to the official genre spelling (e.g. 'Action').", sum(case))
    record(f"{t}.genre: genre not in the allowed list", "Removed that genre token only; the row is kept.", sum(unk), always=False)
    df["genre"] = new_vals


def clean_language(df, t):
    raw = df["language"]
    key = raw.str.lower()
    mapped = key.map(LANG_BY_KEY)
    is_code = raw.notna() & key.isin(LANG_CODES)
    case = raw.notna() & mapped.notna() & ~is_code & (raw != mapped)
    unknown = raw.notna() & mapped.isna()
    record(f"{t}.language: ISO code instead of name (en, hi ...)", "Replaced with the full language name.", is_code.sum())
    record(f"{t}.language: inconsistent casing (ENGLISH, english)", "Standardised to Title Case full name.", case.sum())
    record(f"{t}.language: unrecognised language", "Left unchanged for manual review.", unknown.sum(), always=False)
    df["language"] = mapped.where(mapped.notna(), raw)


def clean_audience_rating(df, t):
    a = pd.to_numeric(df["audience_rating"], errors="coerce")
    nonnum = df["audience_rating"].notna() & a.isna()
    scaled = a.notna() & (a > 10) & (a <= 100)
    record(f"{t}.audience_rating: non-numeric text", "Set to NULL; row kept.", nonnum.sum(), always=False)
    record(f"{t}.audience_rating: value above 10 (looks like a 0-100 score)",
           "Divided by 10 when the value is between 10 and 100; row kept.", scaled.sum())
    a[scaled] = a[scaled] / 10
    bad = a.notna() & ((a < 0) | (a > 10))
    record(f"{t}.audience_rating: negative value or above 100", "Set to NULL; row kept.", bad.sum())
    a[bad] = np.nan
    df["audience_rating"] = a.round(1)


def check_foreign_key(df, t, col, valid_ids, parent):
    num = pd.to_numeric(df[col], errors="coerce")
    orphan = num.notna() & ~num.isin(valid_ids)
    record(f"{t}.{col}: no matching row in {parent} (orphan foreign key)",
           "Set to NULL so the movie's other data is kept; row kept.", orphan.sum())
    num[orphan] = np.nan
    df[col] = num.astype("Int64")


# --------------------------------------------------------------------------
# One cleaner per table
# --------------------------------------------------------------------------
def clean_directors(df):
    t = "directors"
    df = drop_exact_duplicates(df, t)
    df = check_primary_key(df, t, "director_id")
    clean_person_or_company_name(df, t, "director_name")
    clean_country(df, t)
    to_int_range(df, t, "debut_year", 1985, 2025, "implausible debut year")
    return df


def clean_studios(df):
    t = "studios"
    df = drop_exact_duplicates(df, t)
    df = check_primary_key(df, t, "studio_id")
    clean_person_or_company_name(df, t, "studio_name")
    strip_text(df, t, "studio_type")
    mapped = df["studio_type"].str.lower().map(STUDIO_TYPES)
    record(f"{t}.studio_type: value not Major/Mid/Indie", "Set to NULL; row kept.",
           (df["studio_type"].notna() & mapped.isna()).sum(), always=False)
    df["studio_type"] = mapped
    clean_country(df, t)
    to_int_range(df, t, "founded_year", 1900, 2025, "implausible founding year")
    return df


def clean_actors(df):
    t = "actors"
    df = drop_exact_duplicates(df, t)
    df = check_primary_key(df, t, "actor_id")
    clean_person_or_company_name(df, t, "actor_name")
    to_int_range(df, t, "birth_year", 1900, 2010, "implausible birth year")
    return df


def clean_movies(df, director_ids, studio_ids):
    t = "movies"
    df = drop_exact_duplicates(df, t)
    df = check_primary_key(df, t, "movie_id")

    # title text
    strip_text(df, t, "title")
    s = df["title"]
    shouting = s.notna() & ((s == s.str.upper()) | (s == s.str.lower()))
    df.loc[shouting, "title"] = s[shouting].map(smart_title)
    record(f"{t}.title: ALL CAPS or all lowercase", "Converted to Title Case.", shouting.sum())

    # dates, then near-duplicates (need clean title + parsed date)
    raw_date, parsed = clean_release_date(df, t)
    title_key = df["title"].str.lower().str.replace(r"\s+", " ", regex=True)
    when = parsed.dt.year.astype("Int64").astype("string").fillna("raw:" + raw_date.fillna(""))
    eligible = df["title"].notna() & raw_date.notna()
    probe = pd.DataFrame({"t": title_key, "w": when})[eligible]
    dup = probe.duplicated(keep="first")
    near = pd.Series(False, index=df.index)
    near[dup[dup].index] = True
    df = remove_rows(
        df, near, t, "near_duplicates", f"{t}: same movie under a different ID (near-duplicate)",
        "Same title (ignoring case/spaces) in the same release year = one movie; kept the lowest ID, saved the rest to removed_rows/.")

    # categorical text
    strip_text(df, t, "genre")
    clean_genre(df, t)
    strip_text(df, t, "language")
    clean_language(df, t)

    # numbers
    clean_money(df, t, "budget")
    clean_money(df, t, "revenue")
    clean_audience_rating(df, t)
    to_int_range(df, t, "critic_rating", 0, 100, "critic rating outside 0-100")
    to_int_range(df, t, "vote_count", 0, 10**9, "negative vote count")
    to_int_range(df, t, "runtime_min", 60, 240, "implausible runtime")

    # foreign keys
    check_foreign_key(df, t, "director_id", director_ids, "directors")
    check_foreign_key(df, t, "studio_id", studio_ids, "studios")

    # missing values are reported, never filled in or dropped
    key_cols = ["budget", "revenue", "audience_rating", "genre", "release_date"]
    for c in key_cols:
        record(f"{t}.{c}: NULL values remaining after cleaning",
               "Kept as NULL (no imputation); the row stays in the file.", df[c].isna().sum())
    df["analysis_ready"] = df[key_cols].notna().all(axis=1)
    record(f"{t}: rows missing at least one key field",
           "Kept; flagged analysis_ready = False so they can be excluded from analysis explicitly.",
           (~df["analysis_ready"]).sum())
    return df


def clean_movie_cast(df, movie_ids, actor_ids):
    t = "movie_cast"
    df = drop_exact_duplicates(df, t)
    for col in ("movie_id", "actor_id"):
        num = pd.to_numeric(df[col], errors="coerce")
        df = remove_rows(df, num.isna(), t, f"missing_{col}", f"{t}.{col}: missing or non-numeric",
                         "Removed (the link cannot be used); saved to removed_rows/.")
        df[col] = pd.to_numeric(df[col]).astype("Int64")
    to_int_range(df, t, "billing_order", 1, 3, "invalid billing order")
    df = remove_rows(
        df, df.duplicated(subset=["movie_id", "actor_id"], keep="first"), t, "repeat_pair",
        f"{t}: same actor listed twice for one movie", "Kept the first row for each movie/actor pair; saved the rest to removed_rows/.")
    df = remove_rows(
        df, ~df["movie_id"].isin(movie_ids), t, "orphan_movie", f"{t}.movie_id: no matching row in movies",
        "Removed (cast entry for a movie that does not exist); saved to removed_rows/.")
    df = remove_rows(
        df, ~df["actor_id"].isin(actor_ids), t, "orphan_actor", f"{t}.actor_id: no matching row in actors",
        "Removed (cast entry for an actor that does not exist); saved to removed_rows/.")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def read_raw(name):
    """Read everything as text; only truly empty cells become NULL ('N/A' stays visible to be logged)."""
    path = os.path.join(RAW_DIR, f"{name}.csv")
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def main():
    os.makedirs(REMOVED_DIR, exist_ok=True)
    for f in os.listdir(REMOVED_DIR):          # clear files from a previous run
        if f.endswith(".csv"):
            os.remove(os.path.join(REMOVED_DIR, f))

    raw = {n: read_raw(n) for n in ["directors", "studios", "actors", "movies", "movie_cast"]}
    rows_in = {n: len(d) for n, d in raw.items()}

    clean = {}
    clean["directors"] = clean_directors(raw["directors"])
    clean["studios"] = clean_studios(raw["studios"])
    clean["actors"] = clean_actors(raw["actors"])
    clean["movies"] = clean_movies(raw["movies"],
                                   clean["directors"]["director_id"].dropna().astype(int).tolist(),
                                   clean["studios"]["studio_id"].dropna().astype(int).tolist())
    clean["movie_cast"] = clean_movie_cast(raw["movie_cast"],
                                           clean["movies"]["movie_id"].dropna().astype(int).tolist(),
                                           clean["actors"]["actor_id"].dropna().astype(int).tolist())

    for name, df in clean.items():
        df.to_csv(os.path.join(CLEAN_DIR, f"{name}.csv"), index=False, encoding="utf-8")
    for table, slug, rows in removed:
        rows.to_csv(os.path.join(REMOVED_DIR, f"{table}__{slug}.csv"), index=False, encoding="utf-8")
    pd.DataFrame(log, columns=["issue", "rule_applied", "rows_affected"]).to_csv(
        os.path.join(CLEAN_DIR, "data_quality_log.csv"), index=False, encoding="utf-8")

    # row reconciliation: every input row is either kept or saved in removed_rows/
    print(f"{'table':<12}{'rows in':>9}{'removed':>9}{'rows out':>10}")
    for name in raw:
        n_removed = sum(len(d) for t, _, d in removed if t == name)
        n_out = len(clean[name])
        assert rows_in[name] == n_out + n_removed, f"Row count mismatch in {name}"
        print(f"{name:<12}{rows_in[name]:>9,}{n_removed:>9,}{n_out:>10,}")

    m = clean["movies"]
    print(f"\nmovies flagged analysis_ready: {m['analysis_ready'].mean():.1%} "
          f"({int(m['analysis_ready'].sum()):,} of {len(m):,} rows have every key field)")
    print(f"Wrote {len(log)} rules to {os.path.join(CLEAN_DIR, 'data_quality_log.csv')}")


if __name__ == "__main__":
    main()
