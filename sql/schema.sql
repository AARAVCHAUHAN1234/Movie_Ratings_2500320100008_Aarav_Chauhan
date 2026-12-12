-- =====================================================================
-- Star schema: Movie Ratings and Box-Office Analysis   (SQLite)
-- Grain of the fact table: ONE ROW PER MOVIE.
-- Run with:  sqlite3 movies.db < star_schema_sqlite.sql
-- =====================================================================
PRAGMA foreign_keys = ON;      -- SQLite ignores foreign keys unless this is set on EVERY connection

DROP VIEW  IF EXISTS vw_movie_analysis;
DROP TABLE IF EXISTS bridge_movie_cast;
DROP TABLE IF EXISTS bridge_movie_genre;
DROP TABLE IF EXISTS fact_movie_performance;
DROP TABLE IF EXISTS dim_actor;
DROP TABLE IF EXISTS dim_genre;
DROP TABLE IF EXISTS dim_language;
DROP TABLE IF EXISTS dim_studio;
DROP TABLE IF EXISTS dim_director;
DROP TABLE IF EXISTS dim_date;

-- ---------------------------------------------------------------------
-- DIMENSIONS
-- Key 0 in dim_date / dim_director / dim_studio / dim_language is the
-- "Unknown" member, so facts with a missing value still join and are kept.
-- ---------------------------------------------------------------------
CREATE TABLE dim_date (
    date_key       INTEGER PRIMARY KEY,                 -- YYYYMMDD, e.g. 20220528 (0 = Unknown)
    full_date      TEXT    UNIQUE,                      -- 'YYYY-MM-DD'
    cal_year       INTEGER CHECK (cal_year    BETWEEN 1900 AND 2100),
    cal_quarter    INTEGER CHECK (cal_quarter BETWEEN 1 AND 4),
    cal_month      INTEGER CHECK (cal_month   BETWEEN 1 AND 12),
    month_name     TEXT    NOT NULL,
    release_season TEXT    CHECK (release_season IN ('Summer', 'Holiday', 'Other')),
    CHECK (date_key = 0 OR full_date IS NOT NULL)
);

CREATE TABLE dim_director (
    director_key  INTEGER PRIMARY KEY,                  -- surrogate key (0 = Unknown)
    director_id   INTEGER UNIQUE,                       -- natural key from the source file
    director_name TEXT    NOT NULL,
    country       TEXT,
    debut_year    INTEGER CHECK (debut_year BETWEEN 1985 AND 2025)
);

CREATE TABLE dim_studio (
    studio_key   INTEGER PRIMARY KEY,                   -- surrogate key (0 = Unknown)
    studio_id    INTEGER UNIQUE,                        -- natural key from the source file
    studio_name  TEXT    NOT NULL,
    studio_type  TEXT    CHECK (studio_type IN ('Major', 'Mid', 'Indie')),
    country      TEXT,
    founded_year INTEGER CHECK (founded_year BETWEEN 1900 AND 2025)
);

CREATE TABLE dim_language (
    language_key  INTEGER PRIMARY KEY,                  -- 0 = Unknown
    language_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_genre (
    genre_key  INTEGER PRIMARY KEY,
    genre_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_actor (
    actor_key  INTEGER PRIMARY KEY,
    actor_id   INTEGER NOT NULL UNIQUE,                 -- natural key from the source file
    actor_name TEXT    NOT NULL,
    birth_year INTEGER CHECK (birth_year BETWEEN 1900 AND 2010)
);

-- ---------------------------------------------------------------------
-- FACT: one row per movie. Measures are NULL when unknown (never 0).
-- ---------------------------------------------------------------------
CREATE TABLE fact_movie_performance (
    movie_id        INTEGER PRIMARY KEY,                -- grain: one row per movie
    title           TEXT    NOT NULL,                   -- degenerate dimension
    date_key        INTEGER NOT NULL DEFAULT 0 REFERENCES dim_date (date_key),
    director_key    INTEGER NOT NULL DEFAULT 0 REFERENCES dim_director (director_key),
    studio_key      INTEGER NOT NULL DEFAULT 0 REFERENCES dim_studio (studio_key),
    language_key    INTEGER NOT NULL DEFAULT 0 REFERENCES dim_language (language_key),
    budget          INTEGER CHECK (budget  IS NULL OR budget  > 0),       -- USD
    revenue         INTEGER CHECK (revenue IS NULL OR revenue > 0),       -- USD
    audience_rating REAL    CHECK (audience_rating BETWEEN 0 AND 10),
    critic_rating   INTEGER CHECK (critic_rating   BETWEEN 0 AND 100),
    vote_count      INTEGER CHECK (vote_count >= 0),
    runtime_min     INTEGER CHECK (runtime_min BETWEEN 60 AND 240),
    analysis_ready  INTEGER NOT NULL DEFAULT 0 CHECK (analysis_ready IN (0, 1)),
    -- a movie may only be flagged analysis-ready if its core measures and date are present
    CHECK (analysis_ready = 0
           OR (budget IS NOT NULL AND revenue IS NOT NULL
               AND audience_rating IS NOT NULL AND date_key <> 0))
);

-- ---------------------------------------------------------------------
-- BRIDGES: a movie has 1-3 genres and about 3 billed actors (many-to-many)
-- ---------------------------------------------------------------------
CREATE TABLE bridge_movie_genre (
    movie_id       INTEGER NOT NULL REFERENCES fact_movie_performance (movie_id),
    genre_key      INTEGER NOT NULL REFERENCES dim_genre (genre_key),
    genre_position INTEGER NOT NULL CHECK (genre_position BETWEEN 1 AND 3),  -- order listed in source
    PRIMARY KEY (movie_id, genre_key)
);

CREATE TABLE bridge_movie_cast (
    movie_id      INTEGER NOT NULL REFERENCES fact_movie_performance (movie_id),
    actor_key     INTEGER NOT NULL REFERENCES dim_actor (actor_key),
    billing_order INTEGER CHECK (billing_order BETWEEN 1 AND 3),             -- NULL if unknown
    PRIMARY KEY (movie_id, actor_key)
);

-- ---------------------------------------------------------------------
-- Indexes on foreign keys (neither SQLite nor Oracle creates these automatically)
-- ---------------------------------------------------------------------
CREATE INDEX ix_fact_date       ON fact_movie_performance (date_key);
CREATE INDEX ix_fact_director   ON fact_movie_performance (director_key);
CREATE INDEX ix_fact_studio     ON fact_movie_performance (studio_key);
CREATE INDEX ix_fact_language   ON fact_movie_performance (language_key);
CREATE INDEX ix_bridge_genre_g  ON bridge_movie_genre (genre_key);
CREATE INDEX ix_bridge_cast_a   ON bridge_movie_cast (actor_key);

-- ---------------------------------------------------------------------
-- Unknown members
-- ---------------------------------------------------------------------
INSERT INTO dim_date     (date_key, full_date, cal_year, cal_quarter, cal_month, month_name, release_season)
                  VALUES (0, NULL, NULL, NULL, NULL, 'Unknown', NULL);
INSERT INTO dim_director (director_key, director_id, director_name, country, debut_year)
                  VALUES (0, NULL, 'Unknown', NULL, NULL);
INSERT INTO dim_studio   (studio_key, studio_id, studio_name, studio_type, country, founded_year)
                  VALUES (0, NULL, 'Unknown', NULL, NULL, NULL);
INSERT INTO dim_language (language_key, language_name) VALUES (0, 'Unknown');

-- ---------------------------------------------------------------------
-- Convenience view: derived measures (profit, ROI) live here, not in the fact table
-- ---------------------------------------------------------------------
CREATE VIEW vw_movie_analysis AS
SELECT f.movie_id,
       f.title,
       d.full_date,
       d.cal_year,
       d.cal_month,
       d.release_season,
       dr.director_name,
       s.studio_name,
       s.studio_type,
       l.language_name,
       f.budget,
       f.revenue,
       f.revenue - f.budget                           AS profit,
       (f.revenue - f.budget) * 1.0 / f.budget        AS roi,   -- * 1.0 avoids integer division in SQLite
       f.audience_rating,
       f.critic_rating,
       f.vote_count,
       f.runtime_min,
       f.analysis_ready
FROM   fact_movie_performance f
JOIN   dim_date     d  ON d.date_key      = f.date_key
JOIN   dim_director dr ON dr.director_key = f.director_key
JOIN   dim_studio   s  ON s.studio_key    = f.studio_key
JOIN   dim_language l  ON l.language_key  = f.language_key;
