-- =====================================================================
-- Business-question queries: Movie Ratings and Box-Office Analysis
-- Written for SQLite. Lines starting with "-- ORACLE:" mark what must change for Oracle.
--
-- Rules for this file (the Python runner depends on them):
--   * each query starts with a marker line   -- name: <query_name>
--   * each query is ONE SELECT / WITH statement ending in a semicolon
--   * the query name becomes the CSV file name
--
-- Scope: every query uses only movies with analysis_ready = 1, i.e. budget, revenue,
--        audience_rating, genre and release date are all present.
-- ROI  = (revenue - budget) / budget          (1.0 means revenue was double the budget)
-- Loss-making = revenue < budget.
--
-- ORACLE summary (details are marked next to each query):
--   1. LIMIT n                -> FETCH FIRST n ROWS ONLY   (12c and later; older: ROWNUM)
--   2. "* 1.0" in ROI         -> not needed, Oracle division is not integer division (harmless to keep)
--   3. Table aliases          -> written WITHOUT the word AS (Oracle rejects "table AS alias")
--   4. GROUP BY / HAVING      -> never use a select-list alias (Oracle rejects it); queries use CTEs instead
--   5. Windows (LAG, RANK, ROW_NUMBER), CASE, CTEs, UNION ALL -> identical syntax in Oracle
--   6. Keep the ampersand character out of text literals and comments (SQL*Plus and SQL Developer treat it as a variable prompt)
-- =====================================================================


-- name: q1_rating_band_vs_revenue
-- BQ1: Do higher-rated movies earn more at the box office?
-- Uses: CASE (rating bands), GROUP BY
-- ORACLE: no change needed (the "* 1.0" is harmless).
WITH banded AS (
    SELECT f.revenue,
           f.budget,
           (f.revenue - f.budget) * 1.0 / f.budget AS roi,
           CASE WHEN f.audience_rating < 5 THEN '1: below 5'
                WHEN f.audience_rating < 6 THEN '2: 5 to 5.9'
                WHEN f.audience_rating < 7 THEN '3: 6 to 6.9'
                WHEN f.audience_rating < 8 THEN '4: 7 to 7.9'
                ELSE '5: 8 and above'
           END AS rating_band
    FROM fact_movie_performance f
    WHERE f.analysis_ready = 1
)
SELECT rating_band,
       COUNT(*)                                                                         AS movies,
       ROUND(AVG(revenue), 0)                                                           AS avg_revenue,
       ROUND(AVG(roi), 2)                                                               AS avg_roi,
       ROUND(100.0 * SUM(CASE WHEN revenue < budget THEN 1 ELSE 0 END) / COUNT(*), 1)   AS pct_loss_making
FROM banded
GROUP BY rating_band
ORDER BY rating_band;


-- name: q2_rating_premium_by_studio_type
-- BQ1: Does the rating-to-revenue link hold for major, mid-size and indie studios?
-- Uses: JOIN, CASE (rating group), GROUP BY
-- ORACLE: no change needed.
WITH scored AS (
    SELECT s.studio_type,
           CASE WHEN f.audience_rating >= 7 THEN 'High rating (7 and above)'
                ELSE 'Lower rating (under 7)'
           END AS rating_group,
           f.revenue,
           (f.revenue - f.budget) * 1.0 / f.budget AS roi
    FROM fact_movie_performance f
    JOIN dim_studio s ON s.studio_key = f.studio_key
    WHERE f.analysis_ready = 1
      AND s.studio_type IS NOT NULL
)
SELECT studio_type,
       rating_group,
       COUNT(*)                  AS movies,
       ROUND(AVG(revenue), 0)    AS avg_revenue,
       ROUND(AVG(roi), 2)        AS avg_roi
FROM scored
GROUP BY studio_type, rating_group
ORDER BY studio_type, rating_group;


-- name: q3_genre_roi_and_risk
-- BQ2: Which genres give the best return on investment, and which are the riskiest?
-- Uses: three-table JOIN through the genre bridge, GROUP BY, CASE (risk label), RANK window
-- NOTE: a movie with several genres is counted once in each of its genres.
-- Risk label compares each genre's loss-making share with the average genre (+25% / -25%).
-- ORACLE: no change needed.
WITH genre_stats AS (
    SELECT g.genre_name,
           COUNT(*)                                                                        AS movies,
           ROUND(AVG((f.revenue - f.budget) * 1.0 / f.budget), 2)                          AS avg_roi,
           ROUND(AVG(f.audience_rating), 2)                                                AS avg_rating,
           ROUND(100.0 * SUM(CASE WHEN f.revenue < f.budget THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_loss_making
    FROM fact_movie_performance f
    JOIN bridge_movie_genre b ON b.movie_id  = f.movie_id
    JOIN dim_genre g          ON g.genre_key = b.genre_key
    WHERE f.analysis_ready = 1
    GROUP BY g.genre_name
)
SELECT genre_name,
       movies,
       avg_roi,
       avg_rating,
       pct_loss_making,
       CASE WHEN pct_loss_making > 1.25 * AVG(pct_loss_making) OVER () THEN 'Higher risk'
            WHEN pct_loss_making < 0.75 * AVG(pct_loss_making) OVER () THEN 'Lower risk'
            ELSE 'Average risk'
       END AS risk_label,
       RANK() OVER (ORDER BY avg_roi DESC) AS roi_rank
FROM genre_stats
ORDER BY roi_rank;


-- name: q4_monthly_release_profile
-- BQ3: How does release timing (month and season) affect box-office performance?
-- Uses: JOIN, GROUP BY, LAG (change versus the previous calendar month), CASE
-- ORACLE: no change needed. (If month_name was loaded with TO_CHAR, force English with
--         TO_CHAR(d, 'Month', 'NLS_DATE_LANGUAGE=ENGLISH') in your loader.)
WITH monthly AS (
    SELECT d.cal_month,
           d.month_name,
           d.release_season,
           COUNT(*)                                               AS movies,
           ROUND(AVG(f.revenue), 0)                               AS avg_revenue,
           ROUND(AVG((f.revenue - f.budget) * 1.0 / f.budget), 2) AS avg_roi
    FROM fact_movie_performance f
    JOIN dim_date d ON d.date_key = f.date_key
    WHERE f.analysis_ready = 1
    GROUP BY d.cal_month, d.month_name, d.release_season
)
SELECT cal_month,
       month_name,
       release_season,
       movies,
       avg_revenue,
       avg_roi,
       ROUND(avg_roi - LAG(avg_roi) OVER (ORDER BY cal_month), 2) AS roi_change_vs_prev_month,
       CASE WHEN avg_roi > AVG(avg_roi) OVER () THEN 'Above average month'
            ELSE 'At or below average month'
       END AS vs_average_month
FROM monthly
ORDER BY cal_month;


-- name: q5_budget_band_returns
-- BQ4: At what budget level do returns start to diminish?
-- Uses: CASE (budget bands), GROUP BY, LAG (ROI change versus the next-smaller band), CASE (trend label)
-- Reading guide: one dip is noise. Look for the band after which ROI stays below its peak
-- (roi_gap_to_best_band is how far each band is below the best band).
-- ORACLE: no change needed.
WITH banded AS (
    SELECT f.budget,
           f.revenue,
           (f.revenue - f.budget) * 1.0 / f.budget AS roi,
           CASE WHEN f.budget < 10000000  THEN '1: under 10M'
                WHEN f.budget < 25000000  THEN '2: 10M to 25M'
                WHEN f.budget < 50000000  THEN '3: 25M to 50M'
                WHEN f.budget < 100000000 THEN '4: 50M to 100M'
                WHEN f.budget < 200000000 THEN '5: 100M to 200M'
                ELSE '6: 200M and above'
           END AS budget_band
    FROM fact_movie_performance f
    WHERE f.analysis_ready = 1
),
band_stats AS (
    SELECT budget_band,
           COUNT(*)                                                                         AS movies,
           ROUND(AVG(budget), 0)                                                            AS avg_budget,
           ROUND(AVG(revenue), 0)                                                           AS avg_revenue,
           ROUND(AVG(roi), 2)                                                               AS avg_roi,
           ROUND(100.0 * SUM(CASE WHEN revenue < budget THEN 1 ELSE 0 END) / COUNT(*), 1)   AS pct_loss_making
    FROM banded
    GROUP BY budget_band
),
with_change AS (
    SELECT band_stats.*,
           LAG(avg_roi) OVER (ORDER BY budget_band) AS prev_band_roi
    FROM band_stats
)
SELECT budget_band,
       movies,
       avg_budget,
       avg_revenue,
       avg_roi,
       pct_loss_making,
       ROUND(avg_roi - prev_band_roi, 2) AS roi_change_vs_prev_band,
       ROUND(avg_roi - MAX(avg_roi) OVER (), 2) AS roi_gap_to_best_band,
       CASE WHEN prev_band_roi IS NULL      THEN 'First band'
            WHEN avg_roi < prev_band_roi    THEN 'Returns falling'
            ELSE 'Returns rising'
       END AS trend
FROM with_change
ORDER BY budget_band;


-- name: q6_top_directors
-- BQ5: Which directors consistently deliver profitable, well-rated films?
-- Uses: JOIN, GROUP BY, HAVING, CASE (consistency label)
-- ORACLE: replace the last line  LIMIT 15;  with  FETCH FIRST 15 ROWS ONLY;
SELECT dr.director_name,
       dr.country,
       COUNT(*)                                                                         AS movies,
       ROUND(AVG(f.revenue), 0)                                                         AS avg_revenue,
       ROUND(AVG((f.revenue - f.budget) * 1.0 / f.budget), 2)                           AS avg_roi,
       ROUND(AVG(f.audience_rating), 2)                                                 AS avg_rating,
       ROUND(100.0 * SUM(CASE WHEN f.revenue > f.budget THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_profitable,
       CASE WHEN 100.0 * SUM(CASE WHEN f.revenue > f.budget THEN 1 ELSE 0 END) / COUNT(*) >= 75
                 AND AVG(f.audience_rating) >= 6.5 THEN 'Consistent hit-maker'
            WHEN 100.0 * SUM(CASE WHEN f.revenue > f.budget THEN 1 ELSE 0 END) / COUNT(*) >= 75
                 THEN 'Profitable, average ratings'
            ELSE 'Mixed record'
       END AS consistency_label
FROM fact_movie_performance f
JOIN dim_director dr ON dr.director_key = f.director_key
WHERE f.analysis_ready = 1
  AND f.director_key <> 0
GROUP BY dr.director_key, dr.director_name, dr.country
HAVING COUNT(*) >= 8
ORDER BY avg_roi DESC
LIMIT 15;


-- name: q7_top_studios_and_actors
-- BQ5: Which studios and actors consistently deliver profitable films? (top 10 of each)
-- Uses: JOIN (including the cast bridge), GROUP BY, HAVING, UNION ALL, CASE, ROW_NUMBER window
-- ORACLE: no change needed. (The top-10 cut uses ROW_NUMBER instead of LIMIT, so it is portable.)
WITH entity_stats AS (
    SELECT 'studio'                                                                       AS entity_type,
           s.studio_name                                                                  AS entity_name,
           COUNT(*)                                                                       AS movies,
           ROUND(AVG(f.revenue), 0)                                                       AS avg_revenue,
           ROUND(AVG((f.revenue - f.budget) * 1.0 / f.budget), 2)                         AS avg_roi,
           ROUND(AVG(f.audience_rating), 2)                                               AS avg_rating,
           ROUND(100.0 * SUM(CASE WHEN f.revenue > f.budget THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_profitable
    FROM fact_movie_performance f
    JOIN dim_studio s ON s.studio_key = f.studio_key
    WHERE f.analysis_ready = 1
      AND f.studio_key <> 0
    GROUP BY s.studio_key, s.studio_name
    HAVING COUNT(*) >= 20
    UNION ALL
    SELECT 'actor',
           a.actor_name,
           COUNT(*),
           ROUND(AVG(f.revenue), 0),
           ROUND(AVG((f.revenue - f.budget) * 1.0 / f.budget), 2),
           ROUND(AVG(f.audience_rating), 2),
           ROUND(100.0 * SUM(CASE WHEN f.revenue > f.budget THEN 1 ELSE 0 END) / COUNT(*), 1)
    FROM fact_movie_performance f
    JOIN bridge_movie_cast b ON b.movie_id  = f.movie_id
    JOIN dim_actor a         ON a.actor_key = b.actor_key
    WHERE f.analysis_ready = 1
    GROUP BY a.actor_key, a.actor_name
    HAVING COUNT(*) >= 12
),
ranked AS (
    SELECT entity_type, entity_name, movies, avg_revenue, avg_roi, avg_rating, pct_profitable,
           ROW_NUMBER() OVER (PARTITION BY entity_type ORDER BY avg_roi DESC) AS rank_in_type
    FROM entity_stats
)
SELECT entity_type,
       rank_in_type,
       entity_name,
       movies,
       avg_revenue,
       avg_roi,
       avg_rating,
       pct_profitable,
       CASE WHEN pct_profitable >= 90 THEN 'Consistently profitable'
            WHEN pct_profitable >= 80 THEN 'Usually profitable'
            ELSE 'Mixed record'
       END AS consistency_label
FROM ranked
WHERE rank_in_type <= 10
ORDER BY entity_type, rank_in_type;
