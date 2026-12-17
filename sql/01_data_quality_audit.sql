WITH sku_stats AS (
    SELECT
        h.sku_id,
        COUNT(DISTINCT h.week_id) AS active_weeks,
        AVG(CASE WHEN h.unit_price > 0 THEN h.unit_price END) AS avg_price,
        SUM(CASE WHEN h.actual_demand < 0 THEN 1 ELSE 0 END) AS negative_demand_rows
    FROM fact_demand_history h
    GROUP BY h.sku_id
),
weekly_totals AS (
    SELECT
        week_id,
        SUM(actual_demand) AS total_weekly_demand
    FROM fact_demand_history
    GROUP BY week_id
)
SELECT
    'SKU_MISSING_CATEGORY' AS audit_rule,
    sku_id AS entity_id,
    'Category is ? or empty' AS detail
FROM dim_sku
WHERE category IS NULL OR TRIM(category) IN ('', '?')

UNION ALL

SELECT
    'ZERO_DEMAND_WEEK' AS audit_rule,
    CAST(week_id AS TEXT) AS entity_id,
    'Total weekly demand <= 0' AS detail
FROM weekly_totals
WHERE total_weekly_demand <= 0

UNION ALL

SELECT
    'NEGATIVE_DEMAND_RETURN' AS audit_rule,
    sku_id AS entity_id,
    'Negative demand rows: ' || negative_demand_rows AS detail
FROM sku_stats
WHERE negative_demand_rows > 0

UNION ALL

SELECT
    'PRICE_OUTLIER' AS audit_rule,
    h.sku_id || '@Wk' || h.week_id AS entity_id,
    'unit_price=' || ROUND(h.unit_price, 2) || ' vs sku_avg=' || ROUND(s.avg_price, 2) AS detail
FROM fact_demand_history h
JOIN sku_stats s ON h.sku_id = s.sku_id
WHERE s.avg_price > 0
  AND h.unit_price > 0
  AND (h.unit_price > 3.0 * s.avg_price OR h.unit_price < 0.33 * s.avg_price)

UNION ALL

SELECT
    'COLD_START_SKU' AS audit_rule,
    sku_id AS entity_id,
    'Active weeks < 24: ' || active_weeks AS detail
FROM sku_stats
WHERE active_weeks < 24;
