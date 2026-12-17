WITH sku_metrics AS (
    SELECT
        h.sku_id,
        s.category,
        SUM(h.actual_demand * h.unit_price) AS total_revenue,
        AVG(h.actual_demand) AS mean_demand,
        AVG(h.actual_demand * h.actual_demand) AS mean_sq_demand,
        COUNT(*) AS n_weeks
    FROM fact_demand_history h
    JOIN dim_sku s ON h.sku_id = s.sku_id
    GROUP BY h.sku_id, s.category
),
sku_cv AS (
    SELECT
        sku_id,
        category,
        total_revenue,
        mean_demand,
        CASE
            WHEN mean_demand > 1e-9 AND n_weeks > 1 THEN
                SQRT(MAX(0.0, (mean_sq_demand - mean_demand * mean_demand) * n_weeks / (n_weeks - 1.0))) / mean_demand
            ELSE 0.0
        END AS cv,
        SUM(total_revenue) OVER (ORDER BY total_revenue DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_revenue,
        SUM(total_revenue) OVER () AS grand_revenue
    FROM sku_metrics
)
SELECT
    sku_id,
    category,
    ROUND(total_revenue, 2) AS total_revenue,
    ROUND(cum_revenue / NULLIF(grand_revenue, 0) * 100.0, 2) AS cum_revenue_pct,
    ROUND(cv, 4) AS demand_cv,
    CASE
        WHEN cum_revenue / NULLIF(grand_revenue, 0) <= 0.80 THEN 'A'
        WHEN cum_revenue / NULLIF(grand_revenue, 0) <= 0.95 THEN 'B'
        ELSE 'C'
    END AS sql_abc_class,
    CASE
        WHEN cv < 0.20 THEN 'X'
        WHEN cv < 0.40 THEN 'Y'
        ELSE 'Z'
    END AS sql_xyz_class
FROM sku_cv
ORDER BY total_revenue DESC;
