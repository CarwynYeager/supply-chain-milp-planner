WITH lagged AS (
    SELECT
        h.sku_id,
        h.week_id,
        c.is_q4,
        h.actual_demand,
        LAG(h.actual_demand, 1) OVER (PARTITION BY h.sku_id ORDER BY h.week_id) AS lag_1w_demand,
        AVG(h.actual_demand) OVER (
            PARTITION BY h.sku_id
            ORDER BY h.week_id
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ) AS rolling_4w_avg
    FROM fact_demand_history h
    JOIN dim_calendar c ON h.week_id = c.week_id
)
SELECT
    sku_id,
    ROUND(AVG(actual_demand), 2) AS overall_avg_weekly_demand,
    ROUND(AVG(CASE WHEN is_q4 = 1 THEN actual_demand END), 2) AS q4_avg_demand,
    ROUND(AVG(CASE WHEN is_q4 = 0 THEN actual_demand END), 2) AS non_q4_avg_demand,
    ROUND(
        AVG(CASE WHEN is_q4 = 1 THEN actual_demand END)
        / NULLIF(AVG(CASE WHEN is_q4 = 0 THEN actual_demand END), 0),
        3
    ) AS q4_seasonality_ratio,
    ROUND(MAX(rolling_4w_avg), 2) AS peak_4w_rolling_avg,
    ROUND(AVG(ABS(actual_demand - COALESCE(lag_1w_demand, actual_demand))), 2) AS avg_wow_abs_swing
FROM lagged
GROUP BY sku_id
ORDER BY q4_seasonality_ratio DESC;
