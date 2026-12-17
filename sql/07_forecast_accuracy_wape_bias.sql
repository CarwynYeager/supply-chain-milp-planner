WITH cluster_actuals AS (
    SELECT
        h.week_id,
        s.cluster_id,
        SUM(h.actual_demand) AS raw_cluster_demand
    FROM fact_demand_history h
    JOIN dim_sku s ON h.sku_id = s.sku_id
    GROUP BY h.week_id, s.cluster_id
),
cluster_eval AS (
    SELECT
        f.cluster_id,
        f.week_id,
        f.point_forecast,
        ca.raw_cluster_demand,
        ABS(f.point_forecast - ca.raw_cluster_demand) AS abs_err,
        (f.point_forecast - ca.raw_cluster_demand) AS signed_err
    FROM fact_forecast f
    JOIN cluster_actuals ca
      ON f.week_id = ca.week_id
     AND f.cluster_id = ca.cluster_id
    WHERE f.scenario_id = 'SCEN_RH'
)
SELECT
    cluster_id,
    COUNT(*) AS forecast_weeks,
    ROUND(SUM(raw_cluster_demand), 1) AS total_raw_actual_demand,
    ROUND(SUM(point_forecast), 1) AS total_point_forecast,
    ROUND(SUM(abs_err) / NULLIF(SUM(raw_cluster_demand), 0) * 100.0, 2) AS raw_wape_pct,
    ROUND(SUM(signed_err) / NULLIF(SUM(raw_cluster_demand), 0) * 100.0, 2) AS forecast_bias_pct
FROM cluster_eval
GROUP BY cluster_id
ORDER BY raw_wape_pct DESC;
