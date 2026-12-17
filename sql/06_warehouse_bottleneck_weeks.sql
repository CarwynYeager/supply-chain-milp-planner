WITH weekly_wh AS (
    SELECT
        i.scenario_id,
        sc.scenario_name,
        i.week_id,
        sc.w_max_m3,
        MAX(i.warehouse_used_m3) AS ending_wh_m3,
        SUM(i.midweek_receipt_vol) AS midweek_receipt_m3,
        SUM(i.backorder_qty) AS total_backorder_units
    FROM fact_weekly_inventory i
    JOIN dim_scenario sc ON i.scenario_id = sc.scenario_id
    GROUP BY i.scenario_id, sc.scenario_name, i.week_id, sc.w_max_m3
)
SELECT
    scenario_id,
    scenario_name,
    week_id,
    ROUND(ending_wh_m3, 2) AS ending_wh_m3,
    ROUND(midweek_receipt_m3, 2) AS midweek_receipt_m3,
    ROUND(w_max_m3, 2) AS w_max_m3,
    ROUND(ending_wh_m3 / NULLIF(w_max_m3, 0) * 100.0, 2) AS ending_utilization_pct,
    CASE
        WHEN ending_wh_m3 > w_max_m3 + 1e-6 THEN 'OVER_CAPACITY'
        WHEN midweek_receipt_m3 > w_max_m3 + 1e-6 THEN 'MIDWEEK_PEAK_EXCEEDED'
        WHEN ending_wh_m3 / NULLIF(w_max_m3, 0) >= 0.90 THEN 'CRITICAL_>=90%'
        ELSE 'ELEVATED_>=75%'
    END AS bottleneck_status,
    ROUND(total_backorder_units, 1) AS total_backorder_units
FROM weekly_wh
WHERE ending_wh_m3 / NULLIF(w_max_m3, 0) >= 0.75
   OR midweek_receipt_m3 > w_max_m3 + 1e-6
ORDER BY scenario_id, week_id;
