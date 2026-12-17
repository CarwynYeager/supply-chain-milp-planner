WITH inv_agg AS (
    SELECT
        i.scenario_id,
        AVG(total_wc) AS avg_working_capital_usd,
        AVG(total_shipped_cogs) AS avg_weekly_shipped_cogs_usd
    FROM (
        SELECT
            scenario_id,
            week_id,
            SUM(working_capital_usd) AS total_wc,
            SUM(shipped_cogs_usd) AS total_shipped_cogs
        FROM fact_weekly_inventory
        GROUP BY scenario_id, week_id
    ) i
    GROUP BY i.scenario_id
),
po_agg AS (
    SELECT
        p.scenario_id,
        SUM(p.purchase_spend) AS total_purchase_spend,
        SUM(p.purchase_spend * s.payment_terms_days) AS weighted_terms_num
    FROM fact_purchase_orders p
    JOIN dim_supplier s ON p.supplier_id = s.supplier_id
    GROUP BY p.scenario_id
)
SELECT
    sc.scenario_id,
    sc.scenario_name,
    ROUND(inv_agg.avg_working_capital_usd, 2) AS avg_working_capital_usd,
    ROUND(inv_agg.avg_working_capital_usd / NULLIF(inv_agg.avg_weekly_shipped_cogs_usd, 0), 2) AS avg_wos,
    ROUND(52.0 / NULLIF(inv_agg.avg_working_capital_usd / NULLIF(inv_agg.avg_weekly_shipped_cogs_usd, 0), 0), 2) AS annualized_turnover,
    ROUND((inv_agg.avg_working_capital_usd / NULLIF(inv_agg.avg_weekly_shipped_cogs_usd, 0)) * 7.0, 2) AS dio_days,
    ROUND(COALESCE(po_agg.weighted_terms_num / NULLIF(po_agg.total_purchase_spend, 0), 0.0), 2) AS dpo_days,
    ROUND(
        (inv_agg.avg_working_capital_usd / NULLIF(inv_agg.avg_weekly_shipped_cogs_usd, 0)) * 7.0
        - COALESCE(po_agg.weighted_terms_num / NULLIF(po_agg.total_purchase_spend, 0), 0.0),
        2
    ) AS ccc_proxy_days
FROM dim_scenario sc
JOIN inv_agg ON sc.scenario_id = inv_agg.scenario_id
LEFT JOIN po_agg ON sc.scenario_id = po_agg.scenario_id
ORDER BY sc.scenario_id;
