DROP VIEW IF EXISTS vw_scenario_comparison;

CREATE VIEW vw_scenario_comparison AS
WITH po_kpi AS (
    SELECT
        p.scenario_id,
        COUNT(*) AS total_po_lines,
        SUM(p.purchase_spend) AS total_purchase_spend,
        SUM(p.fixed_cost) AS total_fixed_cost,
        SUM(p.purchase_spend * sup.payment_terms_days) AS weighted_terms_num
    FROM fact_purchase_orders p
    JOIN dim_supplier sup ON p.supplier_id = sup.supplier_id
    GROUP BY p.scenario_id
),
inv_kpi AS (
    SELECT
        w.scenario_id,
        MAX(w.ending_wh_m3) AS peak_warehouse_m3,
        AVG(w.total_wc) AS avg_working_capital_usd,
        AVG(w.total_shipped_cogs) AS avg_weekly_shipped_cogs_usd,
        SUM(w.total_bo) AS total_backorder_units,
        SUM(w.total_demand) AS total_demand_units,
        SUM(w.total_unmet) AS total_unmet_units
    FROM (
        SELECT
            scenario_id,
            week_id,
            MAX(warehouse_used_m3) AS ending_wh_m3,
            SUM(working_capital_usd) AS total_wc,
            SUM(shipped_cogs_usd) AS total_shipped_cogs,
            SUM(backorder_qty) AS total_bo,
            SUM(demand_qty) AS total_demand,
            SUM(unmet_demand_qty) AS total_unmet
        FROM fact_weekly_inventory
        GROUP BY scenario_id, week_id
    ) w
    GROUP BY w.scenario_id
)
SELECT
    sc.scenario_id,
    sc.scenario_name,
    sc.strategy_type,
    COALESCE(po.total_po_lines, 0) AS total_po_lines,
    ROUND(COALESCE(po.total_purchase_spend, 0.0), 2) AS total_purchase_spend,
    ROUND(COALESCE(po.total_fixed_cost, 0.0), 2) AS total_fixed_cost,
    ROUND(inv.peak_warehouse_m3, 2) AS peak_warehouse_m3,
    ROUND(inv.peak_warehouse_m3 / NULLIF(sc.w_max_m3, 0) * 100.0, 2) AS peak_wh_util_pct,
    ROUND(inv.avg_working_capital_usd, 2) AS avg_working_capital_usd,
    ROUND(inv.avg_working_capital_usd / NULLIF(inv.avg_weekly_shipped_cogs_usd, 0), 2) AS avg_wos,
    ROUND((inv.avg_working_capital_usd / NULLIF(inv.avg_weekly_shipped_cogs_usd, 0)) * 7.0, 2) AS dio_days,
    ROUND(COALESCE(po.weighted_terms_num / NULLIF(po.total_purchase_spend, 0), 0.0), 2) AS dpo_days,
    ROUND(
        (inv.avg_working_capital_usd / NULLIF(inv.avg_weekly_shipped_cogs_usd, 0)) * 7.0
        - COALESCE(po.weighted_terms_num / NULLIF(po.total_purchase_spend, 0), 0.0),
        2
    ) AS ccc_proxy_days,
    ROUND(inv.total_backorder_units, 1) AS total_backorder_units,
    ROUND((1.0 - inv.total_unmet_units / NULLIF(inv.total_demand_units, 0)) * 100.0, 2) AS demand_fill_rate_pct
FROM dim_scenario sc
JOIN inv_kpi inv ON sc.scenario_id = inv.scenario_id
LEFT JOIN po_kpi po ON sc.scenario_id = po.scenario_id;

SELECT * FROM vw_scenario_comparison ORDER BY scenario_id;
