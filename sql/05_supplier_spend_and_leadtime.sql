WITH po_summary AS (
    SELECT
        p.scenario_id,
        p.supplier_id,
        sup.supplier_name,
        sup.tier,
        sup.lead_time_wks,
        sup.payment_terms_days,
        COUNT(*) AS po_line_count,
        SUM(p.order_qty) AS total_units,
        SUM(p.purchase_spend) AS total_purchase_spend,
        SUM(p.fixed_cost) AS total_fixed_cost
    FROM fact_purchase_orders p
    JOIN dim_supplier sup ON p.supplier_id = sup.supplier_id
    GROUP BY p.scenario_id, p.supplier_id, sup.supplier_name, sup.tier, sup.lead_time_wks, sup.payment_terms_days
)
SELECT
    scenario_id,
    supplier_id,
    supplier_name,
    tier,
    lead_time_wks,
    payment_terms_days,
    po_line_count,
    ROUND(total_units, 1) AS total_units,
    ROUND(total_purchase_spend, 2) AS total_purchase_spend,
    ROUND(total_fixed_cost, 2) AS total_fixed_cost,
    ROUND(
        total_purchase_spend / NULLIF(SUM(total_purchase_spend) OVER (PARTITION BY scenario_id), 0) * 100.0,
        2
    ) AS spend_share_pct,
    ROUND(total_fixed_cost / NULLIF(po_line_count, 0), 2) AS avg_fixed_cost_per_line
FROM po_summary
ORDER BY scenario_id, total_purchase_spend DESC;
