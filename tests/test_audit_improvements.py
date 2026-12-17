import io
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from src.model import load_sc_data, solve_milp
from src.predict_optimize import clean_retail_history_df, load_retail_history, segment_skus, validate_retail_history
from src.reporting import _build_procurement_excel_bytes, _build_schedule_rows
from src.star_schema import run_sql_file


def test_evaluate_plan_new_operational_and_cash_kpis() -> None:
    data = load_sc_data()
    res = solve_milp(data, mip_rel_gap=1e-3, time_limit=30.0)
    assert res["success"] is True
    assert len(res["sku_fill_rates"]) == len(data["skus"])
    assert len(res["sku_stockout_weeks"]) == len(data["skus"])
    assert np.all((res["sku_fill_rates"] >= 0.0) & (res["sku_fill_rates"] <= 1.0))
    assert len(res["supplier_capacity_util"]) == len(data["suppliers"])
    assert np.all(res["supplier_capacity_util"] <= 1.0 + 1e-6)
    total_committed = float(res["purchase_cost"] + res["fixed_order_cost"])
    total_outflow = float(sum(res["weekly_cash_outflow"]) + res["post_horizon_payables"])
    assert abs(total_committed - total_outflow) <= 1e-4


def test_clean_retail_history_df_handles_returns_and_missing_values() -> None:
    base_df = load_retail_history().copy()
    dirty = base_df.copy()
    dirty.loc[0, "demand"] = -15.0
    dirty.loc[1, "unit_price"] = np.nan
    dirty.loc[2, "category"] = ""
    ok_raw, _ = validate_retail_history(dirty, min_skus=6, min_weeks=36)
    assert ok_raw is False
    cleaned, stats = clean_retail_history_df(dirty)
    assert stats["clamped_negative_rows"] == 1
    assert stats["imputed_price_rows"] == 1
    ok_clean, msg_clean = validate_retail_history(cleaned, min_skus=6, min_weeks=36)
    assert ok_clean is True, msg_clean


def test_segment_skus_bfill_does_not_leak_test_prices_into_train() -> None:
    df1 = load_retail_history().copy()
    df2 = df1.copy()
    sku0 = df1["sku_id"].iloc[0]
    df1.loc[(df1["sku_id"] == sku0) & (df1["week"] == 1), "unit_price"] = np.nan
    df2.loc[(df2["sku_id"] == sku0) & (df2["week"] == 1), "unit_price"] = np.nan
    df2.loc[df2["week"] > 92, "unit_price"] = df2.loc[df2["week"] > 92, "unit_price"] * 5.0
    base = load_sc_data()
    seg1 = segment_skus(df1, train_weeks=92, base_data=base, strict_future_exog=True)
    seg2 = segment_skus(df2, train_weeks=92, base_data=base, strict_future_exog=True)
    for cid in seg1["cluster_exog"]:
        np.testing.assert_allclose(seg1["cluster_exog"][cid][:92], seg2["cluster_exog"][cid][:92], atol=1e-9)


def test_erp_excel_export_keeps_purchase_spend_at_col_l_and_adds_erp_fields() -> None:
    data = load_sc_data()
    res = solve_milp(data, mip_rel_gap=1e-3, time_limit=30.0)
    sched = _build_schedule_rows(res, data, start_week=1)
    assert len(sched) > 0
    for key in ("PO Ref ID", "Order Date", "Expected Arrival Date", "UoM"):
        assert key in sched[0]
    wh_rows = [{"Week": f"Wk {t + 1}", "MILP Warehouse (m3)": round(float(res["warehouse_usage"][t]), 2), "Capacity (m3)": 1800.0, "Utilization (%)": 0.0} for t in range(int(data["horizon"]))]
    xlsx = _build_procurement_excel_bytes(data, res, res, sched, wh_rows)
    wb = load_workbook(io.BytesIO(xlsx), data_only=False)
    ws_po = wb["PO Schedule"]
    assert ws_po["L1"].value == "Purchase Spend (USD)"
    assert str(ws_po["L2"].value).startswith("=")


def test_app_has_total_budget_control_and_sql_view_has_fill_rate() -> None:
    root = Path(__file__).resolve().parent.parent
    conn = sqlite3.connect(root / "data" / "warehouse_sop.db")
    try:
        cols, rows = run_sql_file(conn, root / "sql" / "08_scenario_comparison_view.sql")
    finally:
        conn.close()
    assert "demand_fill_rate_pct" in cols
    assert len(rows) == 4
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    cb_labels = [cb.label for cb in at.checkbox]
    assert "Enforce Total Horizon Spend Budget Cap" in cb_labels
