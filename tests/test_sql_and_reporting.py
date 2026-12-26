import io
import sqlite3
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from src.baseline import solve_heuristic_baseline
from src.model import diagnose_infeasibility, evaluate_plan, load_sc_data, solve_milp
from src.predict_optimize import (
    SYNTHETIC_HISTORY_PATH,
    clean_retail_history_df,
    disaggregate_cluster_orders,
    load_retail_history,
    normalize_retail_history_df,
    segment_skus,
    solve_rolling_horizon_pto,
    validate_retail_history,
)
from src.reporting import _build_procurement_excel_bytes, _build_schedule_rows, _build_tab4_excel_bytes
from src.star_schema import STAR_SCHEMA_TABLES, build_star_schema, run_sql_file


def _kpi_sc_data(demand: list[float]) -> dict:
    return {
        "horizon": len(demand),
        "warehouse_capacity": 1000.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Primary",
                "lead_time": 0,
                "price_multiplier": 1.0,
                "fixed_order_cost": 10.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [500.0] * len(demand),
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item 1",
                "base_unit_cost": 10.0,
                "holding_cost": 1.0,
                "backorder_penalty": 5.0,
                "volume": 1.0,
                "safety_stock": 0.0,
                "initial_inventory": 0.0,
                "base_moq": 1.0,
                "demand": demand,
            }
        ],
    }


def test_supply_chain_kpis_exact_formula() -> None:
    sc = _kpi_sc_data([10.0, 20.0])
    q = np.array([[[20.0, 20.0]]], dtype=float)
    ev = evaluate_plan(sc, q)
    assert abs(ev["avg_working_capital"] - 100.0) <= 1e-9
    assert abs(ev["avg_wos"] - (2.0 / 3.0)) <= 1e-9
    assert abs(ev["inventory_turnover"] - 78.0) <= 1e-9
    assert abs(ev["inventory_turnover"] - (52.0 / ev["avg_wos"])) <= 1e-9
    assert abs(ev["value_fill_rate"] - 1.0) <= 1e-9
    assert abs(ev["peak_midweek_receipt"] - 30.0) <= 1e-9

    sc_bo = _kpi_sc_data([10.0, 10.0])
    ev_bo = evaluate_plan(sc_bo, np.array([[[5.0, 10.0]]], dtype=float))
    assert ev_bo["avg_wos"] == 0.0
    assert ev_bo["inventory_turnover"] == 0.0

    sc_zero = _kpi_sc_data([0.0, 0.0])
    ev_zero = evaluate_plan(sc_zero, np.zeros((1, 1, 2), dtype=float))
    assert ev_zero["avg_working_capital"] == 0.0
    assert ev_zero["avg_wos"] == 0.0
    assert ev_zero["inventory_turnover"] == 0.0


def test_enforce_peak_receipt_cap_and_diagnosis() -> None:
    sc = load_sc_data()
    sc["enforce_peak_receipt_cap"] = True
    opt = solve_milp(sc, mip_rel_gap=1e-2, time_limit=20.0)
    assert opt["success"] is True
    assert opt["peak_receipt_ok"] is True
    assert opt["peak_midweek_receipt"] <= float(sc["warehouse_capacity"]) + 1e-6

    sc_tight = _kpi_sc_data([100.0, 100.0])
    sc_tight["warehouse_capacity"] = 50.0
    sc_tight["enforce_peak_receipt_cap"] = True
    sc_tight["end_of_horizon_safety"] = True
    sc_tight["skus"][0]["initial_inventory"] = 50.0
    sc_tight["skus"][0]["safety_stock"] = 30.0
    res_fail = solve_milp(sc_tight, mip_rel_gap=1e-2, time_limit=10.0)
    assert res_fail["success"] is False
    assert any("enforce_peak_receipt_cap" in b for b in diagnose_infeasibility(sc_tight))


def test_excel_export_has_three_valid_sheets() -> None:
    sc = load_sc_data()
    base = solve_heuristic_baseline(sc)
    opt = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0)
    assert opt["success"] is True
    curr = str(sc.get("currency_unit") or "USD")
    vol_u = str(sc.get("volume_unit") or "m3")
    w_max = float(sc["warehouse_capacity"])
    schedule_rows = _build_schedule_rows(opt, sc, start_week=1)
    wh_inv_rows = [
        {
            "Week": f"Wk {t + 1}",
            f"MILP Warehouse ({vol_u})": round(float(opt["warehouse_usage"][t]), 2),
            f"Capacity ({vol_u})": round(w_max, 2),
            "Utilization (%)": round(float(opt["warehouse_usage"][t]) / w_max * 100.0, 2) if w_max > 0 else 0.0,
            f"Working Capital ({curr})": round(float(np.dot([float(s["base_unit_cost"]) for s in sc["skus"]], opt["inventory"][:, t])), 2),
            f"Weekly Spend ({curr})": round(float(opt["weekly_spend"][t]), 2),
            **{f"{sku['id']} Inv": round(float(opt["inventory"][i, t]), 2) for i, sku in enumerate(sc["skus"])},
        }
        for t in range(int(sc["horizon"]))
    ]
    xlsx_bytes = _build_procurement_excel_bytes(sc, base, opt, schedule_rows, wh_inv_rows)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Executive KPIs", "PO Schedule", "Weekly Inventory & Capacity"]
    kpi_labels = [wb["Executive KPIs"].cell(row=r, column=1).value for r in range(2, wb["Executive KPIs"].max_row + 1)]
    assert any("Average Working Capital Tied Up" in str(lbl) for lbl in kpi_labels)
    assert "Average Weeks of Supply (WOS)" in kpi_labels
    assert "Annualized Inventory Turnover" in kpi_labels
    assert wb["PO Schedule"].max_row == len(schedule_rows) + 2
    assert wb["Weekly Inventory & Capacity"].max_row == int(sc["horizon"]) + 1
    assert str(wb["Executive KPIs"].cell(row=2, column=4).value) == "=C2-B2"
    assert wb["PO Schedule"].cell(row=len(schedule_rows) + 2, column=1).value == "TOTAL"
    assert str(wb["PO Schedule"].cell(row=2, column=12).value).startswith("=")
    assert str(wb["Weekly Inventory & Capacity"].cell(row=2, column=4).value).startswith("=IF(")


def test_disaggregate_largest_remainder_and_sku_cost_basis() -> None:
    sc = load_sc_data()
    df = load_retail_history(SYNTHETIC_HISTORY_PATH)
    train_weeks = 92
    seg = segment_skus(df, train_weeks=train_weeks, base_data=sc)
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = 37.4
    q[1, 1, 2] = 53.6
    q[0, 2, 1] = 19.2
    out = disaggregate_cluster_orders(q, sc, df, seg, train_weeks=train_weeks, start_week=train_weeks + 1)
    assert not out.empty
    assert all(isinstance(v, (int, np.integer)) and v > 0 for v in out["Allocated Qty"])
    grouped = out.groupby(["Order Week", "Supplier", "Cluster Group"], as_index=False).agg(
        alloc_sum=("Allocated Qty", "sum"),
        cluster_qty=("Cluster Qty", "first"),
    )
    assert (grouped["alloc_sum"] == grouped["cluster_qty"]).all()
    tr_weeks = set(sorted(df["week"].unique())[:train_weeks])
    tr_med = df[df["week"].isin(tr_weeks)].groupby("sku_id")["unit_price"].median().to_dict()
    sup_mult = {f"{s['id']} ({s['name']})": float(s["price_multiplier"]) for s in sc["suppliers"]}
    cluster_base = {s["id"]: float(s["base_unit_cost"]) for s in sc["skus"]}
    for _, row in out.iterrows():
        assert abs(float(row["Median Retail Price"]) - round(float(tr_med[row["SKU ID"]]), 2)) <= 1e-6
        expected_uc = round(cluster_base[row["Cluster Group"]] * sup_mult[row["Supplier"]], 2)
        assert abs(float(row["Est Unit Cost"]) - expected_uc) <= 1e-6
        assert row["Cost Basis"] == "Scaled Demo Benchmark (Non-Comparable)"
        assert row["Order Mode"] == "Scaled Demo"

    df_with_cost = df.copy()
    df_with_cost["unit_cost"] = (df_with_cost["unit_price"] * 0.55).round(2)
    out_cost = disaggregate_cluster_orders(q, sc, df_with_cost, seg, train_weeks=train_weeks, start_week=train_weeks + 1)
    tr_cost_med = df_with_cost[df_with_cost["week"].isin(tr_weeks)].groupby("sku_id")["unit_cost"].median().to_dict()
    for _, row in out_cost.iterrows():
        expected_uc = round(float(tr_cost_med[row["SKU ID"]]) * sup_mult[row["Supplier"]], 2)
        assert abs(float(row["Est Unit Cost"]) - expected_uc) <= 1e-6
        assert row["Cost Basis"] == "CSV unit_cost"

    tab4_xlsx = _build_tab4_excel_bytes([{"Metric": "Planned MILP Total Cost", "Value": 100.0}], out_cost)
    wb4 = load_workbook(io.BytesIO(tab4_xlsx))
    assert wb4.sheetnames == ["Forecast & Realized Summary", "SKU-Level PO Schedule"]
    assert wb4["SKU-Level PO Schedule"].cell(row=len(out_cost) + 2, column=1).value == "TOTAL"


def test_big_m_allows_initial_backorder_with_future_in_transit() -> None:
    sc = load_sc_data()
    sc["horizon"] = 3
    sc["end_of_horizon_safety"] = True
    for sup in sc["suppliers"]:
        sup["weekly_capacity"] = [500.0, 500.0, 500.0]
    sc["skus"] = [sc["skus"][0].copy()]
    sku = sc["skus"][0]
    sku["initial_inventory"] = 0.0
    sku["initial_backorder"] = 120.0
    sku["safety_stock"] = 30.0
    sku["base_moq"] = 10.0
    sku["in_transit"] = [0.0, 0.0, 200.0]
    sku["demand"] = [10.0, 10.0, 10.0]
    res = solve_milp(sc, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res["success"] is True
    assert float(res["inventory"][0, -1]) >= 30.0 - 1e-6


def test_shipped_cogs_and_cash_cycle_kpis_when_backorder_cleared() -> None:
    sc = load_sc_data()
    sc["horizon"] = 2
    sc["suppliers"] = [sc["suppliers"][0].copy()]
    sc["suppliers"][0]["lead_time"] = 0
    sc["suppliers"][0]["payment_terms_days"] = 45.0
    sc["suppliers"][0]["weekly_capacity"] = [500.0, 500.0]
    sc["skus"] = [sc["skus"][0].copy()]
    sku = sc["skus"][0]
    sku["base_unit_cost"] = 10.0
    sku["holding_cost"] = 1.0
    sku["backorder_penalty"] = 5.0
    sku["safety_stock"] = 0.0
    sku["initial_inventory"] = 0.0
    sku["initial_backorder"] = 0.0
    sku["base_moq"] = 1.0
    sku["in_transit"] = []
    sku["demand"] = [10.0, 10.0]
    q = np.array([[[5.0, 20.0]]], dtype=float)
    ev = evaluate_plan(sc, q)
    assert abs(ev["fill_rate"] - 0.75) <= 1e-9
    assert abs(ev["avg_working_capital"] - 25.0) <= 1e-9
    assert abs(ev["avg_wos"] - 0.25) <= 1e-9
    assert abs(ev["inventory_turnover"] - 208.0) <= 1e-9
    assert abs(ev["dio_days"] - 1.75) <= 1e-9
    assert abs(ev["dpo_days"] - 45.0) <= 1e-9
    assert abs(ev["ccc_proxy_days"] - (-43.25)) <= 1e-9


def test_rolling_horizon_enforces_total_budget() -> None:
    hist = normalize_retail_history_df(load_retail_history())
    sc = load_sc_data()
    sc["horizon"] = 4
    for sup in sc["suppliers"]:
        sup["weekly_capacity"] = sup["weekly_capacity"][:4]
    for sku in sc["skus"]:
        sku["demand"] = sku["demand"][:4]
    sc["total_budget"] = 15000.0
    total_weeks = int(hist["week"].nunique())
    train_weeks = total_weeks - 4
    seg = segment_skus(hist, train_weeks=train_weeks, base_data=sc, scale_to_base=True, strict_future_exog=True)
    specs = {s["id"]: {"kind": "trend_fourier", "alpha": 1.0, "decay": 1.0, "use_exog": False, "huber": True, "winz": True, "downweight_zero": False} for s in sc["skus"]}
    fc = {"model_specs": specs, "cost_aware_shifts": {s["id"]: 0.0 for s in sc["skus"]}}
    rh = solve_rolling_horizon_pto(sc, seg["cluster_series"], seg.get("cluster_exog", {}), fc, train_weeks=train_weeks, mip_rel_gap=0.02, time_limit=3.0)
    assert rh["budget_ok"] is True
    assert float(rh["purchase_cost"] + rh["fixed_order_cost"]) <= 15000.0 + 1e-4


def test_star_schema_and_all_sql_queries_execute_cleanly(tmp_path: Path) -> None:
    db_file = tmp_path / "sop_test.db"
    csv_dir = tmp_path / "csv"
    out = build_star_schema(db_file, csv_dir=csv_dir)
    for tbl in STAR_SCHEMA_TABLES:
        assert out["row_counts"][tbl] > 0
        assert (csv_dir / f"{tbl}.csv").exists()

    sql_dir = Path(__file__).resolve().parent.parent / "sql"
    sql_files = sorted(sql_dir.glob("*.sql"))
    assert len(sql_files) == 8

    conn = sqlite3.connect(db_file)
    try:
        for sql_path in sql_files:
            cols, rows = run_sql_file(conn, sql_path)
            assert len(cols) > 0, f"No columns returned by {sql_path.name}"
            if sql_path.name != "01_data_quality_audit.sql":
                assert len(rows) > 0, f"No rows returned by {sql_path.name}"
    finally:
        conn.close()


def test_app_infeasible_keeps_all_four_tabs_accessible() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    next(sb for sb in at.selectbox if sb.label == "MIP Relative Gap").set_value(0.001)
    next(cb for cb in at.checkbox if cb.label == "Enforce Weekly Spend Budget Cap").check()
    at.run()
    next(ni for ni in at.number_input if ni.label.startswith("Weekly Budget Cap")).set_value(1000.0)
    next(cb for cb in at.checkbox if cb.label == "Enforce Ending Inventory >= Safety Stock").check()
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 4
    assert len(at.error) >= 1
    assert any("Likely binding bottleneck(s):" in w.value for w in at.warning)


def test_app_joint_replenishment_banner_shows_lines_and_pos() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    next(cb for cb in at.checkbox if cb.label == "Joint Replenishment (Supplier PO Consolidation)").check()
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 4
    assert any(m.label == "Total Orders (Lines / POs)" for m in at.metric)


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
    sb_labels = [sb.label for sb in at.selectbox]
    sl_labels = [sl.label for sl in at.slider]
    assert "Enforce Total Horizon Spend Budget Cap" in cb_labels
    assert "Case-Pack / Integer Solver Mode" in sb_labels
    assert "Rolling-Horizon Cost-Aware Demand Shift" in cb_labels
    assert "Rolling-Horizon Warehouse Capacity Buffer (%)" in sl_labels
    assert "RH Weekly Time Limit (s)" in sl_labels


def test_sql_07_wape_and_bias_match_scaled_forecast_metrics(tmp_path: Path) -> None:
    from src.predict_optimize import run_predict_then_optimize

    pto_res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=0.005)
    db_file = tmp_path / "sop_wape_test.db"
    build_star_schema(db_file, pto_res=pto_res)
    sql_path = Path(__file__).resolve().parent.parent / "sql" / "07_forecast_accuracy_wape_bias.sql"
    conn = sqlite3.connect(db_file)
    try:
        cols, rows = run_sql_file(conn, sql_path)
    finally:
        conn.close()
    assert "wape_pct" in cols
    assert "forecast_bias_pct" in cols
    wape_idx = cols.index("wape_pct")
    bias_idx = cols.index("forecast_bias_pct")
    cid_idx = cols.index("cluster_id")
    metrics_map = pto_res["forecasting"]["metrics_df"].set_index("Cluster Group")["Test WAPE (%)"].to_dict()
    assert len(rows) == len(metrics_map)
    for r in rows:
        cid = r[cid_idx]
        wape_sql = float(r[wape_idx])
        bias_sql = float(r[bias_idx])
        assert 0.0 <= wape_sql < 50.0
        assert abs(bias_sql) < 50.0
        assert abs(wape_sql - float(metrics_map[cid])) <= 0.15


def test_build_scenario_diff_rows_and_app_new_controls() -> None:
    from src.reporting import build_scenario_diff_rows

    snap_a = {"total_cost": 100.0, "purchase_cost": 60.0, "fixed_order_cost": 20.0, "holding_cost": 15.0, "backorder_cost": 5.0, "fill_rate": 0.95, "total_orders": 10, "peak_warehouse": 500.0, "avg_working_capital": 200.0, "ccc_proxy_days": 10.0}
    snap_b = {"total_cost": 110.0, "purchase_cost": 66.0, "fixed_order_cost": 20.0, "holding_cost": 19.0, "backorder_cost": 5.0, "fill_rate": 0.98, "total_orders": 12, "peak_warehouse": 550.0, "avg_working_capital": 220.0, "ccc_proxy_days": 12.0}
    rows = build_scenario_diff_rows(snap_a, snap_b)
    tot_row = next(r for r in rows if r["Metric"].startswith("Total Cost"))
    assert tot_row["Diff (B - A)"] == 10.0
    assert tot_row["Diff (%)"] == 10.0

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    cb_labels = [cb.label for cb in at.checkbox]
    btn_labels = [b.label for b in at.button]
    assert "Enforce Weekly Cash Outflow Cap (Payment-Terms Lagged)" in cb_labels
    assert "Enforce Dual-Sourcing Cap (Max Supplier Share)" in cb_labels
    assert "Pin Current Run as Snapshot A" in btn_labels
    assert "Re-Optimize Around Overrides" in btn_labels


def test_cached_pto_pipeline_rh_time_limit_cache_hit_and_miss(monkeypatch) -> None:
    import app as sc_app

    captured: list[dict] = []

    def _fake_run(**kwargs) -> dict:
        captured.append(kwargs)
        return {"sentinel": "computed", "rh_time_limit": kwargs["rh_time_limit"]}

    monkeypatch.setattr(sc_app, "load_disk_cache", lambda: {"pto_default": {"sentinel": "disk_cache"}})
    monkeypatch.setattr(sc_app, "run_predict_then_optimize", _fake_run)
    sc_app.cached_pto_pipeline.clear()
    try:
        res_hit = sc_app.cached_pto_pipeline(service_level=0.95, mip_rel_gap=0.005)
        assert res_hit == {"sentinel": "disk_cache"}
        assert captured == []

        res_miss = sc_app.cached_pto_pipeline(service_level=0.95, mip_rel_gap=0.005, rh_time_limit=6.0)
        assert res_miss == {"sentinel": "computed", "rh_time_limit": 6.0}
        assert len(captured) == 1
        assert captured[0]["rh_time_limit"] == 6.0
    finally:
        sc_app.cached_pto_pipeline.clear()
