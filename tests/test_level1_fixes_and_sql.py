import sqlite3
from pathlib import Path

import numpy as np

from src.model import evaluate_plan, load_sc_data, solve_milp
from src.predict_optimize import _fit_forecast_candidate, load_retail_history, normalize_retail_history_df, segment_skus, solve_rolling_horizon_pto
from src.star_schema import STAR_SCHEMA_TABLES, build_star_schema, run_sql_file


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
    from streamlit.testing.v1 import AppTest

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
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    next(cb for cb in at.checkbox if cb.label == "Joint Replenishment (Supplier PO Consolidation)").check()
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs) == 4
    assert any(m.label == "Total Orders (Lines / POs)" for m in at.metric)
