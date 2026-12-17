import io

import numpy as np
from openpyxl import load_workbook

from src.reporting import _build_procurement_excel_bytes, _build_schedule_rows, _build_tab4_excel_bytes
from src.baseline import solve_heuristic_baseline
from src.model import diagnose_infeasibility, evaluate_plan, load_sc_data, solve_milp
from src.predict_optimize import SYNTHETIC_HISTORY_PATH, disaggregate_cluster_orders, load_retail_history, segment_skus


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
        assert row["Cost Basis"] == "Cluster Standard Cost"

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
