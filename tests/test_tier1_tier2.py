from pathlib import Path
import copy

import numpy as np
import pandas as pd

from src.baseline import solve_heuristic_baseline
from src.model import load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import audit_retail_history, disaggregate_cluster_orders, run_live_plan, run_predict_then_optimize
from src.stress_test import mutate_scenario


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_joint_replenishment_reduces_fixed_cost_and_tracks_po_shipments() -> None:
    base_data = load_sc_data()
    res_std = solve_milp(base_data, mip_rel_gap=1e-4)
    joint_data = mutate_scenario(base_data, joint_replenishment=True)
    ok, err = validate_sc_data(joint_data)
    assert ok, err
    res_joint = solve_milp(joint_data, mip_rel_gap=1e-4)
    assert res_std["success"] and res_joint["success"]
    assert res_joint["total_cost"] <= res_std["total_cost"] + 1e-4
    assert res_joint["total_po_shipments"] <= res_joint["total_orders"]


def test_end_of_horizon_safety_stock_enforced() -> None:
    base_data = load_sc_data()
    eoh_data = mutate_scenario(base_data, end_of_horizon_safety=True)
    ok, err = validate_sc_data(eoh_data)
    assert ok, err
    res = solve_milp(eoh_data, mip_rel_gap=1e-4)
    assert res["success"]
    assert res["end_inv_ok"]
    safeties = np.array([float(s["safety_stock"]) for s in eoh_data["skus"]])
    assert np.all(res["inventory"][:, -1] >= safeties - 1e-6)


def test_pack_size_integrality_milp_and_baseline() -> None:
    base_data = load_sc_data()
    pack_data = mutate_scenario(base_data, pack_size_override=4.0)
    ok, err = validate_sc_data(pack_data)
    assert ok, err
    res_milp = solve_milp(pack_data, mip_rel_gap=1e-3)
    res_base = solve_heuristic_baseline(pack_data)
    assert res_milp["success"] and res_milp["pack_ok"]
    assert res_base["success"] and res_base["pack_ok"]


def test_budget_constraints_enforced() -> None:
    base_data = load_sc_data()
    b_data = mutate_scenario(base_data, weekly_budget=18000.0, total_budget=95000.0)
    ok, err = validate_sc_data(b_data)
    assert ok, err
    res = solve_milp(b_data, mip_rel_gap=1e-3)
    assert res["success"] and res["budget_ok"]
    assert all(sp <= 18000.0 + 1e-4 for sp in res["weekly_spend"])
    assert (res["purchase_cost"] + res["fixed_order_cost"]) <= 95000.0 + 1e-4


def test_baseline_zero_volume_sku_no_division_by_zero() -> None:
    d = copy.deepcopy(load_sc_data())
    d["skus"][0]["volume"] = 0.0
    ok, err = validate_sc_data(d)
    assert ok, err
    res = solve_heuristic_baseline(d)
    assert res["success"]
    assert np.isfinite(res["total_cost"])


def test_audit_retail_history_detects_uci_anomalies() -> None:
    uci_path = DATA_DIR / "online_retail_II_sku_weekly_train92.csv"
    df = pd.read_csv(uci_path)
    warnings = audit_retail_history(df)
    joined = " ".join(warnings)
    assert "placeholder/missing category" in joined
    assert "zero-demand week" in joined


def test_strict_future_exog_and_disaggregation_sum_preservation(pto_uci) -> None:
    res = pto_uci
    assert res["success"]
    assert np.isfinite(res["rolling_pto_on_actual"]["total_cost"])
    dis_df = res["disaggregated_orders_df"]
    assert not dis_df.empty
    rh_q = res["rolling_pto_on_actual"]["q"]
    expected_int_total = sum(int(round(float(v))) for v in rh_q[rh_q > 1e-6])
    assert int(dis_df["Allocated Qty"].sum()) == expected_int_total


def test_live_plan_mode_default_and_uci(live_default) -> None:
    res_def = live_default
    assert res_def["success"]
    assert res_def["forecast_start_week"] == 105
    assert res_def["live_plan"]["warehouse_ok"]
    assert not res_def["disaggregated_orders_df"].empty

    res_uci = live_default
    assert res_uci["success"]
    assert res_uci["forecast_start_week"] == 105
    assert res_uci["live_plan"]["warehouse_ok"]
    assert not res_uci["disaggregated_orders_df"].empty
