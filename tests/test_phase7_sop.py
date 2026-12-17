import copy

import numpy as np
import pandas as pd

from src.reporting import _apply_policy
from src.baseline import solve_heuristic_baseline
from src.model import (
    diagnose_infeasibility,
    evaluate_plan,
    is_plan_feasible,
    load_sc_data,
    solve_milp,
    validate_sc_data,
)
from src.predict_optimize import (
    SYNTHETIC_HISTORY_PATH,
    forecast_cluster_demands,
    load_retail_history,
    normalize_retail_history_df,
    segment_skus,
    solve_rolling_horizon_pto,
    validate_retail_history,
)


def test_integer_orders_milp_and_baseline() -> None:
    data = copy.deepcopy(load_sc_data())
    data["integer_orders"] = True
    opt = solve_milp(data, mip_rel_gap=1e-3, time_limit=30.0)
    base = solve_heuristic_baseline(data)
    assert opt["success"] is True
    assert opt["pack_ok"] is True
    assert np.allclose(opt["q"], np.round(opt["q"]), atol=1e-4)
    assert np.allclose(base["q"], np.round(base["q"]), atol=1e-4)


def test_baseline_respects_budget_and_peak_receipt_cap() -> None:
    data = copy.deepcopy(load_sc_data())
    data["weekly_budget"] = 12000.0
    data["total_budget"] = 90000.0
    data["enforce_peak_receipt_cap"] = True
    base = solve_heuristic_baseline(data)
    assert base["budget_ok"] is True
    assert base["peak_receipt_ok"] is True
    assert base["success"] == is_plan_feasible(base)


def test_initial_backorder_and_rh_failed_weeks() -> None:
    data = copy.deepcopy(load_sc_data())
    data["skus"][0]["initial_inventory"] = 0.0
    data["skus"][0]["initial_backorder"] = 15.0
    ok, msg = validate_sc_data(data)
    assert ok is True, msg
    q = np.zeros((len(data["suppliers"]), len(data["skus"]), int(data["horizon"])), dtype=float)
    ev = evaluate_plan(data, q)
    in_tr_0 = float(data["skus"][0].get("in_transit", [0.0])[0]) if data["skus"][0].get("in_transit") else 0.0
    assert ev["backorder"][0, 0] >= max(0.0, 15.0 + data["skus"][0]["demand"][0] - in_tr_0) - 1e-6
    assert ev["midweek_receipt_volume"][0] >= 0.0

    hist = load_retail_history(SYNTHETIC_HISTORY_PATH)
    seg = segment_skus(hist, train_weeks=92, base_data=data)
    fc = forecast_cluster_demands(seg["cluster_series"], train_weeks=92, horizon=int(data["horizon"]))
    infeasible_sub = copy.deepcopy(data)
    infeasible_sub["weekly_budget"] = 1.0
    infeasible_sub["end_of_horizon_safety"] = True
    rh = solve_rolling_horizon_pto(
        infeasible_sub,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
    )
    assert len(rh["failed_weeks"]) > 0


def test_validate_sc_data_rejects_non_bool_policies() -> None:
    data = copy.deepcopy(load_sc_data())
    for key in ("enforce_peak_receipt_cap", "integer_orders"):
        bad = copy.deepcopy(data)
        bad[key] = "yes"
        ok, _ = validate_sc_data(bad)
        assert ok is False
    bad_bo = copy.deepcopy(data)
    bad_bo["skus"][0]["initial_backorder"] = -5.0
    assert validate_sc_data(bad_bo)[0] is False


def test_normalize_retail_history_calendar_dates() -> None:
    dates = pd.date_range("2024-01-01", periods=36, freq="W-MON").strftime("%Y-%m-%d").tolist()
    rows = []
    for sku_idx in range(6):
        for d in dates:
            rows.append({"sku_id": f"S{sku_idx}", "category": "CatA", "week_start_date": d, "demand": 10.0 + sku_idx, "unit_price": 5.0})
    df_wsd = pd.DataFrame(rows)
    norm1 = normalize_retail_history_df(df_wsd)
    assert sorted(norm1["week"].unique().tolist()) == list(range(1, 37))
    assert validate_retail_history(df_wsd, min_skus=6, min_weeks=36) == (True, "")

    df_wk_date = df_wsd.rename(columns={"week_start_date": "week"})
    norm2 = normalize_retail_history_df(df_wk_date)
    assert sorted(norm2["week"].unique().tolist()) == list(range(1, 37))
    assert validate_retail_history(df_wk_date, min_skus=6, min_weeks=36) == (True, "")


def test_diagnose_infeasibility_quantitative_details() -> None:
    data = copy.deepcopy(load_sc_data())
    data["warehouse_capacity"] = 200.0
    msgs = diagnose_infeasibility(data)
    assert any("m3" in m or "shortfall" in m for m in msgs)


def test_apply_policy_preserves_per_sku_pack_size() -> None:
    data = copy.deepcopy(load_sc_data())
    data["skus"][0]["pack_size"] = 6.0
    data["skus"][1]["pack_size"] = 12.0
    out = _apply_policy(data, joint_rep=False, end_safety=False, pack_size=None, weekly_budget=0.0)
    assert out["skus"][0]["pack_size"] == 6.0
    assert out["skus"][1]["pack_size"] == 12.0
