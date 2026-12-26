import copy

import numpy as np
import pandas as pd

from src.baseline import solve_heuristic_baseline, solve_silver_meal_baseline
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
    audit_retail_history,
    forecast_cluster_demands,
    load_retail_history,
    normalize_retail_history_df,
    run_live_plan,
    segment_skus,
    solve_rolling_horizon_pto,
    validate_retail_history,
)
from src.reporting import _apply_policy, _build_schedule_rows, _parse_csv_upload
from src.stress_test import (
    run_demand_surge_scenario,
    run_disruption_scenario,
    run_fixed_cost_monotonicity,
    run_service_cost_tradeoff,
)


def _tiny_sc_data() -> dict:
    return {
        "horizon": 4,
        "warehouse_capacity": 500.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Primary",
                "lead_time": 1,
                "price_multiplier": 1.0,
                "fixed_order_cost": 50.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [200.0, 200.0, 200.0, 200.0],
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
                "demand": [10.0, 10.0, 10.0, 10.0],
            }
        ],
    }


def test_milp_optimal_and_evaluator_consistency() -> None:
    data = load_sc_data()
    res = solve_milp(data)
    assert res["success"]
    assert res["warehouse_ok"]
    assert res["supplier_cap_ok"]
    assert res["moq_ok"]
    assert abs(res["objective"] - res["total_cost"]) <= 1e-4


def test_milp_inventory_and_moq_invariants() -> None:
    data = load_sc_data()
    res = solve_milp(data)
    T = int(data["horizon"])
    suppliers = data["suppliers"]
    skus = data["skus"]
    w_max = float(data["warehouse_capacity"])

    q = res["q"]
    inv = res["inventory"]
    bo = res["backorder"]

    for i, sku in enumerate(skus):
        prev_net = float(sku["initial_inventory"])
        in_transit = [float(v) for v in sku.get("in_transit", [])]
        demand = [float(v) for v in sku["demand"]]
        for t in range(T):
            arr = in_transit[t] if t < len(in_transit) else 0.0
            for s_idx, sup in enumerate(suppliers):
                lead = int(sup["lead_time"])
                if t - lead >= 0:
                    arr += float(q[s_idx, i, t - lead])
            curr_net = float(inv[i, t] - bo[i, t])
            assert abs(curr_net - (prev_net + arr - demand[t])) <= 1e-6
            prev_net = curr_net

    for t in range(T):
        vol_t = sum(float(skus[i]["volume"]) * float(inv[i, t]) for i in range(len(skus)))
        assert vol_t <= w_max + 1e-6

    for s_idx, sup in enumerate(suppliers):
        moq_mult = float(sup["moq_multiplier"])
        caps = [float(v) for v in sup["weekly_capacity"]]
        for t in range(T):
            assert float(np.sum(q[s_idx, :, t])) <= caps[t] + 1e-6
            for i, sku in enumerate(skus):
                moq_val = float(sku["base_moq"]) * moq_mult
                qty = float(q[s_idx, i, t])
                assert qty == 0.0 or qty >= moq_val - 1e-6


def test_baseline_feasible_and_milp_outperforms() -> None:
    data = load_sc_data()
    base = solve_heuristic_baseline(data)
    opt = solve_milp(data)
    assert base["success"]
    assert base["warehouse_ok"]
    assert base["supplier_cap_ok"]
    assert base["moq_ok"]
    assert opt["success"]
    savings_pct = (base["total_cost"] - opt["total_cost"]) / base["total_cost"]
    assert savings_pct >= 0.03


def test_supplier_disruption_stress() -> None:
    data = load_sc_data()
    res = run_disruption_scenario(data)
    assert res["baseline"]["success"]
    assert res["milp"]["success"]
    assert res["milp"]["warehouse_ok"]
    assert res["milp"]["supplier_cap_ok"]
    assert res["milp"]["moq_ok"]
    assert res["milp"]["total_cost"] < res["baseline"]["total_cost"]


def test_peak_demand_surge_stress() -> None:
    data = load_sc_data()
    res = run_demand_surge_scenario(data)
    assert res["baseline"]["success"]
    assert res["milp"]["success"]
    assert res["milp"]["warehouse_ok"]
    assert res["milp"]["supplier_cap_ok"]
    assert res["milp"]["moq_ok"]
    assert res["milp"]["total_cost"] < res["baseline"]["total_cost"]


def test_service_cost_tradeoff_curve() -> None:
    data = load_sc_data()
    rows = run_service_cost_tradeoff(data, multipliers=[0.5, 1.0, 1.5])
    assert len(rows) == 3
    for row in rows:
        assert row["success"]
    costs = [r["total_cost"] for r in rows]
    assert costs[0] <= costs[1] + 1e-1
    assert costs[1] <= costs[2] + 1e-1


def test_fixed_order_cost_monotonicity() -> None:
    data = load_sc_data()
    res = run_fixed_cost_monotonicity(data, scale_low=0.5, scale_high=2.0)
    assert res["low"]["success"]
    assert res["high"]["success"]
    assert res["high"]["total_orders"] <= res["low"]["total_orders"]
    assert res["high"]["total_cost"] >= res["low"]["total_cost"]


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


def test_fifo_fill_rate_persistent_backorder() -> None:
    sc = _tiny_sc_data()
    q = np.zeros((1, 1, 4), dtype=float)
    q[0, 0, 0] = 10.0
    q[0, 0, 1] = 10.0
    q[0, 0, 2] = 10.0
    ev = evaluate_plan(sc, q)
    assert abs(ev["fill_rate"] - 0.0) <= 1e-9


def test_big_m_pack_size_does_not_cause_spurious_infeasibility() -> None:
    sc = _tiny_sc_data()
    sc["horizon"] = 2
    sc["end_of_horizon_safety"] = True
    sc["suppliers"][0]["weekly_capacity"] = [100.0, 100.0]
    sc["skus"][0]["demand"] = [0.0, 0.0]
    sc["skus"][0]["safety_stock"] = 41.0
    sc["skus"][0]["pack_size"] = 25.0
    res = solve_milp(sc, mip_rel_gap=1e-4, time_limit=10.0)
    assert res["success"] is True
    assert abs(float(res["q"][0, 0, 0]) - 50.0) <= 1e-6


def test_validate_sc_data_rejects_low_backorder_penalty() -> None:
    sc = load_sc_data()
    bad = copy.deepcopy(sc)
    bad["skus"][0]["holding_cost"] = 5.0
    bad["skus"][0]["backorder_penalty"] = 2.0
    ok, msg = validate_sc_data(bad)
    assert ok is False
    assert "backorder_penalty" in msg


def test_build_schedule_rows_joint_replenishment_fixed_cost_matches_model() -> None:
    sc = load_sc_data()
    sc["joint_replenishment"] = True
    for sup in sc["suppliers"]:
        sup["line_order_cost"] = 25.0
    res = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0)
    assert res["success"] is True
    rows = _build_schedule_rows(res, sc)
    table_fixed_sum = sum(r["Fixed Cost (USD)"] for r in rows)
    assert abs(table_fixed_sum - res["fixed_order_cost"]) <= 1e-2


def test_apply_policy_can_disable_json_embedded_policies() -> None:
    sc = load_sc_data()
    sc["joint_replenishment"] = True
    sc["end_of_horizon_safety"] = True
    sc["weekly_budget"] = 20000.0
    for sku in sc["skus"]:
        sku["pack_size"] = 4.0
    cleared = _apply_policy(sc, False, False, 0.0, 0.0)
    assert cleared["joint_replenishment"] is False
    assert cleared["end_of_horizon_safety"] is False
    assert cleared["weekly_budget"] is None
    assert all("pack_size" not in sku for sku in cleared["skus"])


def test_diagnose_infeasibility_identifies_tight_weekly_budget() -> None:
    sc = load_sc_data()
    sc["end_of_horizon_safety"] = True
    sc["weekly_budget"] = 100.0
    res = solve_milp(sc, mip_rel_gap=1e-2, time_limit=10.0)
    assert res["success"] is False
    bottlenecks = diagnose_infeasibility(sc)
    assert any("weekly_budget" in b for b in bottlenecks)


def test_live_mode_accepts_24_week_csv_validation() -> None:
    rows = []
    for w in range(1, 25):
        for k in range(1, 7):
            rows.append(
                {
                    "week": w,
                    "sku_id": f"R-{k:02d}",
                    "category": "CatA",
                    "unit_price": 10.0 + k,
                    "demand": 20.0 + w,
                }
            )
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    ok_live, _ = _parse_csv_upload(csv_bytes, min_skus=6, min_weeks=24)
    ok_backtest, _ = _parse_csv_upload(csv_bytes, min_skus=6, min_weeks=36)
    assert ok_live is True
    assert ok_backtest is False


def test_build_schedule_rows_handles_null_line_order_cost() -> None:
    sc = load_sc_data()
    sc["joint_replenishment"] = True
    for sup in sc["suppliers"]:
        sup["line_order_cost"] = None
    res = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0)
    assert res["success"] is True
    rows = _build_schedule_rows(res, sc)
    table_fixed_sum = sum(r["Fixed Cost (USD)"] for r in rows)
    assert abs(table_fixed_sum - res["fixed_order_cost"]) <= 1e-2


def test_live_plan_infeasible_returns_failed_data_for_diagnosis() -> None:
    rows = []
    for w in range(1, 25):
        for k in range(1, 7):
            rows.append(
                {
                    "week": w,
                    "sku_id": f"R-{k:02d}",
                    "category": "CatA",
                    "unit_price": 10.0 + k,
                    "demand": 20.0 + w,
                }
            )
    hist_df = pd.DataFrame(rows)
    sc = load_sc_data()
    sc["end_of_horizon_safety"] = True
    sc["weekly_budget"] = 1.0
    res = run_live_plan(history_df=hist_df, base_data=sc, mip_rel_gap=1e-2, time_limit=10.0)
    assert res["success"] is False
    assert "failed_data" in res
    bottlenecks = diagnose_infeasibility(res["failed_data"])
    assert any("weekly_budget" in b for b in bottlenecks)


def test_dirty_csv_validation_cold_start_and_live_holiday_warning() -> None:
    bad_week_df = pd.DataFrame([{"week": "invalid_week", "sku_id": "R-01", "category": "CatA", "unit_price": 10.0, "demand": 5.0}])
    ok_w, msg_w = validate_retail_history(bad_week_df, min_skus=1, min_weeks=1)
    assert ok_w is False and "week" in msg_w

    bad_dem_df = pd.DataFrame([{"week": 1, "sku_id": "R-01", "category": "CatA", "unit_price": 10.0, "demand": "abc"}])
    ok_d, msg_d = _parse_csv_upload(bad_dem_df.to_csv(index=False).encode("utf-8"), min_skus=1, min_weeks=1)
    assert ok_d is False and "demand" in msg_d

    dup_df = pd.DataFrame([
        {"week": 1, "sku_id": "R-01", "category": "CatA", "unit_price": 10.0, "demand": 5.0},
        {"week": 1, "sku_id": "R-01", "category": "CatA", "unit_price": 10.0, "demand": 6.0},
    ])
    ok_dup, msg_dup = validate_retail_history(dup_df, min_skus=1, min_weeks=1)
    assert ok_dup is False and "duplicate" in msg_dup

    rows = []
    for w in range(1, 25):
        for k in range(1, 7):
            rows.append({"week": w, "sku_id": f"R-{k:02d}", "category": "CatA", "unit_price": 10.0 + k, "demand": 20.0 + w, "is_holiday": 0})
    rows.append({"week": 24, "sku_id": "R-COLD", "category": "CatA", "unit_price": 15.0, "demand": 5.0, "is_holiday": 0})
    hist_df = pd.DataFrame(rows)
    warns = audit_retail_history(hist_df, train_weeks=20)
    assert any("cold-start" in w for w in warns)

    live_res = run_live_plan(history_df=hist_df[hist_df["sku_id"] != "R-COLD"], mip_rel_gap=1e-2, time_limit=10.0)
    assert live_res["success"] is True
    assert any("< 52" in w for w in live_res.get("warnings", []))


def test_w_max_propagates_to_tab3_and_tab4_while_preserving_default_cache() -> None:
    from app import cached_live_plan, cached_pto_pipeline, cached_stress_suite, load_disk_cache

    sc = load_sc_data()
    assert _apply_policy(sc, False, False, 0.0, 0.0)["warehouse_capacity"] == sc["warehouse_capacity"]
    assert _apply_policy(sc, False, False, 0.0, 0.0, w_max=1200.0)["warehouse_capacity"] == 1200.0

    disk = load_disk_cache()
    default_w = float(sc["warehouse_capacity"])

    suite_default = cached_stress_suite(mip_gap=0.001, w_max=default_w)
    assert suite_default is disk["stress_suites"]["0.001"]
    suite_custom = cached_stress_suite(mip_gap=0.001, w_max=1200.0)
    assert suite_custom is not disk["stress_suites"]["0.001"]
    assert suite_custom["disruption"]["milp"]["peak_warehouse"] <= 1200.0 + 1e-6
    assert suite_custom["surge"]["milp"]["peak_warehouse"] <= 1200.0 + 1e-6

    live_default = cached_live_plan(service_level=0.95, mip_rel_gap=0.005, w_max=default_w)
    assert live_default is disk["live_default"]
    live_custom = cached_live_plan(service_level=0.95, mip_rel_gap=0.005, w_max=1200.0)
    assert live_custom is not disk["live_default"]
    assert live_custom["live_data"]["warehouse_capacity"] == 1200.0
    assert live_custom["live_plan"]["peak_warehouse"] <= 1200.0 + 1e-6

    pto_default = cached_pto_pipeline(service_level=0.95, mip_rel_gap=0.005, w_max=default_w)
    assert pto_default is disk["pto_default"]
    pto_custom = cached_pto_pipeline(service_level=0.95, mip_rel_gap=0.005, w_max=1200.0)
    assert pto_custom is not disk["pto_default"]
    assert pto_custom["oracle_on_actual"]["peak_warehouse"] <= 1200.0 + 1e-6


def test_solve_milp_rejects_low_backorder_penalty_directly() -> None:
    sc = load_sc_data()
    sc["skus"][0]["backorder_penalty"] = 0.5 * float(sc["skus"][0]["holding_cost"])
    res = solve_milp(sc, mip_rel_gap=1e-4, use_cache=False)
    assert res["success"] is False
    assert "backorder_penalty" in res["message"]


def test_solve_milp_reports_achieved_gap() -> None:
    sc = load_sc_data()
    res = solve_milp(sc, mip_rel_gap=1e-4, time_limit=30.0, use_cache=False)
    assert res["success"] is True
    assert res["optimal"] is True
    assert res["achieved_gap"] is not None
    assert res["achieved_gap"] <= 1e-4 + 1e-6


def test_silver_meal_baseline_beats_order_up_to_and_respects_policies() -> None:
    sc = load_sc_data()
    base = solve_heuristic_baseline(sc)
    sm = solve_silver_meal_baseline(sc)
    milp = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0)
    assert is_plan_feasible(sm)
    assert milp["total_cost"] <= sm["total_cost"] + 1e-4
    assert sm["total_cost"] <= base["total_cost"] + 1e-4
    assert sm["total_orders"] <= base["total_orders"]

    pol = _apply_policy(sc, joint_rep=True, end_safety=False, pack_size=5.0, weekly_budget=18000.0, peak_receipt_cap=True)
    sm_pol = solve_silver_meal_baseline(pol)
    assert is_plan_feasible(sm_pol)
    assert sm_pol["warehouse_ok"] and sm_pol["peak_receipt_ok"] and sm_pol["pack_ok"] and sm_pol["budget_ok"]


def test_evaluate_plan_cumulative_vs_ontime_fill_rate() -> None:
    sc = _tiny_sc_data()
    sc["horizon"] = 2
    sc["suppliers"][0]["lead_time"] = 0
    sc["suppliers"][0]["weekly_capacity"] = [100.0, 100.0]
    sc["skus"][0]["demand"] = [10.0, 10.0]
    sc["skus"][0]["initial_inventory"] = 0.0
    q = np.zeros((1, 1, 2), dtype=float)
    q[0, 0, 0] = 4.0
    q[0, 0, 1] = 16.0
    ev = evaluate_plan(sc, q)
    assert abs(ev["fill_rate"] - 0.7) <= 1e-9
    assert abs(ev["cumulative_fill_rate"] - 1.0) <= 1e-9
    assert 0.0 <= ev["fill_rate"] < ev["cumulative_fill_rate"] <= 1.0


def test_economic_parameter_audit_and_min_fill_rate_protection() -> None:
    from src.model import audit_economic_parameters

    sc = _tiny_sc_data()
    sc["horizon"] = 3
    sc["suppliers"][0]["lead_time"] = 0
    sc["suppliers"][0]["weekly_capacity"] = [200.0, 200.0, 200.0]
    sc["skus"][0]["initial_inventory"] = 0.0
    sc["skus"][0]["demand"] = [20.0, 20.0, 20.0]
    sc["skus"][0]["base_unit_cost"] = 50.0
    sc["skus"][0]["backorder_penalty"] = 10.0

    warns = audit_economic_parameters(sc)
    assert any("Economic parameter alert" in w for w in warns)

    res_unprotected = solve_milp(sc, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res_unprotected["success"] is True
    assert res_unprotected["fill_rate"] < 0.1

    sc_guarded = copy.deepcopy(sc)
    sc_guarded["min_fill_rate"] = 0.90
    res_guarded = solve_milp(sc_guarded, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res_guarded["success"] is True
    assert res_guarded["fill_rate_ok"] is True
    assert res_guarded["fill_rate"] >= 0.90 - 1e-6


def test_relative_order_eps_and_tight_big_m_invariants() -> None:
    from src.model import _order_eps

    q_huge = np.array([[[1e8, 1e-5]]])
    eps_huge = _order_eps(q_huge, np.array([[50.0]]))
    assert eps_huge > 1e-5
    assert eps_huge <= 5.0

    q_small = np.array([[[0.5, 0.0]]])
    eps_small = _order_eps(q_small, np.array([[0.2]]))
    assert eps_small < 0.2

    sc = load_sc_data()
    res = solve_milp(sc, mip_rel_gap=1e-4, time_limit=20.0, use_cache=False)
    assert res["success"] is True
    assert abs(res["total_cost"] - 96422.19) <= 1e-2

    sc_prune = _tiny_sc_data()
    sc_prune["suppliers"][0]["weekly_capacity"] = [5.0, 50.0, 50.0, 50.0]
    sc_prune["skus"][0]["base_moq"] = 10.0
    res_p = solve_milp(sc_prune, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res_p["success"] is True
    assert float(res_p["q"][0, 0, 0]) == 0.0


def test_solve_milp_invalid_pack_mode_fails() -> None:
    sc = _tiny_sc_data()
    res = solve_milp(sc, pack_mode="invalid_mode", use_cache=False)
    assert res["success"] is False
    assert "Invalid pack_mode" in res["message"]


def test_solve_milp_relaxed_round_pack_feasible() -> None:
    sc = load_sc_data()
    for sku in sc["skus"]:
        sku["pack_size"] = 12.0
    res = solve_milp(sc, mip_rel_gap=0.015, time_limit=10.0, use_cache=False, pack_mode="relaxed_round")
    assert res["success"] is True
    assert res["optimal"] is False
    assert res["pack_mode_used"] == "relaxed_round"
    assert is_plan_feasible(res) is True
    assert res["pack_ok"] is True
    assert res["moq_ok"] is True


def test_solve_milp_auto_pack_mode_small_hard_and_infeasible() -> None:
    sc_small = _tiny_sc_data()
    sc_small["skus"][0]["pack_size"] = 4.0
    res_small = solve_milp(sc_small, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False, pack_mode="auto")
    assert res_small["success"] is True
    assert res_small["optimal"] is True
    assert res_small["pack_mode_used"] == "strict_milp"
    assert res_small["pack_ok"] is True

    sc_hard = load_sc_data()
    for sku in sc_hard["skus"]:
        sku["pack_size"] = 12.0
    res_hard = solve_milp(sc_hard, mip_rel_gap=0.015, time_limit=0.1, use_cache=False, pack_mode="auto")
    assert res_hard["success"] is True
    assert is_plan_feasible(res_hard) is True
    assert res_hard["pack_ok"] is True

    sc_inf = _tiny_sc_data()
    sc_inf["end_of_horizon_safety"] = True
    sc_inf["warehouse_capacity"] = 5.0
    sc_inf["skus"][0]["initial_inventory"] = 0.0
    sc_inf["skus"][0]["safety_stock"] = 50.0
    sc_inf["skus"][0]["pack_size"] = 12.0
    res_inf = solve_milp(sc_inf, mip_rel_gap=1e-3, time_limit=5.0, use_cache=False, pack_mode="auto")
    assert res_inf["success"] is False


def test_cash_outflow_budget_lagged_vs_weekly_budget_and_baseline() -> None:
    sc = _tiny_sc_data()
    sc["horizon"] = 4
    sc["suppliers"][0]["lead_time"] = 0
    sc["suppliers"][0]["fixed_order_cost"] = 0.0
    sc["suppliers"][0]["payment_terms_days"] = 28.0
    sc["suppliers"][0]["weekly_capacity"] = [500.0] * 4
    sc["skus"][0]["initial_inventory"] = 0.0
    sc["skus"][0]["safety_stock"] = 0.0
    sc["skus"][0]["base_unit_cost"] = 10.0
    sc["skus"][0]["base_moq"] = 1.0
    sc["skus"][0]["demand"] = [20.0, 20.0, 10.0, 10.0]

    sc_wb = copy.deepcopy(sc)
    sc_wb["end_of_horizon_safety"] = False
    sc_wb["weekly_budget"] = 150.0
    sc_wb["min_fill_rate"] = 1.0
    res_wb = solve_milp(sc_wb, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res_wb["success"] is False

    sc_co = copy.deepcopy(sc)
    sc_co["cash_outflow_budget"] = 150.0
    sc_co["min_fill_rate"] = 1.0
    res_co = solve_milp(sc_co, mip_rel_gap=1e-4, time_limit=10.0, use_cache=False)
    assert res_co["success"] is True
    assert res_co["cash_outflow_ok"] is True
    assert max(res_co["weekly_cash_outflow"]) <= 150.0 + 1e-4

    base_co = solve_heuristic_baseline(sc_co)
    assert base_co["cash_outflow_ok"] is True

    sc_tight = copy.deepcopy(sc_co)
    sc_tight["suppliers"][0]["payment_terms_days"] = 0.0
    sc_tight["cash_outflow_budget"] = 10.0
    res_tight = solve_milp(sc_tight, mip_rel_gap=1e-2, time_limit=10.0, use_cache=False)
    assert res_tight["success"] is False
    bns = diagnose_infeasibility(sc_tight)
    assert any("cash_outflow_budget" in b for b in bns)


def test_max_supplier_share_dual_sourcing_and_diagnose() -> None:
    sc = load_sc_data()
    unconstrained = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0, use_cache=False)
    assert unconstrained["success"] is True
    assert max(unconstrained["supplier_volume_shares"].values()) > 0.70

    sc_ds = copy.deepcopy(sc)
    sc_ds["max_supplier_share"] = 0.60
    res_ds = solve_milp(sc_ds, mip_rel_gap=1e-3, time_limit=20.0, use_cache=False)
    assert res_ds["success"] is True
    assert res_ds["supplier_share_ok"] is True
    assert max(res_ds["supplier_volume_shares"].values()) <= 0.60 + 1e-5
    assert res_ds["total_cost"] >= unconstrained["total_cost"] - 1e-4

    sc_bad = copy.deepcopy(sc)
    sc_bad["min_fill_rate"] = 0.50
    sc_bad["max_supplier_share"] = 0.20
    res_bad = solve_milp(sc_bad, mip_rel_gap=1e-2, time_limit=10.0, use_cache=False)
    assert res_bad["success"] is False
    assert any("max_supplier_share" in b for b in diagnose_infeasibility(sc_bad))


def test_po_overrides_exact_min_max_cost_invariant_and_validation() -> None:
    from src.model import compute_override_impact

    sc = load_sc_data()
    base_opt = solve_milp(sc, mip_rel_gap=1e-3, time_limit=20.0, use_cache=False)
    assert base_opt["success"] is True

    sc_ov = copy.deepcopy(sc)
    sc_ov["po_overrides"] = [
        {"supplier_id": "SUP-2", "sku_id": "SKU-01", "week": 2, "mode": "exact", "qty": 60.0},
        {"supplier_id": "SUP-3", "sku_id": "SKU-03", "week": 3, "mode": "min", "qty": 30.0},
        {"supplier_id": "SUP-1", "sku_id": "SKU-02", "week": 1, "mode": "max", "qty": 0.0},
    ]
    ov_opt = solve_milp(sc_ov, mip_rel_gap=1e-3, time_limit=20.0, use_cache=False)
    assert ov_opt["success"] is True
    assert ov_opt["overrides_ok"] is True
    assert abs(float(ov_opt["q"][1, 0, 1]) - 60.0) <= 1e-4
    assert float(ov_opt["q"][2, 2, 2]) >= 30.0 - 1e-4
    assert float(ov_opt["q"][0, 1, 0]) <= 1e-6

    impact = compute_override_impact(base_opt, ov_opt)
    assert impact["cost_of_override"] >= -1e-4

    sc_past = copy.deepcopy(sc)
    sc_past["po_overrides"] = [{"supplier_id": "SUP-1", "sku_id": "SKU-01", "week": 12, "mode": "exact", "qty": 40.0}]
    res_past = solve_milp(sc_past, mip_rel_gap=1e-3, time_limit=10.0, use_cache=False)
    assert res_past["success"] is False

    sc_inf = copy.deepcopy(sc)
    sc_inf["po_overrides"] = [{"supplier_id": "SUP-3", "sku_id": "SKU-01", "week": 1, "mode": "exact", "qty": 5000.0}]
    res_inf = solve_milp(sc_inf, mip_rel_gap=1e-2, time_limit=10.0, use_cache=False)
    assert res_inf["success"] is False
    assert any("po_overrides" in b for b in diagnose_infeasibility(sc_inf))


def test_run_fill_rate_pareto_monotone_and_knee() -> None:
    from src.stress_test import run_fill_rate_pareto

    sc = _tiny_sc_data()
    sc["horizon"] = 4
    sc["suppliers"][0]["lead_time"] = 0
    sc["suppliers"][0]["fixed_order_cost"] = 50.0
    sc["suppliers"][0]["weekly_capacity"] = [200.0] * 4
    sc["skus"][0]["initial_inventory"] = 0.0
    sc["skus"][0]["safety_stock"] = 0.0
    sc["skus"][0]["base_unit_cost"] = 20.0
    sc["skus"][0]["holding_cost"] = 1.0
    sc["skus"][0]["backorder_penalty"] = 3.0
    sc["skus"][0]["base_moq"] = 1.0
    sc["skus"][0]["demand"] = [20.0, 20.0, 20.0, 20.0]

    pareto = run_fill_rate_pareto(sc, targets=[0.50, 0.70, 0.90, 1.00], mip_rel_gap=1e-4, time_limit=10.0)
    pts = [p for p in pareto["points"] if p["success"]]
    assert len(pts) >= 3
    for idx in range(len(pts) - 1):
        assert pts[idx]["total_cost"] <= pts[idx + 1]["total_cost"] + 1e-4
    k_idx = pareto["knee_index"]
    assert k_idx is not None and 0 <= k_idx < len(pareto["points"])
    assert pareto["points"][k_idx]["success"] is True


def test_apply_policy_can_disable_json_max_supplier_share() -> None:
    sc = load_sc_data()
    sc["max_supplier_share"] = 0.60
    cleared = _apply_policy(sc, False, False, 0.0, 0.0, max_supplier_share=1.0)
    assert cleared["max_supplier_share"] is None


def test_select_pareto_knee_rejects_concave_middle_point() -> None:
    from src.stress_test import _select_pareto_knee

    convex_pts = [
        {"success": True, "fill_rate": 0.85, "total_cost": 100.0},
        {"success": True, "fill_rate": 0.95, "total_cost": 110.0},
        {"success": True, "fill_rate": 1.00, "total_cost": 200.0},
    ]
    assert _select_pareto_knee(convex_pts) == 1

    concave_pts = [
        {"success": True, "fill_rate": 0.85, "total_cost": 100.0},
        {"success": True, "fill_rate": 0.92, "total_cost": 195.0},
        {"success": True, "fill_rate": 1.00, "total_cost": 200.0},
    ]
    assert _select_pareto_knee(concave_pts) == 0


def test_is_operational_feasible_separates_end_inv_but_keeps_fill_rate() -> None:
    from src.model import is_operational_feasible, is_plan_feasible

    base_metrics = {
        "warehouse_ok": True,
        "peak_receipt_ok": True,
        "supplier_cap_ok": True,
        "moq_ok": True,
        "end_inv_ok": False,
        "budget_ok": True,
        "cash_outflow_ok": True,
        "supplier_share_ok": True,
        "overrides_ok": True,
        "pack_ok": True,
        "fill_rate_ok": True,
    }
    assert is_plan_feasible(base_metrics) is False
    assert is_operational_feasible(base_metrics) is True

    low_fill = dict(base_metrics, end_inv_ok=True, fill_rate_ok=False)
    assert is_operational_feasible(low_fill) is False


def test_pack_mode_auto_respects_time_limit(monkeypatch) -> None:
    import src.model as mdl

    sc = load_sc_data()
    for sku in sc["skus"]:
        sku["pack_size"] = 12.0
    sc["integer_orders"] = True
    seen_tls = []

    def fake_core(data, a, steps, is_int_ord, mip_rel_gap, time_limit, allow_warehouse_slack, relax_q_integrality=False):
        seen_tls.append((relax_q_integrality, float(time_limit)))
        return {
            "success": True,
            "optimal": False,
            "status": 1,
            "message": "Time limit",
            "achieved_gap": 0.50,
            "solve_time_sec": float(time_limit),
            "total_cost": 100.0,
        }

    monkeypatch.setattr(mdl, "_solve_milp_core", fake_core)
    out = mdl.solve_milp(sc, mip_rel_gap=0.01, time_limit=2.0, use_cache=False, pack_mode="auto")
    assert out["success"] is True
    assert len(seen_tls) == 2
    assert seen_tls[0] == (False, 1.4)
    assert seen_tls[1][0] is True
    assert 1.5 - 1e-6 <= seen_tls[1][1] <= 2.0 + 1e-6


def test_assess_milp_scale_and_guard_for_large_n() -> None:
    from src.model import assess_milp_scale

    small_sc = load_sc_data()
    small_info = assess_milp_scale(small_sc)
    assert small_info["is_large_scale"] is False
    assert small_info["warning"] is None
    small_res = solve_milp(small_sc, mip_rel_gap=1e-2, time_limit=5.0, use_cache=False)
    assert small_res["scale_warning"] is None

    large_sc = copy.deepcopy(small_sc)
    base_skus = small_sc["skus"]
    large_skus = []
    for k in range(60):
        item = copy.deepcopy(base_skus[k % len(base_skus)])
        item["id"] = f"SKU-{k + 1:03d}"
        large_skus.append(item)
    large_sc["skus"] = large_skus
    large_sc["warehouse_capacity"] = float(small_sc["warehouse_capacity"]) * 10.0

    large_info = assess_milp_scale(large_sc)
    assert large_info["n_skus"] == 60
    assert large_info["n_binary_vars"] == 3 * 60 * 12
    assert large_info["is_large_scale"] is True
    assert "clustering" in str(large_info["warning"])

    guarded_res = solve_milp(large_sc, mip_rel_gap=1e-2, time_limit=5.0, use_cache=False, max_direct_skus=30)
    assert guarded_res["success"] is False
    assert guarded_res["solve_time_sec"] < 0.2
    assert "max_direct_skus=30" in guarded_res["message"]
    assert guarded_res["scale_warning"] == large_info["warning"]

