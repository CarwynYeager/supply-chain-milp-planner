import copy

import numpy as np
import pandas as pd

from src.reporting import _apply_policy, _build_schedule_rows, _parse_csv_upload
from src.model import diagnose_infeasibility, evaluate_plan, load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import audit_retail_history, run_live_plan, validate_retail_history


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
