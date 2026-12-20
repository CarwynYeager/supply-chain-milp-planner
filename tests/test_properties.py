import copy
import io

from hypothesis import given, settings, strategies as st
from tests._hyp import ex
import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest

from app import _is_default_w_max, _matches_preset
from src.reporting import _apply_policy, _build_procurement_excel_bytes, _build_schedule_rows, _from_json, _parse_csv_upload, _to_json
from src.baseline import solve_heuristic_baseline
from src.model import evaluate_plan, is_plan_feasible, load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import forecast_cluster_demands
from src.stress_test import mutate_scenario


@settings(max_examples=ex(8), deadline=None)
@given(
    disruption_factor=st.floats(min_value=0.5, max_value=1.0, allow_nan=False, allow_infinity=False),
    surge_factor=st.floats(min_value=0.8, max_value=1.25, allow_nan=False, allow_infinity=False),
    w_max=st.floats(min_value=1400.0, max_value=2400.0, allow_nan=False, allow_infinity=False),
    safety_mult=st.floats(min_value=0.5, max_value=1.3, allow_nan=False, allow_infinity=False),
    fixed_cost_mult=st.floats(min_value=0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
)
def test_prop_milp_feasible_and_beats_or_equals_baseline(
    disruption_factor: float,
    surge_factor: float,
    w_max: float,
    safety_mult: float,
    fixed_cost_mult: float,
) -> None:
    base_data = load_sc_data()
    sup1_id = base_data["suppliers"][0]["id"]
    sc = mutate_scenario(
        base_data,
        disruption_factor=disruption_factor,
        supplier_id=sup1_id,
        surge_factor=surge_factor,
        w_max=w_max,
        safety_mult=safety_mult,
        fixed_cost_mult=fixed_cost_mult,
    )
    base = solve_heuristic_baseline(sc)
    milp = solve_milp(sc, mip_rel_gap=1e-3, time_limit=30.0)

    assert milp["success"] is True
    assert np.isfinite(milp["total_cost"])
    assert milp["peak_warehouse"] <= sc["warehouse_capacity"] + 1e-4

    ev = evaluate_plan(sc, milp["q"])
    assert abs(ev["total_cost"] - milp["total_cost"]) <= 1e-2

    if base["warehouse_ok"] and base["supplier_cap_ok"] and base["moq_ok"]:
        assert milp["total_cost"] <= base["total_cost"] + 1e-3


@settings(max_examples=ex(6), deadline=None)
@given(
    w_low=st.floats(min_value=1300.0, max_value=1800.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=100.0, max_value=600.0, allow_nan=False, allow_infinity=False),
)
def test_prop_warehouse_relaxation_monotonicity(w_low: float, delta: float) -> None:
    base_data = load_sc_data()
    sc_low = mutate_scenario(base_data, w_max=w_low)
    sc_high = mutate_scenario(base_data, w_max=w_low + delta)

    res_low = solve_milp(sc_low, mip_rel_gap=1e-4, time_limit=30.0)
    res_high = solve_milp(sc_high, mip_rel_gap=1e-4, time_limit=30.0)

    assert res_low["success"] is True
    assert res_high["success"] is True
    assert res_high["total_cost"] <= res_low["total_cost"] * (1.0 + 5e-4) + 1e-2


@settings(max_examples=ex(10), deadline=None)
@given(
    base_level=st.floats(min_value=20.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    amp=st.floats(min_value=0.0, max_value=0.35, allow_nan=False, allow_infinity=False),
    noise_scale=st.floats(min_value=0.02, max_value=0.25, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10000),
    s_lo=st.floats(min_value=0.80, max_value=0.90, allow_nan=False, allow_infinity=False),
    s_hi=st.floats(min_value=0.95, max_value=0.99, allow_nan=False, allow_infinity=False),
)
def test_prop_forecast_conformal_band_and_ss_monotonicity(
    base_level: float,
    amp: float,
    noise_scale: float,
    seed: int,
    s_lo: float,
    s_hi: float,
) -> None:
    rng = np.random.default_rng(seed)
    t = np.arange(1, 61, dtype=float)
    seasonal = 1.0 + amp * np.sin(2.0 * np.pi * t / 52.0)
    trend = 1.0 + 0.002 * t
    noise = rng.normal(1.0, noise_scale, size=len(t))
    series = np.round(np.maximum(0.0, base_level * seasonal * trend * noise), 2)

    fc_lo = forecast_cluster_demands({"SKU-01": series}, train_weeks=48, horizon=12, service_level=s_lo)
    fc_hi = forecast_cluster_demands({"SKU-01": series}, train_weeks=48, horizon=12, service_level=s_hi)

    pred = fc_hi["forecasts"]["SKU-01"]
    low = fc_hi["lower_bounds"]["SKU-01"]
    high = fc_hi["upper_bounds"]["SKU-01"]

    assert np.all(np.isfinite(pred))
    assert np.all(np.isfinite(low))
    assert np.all(np.isfinite(high))
    assert np.all(low >= 0.0)
    assert np.all(low <= pred)
    assert np.all(pred <= high)
    assert fc_hi["safety_stocks"]["SKU-01"] >= fc_lo["safety_stocks"]["SKU-01"]


@settings(max_examples=ex(20), deadline=None)
@given(
    vals=st.lists(st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False), min_size=1, max_size=8),
    count=st.integers(min_value=0, max_value=100),
)
def test_prop_json_roundtrip_and_validator_robustness(vals: list[float], count: int) -> None:
    arr = np.asarray(vals, dtype=float)
    df = pd.DataFrame({"idx": list(range(len(vals))), "val": vals})
    payload = {"count": count, "arr": arr, "df": df, "nested": {"items": vals}}

    restored = _from_json(_to_json(payload))
    assert restored["count"] == count
    assert restored["nested"]["items"] == vals
    np.testing.assert_allclose(restored["arr"], arr)
    pd.testing.assert_frame_equal(restored["df"], df)

    bad_cap = copy.deepcopy(load_sc_data())
    bad_cap["warehouse_capacity"] = -abs(float(vals[0])) - 1.0
    ok_cap, msg_cap = validate_sc_data(bad_cap)
    assert ok_cap is False and isinstance(msg_cap, str) and len(msg_cap) > 0

    bad_dem = copy.deepcopy(load_sc_data())
    bad_dem["skus"][0]["demand"][0] = -abs(float(vals[0])) - 0.5
    ok_dem, msg_dem = validate_sc_data(bad_dem)
    assert ok_dem is False and isinstance(msg_dem, str) and len(msg_dem) > 0

    bad_missing = copy.deepcopy(load_sc_data())
    del bad_missing["suppliers"]
    ok_miss, msg_miss = validate_sc_data(bad_missing)
    assert ok_miss is False and isinstance(msg_miss, str) and len(msg_miss) > 0


@settings(max_examples=ex(15), deadline=None)
@given(
    init_inv=st.floats(min_value=0.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    init_bo=st.floats(min_value=0.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    demands=st.lists(st.floats(min_value=5.0, max_value=60.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    in_tr=st.lists(st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    orders=st.lists(st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=4),
    unit_cost=st.floats(min_value=1.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    h_cost=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_initial_backorder_balance_and_kpi_invariants(
    init_inv: float,
    init_bo: float,
    demands: list[float],
    in_tr: list[float],
    orders: list[float],
    unit_cost: float,
    h_cost: float,
) -> None:
    sc = {
        "horizon": 4,
        "warehouse_capacity": 5000.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": 1,
                "price_multiplier": 1.0,
                "fixed_order_cost": 40.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [500.0, 500.0, 500.0, 500.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item1",
                "base_unit_cost": round(unit_cost, 2),
                "holding_cost": round(h_cost, 2),
                "backorder_penalty": round(2.5 * h_cost, 2),
                "volume": 1.0,
                "safety_stock": 10.0,
                "initial_inventory": round(init_inv, 2),
                "initial_backorder": round(init_bo, 2),
                "base_moq": 0.0,
                "demand": [round(d, 2) for d in demands],
                "in_transit": [round(x, 2) for x in in_tr],
            }
        ],
    }
    q = np.zeros((1, 1, 4), dtype=float)
    q[0, 0, :] = [round(x, 2) for x in orders]
    ev = evaluate_plan(sc, q)
    assert ev["q"][0, 0, 3] == 0.0
    arrivals = np.asarray(sc["skus"][0]["in_transit"], dtype=float).copy()
    for t in range(3):
        arrivals[t + 1] += ev["q"][0, 0, t]
    net_expected = sc["skus"][0]["initial_inventory"] - sc["skus"][0]["initial_backorder"] + np.cumsum(arrivals - np.asarray(sc["skus"][0]["demand"]))
    np.testing.assert_allclose(ev["inventory"][0] - ev["backorder"][0], net_expected, atol=1e-7)
    assert np.all(ev["inventory"][0] * ev["backorder"][0] <= 1e-9)
    assert 0.0 <= ev["fill_rate"] <= 1.0
    assert 0.0 <= ev["value_fill_rate"] <= 1.0
    assert ev["avg_wos"] >= 0.0
    assert ev["inventory_turnover"] >= 0.0
    assert ev["dio_days"] >= 0.0
    assert ev["dpo_days"] >= 0.0
    assert ev["ccc_proxy_days"] == pytest.approx(ev["dio_days"] - ev["dpo_days"], abs=1e-6)


@settings(max_examples=ex(12), deadline=None)
@given(
    joint_rep=st.booleans(),
    end_safety=st.booleans(),
    peak_cap=st.booleans(),
    int_orders=st.booleans(),
    pack_size=st.sampled_from([None, 2.0, 4.0]),
    line_cost=st.sampled_from([None, 0.0, 15.0]),
    use_budget=st.booleans(),
    zero_cost=st.booleans(),
)
def test_prop_policy_combinations_milp_baseline_and_schedule_parity(
    joint_rep: bool,
    end_safety: bool,
    peak_cap: bool,
    int_orders: bool,
    pack_size: float | None,
    line_cost: float | None,
    use_budget: bool,
    zero_cost: bool,
) -> None:
    sc = {
        "horizon": 4,
        "warehouse_capacity": 400.0,
        "joint_replenishment": joint_rep,
        "end_of_horizon_safety": end_safety,
        "enforce_peak_receipt_cap": peak_cap,
        "integer_orders": int_orders,
        "weekly_budget": 1500.0 if use_budget else None,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": 1,
                "price_multiplier": 1.0,
                "fixed_order_cost": 40.0,
                "line_order_cost": line_cost,
                "moq_multiplier": 1.0,
                "weekly_capacity": [120.0, 120.0, 120.0, 120.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item1",
                "base_unit_cost": 0.0 if zero_cost else 10.0,
                "holding_cost": 1.0,
                "backorder_penalty": 4.0,
                "volume": 1.0,
                "safety_stock": 10.0,
                "initial_inventory": 20.0,
                "base_moq": 4.0,
                "demand": [18.0, 22.0, 20.0, 20.0],
                **({"pack_size": pack_size} if pack_size is not None else {}),
            }
        ],
    }
    base = solve_heuristic_baseline(sc)
    milp = solve_milp(sc, mip_rel_gap=1e-3, time_limit=15.0)
    if milp["success"]:
        ev = evaluate_plan(sc, milp["q"])
        assert abs(ev["total_cost"] - milp["total_cost"]) <= 1e-2
        assert is_plan_feasible(milp) is True
        pos_q = milp["q"][milp["q"] > 1e-6]
        if pack_size is not None:
            assert np.all(np.abs(pos_q / pack_size - np.round(pos_q / pack_size)) <= 1e-5)
        elif int_orders:
            assert np.all(np.abs(pos_q - np.round(pos_q)) <= 1e-5)
        rows = _build_schedule_rows(milp, sc)
        assert abs(sum(r["Fixed Cost (USD)"] for r in rows) - milp["fixed_order_cost"]) <= 1e-2
        if base["success"] and milp.get("optimal", True):
            assert milp["total_cost"] <= base["total_cost"] + 1e-2


@settings(max_examples=ex(15), deadline=None)
@given(
    joint_rep=st.booleans(),
    end_safety=st.booleans(),
    pack_size=st.sampled_from([None, 0.0, 5.0]),
    weekly_budget=st.sampled_from([0.0, 15000.0]),
    peak_cap=st.booleans(),
    int_orders=st.booleans(),
    w_max=st.sampled_from([None, 1200.0, 1800.0, 2200.0]),
)
def test_prop_apply_policy_and_w_max_override(
    joint_rep: bool,
    end_safety: bool,
    pack_size: float | None,
    weekly_budget: float,
    peak_cap: bool,
    int_orders: bool,
    w_max: float | None,
) -> None:
    sc = copy.deepcopy(load_sc_data())
    sc["joint_replenishment"] = True
    sc["end_of_horizon_safety"] = True
    sc["enforce_peak_receipt_cap"] = True
    sc["integer_orders"] = True
    sc["weekly_budget"] = 12345.0
    for sku in sc["skus"]:
        sku["pack_size"] = 3.0

    out = _apply_policy(
        sc,
        joint_rep=joint_rep,
        end_safety=end_safety,
        pack_size=pack_size,
        weekly_budget=weekly_budget,
        peak_receipt_cap=peak_cap,
        integer_orders=int_orders,
        w_max=w_max,
    )
    assert out["joint_replenishment"] is joint_rep
    assert out["end_of_horizon_safety"] is end_safety
    assert out["enforce_peak_receipt_cap"] is peak_cap
    assert out["integer_orders"] is int_orders
    assert out["weekly_budget"] == (weekly_budget if weekly_budget > 0 else None)
    if pack_size is None:
        assert all(sku["pack_size"] == 3.0 for sku in out["skus"])
    elif pack_size == 0.0:
        assert all("pack_size" not in sku for sku in out["skus"])
    else:
        assert all(sku["pack_size"] == pack_size for sku in out["skus"])
    expected_w = float(sc["warehouse_capacity"]) if w_max is None else float(w_max)
    assert out["warehouse_capacity"] == expected_w
    assert _is_default_w_max(w_max) is (w_max is None or abs(w_max - float(sc["warehouse_capacity"])) <= 1e-9)


@settings(max_examples=ex(12), deadline=None)
@given(
    bad_val=st.sampled_from(["abc", "-5", "NaN", "inf", ""]),
    use_date=st.booleans(),
    dup_row=st.booleans(),
)
def test_prop_dirty_csv_validation_never_crashes(bad_val: str, use_date: bool, dup_row: bool) -> None:
    if use_date:
        csv_text = f"sku_id,category,week_start_date,demand,unit_price\nA,Cat,2024-01-01,{bad_val},10\n"
    else:
        csv_text = f"sku_id,category,week,demand,unit_price\nA,Cat,1,{bad_val},10\n"
    if dup_row:
        csv_text += "A,Cat,1,12,10\n" if not use_date else "A,Cat,2024-01-01,12,10\n"
    ok, res = _parse_csv_upload(csv_text.encode("utf-8"), min_skus=1, min_weeks=1)
    assert isinstance(ok, bool)
    assert ok is False and isinstance(res, str) and len(res) > 0


@settings(max_examples=ex(15), deadline=None)
@given(
    h_cost=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
    b_mult=st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    init_inv=st.floats(min_value=0.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
)
def test_prop_validate_sc_data_rejects_inflation_and_overflow(h_cost: float, b_mult: float, init_inv: float) -> None:
    sc = copy.deepcopy(load_sc_data())
    sc["skus"][0]["holding_cost"] = h_cost
    sc["skus"][0]["backorder_penalty"] = b_mult * h_cost
    sc["skus"][0]["volume"] = 1.0
    sc["skus"][0]["initial_inventory"] = init_inv
    total_init_vol = sum(float(s["volume"]) * float(s["initial_inventory"]) for s in sc["skus"])
    ok, _ = validate_sc_data(sc)
    if b_mult * h_cost + 1e-9 < 2.0 * h_cost or total_init_vol > float(sc["warehouse_capacity"]) + 1e-6:
        assert ok is False
    else:
        assert ok is True


@settings(max_examples=ex(6), deadline=None)
@given(qty=st.floats(min_value=1.0, max_value=50.0, allow_nan=False, allow_infinity=False))
def test_prop_excel_export_formulas_valid(qty: float) -> None:
    sc = load_sc_data()
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = round(qty, 2)
    plan = evaluate_plan(sc, q)
    sched = _build_schedule_rows(plan, sc)
    wh_rows = [{"Week": f"Wk {t + 1}", "MILP Warehouse (m3)": round(float(plan["warehouse_usage"][t]), 2), "Capacity (m3)": float(sc["warehouse_capacity"]), "Utilization (%)": 0.0} for t in range(int(sc["horizon"]))]
    xlsx_bytes = _build_procurement_excel_bytes(sc, plan, plan, sched, wh_rows)
    wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    ws_po = wb["PO Schedule"]
    assert ws_po.cell(row=2, column=12).value == "=J2*K2"
    assert ws_po.cell(row=3, column=1).value == "TOTAL"
    assert ws_po.cell(row=3, column=10).value == "=SUM(J2:J2)"


@settings(max_examples=ex(10), deadline=None)
@given(
    d0=st.floats(min_value=20.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    d1=st.floats(min_value=20.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    late_it=st.floats(min_value=150.0, max_value=400.0, allow_nan=False, allow_infinity=False),
)
def test_prop_big_m_allows_clearing_pre_arrival_backorder_with_late_in_transit(
    d0: float,
    d1: float,
    late_it: float,
) -> None:
    d0_r, d1_r, late_r = round(d0, 2), round(d1, 2), round(late_it, 2)
    sc = {
        "horizon": 4,
        "warehouse_capacity": 5000.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": 2,
                "price_multiplier": 1.0,
                "fixed_order_cost": 1.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [500.0, 500.0, 500.0, 500.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item1",
                "base_unit_cost": 1.0,
                "holding_cost": 1.0,
                "backorder_penalty": 100.0,
                "volume": 1.0,
                "safety_stock": 0.0,
                "initial_inventory": 0.0,
                "initial_backorder": 0.0,
                "base_moq": 0.0,
                "demand": [d0_r, d1_r, 10.0, 10.0],
                "in_transit": [0.0, 0.0, 0.0, late_r],
            }
        ],
    }
    res = solve_milp(sc, mip_rel_gap=1e-4, use_cache=False)
    assert res["success"] is True and res["optimal"] is True
    assert res["q"][0, 0, 0] >= d0_r + d1_r + 10.0 - 1e-4


@settings(max_examples=ex(10), deadline=None)
@given(
    safety=st.floats(min_value=5.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    demand_wk=st.floats(min_value=5.0, max_value=30.0, allow_nan=False, allow_infinity=False),
)
def test_prop_baseline_fractional_pack_size_with_integer_orders(
    safety: float,
    demand_wk: float,
) -> None:
    sc = copy.deepcopy(load_sc_data())
    sc["integer_orders"] = True
    sc["skus"] = [sc["skus"][0]]
    sc["skus"][0]["pack_size"] = 1.5
    sc["skus"][0]["safety_stock"] = round(safety, 2)
    sc["skus"][0]["demand"] = [round(demand_wk, 2)] * int(sc["horizon"])
    base = solve_heuristic_baseline(sc)
    assert base["success"] is True
    assert is_plan_feasible(base) is True
    nonzero = base["q"][base["q"] > 1e-6]
    assert np.all(np.abs(nonzero - np.round(nonzero)) <= 1e-6)
    assert np.all(np.abs(nonzero / 1.5 - np.round(nonzero / 1.5)) <= 1e-6)


@settings(max_examples=ex(10), deadline=None)
@given(
    train_weeks=st.integers(min_value=14, max_value=22),
    holdout_spike=st.floats(min_value=500.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
)
def test_prop_forecast_cv_no_holdout_leakage_short_train(
    train_weeks: int,
    holdout_spike: float,
) -> None:
    base_series = [10.0 + float((t % 4) * 2) for t in range(train_weeks)]
    s_clean = base_series + [12.0] * 4
    s_spike = base_series + [round(holdout_spike, 2)] * 4
    fc_clean = forecast_cluster_demands({"SKU-1": s_clean}, train_weeks=train_weeks, horizon=4)
    fc_spike = forecast_cluster_demands({"SKU-1": s_spike}, train_weeks=train_weeks, horizon=4)
    m_clean = fc_clean["metrics_df"].iloc[0]
    m_spike = fc_spike["metrics_df"].iloc[0]
    assert m_clean["Selected Model"] == m_spike["Selected Model"]
    assert m_clean["CV MAE"] == pytest.approx(m_spike["CV MAE"], abs=1e-9)
    assert np.isfinite(m_clean["Residual Std"]) and m_clean["Residual Std"] >= 0.0


@settings(max_examples=ex(12), deadline=None)
@given(w_max=st.floats(min_value=500.0, max_value=3000.0, allow_nan=False, allow_infinity=False))
def test_prop_cached_solve_pair_respects_custom_w_max(w_max: float) -> None:
    expected = abs(float(w_max) - 1800.0) <= 1e-9
    assert _matches_preset("Base Case", 1.0, 1.0, w_max, 1.0, 1.0) is expected
