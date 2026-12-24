import copy
from datetime import date, timedelta
import io
import json
import math
import sqlite3
import tempfile

from hypothesis import given, settings, strategies as st
from tests._hyp import ex
import numpy as np
from openpyxl import load_workbook
import pandas as pd
import pytest

from app import PRESETS, _build_scenario_sig, _matches_preset, _no_policy, _parse_json_upload, _resolve_po_override_state
from src.baseline import solve_heuristic_baseline, solve_silver_meal_baseline
from src.model import (
    _effective_order_steps,
    compute_override_impact,
    diagnose_infeasibility,
    evaluate_plan,
    is_plan_feasible,
    load_sc_data,
    solve_milp,
    validate_sc_data,
)
from src.predict_optimize import (
    EXOG_COLS,
    _build_orig_precomp,
    _build_robust_candidates,
    _elastic_net_fit,
    _fit_forecast_candidate,
    _ridge_predict,
    _standardize,
    clean_retail_history_df,
    disaggregate_cluster_orders,
    forecast_cluster_demands,
    load_retail_history,
    normalize_retail_history_df,
    run_predict_then_optimize,
    solve_rolling_horizon_baseline,
    validate_retail_history,
)
from src.reporting import (
    _apply_policy,
    _build_procurement_excel_bytes,
    _build_schedule_rows,
    _build_tab4_excel_bytes,
    _from_json,
    _to_json,
)
from src.star_schema import STAR_SCHEMA_TABLES, build_star_schema
from src.stress_test import (
    _run_pair,
    _select_pareto_knee,
    mutate_scenario,
    run_demand_surge_scenario,
    run_disruption_scenario,
    run_fixed_cost_monotonicity,
    run_service_cost_tradeoff,
    run_stress_suite,
)


def _two_by_two_data(
    horizon: int = 4,
    joint_replenishment: bool = False,
    end_of_horizon_safety: bool = False,
    enforce_peak_receipt_cap: bool = False,
    integer_orders: bool = False,
    pack_size: float | None = None,
    weekly_budget: float | None = None,
    total_budget: float | None = None,
    line_cost: float = 0.0,
    terms: tuple[int, int] = (0, 30),
    leads: tuple[int, int] = (0, 1),
    caps_mat: list[list[float]] | None = None,
    demands_mat: list[list[float]] | None = None,
    vols: tuple[float, float] = (1.0, 2.0),
    base_costs: tuple[float, float] = (10.0, 20.0),
    p_mults: tuple[float, float] = (1.0, 1.2),
    init_invs: tuple[float, float] = (10.0, 5.0),
    init_bos: tuple[float, float] = (0.0, 0.0),
    w_max: float = 1000.0,
    currency_unit: str = "USD",
) -> dict:
    c_mat = caps_mat or [[100.0] * horizon, [100.0] * horizon]
    d_mat = demands_mat or [[10.0] * horizon, [8.0] * horizon]
    return {
        "horizon": horizon,
        "warehouse_capacity": w_max,
        "currency_unit": currency_unit,
        "joint_replenishment": joint_replenishment,
        "end_of_horizon_safety": end_of_horizon_safety,
        "enforce_peak_receipt_cap": enforce_peak_receipt_cap,
        "integer_orders": integer_orders,
        "weekly_budget": weekly_budget,
        "total_budget": total_budget,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": int(leads[0]),
                "price_multiplier": float(p_mults[0]),
                "fixed_order_cost": 25.0,
                "line_order_cost": float(line_cost),
                "payment_terms_days": int(terms[0]),
                "moq_multiplier": 1.0,
                "weekly_capacity": [float(v) for v in c_mat[0]],
            },
            {
                "id": "S2",
                "name": "Sup2",
                "lead_time": int(leads[1]),
                "price_multiplier": float(p_mults[1]),
                "fixed_order_cost": 40.0,
                "line_order_cost": float(line_cost * 1.5),
                "payment_terms_days": int(terms[1]),
                "moq_multiplier": 1.0,
                "weekly_capacity": [float(v) for v in c_mat[1]],
            },
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Sku1",
                "base_unit_cost": float(base_costs[0]),
                "holding_cost": 1.0,
                "backorder_penalty": 5.0,
                "volume": float(vols[0]),
                "safety_stock": 8.0,
                "initial_inventory": float(init_invs[0]),
                "initial_backorder": float(init_bos[0]),
                "base_moq": 5.0,
                "pack_size": pack_size,
                "demand": [float(v) for v in d_mat[0]],
            },
            {
                "id": "K2",
                "name": "Sku2",
                "base_unit_cost": float(base_costs[1]),
                "holding_cost": 1.5,
                "backorder_penalty": 6.0,
                "volume": float(vols[1]),
                "safety_stock": 6.0,
                "initial_inventory": float(init_invs[1]),
                "initial_backorder": float(init_bos[1]),
                "base_moq": 4.0,
                "pack_size": pack_size,
                "demand": [float(v) for v in d_mat[1]],
            },
        ],
    }


@settings(max_examples=ex(25), deadline=None)
@given(
    horizon=st.integers(min_value=4, max_value=5),
    joint_rep=st.booleans(),
    line_cost=st.sampled_from([0.0, 12.5]),
    term0=st.sampled_from([0, 7, 14, 30, 60]),
    term1=st.sampled_from([0, 14, 21, 45]),
    p_mult=st.sampled_from([1.0, 1.25]),
    dem0_zero=st.booleans(),
    cap0_zero=st.booleans(),
    cap1_t0_zero=st.booleans(),
    init_bo0=st.sampled_from([0.0, 5.0]),
    q_vals=st.lists(st.sampled_from([0.0, 10.0, 25.0]), min_size=16, max_size=20),
)
def test_prop_evaluate_plan_lagged_cash_outflow_and_kpi_conservation(
    horizon, joint_rep, line_cost, term0, term1, p_mult, dem0_zero, cap0_zero, cap1_t0_zero, init_bo0, q_vals
):
    d0 = [0.0] * horizon if dem0_zero else [10.0 + t for t in range(horizon)]
    d1 = [8.0] * horizon
    c0 = [0.0] * horizon if cap0_zero else [60.0] * horizon
    c1 = [0.0 if (cap1_t0_zero and t == 0) else 60.0 for t in range(horizon)]
    data = _two_by_two_data(
        horizon=horizon,
        joint_replenishment=joint_rep,
        line_cost=line_cost,
        terms=(term0, term1),
        p_mults=(1.0, p_mult),
        caps_mat=[c0, c1],
        demands_mat=[d0, d1],
        init_bos=(init_bo0, 0.0),
    )
    q = np.zeros((2, 2, horizon), dtype=float)
    idx = 0
    for s in range(2):
        for i in range(2):
            for t in range(horizon):
                if idx < len(q_vals):
                    q[s, i, t] = 0.0 if (s == 0 and cap0_zero) or (s == 1 and cap1_t0_zero and t == 0) else q_vals[idx]
                    idx += 1
    res = evaluate_plan(data, q)
    tot_outflow = sum(res["weekly_cash_outflow"]) + res["post_horizon_payables"]
    assert tot_outflow == pytest.approx(res["purchase_cost"] + res["fixed_order_cost"], abs=1e-5)
    assert tot_outflow == pytest.approx(sum(res["weekly_spend"]), abs=1e-5)

    for i, d_row in enumerate([d0, d1]):
        assert 0.0 <= float(res["sku_fill_rates"][i]) <= 1.0
        assert 0 <= int(res["sku_stockout_weeks"][i]) <= horizon
        if sum(d_row) == 0.0:
            assert float(res["sku_fill_rates"][i]) == 1.0

    caps_arr = np.array([c0, c1], dtype=float)
    for s in range(2):
        cap_sum = float(np.sum(caps_arr[s]))
        if cap_sum <= 1e-9:
            assert float(res["supplier_capacity_util"][s]) == 0.0
        else:
            weighted_sum = float(np.sum(res["supplier_weekly_util"][s] * caps_arr[s]))
            assert float(res["supplier_capacity_util"][s]) * cap_sum == pytest.approx(weighted_sum, abs=1e-5)
        for t in range(horizon):
            if caps_arr[s, t] <= 1e-9:
                assert float(res["supplier_weekly_util"][s, t]) == 0.0

    if res["purchase_cost"] <= 1e-9:
        assert res["dpo_days"] == 0.0
    else:
        assert min(term0, term1) - 1e-6 <= res["dpo_days"] <= max(term0, term1) + 1e-6

    for t in range(horizon):
        assert res["midweek_receipt_volume"][t] >= res["warehouse_usage"][t] - 1e-9
    assert res["peak_midweek_receipt"] >= res["peak_warehouse"] - 1e-9
    assert math.isfinite(res["valuation_gap_pct"])
    if p_mult == 1.0:
        assert res["valuation_gap_pct"] == pytest.approx(0.0, abs=1e-9)


@settings(max_examples=ex(25), deadline=None)
@given(
    field=st.sampled_from([
        "horizon",
        "weekly_budget",
        "total_budget",
        "lead_time",
        "price_multiplier",
        "line_order_cost",
        "payment_terms_days",
        "pack_size",
        "initial_backorder",
        "dup_supplier",
        "dup_sku",
    ]),
    bad_val=st.sampled_from([-2.0, 0.0, float("nan"), float("inf")]),
)
def test_prop_validate_sc_data_edge_rejections(field, bad_val):
    data = _two_by_two_data()
    if field == "horizon":
        data["horizon"] = 1 if math.isfinite(bad_val) and bad_val >= 0 else -1
    elif field in ("weekly_budget", "total_budget"):
        data[field] = bad_val
    elif field == "lead_time":
        data["suppliers"][0]["lead_time"] = -1
    elif field == "price_multiplier":
        data["suppliers"][0]["price_multiplier"] = bad_val
    elif field == "line_order_cost":
        data["suppliers"][0]["line_order_cost"] = -1.0 if bad_val >= 0 else bad_val
    elif field == "payment_terms_days":
        data["suppliers"][0]["payment_terms_days"] = -5.0 if bad_val >= 0 else bad_val
    elif field == "pack_size":
        data["skus"][0]["pack_size"] = bad_val
    elif field == "initial_backorder":
        data["skus"][0]["initial_backorder"] = -1.0 if bad_val >= 0 else bad_val
    elif field == "dup_supplier":
        data["suppliers"][1]["id"] = data["suppliers"][0]["id"]
    elif field == "dup_sku":
        data["skus"][1]["id"] = data["skus"][0]["id"]
    ok, msg = validate_sc_data(data)
    assert not ok
    assert isinstance(msg, str) and len(msg) > 0


@settings(max_examples=ex(10), deadline=None)
@given(
    total_budget=st.sampled_from([None, 500.0, 1500.0]),
    lead0=st.integers(min_value=0, max_value=4),
    peak_cap=st.booleans(),
)
def test_prop_solve_milp_total_budget_and_cache_parity(total_budget, lead0, peak_cap):
    data = _two_by_two_data(
        horizon=4,
        total_budget=total_budget,
        leads=(lead0, 1),
        enforce_peak_receipt_cap=peak_cap,
        w_max=600.0,
    )
    r_uncached = solve_milp(data, mip_rel_gap=1e-4, use_cache=False)
    r_cached_1 = solve_milp(data, mip_rel_gap=1e-4, use_cache=True)
    assert r_cached_1["success"] == r_uncached["success"]
    if r_uncached["success"]:
        assert r_cached_1["total_cost"] == pytest.approx(r_uncached["total_cost"], abs=1e-6)
        assert np.allclose(r_cached_1["q"], r_uncached["q"], atol=1e-6)
        assert r_uncached["budget_ok"]
        r_cached_1["total_cost"] = -99999.0
        r_cached_1["q"][0, 0, 0] = 99999.0
        r_cached_2 = solve_milp(data, mip_rel_gap=1e-4, use_cache=True)
        assert r_cached_2["total_cost"] == pytest.approx(r_uncached["total_cost"], abs=1e-6)
        assert np.allclose(r_cached_2["q"], r_uncached["q"], atol=1e-6)


@settings(max_examples=ex(8), deadline=None)
@given(
    mode=st.sampled_from(["total_budget", "weekly_budget", "tight_wh", "peak_receipt"]),
)
def test_prop_diagnose_infeasibility_non_empty(mode):
    if mode == "total_budget":
        data = _two_by_two_data(end_of_horizon_safety=True, total_budget=1.0, init_invs=(0.0, 0.0))
    elif mode == "weekly_budget":
        data = _two_by_two_data(end_of_horizon_safety=True, weekly_budget=1.0, init_invs=(0.0, 0.0))
    elif mode == "tight_wh":
        data = _two_by_two_data(end_of_horizon_safety=True, w_max=5.0, init_invs=(1.0, 1.0))
    else:
        data = _two_by_two_data(
            enforce_peak_receipt_cap=True,
            w_max=30.0,
            init_invs=(15.0, 5.0),
            demands_mat=[[20.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        )
        data["skus"][0]["in_transit"] = [25.0, 0.0, 0.0, 0.0]
    res = solve_milp(data, mip_rel_gap=1e-4, use_cache=False)
    assert not res["success"]
    diag = diagnose_infeasibility(data)
    assert isinstance(diag, list) and len(diag) > 0
    assert all(isinstance(msg, str) and len(msg) > 0 for msg in diag)


@settings(max_examples=ex(20), deadline=None)
@given(
    joint_rep=st.booleans(),
    peak_cap=st.booleans(),
    int_orders=st.booleans(),
    pack_size=st.sampled_from([None, 2.0, 5.0]),
    weekly_budget=st.sampled_from([None, 120.0, 500.0]),
    total_budget=st.sampled_from([None, 250.0, 900.0]),
    zero_vol=st.booleans(),
    zero_cost=st.booleans(),
)
def test_prop_baseline_universal_nonterminal_feasibility(
    joint_rep, peak_cap, int_orders, pack_size, weekly_budget, total_budget, zero_vol, zero_cost
):
    data = _two_by_two_data(
        horizon=4,
        joint_replenishment=joint_rep,
        enforce_peak_receipt_cap=peak_cap,
        integer_orders=int_orders,
        pack_size=pack_size,
        weekly_budget=weekly_budget,
        total_budget=total_budget,
        line_cost=10.0,
        vols=(0.0 if zero_vol else 1.5, 2.0),
        base_costs=(0.0 if zero_cost else 12.0, 18.0),
        w_max=150.0,
    )
    ok, err = validate_sc_data(data)
    assert ok, err
    res = solve_heuristic_baseline(data)
    assert res["warehouse_ok"]
    assert res["peak_receipt_ok"]
    assert res["supplier_cap_ok"]
    assert res["moq_ok"]
    assert res["budget_ok"]
    assert res["pack_ok"]


@settings(max_examples=ex(30), deadline=None)
@given(
    weeks=st.lists(st.sampled_from([1, 2, 0, -3, 1.5, float("nan"), float("inf"), -float("inf"), "bad"]), min_size=4, max_size=12),
    skus=st.lists(st.sampled_from(["SKU_A", "SKU_B", "", "nan", " SKU_A "]), min_size=4, max_size=12),
    demands=st.lists(st.sampled_from([10.0, 0.0, -5.0, float("nan"), float("inf"), -float("inf"), "x"]), min_size=4, max_size=12),
    prices=st.lists(st.sampled_from([12.0, 0.0, -2.0, float("nan"), float("inf"), -float("inf")]), min_size=4, max_size=12),
    costs=st.lists(st.sampled_from([6.0, 0.0, -1.0, float("nan"), float("inf")]), min_size=4, max_size=12),
    include_cost=st.booleans(),
    include_exog=st.booleans(),
)
def test_prop_clean_retail_history_invariants_and_idempotency(
    weeks, skus, demands, prices, costs, include_cost, include_exog
):
    n = min(len(weeks), len(skus), len(demands), len(prices), len(costs))
    payload = {
        "week": weeks[:n],
        "sku_id": skus[:n],
        "category": ["Cat1"] * n,
        "demand": demands[:n],
        "unit_price": prices[:n],
    }
    if include_cost:
        payload["unit_cost"] = costs[:n]
    if include_exog:
        for col in EXOG_COLS:
            payload[col] = [float("inf") if idx % 3 == 0 else 1.0 for idx in range(n)]
    df = pd.DataFrame(payload)
    cleaned, rep = clean_retail_history_df(df)
    assert rep["dropped_rows"] + rep["dedup_merged_rows"] + len(cleaned) == len(df)
    if not cleaned.empty:
        ok, err = validate_retail_history(cleaned, min_skus=1, min_weeks=1)
        assert ok, err
        cleaned2, rep2 = clean_retail_history_df(cleaned)
        assert cleaned2.equals(cleaned)
        assert all(v == 0 for v in rep2.values())


@settings(max_examples=ex(25), deadline=None)
@given(
    offsets=st.lists(st.integers(min_value=0, max_value=30), min_size=3, max_size=15),
)
def test_prop_normalize_retail_history_date_monotonicity_and_idempotency(offsets):
    base_dt = date(2024, 1, 1)
    dates = [(base_dt + timedelta(weeks=int(o))).isoformat() for o in offsets]
    df = pd.DataFrame({
        "week_start_date": dates,
        "sku_id": [f"S{i % 2}" for i in range(len(dates))],
        "category": ["C"] * len(dates),
        "demand": [10.0] * len(dates),
        "unit_price": [5.0] * len(dates),
    })
    out = normalize_retail_history_df(df)
    assert "week" in out.columns
    min_off = min(offsets)
    expected = [int(o) - min_off + 1 for o in offsets]
    assert list(out["week"]) == expected
    out2 = normalize_retail_history_df(out)
    assert out2.equals(out)


@settings(max_examples=ex(10), deadline=None)
@given(
    all_zero=st.booleans(),
    c_lo=st.floats(min_value=0.0, max_value=0.75, allow_nan=False, allow_infinity=False),
    c_delta=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    live_mode=st.booleans(),
)
def test_prop_forecast_cost_ratio_monotonicity_and_zero_guard(all_zero, c_lo, c_delta, live_mode):
    c_hi = min(1.0, c_lo + c_delta)
    n_len = 48 if live_mode else 60
    s1 = np.zeros(n_len) if all_zero else np.full(n_len, 25.0) + np.sin(np.arange(n_len) * 0.4) * 4.0
    s2 = np.zeros(n_len) if all_zero else np.full(n_len, 40.0) + np.cos(np.arange(n_len) * 0.3) * 5.0
    series = {"C1": s1, "C2": s2}
    res_lo = forecast_cluster_demands(
        series, train_weeks=48, horizon=8, service_level=0.95, cost_ratios={"C1": c_lo, "C2": c_lo}, live_mode=live_mode
    )
    res_hi = forecast_cluster_demands(
        series, train_weeks=48, horizon=8, service_level=0.95, cost_ratios={"C1": c_hi, "C2": c_hi}, live_mode=live_mode
    )
    for cid in ("C1", "C2"):
        assert np.all(np.isfinite(res_lo["forecasts"][cid]))
        assert np.all(np.isfinite(res_hi["cost_aware_forecasts"][cid]))
        assert np.all(res_lo["cost_aware_forecasts"][cid] >= res_lo["forecasts"][cid] - 1e-9)
        assert res_hi["cost_aware_shifts"][cid] >= res_lo["cost_aware_shifts"][cid] - 1e-9
        if live_mode:
            assert res_lo["actuals"][cid] is None


@settings(max_examples=ex(20), deadline=None)
@given(
    q_vals=st.lists(st.integers(min_value=0, max_value=80), min_size=4, max_size=4),
    zero_dem=st.booleans(),
    has_unit_cost=st.booleans(),
)
def test_prop_disaggregate_cluster_orders_conservation(q_vals, zero_dem, has_unit_cost):
    data = _two_by_two_data(horizon=2)
    rows_hist = []
    for w in range(1, 5):
        for kid, cid, dem in [("A1", "K1", 0.0 if zero_dem else 12.0), ("A2", "K1", 0.0 if zero_dem else 8.0), ("B1", "K2", 15.0)]:
            row = {"week": w, "sku_id": kid, "category": "Cat", "demand": dem, "unit_price": 20.0}
            if has_unit_cost:
                row["unit_cost"] = 11.0
            rows_hist.append(row)
    hist_df = pd.DataFrame(rows_hist)
    seg = {
        "sku_features_df": pd.DataFrame([
            {"sku_id": "A1", "category": "Cat", "cluster_sku": "K1", "mean_demand": 0.0 if zero_dem else 12.0, "unit_price": 20.0},
            {"sku_id": "A2", "category": "Cat", "cluster_sku": "K1", "mean_demand": 0.0 if zero_dem else 8.0, "unit_price": 20.0},
            {"sku_id": "B1", "category": "Cat", "cluster_sku": "K2", "mean_demand": 15.0, "unit_price": 20.0},
        ])
    }
    q = np.zeros((2, 2, 2), dtype=float)
    q[0, 0, 0] = float(q_vals[0])
    q[0, 1, 0] = float(q_vals[1])
    q[1, 0, 1] = float(q_vals[2])
    q[1, 1, 1] = float(q_vals[3])
    out = disaggregate_cluster_orders(q, data, hist_df, seg, train_weeks=4)
    if out.empty:
        assert all(v == 0 for v in q_vals)
        return
    assert (out["Allocated Qty"] >= 1).all()
    assert out["Allocated Qty"].dtype.kind in ("i", "u")
    expected_basis = "CSV unit_cost" if has_unit_cost else "Estimated (Cluster Cost-to-Price Ratio)"
    assert (out["Cost Basis"] == expected_basis).all()
    for (_, _, _), grp in out.groupby(["Order Week", "Supplier", "Cluster Group"]):
        assert int(grp["Allocated Qty"].sum()) == int(grp["Cluster Qty"].iloc[0])
    for _, r in out.iterrows():
        assert r["Est Purchase Spend"] == pytest.approx(round(r["Allocated Qty"] * r["Est Unit Cost"], 2), abs=1e-6)


@settings(max_examples=ex(25), deadline=None)
@given(
    target_qty=st.integers(min_value=24, max_value=200),
    sku_moq=st.sampled_from([10.0, 20.0, 30.0]),
    sku_pack=st.sampled_from([4.0, 5.0, 10.0]),
)
def test_prop_disaggregate_enforce_sku_lot_rules_invariants(target_qty, sku_moq, sku_pack):
    data = _two_by_two_data(horizon=1)
    rows_hist = []
    for w in range(1, 5):
        for kid, dem in [("A1", 85.0), ("A2", 15.0), ("B1", 50.0)]:
            rows_hist.append({"week": w, "sku_id": kid, "category": "Cat", "demand": dem, "unit_price": 40.0, "moq": sku_moq, "pack_size": sku_pack})
    hist_df = pd.DataFrame(rows_hist)
    seg = {
        "sku_features_df": pd.DataFrame([
            {"sku_id": "A1", "category": "Cat", "cluster_sku": "K1", "mean_demand": 85.0, "unit_price": 40.0},
            {"sku_id": "A2", "category": "Cat", "cluster_sku": "K1", "mean_demand": 15.0, "unit_price": 40.0},
            {"sku_id": "B1", "category": "Cat", "cluster_sku": "K2", "mean_demand": 50.0, "unit_price": 40.0},
        ]),
        "cluster_scale_factors": {"K1": 1.0, "K2": 1.0},
    }
    q = np.zeros((2, 2, 1), dtype=float)
    q[0, 0, 0] = float(target_qty)
    out = disaggregate_cluster_orders(q, data, hist_df, seg, train_weeks=4, scale_to_base=False, enforce_sku_lot_rules=True)
    if out.empty:
        return
    assert int(out["Allocated Qty"].sum()) <= target_qty
    assert (out["Allocated Qty"] >= sku_moq - 1e-6).all()
    assert (out["Allocated Qty"] % int(round(sku_pack)) == 0).all()
    assert (out["MOQ / Pack Advisory"] == "OK").all()


@settings(max_examples=ex(25), deadline=None)
@given(
    rows_n=st.integers(min_value=2, max_value=3),
    cols_n=st.integers(min_value=2, max_value=3),
    arr_flat=st.lists(st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False), min_size=9, max_size=9),
    arr_empty=st.just([]),
    int_val=st.integers(min_value=-1000, max_value=1000),
    flt_val=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    bool_val=st.booleans(),
)
def test_prop_json_roundtrip_ndarrays_and_scalars(rows_n, cols_n, arr_flat, arr_empty, int_val, flt_val, bool_val):
    arr2d = np.array(arr_flat[: rows_n * cols_n], dtype=float).reshape((rows_n, cols_n))
    payload = {
        "a2": arr2d,
        "a3": np.stack([arr2d, arr2d]),
        "empty_arr": np.array(arr_empty, dtype=float),
        "np_int": np.int64(int_val),
        "np_flt": np.float64(flt_val),
        "np_bool": np.bool_(bool_val),
        "empty_df": pd.DataFrame(columns=["x", "y"]),
        "na_df": pd.DataFrame({"x": [1.0, None], "y": ["a", "b"]}),
    }
    restored = _from_json(json.loads(json.dumps(_to_json(payload))))
    assert np.allclose(restored["a2"], payload["a2"])
    assert np.allclose(restored["a3"], payload["a3"])
    assert restored["empty_arr"].size == 0
    assert int(restored["np_int"]) == int_val
    assert float(restored["np_flt"]) == pytest.approx(flt_val)
    assert bool(restored["np_bool"]) is bool_val
    assert isinstance(restored["empty_df"], pd.DataFrame) and restored["empty_df"].empty
    assert isinstance(restored["na_df"], pd.DataFrame) and len(restored["na_df"]) == 2


@settings(max_examples=ex(15), deadline=None)
@given(
    joint_rep=st.booleans(),
    line_cost=st.sampled_from([0.0, 15.0]),
    currency=st.sampled_from(["USD", "EUR", "VND"]),
    empty_orders=st.booleans(),
    q_vals=st.lists(st.sampled_from([0.0, 10.0, 20.0]), min_size=8, max_size=8),
)
def test_prop_schedule_rows_and_excel_exports_parity(joint_rep, line_cost, currency, empty_orders, q_vals):
    data = _two_by_two_data(
        horizon=2,
        joint_replenishment=joint_rep,
        line_cost=line_cost,
        currency_unit=currency,
    )
    q = np.zeros((2, 2, 2), dtype=float)
    if not empty_orders:
        idx = 0
        for s in range(2):
            for i in range(2):
                for t in range(2):
                    q[s, i, t] = q_vals[idx]
                    idx += 1
    plan = evaluate_plan(data, q)
    anchor = date(2026, 2, 2)
    rows = _build_schedule_rows(plan, data, start_week=5, plan_start_date=anchor)
    assert len(rows) == plan["total_orders"]
    refs = [r["PO Ref ID"] for r in rows]
    assert len(refs) == len(set(refs))
    assert sum(r["Quantity"] for r in rows) == pytest.approx(float(np.sum(plan["q"])), abs=1e-2)
    assert sum(r[f"Purchase Spend ({currency})"] for r in rows) == pytest.approx(plan["purchase_cost"], abs=0.1)
    assert sum(r[f"Fixed Cost ({currency})"] for r in rows) == pytest.approx(plan["fixed_order_cost"], abs=0.1)
    for r in rows:
        ord_dt = date.fromisoformat(r["Order Date"])
        arr_dt = date.fromisoformat(r["Expected Arrival Date"])
        assert arr_dt == ord_dt + timedelta(weeks=int(r["Lead Time (wks)"]))

    wh_rows = [
        {
            "Week": f"Wk {5 + t}",
            "MILP Warehouse (m3)": round(float(plan["warehouse_usage"][t]), 2),
            "Capacity (m3)": float(data["warehouse_capacity"]),
            "Utilization (%)": 0.0,
        }
        for t in range(int(data["horizon"]))
    ]
    xl_bytes = _build_procurement_excel_bytes(data, plan, plan, rows, wh_rows)
    wb = load_workbook(io.BytesIO(xl_bytes), data_only=False)
    assert wb.sheetnames == ["Executive KPIs", "PO Schedule", "Weekly Inventory & Capacity"]
    ws_wh = wb["Weekly Inventory & Capacity"]
    assert ws_wh.cell(row=2, column=4).value == "=IF(C2>0,B2/C2,0)"

    if rows:
        sku_df = pd.DataFrame([
            {
                "Order Week": r["Order Week"],
                "Arrival Week": r["Arrival Week"],
                "Supplier": r["Supplier"],
                "Cluster Group": r["SKU"],
                "SKU ID": f"{r['SKU']}-1",
                "Category": "Cat",
                "Cluster Qty": int(r["Quantity"]),
                "Weight (%)": 100.0,
                "Allocated Qty": int(r["Quantity"]),
                "Median Retail Price": 30.0,
                "Est Unit Cost": r[f"Unit Cost ({currency})"],
                "Cost Basis": "Cluster Standard Cost",
                "Est Purchase Spend": r[f"Purchase Spend ({currency})"],
                "MOQ / Pack Advisory": "OK",
            }
            for r in rows
        ])
    else:
        sku_df = pd.DataFrame()
    t4_bytes = _build_tab4_excel_bytes([{"Metric": "Cost", "Value": plan["total_cost"]}], sku_df)
    wb4 = load_workbook(io.BytesIO(t4_bytes), data_only=False)
    assert wb4.sheetnames == ["Forecast & Realized Summary", "SKU-Level PO Schedule"]
    if not sku_df.empty:
        ws4 = wb4["SKU-Level PO Schedule"]
        assert ws4.cell(row=2, column=13).value == "=I2*K2"


@settings(max_examples=ex(3), deadline=None)
@given(
    joint_rep=st.booleans(),
    w_max=st.sampled_from([1500.0, 2200.0]),
    fixed_mult=st.sampled_from([0.8, 1.5]),
)
def test_prop_star_schema_fk_and_conservation(joint_rep, w_max, fixed_mult):
    base = mutate_scenario(load_sc_data(), joint_replenishment=joint_rep, w_max=w_max, fixed_cost_mult=fixed_mult)
    pto_res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=0.01, base_data=base)
    assert pto_res["success"]
    with tempfile.TemporaryDirectory() as tmp:
        db_path = f"{tmp}/sc.sqlite"
        csv_dir = f"{tmp}/csv"
        out = build_star_schema(db_path, csv_dir=csv_dir, base_data=base, pto_res=pto_res)
        assert set(out["row_counts"]) == set(STAR_SCHEMA_TABLES)
        conn = sqlite3.connect(db_path)
        try:
            fk_errs = conn.execute("PRAGMA foreign_key_check").fetchall()
            assert fk_errs == []
            for tbl in STAR_SCHEMA_TABLES:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                assert cnt == out["row_counts"][tbl]
            for scen_id, plan_key in [("SCEN_OL", "pto_on_actual"), ("SCEN_RH", "rolling_pto_on_actual")]:
                po_sums = conn.execute(
                    "SELECT COALESCE(SUM(purchase_spend), 0), COALESCE(SUM(fixed_cost), 0) "
                    "FROM fact_purchase_orders WHERE scenario_id = ?",
                    (scen_id,),
                ).fetchone()
                plan_obj = pto_res[plan_key]
                assert float(po_sums[0]) == pytest.approx(plan_obj["purchase_cost"], abs=0.05)
                assert float(po_sums[1]) == pytest.approx(plan_obj["fixed_order_cost"], abs=0.05)
                inv_cnt = conn.execute(
                    "SELECT COUNT(*) FROM fact_weekly_inventory WHERE scenario_id = ?",
                    (scen_id,),
                ).fetchone()[0]
                assert inv_cnt == len(base["skus"]) * int(pto_res["horizon"])
        finally:
            conn.close()


@settings(max_examples=ex(20), deadline=None)
@given(
    dis_fac=st.floats(min_value=0.3, max_value=1.5, allow_nan=False, allow_infinity=False),
    surge_fac=st.floats(min_value=0.5, max_value=1.8, allow_nan=False, allow_infinity=False),
    w_max=st.floats(min_value=1200.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    wb=st.sampled_from([None, 0.0, -50.0, 1000.0]),
    tb=st.sampled_from([None, 0.0, -100.0, 5000.0]),
    sup_id=st.sampled_from([None, "SUP-1", "UNKNOWN"]),
    peak_weeks=st.sampled_from([(-1, 0, 99), (8, 9, 10, 11)]),
)
def test_prop_mutate_scenario_immutability_and_budget_clearing(
    dis_fac, surge_fac, w_max, wb, tb, sup_id, peak_weeks
):
    orig = load_sc_data()
    snap = copy.deepcopy(orig)
    out = mutate_scenario(
        orig,
        disruption_factor=dis_fac,
        supplier_id=sup_id,
        surge_factor=surge_fac,
        peak_weeks=peak_weeks,
        w_max=w_max,
        weekly_budget=wb,
        total_budget=tb,
    )
    assert orig == snap
    if wb is not None and wb <= 0:
        assert out["weekly_budget"] is None
    if tb is not None and tb <= 0:
        assert out["total_budget"] is None
    ok, err = validate_sc_data(out)
    assert ok, err


@settings(max_examples=ex(30), deadline=None)
@given(
    raw=st.one_of(
        st.binary(min_size=0, max_size=64),
        st.sampled_from([b"[]", b"null", b"123", b"{}", b'{"horizon": 1}']),
    ),
    joint_rep=st.booleans(),
    end_safety=st.booleans(),
    pack_size=st.sampled_from([None, 0.0, -1.0, 6.0]),
    wb=st.sampled_from([0.0, -5.0, 100.0]),
    peak_cap=st.booleans(),
    int_orders=st.booleans(),
    tb=st.sampled_from([0.0, -10.0, 500.0]),
)
def test_prop_app_parse_json_upload_and_no_policy(
    raw, joint_rep, end_safety, pack_size, wb, peak_cap, int_orders, tb
):
    ok, res = _parse_json_upload(raw)
    assert not ok
    assert isinstance(res, str) and len(res) > 0
    expected = not (
        joint_rep
        or end_safety
        or (pack_size is not None and pack_size > 0)
        or wb > 0
        or tb > 0
        or peak_cap
        or int_orders
    )
    assert _no_policy(joint_rep, end_safety, pack_size, wb, peak_cap, int_orders, tb) is expected


@settings(max_examples=ex(25), deadline=None)
@given(
    field=st.sampled_from(["demand", "weekly_capacity"]),
    extra_valid=st.integers(min_value=0, max_value=2),
    bad_val=st.sampled_from([-1e-6, -5.0, float("nan"), float("inf"), float("-inf"), "bad", True, None]),
)
def test_prop_nonneg_list_rejects_trailing_invalid_elements(
    field: str,
    extra_valid: int,
    bad_val: object,
) -> None:
    sc = _two_by_two_data(horizon=4)
    if field == "demand":
        sc["skus"][0]["demand"] = [10.0, 10.0, 10.0, 10.0] + [1.0] * extra_valid + [bad_val]
    else:
        sc["suppliers"][0]["weekly_capacity"] = [200.0, 200.0, 200.0, 200.0] + [1.0] * extra_valid + [bad_val]
    ok, msg = validate_sc_data(sc)
    assert ok is False and isinstance(msg, str) and len(msg) > 0


@settings(max_examples=ex(12), deadline=None)
@given(
    lead=st.integers(min_value=0, max_value=2),
    d0=st.floats(min_value=10.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    d1=st.floats(min_value=10.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    d2=st.floats(min_value=10.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    late_it=st.floats(min_value=0.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    init_bo=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    ps=st.sampled_from([None, 1e-10, 0.5, 1.5, 4.0]),
)
def test_prop_big_m_generalized_late_in_transit_and_pack_size_bounds(
    lead: int,
    d0: float,
    d1: float,
    d2: float,
    late_it: float,
    init_bo: float,
    ps: float | None,
) -> None:
    demands = [round(d0, 2), round(d1, 2), round(d2, 2), 10.0]
    bo_r = round(init_bo, 2)
    sc = {
        "horizon": 4,
        "warehouse_capacity": 5000.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": lead,
                "price_multiplier": 1.0,
                "fixed_order_cost": 1.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [600.0, 600.0, 600.0, 600.0],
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
                "initial_backorder": bo_r,
                "base_moq": 0.0,
                "demand": demands,
                "in_transit": [0.0, 0.0, 0.0, round(late_it, 2)],
            }
        ],
    }
    if ps is not None:
        sc["skus"][0]["pack_size"] = ps
    res = solve_milp(sc, mip_rel_gap=1e-4, use_cache=False)
    assert res["success"] is True and res["optimal"] is True and is_plan_feasible(res) is True
    if ps is None:
        assert res["q"][0, 0, 0] >= sum(demands[: lead + 1]) + bo_r - 1e-4


@settings(max_examples=ex(8), deadline=None)
@given(init_bo=st.floats(min_value=10.0, max_value=200.0, allow_nan=False, allow_infinity=False))
def test_prop_diagnose_infeasibility_relaxes_supplier_with_init_bo_only(init_bo: float) -> None:
    sc = {
        "horizon": 4,
        "warehouse_capacity": 5000.0,
        "end_of_horizon_safety": True,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": 0,
                "price_multiplier": 1.0,
                "fixed_order_cost": 10.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [0.0, 0.0, 0.0, 0.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item1",
                "base_unit_cost": 2.0,
                "holding_cost": 1.0,
                "backorder_penalty": 10.0,
                "volume": 1.0,
                "safety_stock": 0.0,
                "initial_inventory": 0.0,
                "initial_backorder": round(init_bo, 2),
                "base_moq": 0.0,
                "demand": [0.0, 0.0, 0.0, 0.0],
            }
        ],
    }
    assert solve_milp(sc, use_cache=False)["success"] is False
    bottlenecks = diagnose_infeasibility(sc)
    assert any("supplier" in b.lower() for b in bottlenecks)


@settings(max_examples=ex(15), deadline=None)
@given(
    ps=st.sampled_from([0.25, 0.5, 1.5, 2.5, 3.0, 4.0]),
    int_orders=st.booleans(),
    safety=st.floats(min_value=5.0, max_value=40.0, allow_nan=False, allow_infinity=False),
    dem=st.floats(min_value=5.0, max_value=30.0, allow_nan=False, allow_infinity=False),
)
def test_prop_baseline_pack_size_and_integer_orders_lcm_parity(
    ps: float,
    int_orders: bool,
    safety: float,
    dem: float,
) -> None:
    sc = _two_by_two_data(horizon=4, integer_orders=int_orders, pack_size=ps)
    for sku in sc["skus"]:
        sku["safety_stock"] = round(safety, 2)
        sku["demand"] = [round(dem, 2)] * 4
    base = solve_heuristic_baseline(sc)
    assert base["success"] is True and is_plan_feasible(base) is True
    nonzero = base["q"][base["q"] > 1e-6]
    assert np.all(np.abs(nonzero / ps - np.round(nonzero / ps)) <= 1e-6)
    if int_orders:
        assert np.all(np.abs(nonzero - np.round(nonzero)) <= 1e-6)


@settings(max_examples=ex(15), deadline=None)
@given(
    bad_sl=st.sampled_from([-1.0, 0.0, 1.0, 1.5, float("nan"), float("inf"), float("-inf")]),
    train_weeks=st.integers(min_value=14, max_value=22),
    const_val=st.sampled_from([0.0, 10.0, 50.0]),
    holdout_spike=st.floats(min_value=500.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
)
def test_prop_forecast_service_level_guard_and_short_cv_stability(
    bad_sl: float,
    train_weeks: int,
    const_val: float,
    holdout_spike: float,
) -> None:
    with pytest.raises(ValueError):
        forecast_cluster_demands({"SKU-1": [10.0] * 18}, train_weeks=14, horizon=4, service_level=bad_sl)
    s_clean = [const_val] * train_weeks + [const_val] * 4
    s_spike = [const_val] * train_weeks + [round(holdout_spike, 2)] * 4
    fc_clean = forecast_cluster_demands({"SKU-1": s_clean}, train_weeks=train_weeks, horizon=4)
    fc_spike = forecast_cluster_demands({"SKU-1": s_spike}, train_weeks=train_weeks, horizon=4)
    m_clean = fc_clean["metrics_df"].iloc[0]
    m_spike = fc_spike["metrics_df"].iloc[0]
    assert m_clean["Selected Model"] == m_spike["Selected Model"]
    assert m_clean["CV MAE"] == pytest.approx(m_spike["CV MAE"], abs=1e-9)
    assert np.isfinite(m_clean["Residual Std"]) and m_clean["Residual Std"] >= 0.0
    assert np.isfinite(m_clean["ML Safety Stock"]) and m_clean["ML Safety Stock"] >= 0.0


@settings(max_examples=ex(15), deadline=None)
@given(
    preset=st.sampled_from(list(PRESETS.keys()) + ["Custom What-If"]),
    d_sup=st.sampled_from([0.0, 0.05, -0.1]),
    d_surge=st.sampled_from([0.0, 0.05, -0.1]),
    d_w=st.sampled_from([0.0, 50.0, -100.0]),
    d_ss=st.sampled_from([0.0, 0.05, -0.1]),
    d_fc=st.sampled_from([0.0, 0.05, -0.1]),
    zero_costs=st.booleans(),
)
def test_prop_preset_cache_5param_completeness_and_zero_cost_pair_guard(
    preset: str,
    d_sup: float,
    d_surge: float,
    d_w: float,
    d_ss: float,
    d_fc: float,
    zero_costs: bool,
) -> None:
    base_p = PRESETS.get(preset, (1.0, 1.0, 1800.0, 1.0, 1.0))
    expected = preset in PRESETS and all(d == 0.0 for d in (d_sup, d_surge, d_w, d_ss, d_fc))
    assert (
        _matches_preset(
            preset,
            base_p[0] + d_sup,
            base_p[1] + d_surge,
            base_p[2] + d_w,
            base_p[3] + d_ss,
            base_p[4] + d_fc,
        )
        is expected
    )
    sc = {
        "horizon": 4,
        "warehouse_capacity": 1000.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Sup1",
                "lead_time": 1,
                "price_multiplier": 1.0,
                "fixed_order_cost": 0.0 if zero_costs else 10.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [200.0, 200.0, 200.0, 200.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item1",
                "base_unit_cost": 0.0 if zero_costs else 5.0,
                "holding_cost": 0.0 if zero_costs else 1.0,
                "backorder_penalty": 0.0 if zero_costs else 5.0,
                "volume": 1.0,
                "safety_stock": 0.0,
                "initial_inventory": 0.0,
                "base_moq": 0.0,
                "demand": [0.0, 0.0, 0.0, 0.0] if zero_costs else [10.0, 10.0, 10.0, 10.0],
            }
        ],
    }
    res = _run_pair(sc, mip_rel_gap=1e-3)
    assert res["success"] is True
    if res["baseline"]["total_cost"] == 0.0:
        assert res["savings_pct"] is None
    else:
        assert res["savings_pct"] is not None and np.isfinite(res["savings_pct"])


@settings(max_examples=ex(3), deadline=None)
@given(offset=st.sampled_from([0, 10, 53]))
def test_prop_star_schema_shifted_start_week_alignment(offset):
    base = load_sc_data()
    hist = load_retail_history().copy()
    hist["week"] = hist["week"] + offset
    pto_res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=0.01, history_df=hist, base_data=base)
    assert pto_res["success"]
    train_weeks = int(pto_res["train_weeks"])
    horizon = int(pto_res["horizon"])
    holdout_weeks = sorted(int(w) for w in hist["week"].unique())[train_weeks : train_weeks + horizon]
    with tempfile.TemporaryDirectory() as tmp:
        build_star_schema(f"{tmp}/sc.sqlite", history_df=hist, base_data=base, pto_res=pto_res)
        conn = sqlite3.connect(f"{tmp}/sc.sqlite")
        try:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            assert conn.execute("SELECT MIN(week_id), MAX(week_id) FROM dim_calendar").fetchone() == (
                int(hist["week"].min()),
                int(hist["week"].max()),
            )
            assert set(row[0] for row in conn.execute("SELECT DISTINCT week_id FROM fact_forecast")) == set(holdout_weeks)
            assert set(row[0] for row in conn.execute("SELECT DISTINCT week_id FROM fact_weekly_inventory")) == set(holdout_weeks)
            assert all(row[0] in set(holdout_weeks) for row in conn.execute("SELECT order_week_id FROM fact_purchase_orders"))
        finally:
            conn.close()


@settings(max_examples=ex(20), deadline=None)
@given(
    min_skus=st.integers(min_value=2, max_value=4),
    pad_left=st.integers(min_value=1, max_value=3),
    pad_right=st.integers(min_value=0, max_value=3),
    na_val=st.sampled_from([None, float("nan")]),
)
def test_prop_validate_retail_history_category_na_and_stripped_sku_count(min_skus, pad_left, pad_right, na_val):
    df_na = pd.DataFrame({
        "week": [1, 2],
        "sku_id": ["SKU-0", "SKU-0"],
        "category": ["CatA", "CatA"],
        "unit_price": [10.0, 10.0],
        "demand": [5.0, 5.0],
    })
    df_na.loc[0, "category"] = na_val
    assert validate_retail_history(df_na, min_skus=1, min_weeks=1)[0] is False
    df_pad = pd.DataFrame([
        {"week": week, "sku_id": f"SKU-{i}", "category": "CatA", "unit_price": 10.0, "demand": 5.0}
        for i in range(min_skus - 1)
        for week in (1, 2)
    ] + [{
        "week": 3,
        "sku_id": (" " * pad_left) + "SKU-0" + (" " * pad_right),
        "category": "CatA",
        "unit_price": 10.0,
        "demand": 5.0,
    }])
    assert validate_retail_history(df_pad, min_skus=min_skus, min_weeks=2)[0] is False


@settings(max_examples=ex(12), deadline=None)
@given(
    pack_size=st.sampled_from([None, 0.5, 1.5, 2.5, 4.0, 6.0]),
    joint_rep=st.booleans(),
    moq_base=st.sampled_from([0.0, 5.0, 12.0]),
)
def test_prop_pack_size_substitution_and_integer_orders_monotonicity(
    pack_size: float | None,
    joint_rep: bool,
    moq_base: float,
) -> None:
    data_cont = _two_by_two_data(
        horizon=4,
        joint_replenishment=joint_rep,
        integer_orders=False,
        pack_size=pack_size,
        w_max=600.0,
    )
    for sku in data_cont["skus"]:
        sku["base_moq"] = moq_base
    data_int = copy.deepcopy(data_cont)
    data_int["integer_orders"] = True
    r_cont = solve_milp(data_cont, mip_rel_gap=1e-4, use_cache=False)
    r_int = solve_milp(data_int, mip_rel_gap=1e-4, use_cache=False)
    for d, r, int_flag in ((data_cont, r_cont, False), (data_int, r_int, True)):
        if r["success"]:
            assert r["pack_ok"]
            assert r["moq_ok"]
            assert r["warehouse_ok"]
            assert r["supplier_cap_ok"]
            assert evaluate_plan(d, r["q"])["total_cost"] == pytest.approx(r["total_cost"], abs=1e-5)
            for val in r["q"].ravel():
                if val > 1e-6:
                    if pack_size is not None:
                        assert abs(val / pack_size - round(val / pack_size)) <= 1e-5
                    if int_flag:
                        assert abs(val - round(val)) <= 1e-5
    if r_cont["success"] and r_int["success"]:
        assert r_cont["total_cost"] <= r_int["total_cost"] * (1.0 + 1e-3) + 1e-5


@settings(max_examples=ex(12), deadline=None)
@given(
    init_inv0=st.sampled_from([10.0, 40.0, 80.0]),
    w_max=st.sampled_from([30.0, 60.0, 400.0]),
    end_safety=st.booleans(),
    peak_cap=st.booleans(),
)
def test_prop_warehouse_slack_validation_feasibility_and_cache_isolation(
    init_inv0: float,
    w_max: float,
    end_safety: bool,
    peak_cap: bool,
) -> None:
    data = _two_by_two_data(
        horizon=4,
        end_of_horizon_safety=end_safety,
        enforce_peak_receipt_cap=peak_cap,
        init_invs=(init_inv0, 5.0),
        w_max=w_max,
    )
    init_vol = 1.0 * init_inv0 + 2.0 * 5.0
    ok_strict, _ = validate_sc_data(data, allow_init_over_capacity=False)
    ok_allow, _ = validate_sc_data(data, allow_init_over_capacity=True)
    assert ok_allow is True
    assert ok_strict is (init_vol <= w_max + 1e-6)
    r_strict = solve_milp(data, mip_rel_gap=1e-4, use_cache=True, allow_warehouse_slack=False)
    r_slack = solve_milp(data, mip_rel_gap=1e-4, use_cache=True, allow_warehouse_slack=True)
    assert r_slack["success"] is True
    assert r_slack["supplier_cap_ok"]
    assert r_slack["moq_ok"]
    assert r_slack["end_inv_ok"]
    r_strict_2 = solve_milp(data, mip_rel_gap=1e-4, use_cache=True, allow_warehouse_slack=False)
    assert r_strict_2["success"] == r_strict["success"]
    if r_strict["success"]:
        assert r_slack["warehouse_slack_used"] is False
        assert r_slack["max_warehouse_slack"] <= 1e-5
        assert r_slack["warehouse_ok"] is True
        assert r_slack["total_cost"] <= r_strict["total_cost"] * (1.0 + 2e-3) + 1e-4
    else:
        assert r_slack["warehouse_slack_used"] is True or init_vol > w_max + 1e-6


@settings(max_examples=ex(25), deadline=None)
@given(
    p_low=st.sampled_from([2.0, 5.0, 10.0]),
    p_high=st.sampled_from([50.0, 120.0, 200.0]),
    ratio_mode=st.sampled_from(["healthy", "negative"]),
    p_mult=st.sampled_from([1.0, 1.15]),
    include_zero_price=st.booleans(),
)
def test_prop_disaggregate_cluster_cost_ratio_and_margin_warning_guard(
    p_low: float,
    p_high: float,
    ratio_mode: str,
    p_mult: float,
    include_zero_price: bool,
) -> None:
    p1 = 0.0 if include_zero_price else p_low
    c_price = (p1 * 10.0 + p_high * 10.0) / 20.0
    ratio = 0.55 if ratio_mode == "healthy" else 1.25
    base_cost_k1 = round(c_price * ratio, 4)
    data = _two_by_two_data(horizon=1, p_mults=(p_mult, 1.2), base_costs=(base_cost_k1, 20.0))
    rows_hist = []
    for w in range(1, 5):
        for kid, dem, price in [("A1", 10.0, p1), ("A2", 10.0, p_high), ("B1", 15.0, 30.0)]:
            rows_hist.append({"week": w, "sku_id": kid, "category": "Cat", "demand": dem, "unit_price": price})
    hist_df = pd.DataFrame(rows_hist)
    seg = {
        "sku_features_df": pd.DataFrame([
            {"sku_id": "A1", "category": "Cat", "cluster_sku": "K1", "mean_demand": 10.0, "unit_price": p1},
            {"sku_id": "A2", "category": "Cat", "cluster_sku": "K1", "mean_demand": 10.0, "unit_price": p_high},
            {"sku_id": "B1", "category": "Cat", "cluster_sku": "K2", "mean_demand": 15.0, "unit_price": 30.0},
        ]),
        "cluster_scale_factors": {"K1": 1.0, "K2": 1.0},
    }
    q = np.zeros((2, 2, 1), dtype=float)
    q[0, 0, 0] = 40.0
    out = disaggregate_cluster_orders(q, data, hist_df, seg, train_weeks=4, scale_to_base=False)
    assert not out.empty
    assert int(out["Allocated Qty"].sum()) == 40
    for _, row in out.iterrows():
        assert row["Est Purchase Spend"] == pytest.approx(round(row["Allocated Qty"] * row["Est Unit Cost"], 2), abs=1e-6)
        sku_p = p1 if row["SKU ID"] == "A1" else p_high
        if sku_p > 1e-9:
            assert row["Cost Basis"] == "Estimated (Cluster Cost-to-Price Ratio)"
            expected_uc = round(sku_p * (base_cost_k1 / c_price) * p_mult, 2)
            assert row["Est Unit Cost"] == pytest.approx(expected_uc, abs=1e-6)
            if ratio_mode == "healthy":
                assert not str(row["Margin Warning"]).startswith("Negative Margin")
            else:
                assert str(row["Margin Warning"]).startswith("Negative Margin")
        else:
            assert row["Cost Basis"] == "Cluster Standard Cost"
            assert row["Margin Warning"] == "N/A (No CSV unit_cost)"


@settings(max_examples=ex(20), deadline=None)
@given(
    joint_rep=st.booleans(),
    peak_cap=st.booleans(),
    int_ord=st.booleans(),
    pack_size=st.sampled_from([None, 0.5, 2.0, 3.0]),
    weekly_budget=st.sampled_from([None, 500.0, 5000.0]),
    total_budget=st.sampled_from([None, 1500.0, 15000.0]),
    h_cost=st.sampled_from([0.0, 0.5, 2.0]),
    k_cost=st.sampled_from([0.0, 20.0, 150.0]),
)
def test_prop_silver_meal_baseline_universal_feasibility_and_parity(
    joint_rep: bool,
    peak_cap: bool,
    int_ord: bool,
    pack_size: float | None,
    weekly_budget: float | None,
    total_budget: float | None,
    h_cost: float,
    k_cost: float,
) -> None:
    data = _two_by_two_data(
        horizon=4,
        joint_replenishment=joint_rep,
        enforce_peak_receipt_cap=peak_cap,
        integer_orders=int_ord,
        pack_size=pack_size,
        weekly_budget=weekly_budget,
        total_budget=total_budget,
        w_max=100.0,
    )
    for sku in data["skus"]:
        sku["holding_cost"] = h_cost
    for sup in data["suppliers"]:
        sup["fixed_order_cost"] = k_cost
    res = solve_silver_meal_baseline(data)
    assert res["success"] is True
    assert math.isfinite(res["total_cost"]) and res["total_cost"] >= 0.0
    assert res["supplier_cap_ok"] is True
    assert res["warehouse_ok"] is True
    assert res["peak_receipt_ok"] is True
    assert res["moq_ok"] is True
    assert res["pack_ok"] is True
    assert res["budget_ok"] is True
    ev = evaluate_plan(data, res["q"])
    assert res["total_cost"] == pytest.approx(ev["total_cost"], abs=1e-6)


@settings(max_examples=ex(10), deadline=None)
@given(
    f_lo=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    f_delta=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_prop_min_fill_rate_validation_and_monotonicity(f_lo: float, f_delta: float) -> None:
    f_lo = round(f_lo, 4)
    f_hi = round(min(1.0, f_lo + f_delta), 4)
    for bad_fr in [-0.1, 1.01, float("nan"), float("inf"), True, "0.9"]:
        bad_data = _two_by_two_data(horizon=4)
        bad_data["min_fill_rate"] = bad_fr
        ok, _ = validate_sc_data(bad_data)
        assert ok is False

    d_lo = _two_by_two_data(horizon=4, init_invs=(0.0, 0.0))
    d_lo["min_fill_rate"] = f_lo
    d_hi = copy.deepcopy(d_lo)
    d_hi["min_fill_rate"] = f_hi
    ok_lo, _ = validate_sc_data(d_lo)
    ok_hi, _ = validate_sc_data(d_hi)
    assert ok_lo is True and ok_hi is True

    r_hi = solve_milp(d_hi, mip_rel_gap=1e-4, time_limit=20.0)
    r_lo = solve_milp(d_lo, mip_rel_gap=1e-4, time_limit=20.0)
    if r_hi.get("success"):
        assert r_lo.get("success") is True
        assert r_lo["fill_rate_ok"] is True and r_hi["fill_rate_ok"] is True
        assert r_lo["fill_rate"] >= f_lo - 1e-6
        assert r_hi["fill_rate"] >= f_hi - 1e-6
        assert r_lo["total_cost"] <= r_hi["total_cost"] + 1e-2


@settings(max_examples=ex(40), deadline=None)
@given(
    ps=st.one_of(
        st.sampled_from([0.123456, 0.3333, 0.25, 1.5, 4.0, 0.000125]),
        st.floats(min_value=0.01, max_value=25.0, allow_nan=False, allow_infinity=False).map(lambda x: round(x, 6)),
    ),
    int_ord=st.booleans(),
)
def test_prop_effective_order_steps_decimal_pack_size_parity(ps: float, int_ord: bool) -> None:
    steps, is_int = _effective_order_steps(np.array([ps], dtype=float), int_ord)
    assert steps[0] > 0.0
    assert bool(is_int[0]) is True
    ratio = steps[0] / ps
    assert abs(ratio - round(ratio)) <= 1e-4
    if int_ord:
        assert abs(steps[0] - round(steps[0])) <= 1e-6


@settings(max_examples=ex(12), deadline=None)
@given(
    delta=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
    t0=st.sampled_from([0, 1, 2]),
    w_bud=st.sampled_from([None, 600.0]),
    t_bud=st.sampled_from([None, 1800.0]),
    fut_mult=st.floats(min_value=0.2, max_value=3.0, allow_nan=False, allow_infinity=False),
)
def test_prop_rolling_horizon_non_anticipativity_and_exog_no_leakage(
    delta: float,
    t0: int,
    w_bud: float | None,
    t_bud: float | None,
    fut_mult: float,
) -> None:
    rng = np.random.default_rng(123)
    s_base = 20.0 + 4.0 * np.sin(np.arange(36) * 0.4) + rng.normal(0.0, 1.0, size=36)
    s_base = np.maximum(1.0, np.round(s_base, 2))
    exog_a = np.column_stack([np.sin(np.arange(36) * 0.25)])
    exog_b = exog_a.copy()
    exog_b[24:, 0] += delta
    fc_a = forecast_cluster_demands(
        {"K1": s_base},
        train_weeks=24,
        horizon=6,
        service_level=0.95,
        cluster_exog={"K1": exog_a},
        strict_future_exog=True,
        price_col_idx={"K1": 0},
    )
    fc_b = forecast_cluster_demands(
        {"K1": s_base},
        train_weeks=24,
        horizon=6,
        service_level=0.95,
        cluster_exog={"K1": exog_b},
        strict_future_exog=True,
        price_col_idx={"K1": 0},
    )
    assert np.allclose(fc_a["forecasts"]["K1"], fc_b["forecasts"]["K1"], atol=1e-9)
    assert fc_a["safety_stocks"]["K1"] == pytest.approx(fc_b["safety_stocks"]["K1"], abs=1e-9)

    act_a = _two_by_two_data(horizon=4, weekly_budget=w_bud, total_budget=t_bud)
    act_b = copy.deepcopy(act_a)
    for sku in act_b["skus"]:
        for t in range(t0 + 1, 4):
            sku["demand"][t] = round(float(sku["demand"][t]) * fut_mult, 2)
    c_series = {"K1": np.full(28, 10.0), "K2": np.full(28, 8.0)}
    c_exog = {"K1": np.zeros((28, 0)), "K2": np.zeros((28, 0))}
    fc_rh = forecast_cluster_demands(c_series, train_weeks=24, horizon=4)
    res_a = solve_rolling_horizon_baseline(act_a, c_series, c_exog, fc_rh, train_weeks=24)
    res_b = solve_rolling_horizon_baseline(act_b, c_series, c_exog, fc_rh, train_weeks=24)
    assert np.allclose(res_a["q"][:, :, : t0 + 1], res_b["q"][:, :, : t0 + 1], atol=1e-9)
    for res in (res_a, res_b):
        assert res["supplier_cap_ok"] is True
        assert res["moq_ok"] is True
        assert res["pack_ok"] is True
        assert res["budget_ok"] is True
        assert res["warehouse_ok"] is True


@settings(max_examples=ex(6), deadline=None)
@given(
    k_cost=st.sampled_from([20.0, 50.0]),
    h_cost=st.sampled_from([0.5, 1.5]),
)
def test_prop_stress_test_monotonicity_and_suite_parity(k_cost: float, h_cost: float) -> None:
    data = _two_by_two_data(horizon=4, w_max=1e6)
    for sup in data["suppliers"]:
        sup["fixed_order_cost"] = k_cost
    for sku in data["skus"]:
        sku["holding_cost"] = h_cost

    tradeoff = run_service_cost_tradeoff(data, multipliers=[0.5, 1.0, 1.5], mip_rel_gap=1e-4)
    assert [r["safety_multiplier"] for r in tradeoff] == [0.5, 1.0, 1.5]
    for row in tradeoff:
        assert row["success"] is True
        assert row["operating_cost"] + row["safety_stock_penalty"] == pytest.approx(row["total_cost"], abs=1e-6)

    mono = run_fixed_cost_monotonicity(data, scale_low=0.5, scale_high=2.0, mip_rel_gap=1e-4)
    assert mono["monotone_ok"] is True
    assert mono["low"]["total_cost"] <= mono["mid"]["total_cost"] + 1e-2 <= mono["high"]["total_cost"] + 2e-2

    suite = run_stress_suite(data, mip_rel_gap=1e-4, primary_supplier="S1")
    dis_single = run_disruption_scenario(data, supplier_id="S1", capacity_factor=0.5, start_week=4, num_weeks=3, mip_rel_gap=1e-4)
    sur_single = run_demand_surge_scenario(data, surge_factor=1.25, peak_weeks=(8, 9, 10, 11), mip_rel_gap=1e-4)
    assert suite["disruption"]["milp"]["total_cost"] == pytest.approx(dis_single["milp"]["total_cost"], abs=1e-4)
    assert suite["surge"]["milp"]["total_cost"] == pytest.approx(sur_single["milp"]["total_cost"], abs=1e-4)


@settings(max_examples=ex(8), deadline=None)
@given(n_cold=st.integers(min_value=1, max_value=3))
def test_prop_star_schema_cold_start_sku_fk_and_inventory_parity(n_cold: int) -> None:
    base = _two_by_two_data(horizon=4)
    train_weeks = 24
    rows_hist = []
    for w in range(1, train_weeks + 5):
        for s_idx in range(12):
            rows_hist.append({
                "week": w,
                "sku_id": f"SKU_{s_idx + 1:02d}",
                "category": "CatA" if s_idx < 6 else "CatB",
                "demand": 5.0 + s_idx * 1.5 + (w % 3),
                "unit_price": 15.0 + s_idx * 2.0,
                "is_promo": 0,
                "is_holiday": 0,
            })
        if w > train_weeks:
            for c_idx in range(n_cold):
                rows_hist.append({
                    "week": w,
                    "sku_id": f"COLD_{c_idx + 1}",
                    "category": "ColdCat",
                    "demand": 4.0 + c_idx,
                    "unit_price": 15.0,
                    "is_promo": 0,
                    "is_holiday": 0,
                })
    hist_df = pd.DataFrame(rows_hist)
    pto_res = run_predict_then_optimize(
        service_level=0.95,
        mip_rel_gap=0.01,
        history_df=hist_df,
        base_data=base,
    )
    assert pto_res["success"] is True
    with tempfile.TemporaryDirectory() as tmp:
        db_path = f"{tmp}/cold.sqlite"
        out = build_star_schema(db_path, csv_dir=None, history_df=hist_df, base_data=base, pto_res=pto_res)
        assert out["row_counts"]["fact_demand_history"] == len(hist_df)
        conn = sqlite3.connect(db_path)
        try:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            orphan_skus = conn.execute(
                "SELECT DISTINCT sku_id FROM fact_demand_history WHERE sku_id NOT IN (SELECT sku_id FROM dim_sku)"
            ).fetchall()
            assert orphan_skus == []
            ol_inv = conn.execute(
                "SELECT COALESCE(SUM(ending_inv), 0) FROM fact_weekly_inventory WHERE scenario_id = 'SCEN_OL'"
            ).fetchone()[0]
            assert float(ol_inv) == pytest.approx(float(np.sum(pto_res["pto_on_actual"]["inventory"])), abs=0.05)
        finally:
            conn.close()


@settings(max_examples=ex(30), deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10000),
    n=st.integers(min_value=8, max_value=40),
    p=st.integers(min_value=1, max_value=8),
    alpha=st.sampled_from([0.0, 1e-4, 0.25, 1.0, 5.0, 50.0]),
    l1_ratio=st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]),
    const_col=st.booleans(),
    const_y=st.booleans(),
)
def test_prop_elastic_net_kkt_stationarity_and_boundary_invariants(
    seed: int,
    n: int,
    p: int,
    alpha: float,
    l1_ratio: float,
    const_col: bool,
    const_y: bool,
) -> None:
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(0.0, 2.0, size=(n, p))
    if const_col:
        x_tr[:, 0] = 3.5
    true_w = rng.normal(0.0, 1.5, size=p)
    y_tr = np.full(n, 7.25, dtype=float) if const_y else (4.0 + x_tr @ true_w + rng.normal(0.0, 0.4, size=n))

    model = _elastic_net_fit(x_tr, y_tr, alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, tol=1e-9)
    mean, scale, coef, intercept = model

    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(scale))
    assert np.all(np.isfinite(coef))
    assert np.isfinite(intercept)
    assert coef.shape == (p,)
    assert intercept == pytest.approx(float(np.mean(y_tr)), abs=1e-9)

    if const_col:
        assert coef[0] == 0.0
    if const_y:
        assert np.allclose(coef, 0.0, atol=1e-12)
        assert np.allclose(_ridge_predict(model, x_tr), y_tr, atol=1e-9)

    x_s, _, _ = _standardize(x_tr)
    col_sq = np.sum(x_s * x_s, axis=0) / max(n, 1)
    y_c = y_tr - intercept
    if alpha > 0.0:
        r = y_c - x_s @ coef
        grad = -(x_s.T @ r) / n
        l1 = alpha * l1_ratio
        l2 = alpha * (1.0 - l1_ratio)
        for j in range(p):
            if col_sq[j] <= 1e-12:
                continue
            if abs(coef[j]) > 1e-8:
                kkt_res = abs(grad[j] + l2 * coef[j] + l1 * np.sign(coef[j]))
                assert kkt_res <= 1e-3 * max(1.0, abs(grad[j]))
            else:
                assert abs(grad[j]) <= l1 + 1e-3

    if l1_ratio > 0.0 and np.any(col_sq > 1e-12):
        alpha_max = float(np.max(np.abs((x_s.T @ y_c) / n)))
        alpha_hi = (alpha_max + 1.0) / l1_ratio
        _, _, coef_hi, _ = _elastic_net_fit(x_tr, y_tr, alpha=alpha_hi, l1_ratio=l1_ratio, max_iter=5000, tol=1e-9)
        assert np.allclose(coef_hi, 0.0, atol=1e-12)


@settings(max_examples=ex(25), deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10000),
    train_end=st.integers(min_value=24, max_value=60),
    step_h=st.integers(min_value=1, max_value=12),
    spec_idx=st.integers(min_value=0, max_value=22),
    all_zero=st.booleans(),
    use_mask=st.booleans(),
)
def test_prop_hybrid_pool_precomp_parity_and_no_future_leakage(
    seed: int,
    train_end: int,
    step_h: int,
    spec_idx: int,
    all_zero: bool,
    use_mask: bool,
) -> None:
    rng = np.random.default_rng(seed)
    n_tot = train_end + step_h
    t = np.arange(n_tot, dtype=float)
    s = np.zeros(n_tot, dtype=float) if all_zero else np.maximum(
        0.0,
        40.0 + 10.0 * np.sin(2.0 * np.pi * t / 52.0) + rng.normal(0.0, 4.0, size=n_tot),
    )
    exog = np.column_stack(
        [
            (rng.random(n_tot) > 0.85).astype(float),
            (t % 13 == 0).astype(float),
            rng.uniform(0.0, 0.25, size=n_tot),
        ]
    )
    cands = _build_robust_candidates()
    spec = cands[spec_idx % len(cands)]
    mask_cols = (0, 2) if use_mask else ()

    p_direct = _fit_forecast_candidate(
        s,
        train_end,
        step_h,
        spec,
        exog=exog,
        mask_future_exog_cols=mask_cols,
        precomp=None,
    )
    assert p_direct.shape == (step_h,)
    assert np.all(np.isfinite(p_direct))
    assert np.all(p_direct >= 0.0)

    if spec["winz"]:
        precomp = _build_orig_precomp(s, train_end, step_h, exog, mask_cols)
        p_precomp = _fit_forecast_candidate(
            s,
            train_end,
            step_h,
            spec,
            exog=exog,
            mask_future_exog_cols=mask_cols,
            precomp=precomp,
        )
        assert np.allclose(p_direct, p_precomp, atol=1e-9, rtol=1e-9)

    s_pert = s.copy()
    s_pert[train_end:] += 1e6
    ex_pert = exog.copy()
    if mask_cols:
        ex_pert[train_end:, list(mask_cols)] += 999.0
    p_pert = _fit_forecast_candidate(
        s_pert,
        train_end,
        step_h,
        spec,
        exog=ex_pert,
        mask_future_exog_cols=mask_cols,
        precomp=None,
    )
    assert np.allclose(p_direct, p_pert, atol=1e-9)


@settings(max_examples=ex(40), deadline=None)
@given(
    json_share=st.one_of(st.none(), st.floats(min_value=0.40, max_value=0.99, allow_nan=False, allow_infinity=False)),
    use_dual_cap=st.booleans(),
    slider_share=st.one_of(
        st.sampled_from([0.40, 0.9999999999, 1.0]),
        st.floats(min_value=0.40, max_value=1.00, allow_nan=False, allow_infinity=False),
    ),
    json_budget=st.sampled_from([None, 9000.0]),
    ui_budget=st.sampled_from([0.0, 5000.0]),
)
def test_prop_apply_policy_max_supplier_share_override_and_disable(
    json_share: float | None,
    use_dual_cap: bool,
    slider_share: float,
    json_budget: float | None,
    ui_budget: float,
) -> None:
    data = _two_by_two_data(weekly_budget=json_budget, total_budget=json_budget)
    data["cash_outflow_budget"] = json_budget
    if json_share is not None:
        data["max_supplier_share"] = float(json_share)

    ui_share = float(slider_share) if use_dual_cap else 1.0
    out = _apply_policy(
        data,
        joint_rep=False,
        end_safety=False,
        pack_size=0.0,
        weekly_budget=ui_budget,
        total_budget=ui_budget,
        cash_outflow_budget=ui_budget,
        max_supplier_share=ui_share,
    )
    if not use_dual_cap or slider_share >= 1.0 - 1e-9:
        assert out["max_supplier_share"] is None
    else:
        assert out["max_supplier_share"] == pytest.approx(float(slider_share), abs=1e-9)

    kept = _apply_policy(data, False, False, 0.0, ui_budget, max_supplier_share=None)
    assert kept.get("max_supplier_share") == (float(json_share) if json_share is not None else None)

    expected_b = float(ui_budget) if ui_budget > 0 else None
    assert out["weekly_budget"] == expected_b
    assert out["total_budget"] == expected_b
    assert out["cash_outflow_budget"] == expected_b

    assert _no_policy(False, False, 0.0, 0.0, False, False, 0.0, 0.0, 1.0) is True
    assert _no_policy(False, False, 0.0, 0.0, False, False, 0.0, 0.0, None) is True
    assert _no_policy(False, False, 0.0, 0.0, False, False, 0.0, 0.0, 0.75) is False


@settings(max_examples=ex(10), deadline=None)
@given(
    share_lo=st.floats(min_value=0.55, max_value=0.85, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.0, max_value=0.35, allow_nan=False, allow_infinity=False),
)
def test_prop_dual_sourcing_share_monotonicity_and_feasibility(share_lo: float, delta: float) -> None:
    s_lo = round(float(share_lo), 4)
    s_hi = min(1.0, round(s_lo + float(delta), 4))
    base = _two_by_two_data(horizon=4, w_max=2000.0)
    base["max_supplier_share"] = 0.50

    sc_lo = _apply_policy(base, False, False, 0.0, 0.0, max_supplier_share=s_lo)
    sc_hi = _apply_policy(base, False, False, 0.0, 0.0, max_supplier_share=s_hi)
    sc_off = _apply_policy(base, False, False, 0.0, 0.0, max_supplier_share=1.0)
    assert sc_off["max_supplier_share"] is None

    res_lo = solve_milp(sc_lo, mip_rel_gap=1e-4, time_limit=15.0, use_cache=False)
    res_hi = solve_milp(sc_hi, mip_rel_gap=1e-4, time_limit=15.0, use_cache=False)
    res_off = solve_milp(sc_off, mip_rel_gap=1e-4, time_limit=15.0, use_cache=False)

    if res_lo.get("success"):
        assert res_hi.get("success") is True
        assert res_off.get("success") is True
        ev_lo = evaluate_plan(sc_lo, res_lo["q"])
        assert is_plan_feasible(ev_lo) is True
        assert all(sh <= s_lo + 1e-4 for sh in ev_lo["supplier_volume_shares"].values())
        assert res_off["total_cost"] <= res_hi["total_cost"] + 1e-2
        assert res_hi["total_cost"] <= res_lo["total_cost"] + 2e-2


@settings(max_examples=ex(50), deadline=None)
@given(
    raw_pts=st.lists(
        st.tuples(
            st.booleans(),
            st.one_of(st.none(), st.floats(min_value=0.50, max_value=1.00, allow_nan=False, allow_infinity=False)),
            st.one_of(st.none(), st.floats(min_value=10.0, max_value=10000.0, allow_nan=False, allow_infinity=False)),
        ),
        min_size=0,
        max_size=10,
    ),
    fr0=st.floats(min_value=0.50, max_value=0.75, allow_nan=False, allow_infinity=False),
    fr_gap=st.floats(min_value=0.10, max_value=0.25, allow_nan=False, allow_infinity=False),
    c0=st.floats(min_value=50.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    c_gap=st.floats(min_value=50.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    t_mid=st.floats(min_value=0.15, max_value=0.85, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=0.05, max_value=0.40, allow_nan=False, allow_infinity=False),
    aff_a=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    aff_b=st.floats(min_value=-100.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_prop_select_pareto_knee_convexity_and_invariance(
    raw_pts: list[tuple[bool, float | None, float | None]],
    fr0: float,
    fr_gap: float,
    c0: float,
    c_gap: float,
    t_mid: float,
    eps: float,
    aff_a: float,
    aff_b: float,
) -> None:
    pts = [{"success": ok, "fill_rate": fr, "total_cost": cost} for ok, fr, cost in raw_pts]
    feas = [(i, p) for i, p in enumerate(pts) if p["success"] and p["fill_rate"] is not None and p["total_cost"] is not None]
    k = _select_pareto_knee(pts)
    if not feas:
        assert k is None
    else:
        assert k is not None and 0 <= k < len(pts)
        assert pts[k]["success"] is True and pts[k]["fill_rate"] is not None and pts[k]["total_cost"] is not None
        feas_sorted = sorted(feas, key=lambda x: (float(x[1]["fill_rate"]), float(x[1]["total_cost"])))
        fr_vals = [float(x[1]["fill_rate"]) for x in feas_sorted]
        cost_vals = [float(x[1]["total_cost"]) for x in feas_sorted]
        fr_span, cost_span = max(fr_vals) - min(fr_vals), max(cost_vals) - min(cost_vals)
        if fr_span > 1e-9 and cost_span > 1e-9 and len(feas_sorted) > 2:
            x0, y0 = (fr_vals[0] - min(fr_vals)) / fr_span, (cost_vals[0] - min(cost_vals)) / cost_span
            x1, y1 = (fr_vals[-1] - min(fr_vals)) / fr_span, (cost_vals[-1] - min(cost_vals)) / cost_span
            dx, dy = x1 - x0, y1 - y0
            denom = math.hypot(dx, dy)
            if denom > 1e-12:
                def _signed(pt: dict) -> float:
                    xn = (float(pt["fill_rate"]) - min(fr_vals)) / fr_span
                    yn = (float(pt["total_cost"]) - min(cost_vals)) / cost_span
                    return (dy * xn - dx * yn + x1 * y0 - y1 * x0) / denom

                k_signed = _signed(pts[k])
                assert k_signed >= -1e-12
                for _, pt in feas_sorted:
                    assert k_signed >= _signed(pt) - 1e-11
                pts_aff = [
                    {
                        "success": p["success"],
                        "fill_rate": p["fill_rate"],
                        "total_cost": None if p["total_cost"] is None else float(p["total_cost"]) * aff_a + aff_b,
                    }
                    for p in pts
                ]
                k_aff = _select_pareto_knee(pts_aff)
                assert k_aff is not None
                assert _signed(pts[k_aff]) == pytest.approx(k_signed, abs=1e-9)

    fr1, c1 = fr0 + fr_gap, c0 + c_gap
    fr_mid = fr0 + t_mid * fr_gap
    c_line = c0 + t_mid * c_gap
    convex_pts = [
        {"success": True, "fill_rate": fr0, "total_cost": c0},
        {"success": True, "fill_rate": fr_mid, "total_cost": c_line - eps * c_gap},
        {"success": True, "fill_rate": fr1, "total_cost": c1},
    ]
    assert _select_pareto_knee(convex_pts) == 1
    assert _select_pareto_knee(list(reversed(convex_pts))) == 1

    concave_pts = [
        {"success": True, "fill_rate": fr0, "total_cost": c0},
        {"success": True, "fill_rate": fr_mid, "total_cost": c_line + eps * c_gap},
        {"success": True, "fill_rate": fr1, "total_cost": c1},
    ]
    assert _select_pareto_knee(concave_pts) == 0


_SIG_PARAM_ST = st.tuples(
    st.sampled_from(["Base Case", "Custom", "Surge"]),
    st.floats(min_value=0.3, max_value=1.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=1.0, max_value=1.5, allow_nan=False, allow_infinity=False),
    st.floats(min_value=1000.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.0001, 0.001, 0.005]),
    st.sampled_from(["default", "custom_hash_a", "custom_hash_b"]),
    st.sampled_from(["strict_milp", "auto", "relaxed_round"]),
    st.booleans(),
    st.booleans(),
    st.one_of(st.none(), st.sampled_from([0.0, 4.0, 8.0])),
    st.sampled_from([0.0, 15000.0]),
    st.booleans(),
    st.booleans(),
    st.sampled_from([0.0, 100000.0]),
    st.sampled_from([0.0, 15000.0]),
    st.one_of(st.none(), st.sampled_from([0.6, 0.8, 1.0])),
)


@settings(max_examples=ex(45), deadline=None)
@given(params_a=_SIG_PARAM_ST, params_b=_SIG_PARAM_ST)
def test_prop_po_override_scenario_sig_invalidation(params_a: tuple, params_b: tuple) -> None:
    sig_a = _build_scenario_sig(*params_a)
    sig_b = _build_scenario_sig(*params_b)
    assert len(sig_a) == 18

    ov_state = {"data": {"ok": True}, "res": {"success": True}, "count": 1, "scenario_sig": sig_a}
    resolved_same, stale_same = _resolve_po_override_state(ov_state, sig_a)
    assert resolved_same is ov_state
    assert stale_same is False

    resolved_other, stale_other = _resolve_po_override_state(ov_state, sig_b)
    if params_a == params_b:
        assert resolved_other is ov_state
        assert stale_other is False
    else:
        assert resolved_other is None
        assert stale_other is True

    assert _resolve_po_override_state({"data": {}, "res": {}}, sig_a) == (None, True)
    assert _resolve_po_override_state(None, sig_a) == (None, False)


@settings(max_examples=ex(10), deadline=None)
@given(
    sup_idx=st.integers(min_value=0, max_value=1),
    sku_idx=st.integers(min_value=0, max_value=1),
    week_idx=st.integers(min_value=0, max_value=2),
    mode=st.sampled_from(["exact", "min", "max"]),
    qty=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_prop_po_override_impact_nonnegative_and_exact_diff(
    sup_idx: int,
    sku_idx: int,
    week_idx: int,
    mode: str,
    qty: float,
) -> None:
    base = _two_by_two_data(horizon=4, w_max=1800.0)
    base_opt = solve_milp(base, mip_rel_gap=1e-4, time_limit=15.0, use_cache=False)
    assert base_opt["success"] is True

    ov_data = copy.deepcopy(base)
    ov_data["po_overrides"] = [
        {
            "supplier_id": base["suppliers"][sup_idx]["id"],
            "sku_id": base["skus"][sku_idx]["id"],
            "week": int(week_idx + 1),
            "mode": mode,
            "qty": round(float(qty), 1),
        }
    ]
    ov_opt = solve_milp(ov_data, mip_rel_gap=1e-4, time_limit=15.0, use_cache=False)
    if ov_opt.get("success"):
        imp = compute_override_impact(base_opt, ov_opt)
        assert imp["cost_of_override"] >= -1e-2
        sum_diff = (
            imp["purchase_diff"]
            + imp["fixed_diff"]
            + imp["holding_diff"]
            + imp["backorder_diff"]
            + imp["safety_diff"]
        )
        assert sum_diff == pytest.approx(imp["cost_of_override"], abs=1e-4)

    zero_base = {k: 0.0 for k in ("total_cost", "purchase_cost", "fixed_order_cost", "holding_cost", "backorder_cost", "safety_stock_penalty", "total_orders", "fill_rate", "peak_warehouse", "avg_working_capital")}
    zero_imp = compute_override_impact(zero_base, ov_opt if ov_opt.get("success") else base_opt)
    assert math.isfinite(zero_imp["cost_of_override_pct"])
    assert zero_imp["cost_of_override_pct"] == 0.0
