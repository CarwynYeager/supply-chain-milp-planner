import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline import solve_heuristic_baseline
from src.model import evaluate_plan, load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import (
    SYNTHETIC_HISTORY_PATH,
    audit_retail_history,
    forecast_cluster_demands,
    load_retail_history,
    run_predict_then_optimize,
    segment_skus,
    validate_retail_history,
)
from src.stress_test import mutate_scenario, run_fixed_cost_monotonicity, run_service_cost_tradeoff

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_layer1_abc_xyz_and_pca_kmeans() -> None:
    history = load_retail_history()
    assert history["sku_id"].nunique() == 60
    assert history["week"].nunique() == 104

    seg = segment_skus(history)
    feat_df = seg["sku_features_df"]
    assert len(feat_df) == 60
    assert set(feat_df["abc"]).issubset({"A", "B", "C"})
    assert set(feat_df["xyz"]).issubset({"X", "Y", "Z"})
    assert feat_df["cluster_sku"].nunique() == 6
    assert (seg["cluster_summary_df"]["SKU Count"] >= 6).all()
    assert seg["pca_explained_variance"] > 0.50


def test_layer2_ridge_timeseries_cv_and_safety_stock() -> None:
    history = load_retail_history(SYNTHETIC_HISTORY_PATH)
    seg = segment_skus(history)

    fc_90 = forecast_cluster_demands(seg["cluster_series"], service_level=0.90)
    fc_99 = forecast_cluster_demands(seg["cluster_series"], service_level=0.99)

    assert (fc_90["metrics_df"]["CV WAPE (%)"] < 35.0).all()
    assert fc_90["metrics_df"]["CV WAPE (%)"].mean() < 20.0
    assert (fc_90["metrics_df"]["Residual Std"] > 0.0).all()
    for c_id in fc_90["safety_stocks"]:
        assert fc_99["safety_stocks"][c_id] > fc_90["safety_stocks"][c_id]


def test_layer3_predict_then_optimize_outperforms_baseline_and_bounds_oracle(pto_synthetic) -> None:
    res = pto_synthetic
    base = res["baseline_on_actual"]
    pto = res["pto_on_actual"]
    oracle = res["oracle_on_actual"]

    assert pto["warehouse_ok"] is True
    assert pto["supplier_cap_ok"] is True
    assert pto["moq_ok"] is True
    assert pto["total_cost"] < base["total_cost"]
    assert oracle["total_cost"] <= pto["total_cost"] + 5e-3 * oracle["total_cost"]


def test_schema_validators_and_custom_52w_dataset() -> None:
    base_data = load_sc_data()
    assert validate_sc_data(base_data) == (True, "")
    bad_data = {k: v for k, v in base_data.items() if k != "skus"}
    assert validate_sc_data(bad_data)[0] is False

    history = load_retail_history()
    assert validate_retail_history(history) == (True, "")
    assert validate_retail_history(history.drop(columns=["demand"]))[0] is False
    assert validate_retail_history(history[history["week"] <= 10])[0] is False

    rng = np.random.default_rng(7)
    rows = [
        {
            "week": w,
            "sku_id": f"NEW-{i:02d}",
            "category": f"Cat-{i % 3}",
            "unit_price": 20.0 + i,
            "demand": round(float(max(0.0, 5.0 + i * 0.5 + rng.normal(0.0, 1.0))), 2),
        }
        for i in range(1, 13)
        for w in range(1, 53)
    ]
    custom_df = pd.DataFrame(rows)
    res_scaled = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=custom_df, base_data=base_data, scale_to_base=True)
    res_raw = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=custom_df, base_data=base_data, scale_to_base=False)
    assert res_scaled["success"] is True and res_scaled["train_weeks"] == 40
    assert res_raw["success"] is True and res_raw["train_weeks"] == 40
    assert res_raw["pto_on_actual"]["warehouse_ok"] is True


def test_fill_rate_new_backorders_and_late_order_exclusion() -> None:
    tiny = {
        "horizon": 3,
        "warehouse_capacity": 100.0,
        "suppliers": [
            {
                "id": "S1",
                "name": "Slow",
                "lead_time": 2,
                "price_multiplier": 1.0,
                "fixed_order_cost": 50.0,
                "moq_multiplier": 1.0,
                "weekly_capacity": [100.0, 100.0, 100.0],
            }
        ],
        "skus": [
            {
                "id": "K1",
                "name": "Item",
                "base_unit_cost": 10.0,
                "holding_cost": 1.0,
                "backorder_penalty": 5.0,
                "volume": 1.0,
                "safety_stock": 0.0,
                "initial_inventory": 0.0,
                "base_moq": 1.0,
                "demand": [10.0, 0.0, 0.0],
            }
        ],
    }
    q = np.zeros((1, 1, 3), dtype=float)
    q[0, 0, 1] = 20.0
    ev = evaluate_plan(tiny, q)
    assert abs(ev["fill_rate"] - 0.0) <= 1e-9
    assert ev["purchase_cost"] == 0.0
    assert ev["fixed_order_cost"] == 0.0
    assert ev["total_orders"] == 0


def test_validate_sc_data_rejects_invalid_values() -> None:
    base = load_sc_data()

    neg_dem = copy.deepcopy(base)
    neg_dem["skus"][0]["demand"][0] = -1.0
    assert validate_sc_data(neg_dem)[0] is False

    bad_lt = copy.deepcopy(base)
    bad_lt["suppliers"][0]["lead_time"] = -1
    assert validate_sc_data(bad_lt)[0] is False

    dup_sku = copy.deepcopy(base)
    dup_sku["skus"][1]["id"] = dup_sku["skus"][0]["id"]
    assert validate_sc_data(dup_sku)[0] is False

    bad_it = copy.deepcopy(base)
    bad_it["skus"][0]["in_transit"] = [-5.0, 0.0]
    assert validate_sc_data(bad_it)[0] is False

    over_init = copy.deepcopy(base)
    over_init["skus"][0]["initial_inventory"] = 5000.0
    assert validate_sc_data(over_init)[0] is False


def test_segment_skus_no_holdout_leakage() -> None:
    history = load_retail_history()
    perturbed = history.copy()
    perturbed.loc[perturbed["week"] > 92, "demand"] *= 5.0
    perturbed.loc[perturbed["week"] > 92, "unit_price"] *= 3.0

    seg_a = segment_skus(history, train_weeks=92, scale_to_base=True)
    seg_b = segment_skus(perturbed, train_weeks=92, scale_to_base=True)
    for c_id in seg_a["cluster_series"]:
        np.testing.assert_allclose(seg_a["cluster_series"][c_id][:92], seg_b["cluster_series"][c_id][:92])
        np.testing.assert_allclose(seg_a["cluster_exog"][c_id][:92], seg_b["cluster_exog"][c_id][:92])


def test_stress_tradeoff_operating_cost_and_monotonicity_points() -> None:
    data = load_sc_data()
    rows = run_service_cost_tradeoff(data, multipliers=[0.5, 1.0])
    assert all("operating_cost" in r and r["operating_cost"] is not None for r in rows)
    mono = run_fixed_cost_monotonicity(data)
    assert len(mono["points"]) == 3
    assert mono["monotone_ok"] is True


def test_pto_feasibility_flags_present(pto_synthetic) -> None:
    res = pto_synthetic
    assert res["pto_feasible"] is True
    assert res["rolling_pto_feasible"] is True
    assert res["baseline_feasible"] is True


def test_exogenous_features_and_conformal_bands() -> None:
    history = load_retail_history()
    assert {"is_promo", "is_holiday"}.issubset(history.columns)

    bad_exog = history.copy()
    bad_exog.loc[0, "is_promo"] = np.nan
    assert validate_retail_history(bad_exog)[0] is False

    five_col = history[["week", "sku_id", "category", "unit_price", "demand"]].copy()
    assert validate_retail_history(five_col) == (True, "")

    seg = segment_skus(history)
    fc = forecast_cluster_demands(seg["cluster_series"], cluster_exog=seg["cluster_exog"])
    assert "Selected Model" in fc["metrics_df"].columns
    for c_id in fc["forecasts"]:
        assert c_id in fc["lower_bounds"]
        assert c_id in fc["upper_bounds"]
        assert c_id in fc["selected_models"]
        assert np.all(fc["lower_bounds"][c_id] >= 0.0)
        assert np.all(fc["lower_bounds"][c_id] <= fc["forecasts"][c_id])
        assert np.all(fc["forecasts"][c_id] <= fc["upper_bounds"][c_id])


def test_backward_compatible_test_dataset_accuracy() -> None:
    df_test = pd.read_csv(FIXTURES_DIR / "retail_sku_history_test.csv")
    base_test = json.loads((FIXTURES_DIR / "supply_chain_dataset_test.json").read_text(encoding="utf-8"))
    res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=df_test, base_data=base_test, scale_to_base=True)
    assert res["success"] is True
    assert res["pto_feasible"] is True
    assert res["pto_on_actual"]["total_cost"] < res["baseline_on_actual"]["total_cost"]
    assert res["forecasting"]["metrics_df"]["Test WAPE (%)"].mean() < 12.0


def test_rolling_horizon_cost_aware_pto_and_sku_breakdown(pto_synthetic) -> None:
    res = pto_synthetic
    base = res["baseline_on_actual"]
    pto = res["pto_on_actual"]
    rh = res["rolling_pto_on_actual"]
    oracle = res["oracle_on_actual"]

    assert res["rolling_pto_feasible"] is True
    assert rh["total_cost"] < pto["total_cost"] < base["total_cost"]
    assert oracle["total_cost"] <= rh["total_cost"] + 0.02 * oracle["total_cost"]
    assert (rh["backorder_cost"] + rh["safety_stock_penalty"]) < (pto["backorder_cost"] + pto["safety_stock_penalty"])
    assert rh["fill_rate"] > pto["fill_rate"]

    fc = res["forecasting"]
    for cid in fc["forecasts"]:
        assert np.all(fc["cost_aware_forecasts"][cid] >= fc["forecasts"][cid])

    bd = res["sku_breakdown_df"]
    assert len(bd) == 6
    ol_pen_sum = float((bd["Open-Loop BO Pen (USD)"] + bd["Open-Loop SS Pen (USD)"]).sum())
    assert abs(ol_pen_sum - (pto["backorder_cost"] + pto["safety_stock_penalty"])) < 0.1


def test_uci_real_world_compact_robust_pool_and_rolling_feasibility(default_sc_data, pto_uci) -> None:
    base_data = default_sc_data
    res = pto_uci
    assert res["success"] is True
    assert res["rolling_pto_feasible"] is True
    assert res["rolling_pto_on_actual"]["warehouse_ok"] is True
    assert res["rolling_pto_on_actual"]["peak_warehouse"] <= float(base_data["warehouse_capacity"]) + 1e-6
    assert res["rolling_pto_on_actual"]["total_cost"] < res["baseline_on_actual"]["total_cost"]
    assert res["rolling_savings_vs_baseline_pct"] > 15.0
    metrics_df = res["forecasting"]["metrics_df"]
    mean_cv_wape = float(metrics_df["CV WAPE (%)"].mean())
    mean_test_wape = float(metrics_df["Test WAPE (%)"].mean())
    assert mean_test_wape < 29.0
    assert mean_test_wape <= mean_cv_wape + 2.0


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
    assert "placeholder/missing category" not in joined
    assert "zero-demand week" in joined
    df_missing_cat = df.copy()
    df_missing_cat.loc[0, "category"] = "?"
    assert "placeholder/missing category" in " ".join(audit_retail_history(df_missing_cat))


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


def test_scale_mismatch_warning_on_unscaled_uci() -> None:
    from src.predict_optimize import detect_scale_mismatch, normalize_retail_history_df

    sc = load_sc_data()
    uci_df = normalize_retail_history_df(pd.read_csv(DATA_DIR / "online_retail_II_sku_weekly_train92.csv"))
    seg_scaled = segment_skus(uci_df, train_weeks=92, base_data=sc, scale_to_base=True)
    assert detect_scale_mismatch(seg_scaled["cluster_series"], sc, train_weeks=92, scale_to_base=True) == []
    seg_raw = segment_skus(uci_df, train_weeks=92, base_data=sc, scale_to_base=False)
    warns = detect_scale_mismatch(seg_raw["cluster_series"], sc, train_weeks=92, scale_to_base=False)
    assert len(warns) >= 1
    assert any("Scale mismatch" in w for w in warns)


def test_live_plan_warehouse_buffer_and_wk1_action_df() -> None:
    from src.predict_optimize import run_live_plan

    sc = load_sc_data()
    res = run_live_plan(service_level=0.95, mip_rel_gap=5e-3, base_data=sc, warehouse_buffer_pct=0.10)
    assert res["success"] is True
    expected_cap = round(float(sc["warehouse_capacity"]) * 0.90, 2)
    assert abs(res["effective_warehouse_capacity"] - expected_cap) <= 1e-6
    assert res["live_plan"]["peak_warehouse"] <= expected_cap + 1e-4
    wk1_df = res["wk1_action_df"]
    assert not wk1_df.empty
    assert set(wk1_df["Order Week"].unique()) == {f"Wk {res['forecast_start_week']}"}


def test_winsorize_train_handles_zero_mad_intermittent_series() -> None:
    from src.predict_optimize import _winsorize_train

    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 2.0, 500.0])
    w = _winsorize_train(y)
    assert float(w[-1]) < 20.0
    assert float(w[6]) == 2.0


def test_segment_skus_robust_to_q4_only_sku_and_price_outlier() -> None:
    sc = load_sc_data()
    df = load_retail_history(SYNTHETIC_HISTORY_PATH).copy()
    q4_sku = "RET-01"
    df.loc[(df["sku_id"] == q4_sku) & (((df["week"] - 1) % 52) < 39), "demand"] = 0.0
    df.loc[(df["sku_id"] == q4_sku) & (df["week"] == 5), "unit_price"] = df.loc[df["sku_id"] == q4_sku, "unit_price"].median() * 100.0
    seg = segment_skus(df, train_weeks=92, base_data=sc, strict_future_exog=True)
    feat = seg["sku_features_df"]
    q4_row = feat[feat["sku_id"] == q4_sku].iloc[0]
    assert float(q4_row["seasonality_ratio"]) <= 10.0
    assert np.isfinite(seg["pca_explained_variance"]) and seg["pca_explained_variance"] > 0.45
    for c_ex in seg["cluster_exog"].values():
        if c_ex.shape[1] > 0:
            assert np.all(np.abs(c_ex[:, -1]) <= 2.0 + 1e-9)


def test_map_dates_to_weeks_preserves_calendar_gaps() -> None:
    from src.predict_optimize import normalize_retail_history_df

    df = pd.DataFrame({
        "week_start_date": ["2024-01-01", "2024-01-08", "2024-01-29"],
        "sku_id": ["S1", "S1", "S1"],
        "category": ["C", "C", "C"],
        "demand": [10.0, 12.0, 15.0],
        "unit_price": [5.0, 5.0, 5.0],
    })
    out = normalize_retail_history_df(df)
    assert list(out["week"]) == [1, 2, 5]


def test_clean_retail_history_net_demand_exog_bounds_and_no_price_leakage() -> None:
    from src.predict_optimize import clean_retail_history_df

    df = pd.DataFrame({
        "week": [1, 1, 2, 3, 4],
        "sku_id": ["S1", "S1", "S1", "S1", "S1"],
        "category": ["C", "C", "C", "C", "C"],
        "demand": [100.0, -100.0, 10.0, 12.0, 14.0],
        "unit_price": [10.0, 10.0, np.nan, 10.0, 500.0],
        "is_promo": [5.0, 0.0, 0.0, -1.0, 1.0],
        "promo_discount": [25.0, 0.0, 0.15, 150.0, 0.0],
    })
    cleaned, stats = clean_retail_history_df(df, train_weeks=3)
    assert stats["dedup_merged_rows"] == 1
    assert stats["clamped_negative_rows"] == 0
    assert float(cleaned.loc[cleaned["week"] == 1, "demand"].iloc[0]) == 0.0
    assert float(cleaned.loc[cleaned["week"] == 2, "unit_price"].iloc[0]) == 10.0
    assert float(cleaned.loc[cleaned["week"] == 1, "is_promo"].iloc[0]) == 1.0
    assert float(cleaned.loc[cleaned["week"] == 3, "is_promo"].iloc[0]) == 0.0
    assert abs(float(cleaned.loc[cleaned["week"] == 1, "promo_discount"].iloc[0]) - 0.25) <= 1e-9
    assert float(cleaned.loc[cleaned["week"] == 3, "promo_discount"].iloc[0]) == 1.0


def test_format_milp_cost_label_and_low_fill_rate_warning() -> None:
    from src.reporting import format_milp_cost_label, get_low_fill_rate_warning

    assert format_milp_cost_label({"optimal": True, "achieved_gap": 0.0}) == "Optimal MILP Total Cost"
    assert format_milp_cost_label({"optimal": False, "achieved_gap": 0.0007}) == "Feasible MILP Cost (Time Limit, gap 0.07%)"
    assert format_milp_cost_label({"optimal": False, "achieved_gap": None}) == "Feasible MILP Cost (Time Limit)"

    w_no_safety = get_low_fill_rate_warning(0.637, end_of_horizon_safety=False)
    assert w_no_safety is not None
    assert "63.7%" in w_no_safety
    assert "Enforce Ending Inventory >= Safety Stock" in w_no_safety

    w_with_safety = get_low_fill_rate_warning(0.637, end_of_horizon_safety=True)
    assert w_with_safety is not None
    assert "63.7%" in w_with_safety
    assert "supplier capacity" in w_with_safety

    assert get_low_fill_rate_warning(0.945, end_of_horizon_safety=False) is None


def test_disaggregation_margin_warning_flags_negative_margin() -> None:
    from src.predict_optimize import disaggregate_cluster_orders

    sc = load_sc_data()
    c0 = sc["skus"][0]["id"]
    sup0 = sc["suppliers"][0]
    pm = float(sup0["price_multiplier"])
    history_df = pd.DataFrame({
        "week": [1, 1, 2, 2],
        "sku_id": ["SKU-NEG", "SKU-POS", "SKU-NEG", "SKU-POS"],
        "category": ["Office", "Office", "Office", "Office"],
        "demand": [10.0, 10.0, 10.0, 10.0],
        "unit_price": [4.0, 20.0, 4.0, 20.0],
        "unit_cost": [5.0 / pm, 5.0 / pm, 5.0 / pm, 5.0 / pm],
    })
    feat_df = pd.DataFrame({
        "sku_id": ["SKU-NEG", "SKU-POS"],
        "category": ["Office", "Office"],
        "cluster_sku": [c0, c0],
        "mean_demand": [10.0, 10.0],
        "unit_price": [4.0, 20.0],
    })
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = 20.0
    dis_df = disaggregate_cluster_orders(q, sc, history_df, {"sku_features_df": feat_df}, train_weeks=2, start_week=3)
    assert "Margin Warning" in dis_df.columns
    neg_row = dis_df[dis_df["SKU ID"] == "SKU-NEG"].iloc[0]
    pos_row = dis_df[dis_df["SKU ID"] == "SKU-POS"].iloc[0]
    assert neg_row["Margin Warning"] == "Negative Margin (Cost > Price)"
    assert pos_row["Margin Warning"] == "OK"


def test_custom_csv_scale_warning_behavior() -> None:
    from src.predict_optimize import get_custom_csv_scale_warning

    warn = get_custom_csv_scale_warning(has_custom_csv=True, has_custom_json=False, scale_to_base=True, warehouse_buffer_pct=0.0)
    assert warn is not None
    assert "Supply Chain JSON" in warn
    assert "10%" in warn

    assert get_custom_csv_scale_warning(has_custom_csv=True, has_custom_json=True, scale_to_base=True) is None
    assert get_custom_csv_scale_warning(has_custom_csv=True, has_custom_json=False, scale_to_base=False) is None
    assert get_custom_csv_scale_warning(has_custom_csv=False, has_custom_json=False, scale_to_base=True) is None


def test_calendar_gap_no_holdout_leakage_in_clean_audit_and_disaggregate() -> None:
    from src.predict_optimize import audit_retail_history, clean_retail_history_df, disaggregate_cluster_orders

    sc = load_sc_data()
    c0 = sc["skus"][0]["id"]
    weeks = [1, 2, 6, 7, 13, 14, 15, 16, 17, 18, 19, 20]
    df = pd.DataFrame({
        "week": weeks,
        "sku_id": ["S1"] * len(weeks),
        "category": ["Office"] * len(weeks),
        "demand": [10.0] * len(weeks),
        "unit_price": [10.0, np.nan, np.nan, 10.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0],
    })
    cleaned, _ = clean_retail_history_df(df, train_weeks=12)
    assert float(cleaned.loc[cleaned["week"] == 2, "unit_price"].iloc[0]) == 10.0
    assert float(cleaned.loc[cleaned["week"] == 6, "unit_price"].iloc[0]) == 10.0

    df_cold = pd.concat([
        cleaned,
        pd.DataFrame({
            "week": [13, 14],
            "sku_id": ["COLD-SKU", "COLD-SKU"],
            "category": ["Office", "Office"],
            "demand": [5.0, 5.0],
            "unit_price": [20.0, 20.0],
        }),
    ], ignore_index=True)
    warns = audit_retail_history(df_cold, train_weeks=12)
    assert any("COLD-SKU" in w for w in warns)

    feat_df = pd.DataFrame({
        "sku_id": ["S1"],
        "category": ["Office"],
        "cluster_sku": [c0],
        "mean_demand": [10.0],
        "unit_price": [10.0],
    })
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = 10.0
    dis_df = disaggregate_cluster_orders(q, sc, cleaned, {"sku_features_df": feat_df}, train_weeks=12, start_week=13)
    assert float(dis_df.iloc[0]["Median Retail Price"]) == 10.0


def test_infer_clean_train_weeks_supports_week_start_date_and_gaps() -> None:
    from app import _infer_clean_train_weeks

    dates_full = pd.date_range("2024-01-01", periods=20, freq="7D").strftime("%Y-%m-%d").tolist()
    df_full = pd.DataFrame({
        "week_start_date": dates_full,
        "sku_id": ["S1"] * 20,
        "category": ["C"] * 20,
        "demand": [10.0] * 20,
        "unit_price": [10.0] * 20,
    })
    assert _infer_clean_train_weeks(df_full, horizon=8) == 12

    dates_gapped = [dates_full[0], dates_full[1], dates_full[5], dates_full[19]]
    df_gapped = pd.DataFrame({
        "week_start_date": dates_gapped,
        "sku_id": ["S1"] * 4,
        "category": ["C"] * 4,
        "demand": [10.0] * 4,
        "unit_price": [10.0] * 4,
    })
    assert _infer_clean_train_weeks(df_gapped, horizon=8) == 12


def test_disaggregate_scaled_demo_vs_production_po_mode() -> None:
    from src.predict_optimize import disaggregate_cluster_orders

    sc = load_sc_data()
    hist = load_retail_history()
    seg_scaled = segment_skus(hist, train_weeks=92, base_data=sc, scale_to_base=True)
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = 100.0
    df_scaled = disaggregate_cluster_orders(q, sc, hist, seg_scaled, train_weeks=92, start_week=93, scale_to_base=True)
    assert not df_scaled.empty
    assert set(df_scaled["Order Mode"]) == {"Scaled Demo"}
    assert (df_scaled["Scale Factor"] != 1.0).all()
    assert (df_scaled["Unscaled Est Qty"] > df_scaled["Allocated Qty"]).all()
    assert (df_scaled["Margin Warning"] == "N/A (Scaled Demo Mode)").all()

    seg_unscaled = segment_skus(hist, train_weeks=92, base_data=sc, scale_to_base=False)
    df_prod = disaggregate_cluster_orders(q, sc, hist, seg_unscaled, train_weeks=92, start_week=93, scale_to_base=False)
    assert not df_prod.empty
    assert set(df_prod["Order Mode"]) == {"Production PO"}
    assert (df_prod["Scale Factor"] == 1.0).all()
    assert (df_prod["Unscaled Est Qty"] == df_prod["Allocated Qty"]).all()


def test_rolling_horizon_baselines_and_cv_price_masking(pto_synthetic) -> None:
    from src.predict_optimize import _fit_forecast_candidate

    res = pto_synthetic
    assert "rolling_baseline_on_actual" in res
    assert "rolling_silver_meal_on_actual" in res
    assert isinstance(res["rolling_baseline_feasible"], bool)
    assert isinstance(res["rolling_silver_meal_feasible"], bool)
    assert "rh_fallback_weeks" in res
    assert res["rolling_pto_on_actual"]["total_cost"] <= res["rolling_baseline_on_actual"]["total_cost"] + 1e-6

    s = np.linspace(10.0, 20.0, 60)
    exog = np.zeros((60, 2), dtype=float)
    exog[:, 0] = np.sin(np.arange(60) * 0.2)
    exog[:40, 1] = np.linspace(-0.2, 0.2, 40)
    exog_mut = exog.copy()
    exog_mut[40:48, 1] = 1.9
    spec = {"kind": "trend_fourier", "alpha": 1.0, "decay": 1.0, "use_exog": True, "huber": True, "winz": False, "downweight_zero": False}
    p_masked_1 = _fit_forecast_candidate(s, 40, 8, spec, exog=exog, mask_future_exog_cols=(1,))
    p_masked_2 = _fit_forecast_candidate(s, 40, 8, spec, exog=exog_mut, mask_future_exog_cols=(1,))
    p_unmasked_1 = _fit_forecast_candidate(s, 40, 8, spec, exog=exog)
    p_unmasked_2 = _fit_forecast_candidate(s, 40, 8, spec, exog=exog_mut)
    assert np.allclose(p_masked_1, p_masked_2)
    assert not np.allclose(p_unmasked_1, p_unmasked_2)


def test_rolling_horizon_fallback_on_milp_failure(monkeypatch) -> None:
    import src.predict_optimize as po

    sc = load_sc_data()
    hist = load_retail_history(SYNTHETIC_HISTORY_PATH)
    seg = segment_skus(hist, train_weeks=92, base_data=sc, scale_to_base=True)
    fc = forecast_cluster_demands(seg["cluster_series"], train_weeks=92, horizon=12, strict_future_exog=True, price_col_idx=seg.get("exog_price_col_idx"))
    act_data = copy.deepcopy(sc)
    for sku in act_data["skus"]:
        cid = sku["id"]
        sku["demand"] = fc["actuals"][cid].tolist()
        sku["safety_stock"] = float(fc["safety_stocks"][cid])

    orig_solve = po.solve_milp
    call_count = {"n": 0}

    def flaky_solve(data, *args, **kwargs):
        call_count["n"] += 1
        if int(data["horizon"]) == 12:
            return {"success": False, "message": "Simulated solver failure"}
        return orig_solve(data, *args, **kwargs)

    monkeypatch.setattr(po, "solve_milp", flaky_solve)
    rh = po.solve_rolling_horizon_pto(act_data, seg["cluster_series"], seg.get("cluster_exog", {}), fc, train_weeks=92, strict_future_exog=True, price_col_idx=seg.get("exog_price_col_idx"))
    assert 1 in rh["failed_weeks"]
    assert 1 in rh["fallback_weeks"]
    assert float(np.sum(rh["q"][:, :, 0])) > 0.0
    assert len(rh["weekly_solve_times"]) == 12
    assert len(rh["weekly_achieved_gaps"]) == 12
    assert all(float(t) >= 0.0 for t in rh["weekly_solve_times"])


def test_scale_mismatch_blocks_unscaled_production_po_by_default() -> None:
    from src.predict_optimize import run_live_plan

    sc = load_sc_data()
    uci_df = load_retail_history()
    pto_blocked = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=uci_df, base_data=sc, scale_to_base=False)
    live_blocked = run_live_plan(service_level=0.95, mip_rel_gap=5e-3, history_df=uci_df, base_data=sc, scale_to_base=False)
    assert pto_blocked["success"] is False and pto_blocked.get("blocked_reason") == "scale_mismatch"
    assert live_blocked["success"] is False and live_blocked.get("blocked_reason") == "scale_mismatch"
    assert pto_blocked["scale_warnings"] and live_blocked["scale_warnings"]
    live_override = run_live_plan(service_level=0.95, mip_rel_gap=5e-3, history_df=uci_df, base_data=sc, scale_to_base=False, block_on_scale_mismatch=False)
    assert live_override["success"] is True


def test_disaggregate_enforce_sku_lot_rules_consolidates_moq_and_pack() -> None:
    from src.predict_optimize import disaggregate_cluster_orders

    sc = load_sc_data()
    sc["horizon"] = 2
    sc["suppliers"] = [sc["suppliers"][2]]
    sc["skus"] = [sc["skus"][0]]
    sc["skus"][0]["base_moq"] = 20.0
    rows = []
    for w in range(1, 5):
        rows.append({"week": w, "sku_id": "S-BIG", "category": "Cat", "demand": 90.0, "unit_price": 80.0, "moq": 20.0, "pack_size": 10.0})
        rows.append({"week": w, "sku_id": "S-SMALL", "category": "Cat", "demand": 10.0, "unit_price": 80.0, "moq": 20.0, "pack_size": 10.0})
    hist_df = pd.DataFrame(rows)
    seg = {
        "sku_features_df": pd.DataFrame([
            {"sku_id": "S-BIG", "category": "Cat", "cluster_sku": "SKU-01", "mean_demand": 90.0, "unit_price": 80.0},
            {"sku_id": "S-SMALL", "category": "Cat", "cluster_sku": "SKU-01", "mean_demand": 10.0, "unit_price": 80.0},
        ]),
        "cluster_scale_factors": {"SKU-01": 1.0},
    }
    q = np.zeros((1, 1, 2), dtype=float)
    q[0, 0, 0] = 50.0
    unconstrained = disaggregate_cluster_orders(q, sc, hist_df, seg, train_weeks=4, scale_to_base=False, enforce_sku_lot_rules=False)
    assert (unconstrained["MOQ / Pack Advisory"] != "OK").any()
    constrained = disaggregate_cluster_orders(q, sc, hist_df, seg, train_weeks=4, scale_to_base=False, enforce_sku_lot_rules=True)
    assert (constrained["MOQ / Pack Advisory"] == "OK").all()
    assert int(constrained["Allocated Qty"].sum()) <= 50
    assert (constrained["Allocated Qty"] >= 20).all()
    assert (constrained["Allocated Qty"] % 10 == 0).all()


def test_disaggregate_cost_to_price_ratio_when_no_csv_unit_cost() -> None:
    from src.predict_optimize import disaggregate_cluster_orders

    sc = load_sc_data()
    sc["horizon"] = 2
    sc["suppliers"] = [sc["suppliers"][0]]
    sc["suppliers"][0]["price_multiplier"] = 1.0
    sc["skus"] = [sc["skus"][0]]
    sc["skus"][0]["base_unit_cost"] = 10.0
    rows = []
    for w in range(1, 5):
        rows.append({"week": w, "sku_id": "S-LOW", "category": "Cat", "demand": 50.0, "unit_price": 2.0})
        rows.append({"week": w, "sku_id": "S-HIGH", "category": "Cat", "demand": 50.0, "unit_price": 38.0})
    hist_df = pd.DataFrame(rows)
    seg = {
        "sku_features_df": pd.DataFrame([
            {"sku_id": "S-LOW", "category": "Cat", "cluster_sku": sc["skus"][0]["id"], "mean_demand": 50.0, "unit_price": 2.0},
            {"sku_id": "S-HIGH", "category": "Cat", "cluster_sku": sc["skus"][0]["id"], "mean_demand": 50.0, "unit_price": 38.0},
        ]),
        "cluster_scale_factors": {sc["skus"][0]["id"]: 1.0},
    }
    q = np.zeros((1, 1, 2), dtype=float)
    q[0, 0, 0] = 20.0
    dis_df = disaggregate_cluster_orders(q, sc, hist_df, seg, train_weeks=4, scale_to_base=False)
    assert len(dis_df) == 2
    assert (dis_df["Cost Basis"] == "Estimated (Cluster Cost-to-Price Ratio)").all()
    assert not dis_df["Margin Warning"].astype(str).str.startswith("Negative Margin").any()
    assert (dis_df["Margin Warning"] == "Estimated (No CSV unit_cost)").all()
    low_row = dis_df[dis_df["SKU ID"] == "S-LOW"].iloc[0]
    high_row = dis_df[dis_df["SKU ID"] == "S-HIGH"].iloc[0]
    assert float(low_row["Est Unit Cost"]) == pytest.approx(1.0, abs=0.02)
    assert float(high_row["Est Unit Cost"]) == pytest.approx(19.0, abs=0.02)


def test_solve_milp_allow_warehouse_slack_recovers_over_capacity_init() -> None:
    from src.model import solve_milp

    sc = load_sc_data()
    sc["horizon"] = 3
    sc["warehouse_capacity"] = 50.0
    sc["enforce_peak_receipt_cap"] = True
    sc["skus"] = [sc["skus"][0]]
    sc["skus"][0]["volume"] = 1.0
    sc["skus"][0]["initial_inventory"] = 45.0
    sc["skus"][0]["in_transit"] = [20.0, 0.0, 0.0]
    sc["skus"][0]["demand"] = [10.0, 10.0, 10.0]
    sc["skus"][0]["safety_stock"] = 0.0
    strict_res = solve_milp(sc, mip_rel_gap=1e-3, use_cache=False, allow_warehouse_slack=False)
    assert strict_res["success"] is False
    slack_res = solve_milp(sc, mip_rel_gap=1e-3, use_cache=False, allow_warehouse_slack=True)
    assert slack_res["success"] is True
    assert slack_res["warehouse_slack_used"] is True
    assert slack_res["max_warehouse_slack"] >= 15.0 - 1e-5


def test_solve_milp_pack_size_6_tight_reformulation_feasible() -> None:
    from src.model import solve_milp

    sc = load_sc_data()
    for sku in sc["skus"]:
        sku["pack_size"] = 6.0
    res = solve_milp(sc, mip_rel_gap=0.015, time_limit=10.0, use_cache=False)
    assert res["success"] is True
    assert res["pack_ok"] is True


def test_strict_future_exog_masks_holdout_promo_and_cv_selection() -> None:
    history = load_retail_history()
    perturbed = history.copy()
    mask_ho = perturbed["week"] > 92
    perturbed.loc[mask_ho, "is_promo"] = 1 - perturbed.loc[mask_ho, "is_promo"]
    perturbed.loc[mask_ho, "unit_price"] *= 1.5

    seg_a = segment_skus(history, train_weeks=92, scale_to_base=True, strict_future_exog=True)
    seg_b = segment_skus(perturbed, train_weeks=92, scale_to_base=True, strict_future_exog=True)
    for cid in seg_a["exog_mask_col_idx"]:
        assert 0 in seg_a["exog_mask_col_idx"][cid]
        assert 1 not in seg_a["exog_mask_col_idx"][cid]

    fc_a = forecast_cluster_demands(
        seg_a["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg_a["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg_a["exog_price_col_idx"],
        exog_mask_col_idx=seg_a["exog_mask_col_idx"],
    )
    fc_b = forecast_cluster_demands(
        seg_b["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg_b["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg_b["exog_price_col_idx"],
        exog_mask_col_idx=seg_b["exog_mask_col_idx"],
    )

    for cid in fc_a["forecasts"]:
        assert np.allclose(fc_a["forecasts"][cid], fc_b["forecasts"][cid], atol=1e-9)
    assert fc_a["selected_models"] == fc_b["selected_models"]
    assert np.allclose(
        fc_a["metrics_df"]["CV WAPE (%)"].to_numpy(),
        fc_b["metrics_df"]["CV WAPE (%)"].to_numpy(),
        atol=1e-9,
    )


def test_rolling_horizon_masks_future_promo_but_uses_past_holdout_promo() -> None:
    from src.predict_optimize import _prepare_rh_subproblem

    sc = load_sc_data()
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )

    fc_ex = copy.deepcopy(fc)
    target_cid = next((cid for cid, sp in fc_ex["model_specs"].items() if sp.get("use_exog")), "SKU-02")
    fc_ex["model_specs"][target_cid]["use_exog"] = True

    t_step = 4
    act_data = copy.deepcopy(sc)
    net_inv = np.zeros(len(act_data["skus"]), dtype=float)
    arrivals = np.zeros((len(act_data["skus"]), int(act_data["horizon"])), dtype=float)

    _, raw_base = _prepare_rh_subproblem(
        act_data,
        t_step,
        net_inv,
        arrivals,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc_ex,
        train_weeks=92,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )

    exog_fut = copy.deepcopy(seg["cluster_exog"])
    for cid in exog_fut:
        exog_fut[cid][92 + t_step :, 0] = 1.0 - exog_fut[cid][92 + t_step :, 0]
    _, raw_fut = _prepare_rh_subproblem(
        act_data,
        t_step,
        net_inv,
        arrivals,
        seg["cluster_series"],
        exog_fut,
        fc_ex,
        train_weeks=92,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    for idx in range(len(act_data["skus"])):
        assert np.allclose(raw_base[idx], raw_fut[idx], atol=1e-9)

    exog_past = copy.deepcopy(seg["cluster_exog"])
    exog_past[target_cid][92 : 92 + t_step, 0] = 1.0 - exog_past[target_cid][92 : 92 + t_step, 0]
    _, raw_past = _prepare_rh_subproblem(
        act_data,
        t_step,
        net_inv,
        arrivals,
        seg["cluster_series"],
        exog_past,
        fc_ex,
        train_weeks=92,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    target_idx = next(i for i, sku in enumerate(act_data["skus"]) if sku["id"] == target_cid)
    assert not np.allclose(raw_base[target_idx], raw_past[target_idx], atol=1e-6)


def test_unmasked_future_promo_negative_control_and_holiday_not_masked() -> None:
    from src.predict_optimize import _fit_forecast_candidate

    history = load_retail_history()
    flipped_promo = history.copy()
    mask_ho = flipped_promo["week"] > 92
    flipped_promo.loc[mask_ho, "is_promo"] = 1 - flipped_promo.loc[mask_ho, "is_promo"]

    seg_a = segment_skus(history, train_weeks=92, scale_to_base=True, strict_future_exog=False)
    seg_b = segment_skus(flipped_promo, train_weeks=92, scale_to_base=True, strict_future_exog=False)
    fc_a = forecast_cluster_demands(
        seg_a["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg_a["cluster_exog"],
        strict_future_exog=False,
        price_col_idx=seg_a["exog_price_col_idx"],
        exog_mask_col_idx=seg_a["exog_mask_col_idx"],
    )
    fc_b = forecast_cluster_demands(
        seg_b["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg_b["cluster_exog"],
        strict_future_exog=False,
        price_col_idx=seg_b["exog_price_col_idx"],
        exog_mask_col_idx=seg_b["exog_mask_col_idx"],
    )
    assert any(not np.allclose(fc_a["forecasts"][cid], fc_b["forecasts"][cid], atol=1e-6) for cid in fc_a["forecasts"])

    flipped_hol = history.copy()
    flipped_hol.loc[flipped_hol["week"] > 92, "is_holiday"] = 1 - flipped_hol.loc[flipped_hol["week"] > 92, "is_holiday"]
    seg_s1 = segment_skus(history, train_weeks=92, scale_to_base=True, strict_future_exog=True)
    seg_s2 = segment_skus(flipped_hol, train_weeks=92, scale_to_base=True, strict_future_exog=True)
    cid_ex = next((cid for cid, sp in fc_a["model_specs"].items() if sp.get("use_exog")), "SKU-02")
    spec_ex = dict(fc_a["model_specs"][cid_ex])
    spec_ex["use_exog"] = True
    p1 = _fit_forecast_candidate(
        seg_s1["cluster_series"][cid_ex],
        92,
        12,
        spec_ex,
        exog=seg_s1["cluster_exog"][cid_ex],
        mask_future_exog_cols=seg_s1["exog_mask_col_idx"][cid_ex],
    )
    p2 = _fit_forecast_candidate(
        seg_s2["cluster_series"][cid_ex],
        92,
        12,
        spec_ex,
        exog=seg_s2["cluster_exog"][cid_ex],
        mask_future_exog_cols=seg_s2["exog_mask_col_idx"][cid_ex],
    )
    assert not np.allclose(p1, p2, atol=1e-6)


def test_legacy_price_col_idx_only_fallback_emits_warning() -> None:
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, scale_to_base=True, strict_future_exog=True)
    with pytest.warns(UserWarning, match="exog_mask_col_idx"):
        forecast_cluster_demands(
            {"SKU-01": seg["cluster_series"]["SKU-01"]},
            train_weeks=92,
            horizon=12,
            cluster_exog={"SKU-01": seg["cluster_exog"]["SKU-01"]},
            strict_future_exog=True,
            price_col_idx={"SKU-01": seg["exog_price_col_idx"]["SKU-01"]},
        )


def test_rolling_horizon_pto_configurable_shift_buffer_and_pack_mode() -> None:
    from src.model import is_operational_feasible, is_plan_feasible
    from src.predict_optimize import solve_rolling_horizon_pto

    sc = load_sc_data()
    for sku in sc["skus"]:
        sku["pack_size"] = 12.0
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    act_data = copy.deepcopy(sc)
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = float(fc["safety_stocks"][cid])

    res_noshift = solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=4.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.0,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=False,
        pack_mode="auto",
    )
    assert is_operational_feasible(res_noshift) is True
    assert res_noshift["warehouse_ok"] is True
    assert res_noshift["pack_ok"] is True
    assert res_noshift["supplier_cap_ok"] is True
    assert res_noshift["moq_ok"] is True
    assert res_noshift["failed_weeks"] == []
    assert res_noshift["total_orders"] > 0

    res_rel = solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=5.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.05,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=True,
        pack_mode="relaxed_round",
    )
    assert is_plan_feasible(res_rel) is True
    assert res_rel["pack_ok"] is True
    assert res_rel["failed_weeks"] == []


def test_run_predict_then_optimize_passes_pack_and_buffer_options() -> None:
    from src.predict_optimize import run_predict_then_optimize

    sc = load_sc_data()
    history = load_retail_history()
    res = run_predict_then_optimize(
        history_df=history,
        base_data=sc,
        rh_time_limit=1.5,
        warehouse_buffer_pct=0.0,
        add_cost_aware_shift=False,
        pack_mode="auto",
    )
    assert res["success"] is True
    assert res["rolling_pto_feasible"] is True
    assert res["rh_failed_weeks"] == []


def test_consolidate_sku_allocs_preserves_pack_total_and_flags_impossible_shortfall() -> None:
    from src.predict_optimize import _consolidate_sku_allocs, disaggregate_cluster_orders

    out_exact = _consolidate_sku_allocs([40, 35, 21], [0.45, 0.35, 0.20], [12.0, 12.0, 12.0], [12, 12, 12], 96)
    assert sum(out_exact) == 96
    assert all(q == 0 or q % 12 == 0 for q in out_exact)

    out_short = _consolidate_sku_allocs([40, 35, 25], [0.45, 0.35, 0.20], [12.0, 12.0, 12.0], [12, 12, 12], 100)
    assert sum(out_short) == 96
    assert all(q == 0 or q % 12 == 0 for q in out_short)

    sc = load_sc_data()
    for sku in sc["skus"]:
        sku["pack_size"] = 12.0
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    q = np.zeros((len(sc["suppliers"]), len(sc["skus"]), int(sc["horizon"])), dtype=float)
    q[0, 0, 0] = 100.0
    po_df = disaggregate_cluster_orders(q, sc, history, seg, train_weeks=92, start_week=93, scale_to_base=False, enforce_sku_lot_rules=True)
    assert int(po_df["Allocated Qty"].sum()) == 96
    assert (po_df["MOQ / Pack Advisory"] == "OK").all()


def test_audit_retail_history_detects_missing_week_rows() -> None:
    from src.predict_optimize import audit_retail_history

    history = load_retail_history()
    sku_0 = str(history["sku_id"].iloc[0])
    gapped = history[~((history["sku_id"] == sku_0) & (history["week"].isin([20, 21])))].copy()
    warns = audit_retail_history(gapped, train_weeks=92)
    assert any("missing week row(s)" in w for w in warns)


def test_rh_fallback_relaxes_only_end_safety_and_preserves_operational_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.predict_optimize as po

    sc = load_sc_data()
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    act_data = copy.deepcopy(sc)
    act_data["end_of_horizon_safety"] = True
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = float(fc["safety_stocks"][cid])

    orig_solve_milp = po.solve_milp
    calls = {"n": 0}

    def fake_solve_milp(data_arg: dict, *args, **kwargs) -> dict:
        calls["n"] += 1
        if len(data_arg["skus"][0]["demand"]) == 12:
            return {"success": False, "optimal": False, "solve_time_sec": 0.01}
        return orig_solve_milp(data_arg, *args, **kwargs)

    monkeypatch.setattr(po, "solve_milp", fake_solve_milp)
    res = po.solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=1.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.15,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=False,
        pack_mode="auto",
    )
    assert 1 in res["failed_weeks"]
    assert 1 in res["fallback_weeks"]
    assert float(np.sum(res["q"][:, :, 0])) > 0.0
    assert res["supplier_cap_ok"] is True
    assert res["moq_ok"] is True
    assert res["pack_ok"] is True


def test_rh_retries_without_cost_aware_shift_before_soft_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.predict_optimize as po

    sc = load_sc_data()
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    act_data = copy.deepcopy(sc)
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = float(fc["safety_stocks"][cid])
    fc["cost_aware_shifts"] = {s["id"]: 50.0 for s in act_data["skus"]}

    orig_solve_milp = po.solve_milp

    def guarded_solve_milp(data_arg: dict, *args, **kwargs) -> dict:
        if len(data_arg["skus"][0]["demand"]) == 12 and float(data_arg["skus"][0]["demand"][0]) > float(fc["forecasts"]["SKU-01"][0]) + 10.0:
            return {"success": False, "optimal": False, "solve_time_sec": 0.01}
        return orig_solve_milp(data_arg, *args, **kwargs)

    monkeypatch.setattr(po, "solve_milp", guarded_solve_milp)
    res = po.solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=1.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.0,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=True,
        pack_mode="auto",
    )
    assert 1 not in res["soft_slack_weeks"]
    assert res["failed_weeks"] == []
    assert res["supplier_cap_ok"] is True


def test_rh_soft_slack_uses_unshifted_demand(monkeypatch) -> None:
    import src.predict_optimize as po

    sc = po.load_sc_data()
    df = po.load_retail_history()
    seg = po.segment_skus(df, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = po.forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        lead_times={s["id"]: 1 for s in sc["skus"]},
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    act_data = copy.deepcopy(sc)
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = float(fc["safety_stocks"][cid])
    fc["cost_aware_shifts"] = {s["id"]: 50.0 for s in act_data["skus"]}

    orig_solve_milp = po.solve_milp
    slack_demands = []

    def spy_solve_milp(data_arg: dict, *args, **kwargs) -> dict:
        if len(data_arg["skus"][0]["demand"]) == 12:
            if kwargs.get("allow_warehouse_slack", False):
                slack_demands.append(float(data_arg["skus"][0]["demand"][0]))
                return orig_solve_milp(data_arg, *args, **kwargs)
            return {"success": False, "optimal": False, "solve_time_sec": 0.05}
        return orig_solve_milp(data_arg, *args, **kwargs)

    monkeypatch.setattr(po, "solve_milp", spy_solve_milp)
    res = po.solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=2.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.0,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=True,
        pack_mode="auto",
    )
    assert 1 in res["soft_slack_weeks"]
    assert len(slack_demands) == 1
    assert abs(slack_demands[0] - float(fc["forecasts"]["SKU-01"][0])) < 1e-4


def test_run_pto_exposes_operational_feasibility_keys() -> None:
    import src.predict_optimize as po

    res = po.run_predict_then_optimize(time_limit=5.0, rh_time_limit=1.0)
    assert res["success"] is True
    assert "rolling_pto_operational_feasible" in res
    assert "rolling_pto_end_inv_ok" in res
    assert "rolling_pto_warehouse_ok" in res
    assert isinstance(res["rolling_pto_operational_feasible"], bool)
    assert isinstance(res["rolling_pto_end_inv_ok"], bool)
    assert isinstance(res["rolling_pto_warehouse_ok"], bool)


def test_clean_retail_history_normalizes_placeholder_categories() -> None:
    import pandas as pd
    from src.predict_optimize import clean_retail_history_df

    df = pd.DataFrame(
        {
            "week": [1, 2, 3, 4, 5, 6, 7],
            "sku_id": ["S1"] * 7,
            "category": ["?", "n/a", "NA", " None ", "", None, "Electronics"],
            "unit_price": [10.0] * 7,
            "demand": [5.0] * 7,
        }
    )
    cleaned, stats = clean_retail_history_df(df)
    assert stats["normalized_category_rows"] == 6
    assert cleaned["category"].tolist() == ["Unknown"] * 6 + ["Electronics"]


def test_rh_cost_aware_shift_throttled_when_warehouse_tight() -> None:
    import src.predict_optimize as po

    sc = load_sc_data()
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    fc["cost_aware_shifts"] = {s["id"]: 50.0 for s in sc["skus"]}

    wide_sc = copy.deepcopy(sc)
    net_inv = np.array([float(s["initial_inventory"]) for s in wide_sc["skus"]], dtype=float)
    arrivals = np.zeros((len(wide_sc["skus"]), wide_sc["horizon"]), dtype=float)
    sub_wide, raw_wide = po._prepare_rh_subproblem(
        wide_sc,
        0,
        net_inv,
        arrivals,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        92,
        True,
        seg["exog_price_col_idx"],
        add_cost_aware_shift=True,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    assert sub_wide["skus"][0]["demand"][0] > raw_wide[0][0] + 40.0

    tight_sc = copy.deepcopy(sc)
    tight_sc["warehouse_capacity"] = 600.0
    sub_tight, raw_tight = po._prepare_rh_subproblem(
        tight_sc,
        0,
        net_inv,
        arrivals,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        92,
        True,
        seg["exog_price_col_idx"],
        add_cost_aware_shift=True,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    assert abs(float(sub_tight["skus"][0]["demand"][0]) - float(raw_tight[0][0])) < 1e-6


def test_rh_last_deliverable_week_relaxes_eoh_before_heuristic_fallback() -> None:
    import src.predict_optimize as po

    sc = load_sc_data()
    history = load_retail_history()
    seg = segment_skus(history, train_weeks=92, base_data=sc, scale_to_base=True, strict_future_exog=True)
    fc = forecast_cluster_demands(
        seg["cluster_series"],
        train_weeks=92,
        horizon=12,
        service_level=0.95,
        cluster_exog=seg["cluster_exog"],
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        exog_mask_col_idx=seg["exog_mask_col_idx"],
    )
    act_data = copy.deepcopy(sc)
    act_data["end_of_horizon_safety"] = True
    act_data["suppliers"][2]["lead_time"] = 0
    act_data["suppliers"][2]["weekly_capacity"][-1] = 5.0
    for sup in act_data["suppliers"][:2]:
        sup["lead_time"] = 2
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = 100.0
        sa["initial_inventory"] = 0.0
    res = po.solve_rolling_horizon_pto(
        act_data,
        seg["cluster_series"],
        seg["cluster_exog"],
        fc,
        train_weeks=92,
        mip_rel_gap=0.015,
        time_limit=2.0,
        strict_future_exog=True,
        price_col_idx=seg["exog_price_col_idx"],
        warehouse_buffer_pct=0.0,
        exog_mask_col_idx=seg["exog_mask_col_idx"],
        add_cost_aware_shift=False,
        pack_mode="auto",
    )
    assert 12 in res["relaxed_eoh_weeks"]
    assert 12 not in res["failed_weeks"]
    assert 12 not in res["fallback_weeks"]

