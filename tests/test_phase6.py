import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import evaluate_plan, load_sc_data, validate_sc_data
from src.predict_optimize import (
    SYNTHETIC_HISTORY_PATH,
    forecast_cluster_demands,
    load_retail_history,
    run_predict_then_optimize,
    segment_skus,
    validate_retail_history,
)
from src.stress_test import run_fixed_cost_monotonicity, run_service_cost_tradeoff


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
    data_dir = Path(__file__).resolve().parent.parent / "data"
    df_test = pd.read_csv(data_dir / "retail_sku_history_test.csv")
    base_test = json.loads((data_dir / "supply_chain_dataset_test.json").read_text(encoding="utf-8"))
    res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, history_df=df_test, base_data=base_test, scale_to_base=True)
    assert res["success"] is True
    assert res["pto_feasible"] is True
    assert res["pto_on_actual"]["total_cost"] < res["baseline_on_actual"]["total_cost"]
    assert res["forecasting"]["metrics_df"]["Test WAPE (%)"].mean() < 10.0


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
