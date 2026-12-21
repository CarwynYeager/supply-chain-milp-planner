import argparse
import copy
import json
import time
import warnings
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

from src.model import evaluate_plan, is_plan_feasible, solve_milp
from src.predict_optimize import (
    _build_robust_candidates,
    _fit_forecast_candidate,
    _lag_mat,
    _prepare_exog,
    _prepare_pto_inputs,
    _resolve_future_exog_mask_cols,
    segment_skus,
)

try:
    from sklearn.ensemble import (
        ExtraTreesRegressor,
        HistGradientBoostingRegressor,
        RandomForestRegressor,
    )
    from sklearn.linear_model import (
        ElasticNet,
        HuberRegressor,
        LinearRegression,
        LogisticRegression,
        Ridge,
    )
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
except ImportError as exc:
    raise ImportError(
        "scikit-learn is required for src.benchmark_forecasters. Install it with: pip install scikit-learn"
    ) from exc


ForecasterFn = Callable[[np.ndarray, int, np.ndarray | None], np.ndarray]


def _invoke_forecaster(
    fn: ForecasterFn,
    s: np.ndarray,
    train_end: int,
    step_h: int,
    exog: np.ndarray | None,
    mask_cols: tuple[int, ...],
) -> np.ndarray:
    s_train = np.asarray(s[:train_end], dtype=float).copy()
    ex_raw = None if exog is None else np.asarray(exog[: train_end + step_h], dtype=float).copy()
    ex_safe = _prepare_exog(ex_raw, train_end, step_h, mask_cols)
    pred = np.asarray(fn(s_train, step_h, ex_safe), dtype=float).reshape(-1)
    if pred.shape != (step_h,):
        raise ValueError(f"Forecaster returned shape {pred.shape}, expected ({step_h},).")
    if not np.all(np.isfinite(pred)):
        raise ValueError("Forecaster returned non-finite predictions.")
    return np.maximum(0.0, pred)


def _recursive_tabular_forecast(
    s_train: np.ndarray,
    step_h: int,
    exog_window: np.ndarray | None,
    make_estimator: Callable[[], object],
) -> np.ndarray:
    train_end = len(s_train)
    t_lag = np.arange(12, train_end)
    x_tr = _lag_mat(s_train, t_lag, exog_window)
    y_tr = s_train[12:train_end]
    est = make_estimator()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(x_tr, y_tr)
    buf = np.empty(train_end + step_h, dtype=float)
    buf[:train_end] = s_train
    for step in range(step_h):
        idx = train_end + step
        x_step = _lag_mat(buf, np.array([idx]), exog_window)
        buf[idx] = max(0.0, float(est.predict(x_step)[0]))
    return buf[train_end:]


def _tab4_robust_ridge_baseline(
    s_train: np.ndarray,
    step_h: int,
    exog_window: np.ndarray | None,
) -> np.ndarray:
    train_end = len(s_train)
    inner_h = min(step_h, max(4, (train_end - 16) // 3)) if train_end >= 20 else min(step_h, max(1, train_end - 13))
    inner_orig = max(13, train_end - inner_h)
    inner_h = max(1, min(inner_h, train_end - inner_orig))
    s_pad = np.zeros(train_end + step_h, dtype=float)
    s_pad[:train_end] = s_train
    cands = _build_robust_candidates()
    oof_t = s_train[inner_orig : inner_orig + inner_h]
    best_mae, best_spec = np.inf, cands[0]
    for spec in cands:
        pred = _fit_forecast_candidate(
            s_pad,
            inner_orig,
            inner_h,
            spec,
            exog=exog_window,
            mask_future_exog_cols=(),
        )
        mae = float(np.mean(np.abs(oof_t - pred)))
        if mae < best_mae:
            best_mae, best_spec = mae, spec
    return _fit_forecast_candidate(
        s_pad,
        train_end,
        step_h,
        best_spec,
        exog=exog_window,
        mask_future_exog_cols=(),
    )


def _seasonal_naive(
    s_train: np.ndarray,
    step_h: int,
    exog_window: np.ndarray | None,
) -> np.ndarray:
    train_end = len(s_train)
    buf = np.empty(train_end + step_h, dtype=float)
    buf[:train_end] = s_train
    for step in range(step_h):
        idx = train_end + step
        lag = 52 if idx >= 52 else 4
        buf[idx] = max(0.0, float(buf[idx - lag]))
    return buf[train_end:]


def _moving_average_4w(
    s_train: np.ndarray,
    step_h: int,
    exog_window: np.ndarray | None,
) -> np.ndarray:
    train_end = len(s_train)
    buf = np.empty(train_end + step_h, dtype=float)
    buf[:train_end] = s_train
    for step in range(step_h):
        idx = train_end + step
        buf[idx] = max(0.0, float(np.mean(buf[idx - 4 : idx])))
    return buf[train_end:]


def _hurdle_logistic_ridge(
    s_train: np.ndarray,
    step_h: int,
    exog_window: np.ndarray | None,
) -> np.ndarray:
    train_end = len(s_train)
    t_lag = np.arange(12, train_end)
    x_tr = _lag_mat(s_train, t_lag, exog_window)
    y_tr = s_train[12:train_end]
    y_bin = (y_tr > 1e-6).astype(int)
    pos_mask = y_bin == 1
    if not np.any(pos_mask):
        return np.zeros(step_h, dtype=float)
    clf = None
    if not np.all(pos_mask):
        clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(x_tr, y_bin)
    y_pos = y_tr[pos_mask]
    reg = None
    fallback_val = float(np.mean(y_pos))
    if len(y_pos) >= 2:
        reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg.fit(x_tr[pos_mask], y_pos)
    buf = np.empty(train_end + step_h, dtype=float)
    buf[:train_end] = s_train
    for step in range(step_h):
        idx = train_end + step
        x_step = _lag_mat(buf, np.array([idx]), exog_window)
        p_pos = 1.0 if clf is None else float(clf.predict_proba(x_step)[0, 1])
        y_hat = fallback_val if reg is None else max(0.0, float(reg.predict(x_step)[0]))
        buf[idx] = max(0.0, p_pos * y_hat)
    return buf[train_end:]


def _make_sklearn_forecaster(make_estimator: Callable[[], object]) -> ForecasterFn:
    def _fn(s_train: np.ndarray, step_h: int, exog_window: np.ndarray | None) -> np.ndarray:
        return _recursive_tabular_forecast(s_train, step_h, exog_window, make_estimator)

    return _fn


def get_default_forecasters() -> dict[str, ForecasterFn]:
    return {
        "tab4_robust_ridge_baseline": _tab4_robust_ridge_baseline,
        "seasonal_naive": _seasonal_naive,
        "moving_average_4w": _moving_average_4w,
        "linear_regression": _make_sklearn_forecaster(
            lambda: Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        ),
        "ridge_regression": _make_sklearn_forecaster(
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
        ),
        "huber_regressor": _make_sklearn_forecaster(
            lambda: Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(alpha=1.0, max_iter=500))])
        ),
        "elastic_net": _make_sklearn_forecaster(
            lambda: Pipeline(
                [("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=2000, random_state=42))]
            )
        ),
        "random_forest": _make_sklearn_forecaster(
            lambda: RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1)
        ),
        "extra_trees": _make_sklearn_forecaster(
            lambda: ExtraTreesRegressor(n_estimators=150, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1)
        ),
        "hist_gradient_boosting": _make_sklearn_forecaster(
            lambda: HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=5, learning_rate=0.05, random_state=42)
        ),
        "hurdle_logistic_ridge": _hurdle_logistic_ridge,
        "svr_rbf": _make_sklearn_forecaster(
            lambda: Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1))])
        ),
        "mlp_neural_net": _make_sklearn_forecaster(
            lambda: Pipeline(
                [("scaler", StandardScaler()), ("model", MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=500, random_state=42))]
            )
        ),
    }


def _compute_safety_stock(res: np.ndarray, service_level: float, z_val: float, lead_time: float) -> float:
    if len(res) == 0:
        return 0.0
    raw_std = float(np.std(res, ddof=1)) if len(res) > 1 else 0.0
    sigma_hat = max(raw_std if np.isfinite(raw_std) else 0.0, 1e-3)
    mad_r = float(np.median(np.abs(res - np.median(res))))
    sigma_rob = max(min(sigma_hat, 1.4826 * mad_r) if mad_r > 1e-9 else sigma_hat, 1e-3)
    q_emp = max(0.0, float(np.quantile(res, service_level)))
    q_norm = z_val * sigma_rob
    ss_unit = 0.50 * min(q_emp, 1.5 * q_norm) + 0.50 * q_norm
    lt_factor = float(np.sqrt(max(1.0, float(lead_time))))
    return round(ss_unit * lt_factor, 2)


def _accuracy_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - actual
    abs_err = np.abs(err)
    denom = max(float(np.sum(np.abs(actual))), 1e-6)
    return {
        "wape_pct": round(float(np.sum(abs_err) / denom) * 100.0, 2),
        "mae": round(float(np.mean(abs_err)), 2),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "bias": round(float(np.mean(err)), 2),
    }


def run_benchmark(
    forecasters: dict[str, ForecasterFn] | None = None,
    service_level: float = 0.95,
    mip_rel_gap: float = 0.015,
    time_limit: float = 6.0,
    history_df: pd.DataFrame | None = None,
    base_data: dict | None = None,
    scale_to_base: bool = True,
    strict_future_exog: bool = True,
    include_milp: bool = True,
) -> dict:
    if not (0.0 < float(service_level) < 1.0):
        raise ValueError("service_level must be strictly between 0 and 1.")
    models = get_default_forecasters() if forecasters is None else dict(forecasters)
    if not models:
        raise ValueError("At least one forecaster must be provided.")

    history_df, base_data, horizon, total_weeks, p_lead, _ = _prepare_pto_inputs(history_df, base_data)
    train_weeks = total_weeks - horizon
    if train_weeks < 24:
        raise ValueError(f"History needs at least {horizon + 24} weeks (got {total_weeks}).")

    seg = segment_skus(
        history_df,
        train_weeks=train_weeks,
        base_data=base_data,
        scale_to_base=scale_to_base,
        strict_future_exog=strict_future_exog,
    )
    cluster_series = seg["cluster_series"]
    cluster_exog = seg.get("cluster_exog") or {}
    exog_mask_col_idx = seg.get("exog_mask_col_idx")
    exog_price_col_idx = seg.get("exog_price_col_idx")
    lead_times = {s["id"]: p_lead for s in base_data["skus"]}

    z_val = float(NormalDist().inv_cdf(service_level))
    val_h = min(horizon, max(4, (train_weeks - 16) // 3)) if train_weeks >= 20 else min(horizon, max(1, train_weeks - 13))
    min_train = max(18, train_weeks - 4 * val_h) if train_weeks >= 20 else max(13, train_weeks - val_h)
    origins = list(range(min_train, train_weeks - val_h + 1, val_h)) or [max(13, train_weeks - val_h)]
    if origins[0] + val_h > train_weeks:
        val_h = max(1, train_weeks - origins[0])

    cluster_ids = sorted(cluster_series)
    mask_map = {
        c_id: _resolve_future_exog_mask_cols(
            c_id,
            strict_future_exog,
            exog_mask_col_idx=exog_mask_col_idx,
            price_col_idx=exog_price_col_idx,
        )
        for c_id in cluster_ids
    }
    series_arr = {c_id: np.asarray(cluster_series[c_id], dtype=float) for c_id in cluster_ids}
    exog_arr = {c_id: (np.asarray(cluster_exog[c_id], dtype=float) if c_id in cluster_exog else None) for c_id in cluster_ids}

    oracle_cost = None
    if include_milp:
        oracle_data = copy.deepcopy(base_data)
        for sa in oracle_data["skus"]:
            cid = sa["id"]
            sa["demand"] = np.round(series_arr[cid][train_weeks : train_weeks + horizon], 2).tolist()
            sa["safety_stock"] = 0.0
        oracle_res = solve_milp(oracle_data, mip_rel_gap, time_limit)
        if not oracle_res.get("success"):
            raise RuntimeError(f"Oracle MILP solve failed: {oracle_res.get('message')}")
        oracle_cost = float(oracle_res["total_cost"])

    leaderboard_rows = []
    per_cluster_rows = []

    for model_name, fn in models.items():
        t0 = time.perf_counter()
        cv_t_all, cv_p_all = [], []
        holdout_t_all, holdout_p_all = [], []
        fc_map, ss_map = {}, {}

        for c_id in cluster_ids:
            s = series_arr[c_id]
            ex = exog_arr[c_id]
            m_cols = mask_map[c_id]

            c_oof_t = np.concatenate([s[orig : orig + val_h] for orig in origins])
            c_oof_p = np.concatenate(
                [_invoke_forecaster(fn, s, orig, val_h, ex, m_cols) for orig in origins]
            )
            cv_t_all.append(c_oof_t)
            cv_p_all.append(c_oof_p)

            ss_val = _compute_safety_stock(c_oof_t - c_oof_p, service_level, z_val, lead_times.get(c_id, 2.0))
            ss_map[c_id] = ss_val

            fc_h = np.round(_invoke_forecaster(fn, s, train_weeks, horizon, ex, m_cols), 2)
            act_h = np.round(s[train_weeks : train_weeks + horizon], 2)
            fc_map[c_id] = fc_h
            holdout_t_all.append(act_h)
            holdout_p_all.append(fc_h)

            c_cv = _accuracy_metrics(c_oof_t, c_oof_p)
            c_ho = _accuracy_metrics(act_h, fc_h)
            per_cluster_rows.append(
                {
                    "model": model_name,
                    "cluster_id": c_id,
                    "cv_wape_pct": c_cv["wape_pct"],
                    "cv_mae": c_cv["mae"],
                    "holdout_wape_pct": c_ho["wape_pct"],
                    "holdout_mae": c_ho["mae"],
                    "safety_stock": ss_val,
                }
            )

        cv_time_sec = round(time.perf_counter() - t0, 3)
        cv_m = _accuracy_metrics(np.concatenate(cv_t_all), np.concatenate(cv_p_all))
        ho_m = _accuracy_metrics(np.concatenate(holdout_t_all), np.concatenate(holdout_p_all))

        row = {
            "model": model_name,
            "cv_wape_pct": cv_m["wape_pct"],
            "cv_mae": cv_m["mae"],
            "cv_rmse": cv_m["rmse"],
            "cv_bias": cv_m["bias"],
            "holdout_wape_pct": ho_m["wape_pct"],
            "holdout_mae": ho_m["mae"],
            "holdout_rmse": ho_m["rmse"],
            "holdout_bias": ho_m["bias"],
            "cv_time_sec": cv_time_sec,
        }

        if include_milp:
            fc_data = copy.deepcopy(base_data)
            act_data = copy.deepcopy(base_data)
            for sf, sa in zip(fc_data["skus"], act_data["skus"]):
                cid = sf["id"]
                sf["demand"] = fc_map[cid].tolist()
                sa["demand"] = np.round(series_arr[cid][train_weeks : train_weeks + horizon], 2).tolist()
                sf["safety_stock"] = float(ss_map[cid])
                sa["safety_stock"] = float(ss_map[cid])

            plan = solve_milp(fc_data, mip_rel_gap, time_limit)
            if plan.get("success"):
                eval_res = evaluate_plan(act_data, plan["q"])
                actual_cost = round(float(eval_res["total_cost"]), 2)
                row.update(
                    {
                        "milp_actual_cost": actual_cost,
                        "milp_fill_rate_pct": round(float(eval_res["fill_rate"]) * 100.0, 2),
                        "milp_stockout_units": round(float(np.sum(eval_res["backorder"])), 2),
                        "milp_feasible": bool(is_plan_feasible(eval_res)),
                        "vpi_regret_pct": round((actual_cost - oracle_cost) / max(oracle_cost, 1e-6) * 100.0, 2),
                    }
                )
            else:
                row.update(
                    {
                        "milp_actual_cost": np.inf,
                        "milp_fill_rate_pct": 0.0,
                        "milp_stockout_units": np.inf,
                        "milp_feasible": False,
                        "vpi_regret_pct": np.inf,
                    }
                )

        leaderboard_rows.append(row)

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(["cv_wape_pct", "cv_mae"], ascending=True).reset_index(drop=True)
    leaderboard_df.insert(0, "cv_rank", np.arange(1, len(leaderboard_df) + 1))
    if include_milp:
        cost_ranks = leaderboard_df["milp_actual_cost"].rank(method="min", ascending=True).astype(int)
        leaderboard_df.insert(1, "milp_cost_rank", cost_ranks)

    per_cluster_df = pd.DataFrame(per_cluster_rows)
    return {
        "leaderboard_df": leaderboard_df,
        "per_cluster_df": per_cluster_df,
        "oracle_cost": oracle_cost,
        "train_weeks": train_weeks,
        "horizon": horizon,
        "origins": origins,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark forecasting models for Tab 4 Predict-Then-Optimize.")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names to run.")
    parser.add_argument("--no-milp", action="store_true", help="Skip Tier 2 MILP evaluation.")
    parser.add_argument("--mip-rel-gap", type=float, default=0.015, help="Relative MIP optimality gap.")
    parser.add_argument("--time-limit", type=float, default=6.0, help="MILP time limit per solve in seconds.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write CSV/JSON outputs.")
    args = parser.parse_args()

    registry = get_default_forecasters()
    if args.models:
        unknown = [m for m in args.models if m not in registry]
        if unknown:
            raise SystemExit(f"Unknown model(s): {unknown}. Available: {list(registry)}")
        selected = {m: registry[m] for m in args.models}
    else:
        selected = registry

    res = run_benchmark(
        forecasters=selected,
        mip_rel_gap=args.mip_rel_gap,
        time_limit=args.time_limit,
        include_milp=not args.no_milp,
    )
    print(f"Train weeks: {res['train_weeks']} | Holdout horizon: {res['horizon']} | CV origins: {res['origins']}")
    if res["oracle_cost"] is not None:
        print(f"Oracle MILP Cost: {res['oracle_cost']:,.2f}")
    print(res["leaderboard_df"].to_string(index=False))

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        res["leaderboard_df"].to_csv(args.out_dir / "benchmark_leaderboard.csv", index=False)
        res["per_cluster_df"].to_csv(args.out_dir / "benchmark_per_cluster.csv", index=False)
        summary = {
            "train_weeks": res["train_weeks"],
            "horizon": res["horizon"],
            "origins": res["origins"],
            "oracle_cost": res["oracle_cost"],
            "leaderboard": res["leaderboard_df"].to_dict(orient="records"),
        }
        (args.out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
