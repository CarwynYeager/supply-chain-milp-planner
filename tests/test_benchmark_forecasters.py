from statistics import NormalDist

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.benchmark_forecasters import (
    _accuracy_metrics,
    _compute_safety_stock,
    _hurdle_logistic_ridge,
    _invoke_forecaster,
    get_default_forecasters,
    run_benchmark,
)
from src.predict_optimize import _elastic_net_fit, _ridge_predict
from tests._hyp import ex


def _make_synthetic_series_and_exog(n_total: int = 104) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    t = np.arange(n_total, dtype=float)
    s = np.maximum(0.0, 120.0 + 18.0 * np.sin(2.0 * np.pi * t / 52.0) + rng.normal(0.0, 8.0, size=n_total))
    s[20:24] = 0.0
    exog = np.column_stack(
        [
            (rng.random(n_total) > 0.85).astype(float),
            (t % 13 == 0).astype(float),
            rng.uniform(0.0, 0.2, size=n_total),
        ]
    )
    return s, exog


def test_all_forecasters_anti_leakage_target_and_exog():
    s, exog = _make_synthetic_series_and_exog(104)
    train_end, step_h = 92, 12
    mask_cols = (0, 2)
    s_perturbed = s.copy()
    s_perturbed[train_end:] += 1e6
    exog_perturbed = exog.copy()
    exog_perturbed[train_end:, list(mask_cols)] += 999.0

    for name, fn in get_default_forecasters().items():
        base_pred = _invoke_forecaster(fn, s, train_end, step_h, exog, mask_cols)
        pert_pred = _invoke_forecaster(fn, s_perturbed, train_end, step_h, exog_perturbed, mask_cols)
        assert np.allclose(base_pred, pert_pred, atol=1e-9), f"Leakage detected in {name}"


def test_all_forecasters_shape_finite_nonnegative():
    s, exog = _make_synthetic_series_and_exog(104)
    train_end, step_h = 92, 12
    mask_cols = (0, 2)
    for name, fn in get_default_forecasters().items():
        p1 = _invoke_forecaster(fn, s, train_end, step_h, exog, mask_cols)
        p2 = _invoke_forecaster(fn, s, train_end, step_h, exog, mask_cols)
        assert p1.shape == (step_h,), f"Bad shape for {name}"
        assert np.all(np.isfinite(p1)), f"Non-finite output for {name}"
        assert np.all(p1 >= 0.0), f"Negative forecast for {name}"
        assert np.allclose(p1, p2, atol=1e-9), f"Non-deterministic output for {name}"


def test_hurdle_edge_cases_all_zero_and_all_positive():
    fn = get_default_forecasters()["hurdle_logistic_ridge"]
    train_end, step_h = 60, 12
    s_zero = np.zeros(train_end + step_h, dtype=float)
    p_zero = _invoke_forecaster(fn, s_zero, train_end, step_h, None, ())
    assert np.allclose(p_zero, 0.0)

    s_pos = np.full(train_end + step_h, 50.0, dtype=float)
    p_pos = _invoke_forecaster(fn, s_pos, train_end, step_h, None, ())
    assert p_pos.shape == (step_h,)
    assert np.all(np.isfinite(p_pos))
    assert np.all(p_pos >= 0.0)


def test_run_benchmark_end_to_end_subset():
    registry = get_default_forecasters()
    subset = {k: registry[k] for k in ("seasonal_naive", "ridge_regression", "random_forest")}
    res = run_benchmark(forecasters=subset, include_milp=True, mip_rel_gap=0.02, time_limit=5.0)
    lb = res["leaderboard_df"]
    assert len(lb) == 3
    assert res["oracle_cost"] > 0.0
    assert list(lb["cv_wape_pct"]) == sorted(lb["cv_wape_pct"])
    required_cols = {
        "cv_rank",
        "milp_cost_rank",
        "model",
        "cv_wape_pct",
        "holdout_wape_pct",
        "milp_actual_cost",
        "milp_fill_rate_pct",
        "milp_stockout_units",
        "milp_feasible",
        "vpi_regret_pct",
    }
    assert required_cols.issubset(set(lb.columns))
    assert lb["milp_feasible"].dtype == bool
    assert np.all(np.isfinite(lb["milp_actual_cost"]))
    assert (lb["milp_actual_cost"] > 0.0).all()
    assert ((lb["milp_fill_rate_pct"] >= 0.0) & (lb["milp_fill_rate_pct"] <= 100.0)).all()


def test_numpy_elastic_net_matches_sklearn():
    rng = np.random.default_rng(123)
    x_tr = rng.normal(0.0, 2.0, size=(80, 10))
    x_te = rng.normal(0.0, 2.0, size=(15, 10))
    y_tr = 5.0 + 1.8 * x_tr[:, 0] - 0.9 * x_tr[:, 3] + rng.normal(0.0, 0.5, size=80)

    np_model = _elastic_net_fit(x_tr, y_tr, alpha=0.5, l1_ratio=0.5, max_iter=2000, tol=1e-7)
    np_pred = _ridge_predict(np_model, x_te)

    sk_model = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=2000, tol=1e-7))])
    sk_model.fit(x_tr, y_tr)
    sk_pred = sk_model.predict(x_te)

    assert np.allclose(np_pred, sk_pred, atol=1e-3)


@settings(max_examples=ex(25), deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10000),
    n=st.integers(min_value=15, max_value=60),
    p=st.integers(min_value=1, max_value=10),
    alpha=st.sampled_from([0.05, 0.25, 0.5, 2.0, 10.0]),
    l1_ratio=st.sampled_from([0.1, 0.5, 0.9, 1.0]),
    const_col=st.booleans(),
)
def test_prop_numpy_elastic_net_parity_with_sklearn(
    seed: int,
    n: int,
    p: int,
    alpha: float,
    l1_ratio: float,
    const_col: bool,
) -> None:
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(0.0, 2.0, size=(n, p))
    x_te = rng.normal(0.0, 2.0, size=(10, p))
    if const_col:
        x_tr[:, 0] = 2.5
        x_te[:, 0] = 2.5
    true_w = rng.normal(0.0, 1.5, size=p)
    y_tr = 3.0 + x_tr @ true_w + rng.normal(0.0, 0.5, size=n)

    np_model = _elastic_net_fit(x_tr, y_tr, alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, tol=1e-8)
    np_pred = _ridge_predict(np_model, x_te)

    sk_model = Pipeline(
        [("scaler", StandardScaler()), ("model", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, tol=1e-8))]
    )
    sk_model.fit(x_tr, y_tr)
    sk_pred = sk_model.predict(x_te)

    assert np.allclose(np_pred, sk_pred, atol=1e-2, rtol=1e-2)


@settings(max_examples=ex(15), deadline=None)
@given(
    model_name=st.sampled_from(
        [
            "tab4_robust_ridge_baseline",
            "seasonal_naive",
            "moving_average_4w",
            "linear_regression",
            "ridge_regression",
            "huber_regressor",
            "elastic_net",
            "hurdle_logistic_ridge",
            "svr_rbf",
        ]
    ),
    seed=st.integers(min_value=0, max_value=10000),
    train_end=st.integers(min_value=24, max_value=65),
    step_h=st.integers(min_value=1, max_value=12),
    use_exog=st.booleans(),
    spike_mag=st.sampled_from([1e3, 1e6]),
)
def test_prop_invoke_forecaster_anti_leakage_and_contract(
    model_name: str,
    seed: int,
    train_end: int,
    step_h: int,
    use_exog: bool,
    spike_mag: float,
) -> None:
    rng = np.random.default_rng(seed)
    n_tot = train_end + step_h
    t = np.arange(n_tot, dtype=float)
    s = np.maximum(0.0, 60.0 + 12.0 * np.sin(2.0 * np.pi * t / 52.0) + rng.normal(0.0, 5.0, size=n_tot))
    s[max(0, train_end // 2) : max(1, train_end // 2 + 2)] = 0.0
    exog = (
        np.column_stack(
            [
                (rng.random(n_tot) > 0.85).astype(float),
                (t % 13 == 0).astype(float),
                rng.uniform(0.0, 0.25, size=n_tot),
            ]
        )
        if use_exog
        else None
    )
    mask_cols = (0, 2) if use_exog else ()
    fn = get_default_forecasters()[model_name]

    p1 = _invoke_forecaster(fn, s, train_end, step_h, exog, mask_cols)
    p2 = _invoke_forecaster(fn, s, train_end, step_h, exog, mask_cols)
    assert p1.shape == (step_h,)
    assert np.all(np.isfinite(p1))
    assert np.all(p1 >= 0.0)
    assert np.allclose(p1, p2, atol=1e-9)

    s_pert = s.copy()
    s_pert[train_end:] += spike_mag
    ex_pert = None if exog is None else exog.copy()
    if ex_pert is not None:
        ex_pert[train_end:, list(mask_cols)] += spike_mag
    p_pert = _invoke_forecaster(fn, s_pert, train_end, step_h, ex_pert, mask_cols)
    assert np.allclose(p1, p_pert, atol=1e-8)


@settings(max_examples=ex(20), deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10000),
    train_end=st.integers(min_value=20, max_value=50),
    step_h=st.integers(min_value=1, max_value=10),
    pos_count=st.sampled_from([0, 1, 2, 5, -1]),
)
def test_prop_hurdle_sparsity_edge_cases(
    seed: int,
    train_end: int,
    step_h: int,
    pos_count: int,
) -> None:
    rng = np.random.default_rng(seed)
    n_tot = train_end + step_h
    if pos_count == -1:
        s = rng.uniform(5.0, 50.0, size=n_tot)
    else:
        s = np.zeros(n_tot, dtype=float)
        if pos_count > 0:
            avail = np.arange(12, train_end)
            chosen = rng.choice(avail, size=min(pos_count, len(avail)), replace=False)
            s[chosen] = rng.uniform(5.0, 50.0, size=len(chosen))

    pred = _invoke_forecaster(_hurdle_logistic_ridge, s, train_end, step_h, None, ())
    assert pred.shape == (step_h,)
    assert np.all(np.isfinite(pred))
    assert np.all(pred >= 0.0)
    if pos_count == 0:
        assert np.allclose(pred, 0.0, atol=1e-12)


@settings(max_examples=ex(40), deadline=None)
@given(
    res_list=st.lists(st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False), min_size=0, max_size=40),
    sl_lo=st.floats(min_value=0.51, max_value=0.90, allow_nan=False, allow_infinity=False),
    sl_delta=st.floats(min_value=0.0, max_value=0.09, allow_nan=False, allow_infinity=False),
    lt_lo=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    lt_delta=st.floats(min_value=0.0, max_value=6.0, allow_nan=False, allow_infinity=False),
)
def test_prop_safety_stock_monotonicity_and_zero_guard(
    res_list: list[float],
    sl_lo: float,
    sl_delta: float,
    lt_lo: float,
    lt_delta: float,
) -> None:
    res = np.asarray(res_list, dtype=float)
    sl_hi = sl_lo + sl_delta
    lt_hi = lt_lo + lt_delta
    z_lo = float(NormalDist().inv_cdf(sl_lo))
    z_hi = float(NormalDist().inv_cdf(sl_hi))

    ss_base = _compute_safety_stock(res, sl_lo, z_lo, lt_lo)
    ss_sl_hi = _compute_safety_stock(res, sl_hi, z_hi, lt_lo)
    ss_lt_hi = _compute_safety_stock(res, sl_lo, z_lo, lt_hi)

    assert np.isfinite(ss_base) and ss_base >= 0.0
    assert np.isfinite(ss_sl_hi) and ss_sl_hi >= 0.0
    assert np.isfinite(ss_lt_hi) and ss_lt_hi >= 0.0
    assert ss_sl_hi + 1e-9 >= ss_base
    assert ss_lt_hi + 1e-9 >= ss_base


@settings(max_examples=ex(40), deadline=None)
@given(
    n=st.integers(min_value=1, max_value=30),
    seed=st.integers(min_value=0, max_value=10000),
    all_zero_actual=st.booleans(),
)
def test_prop_accuracy_metrics_inequalities_and_zero_guard(
    n: int,
    seed: int,
    all_zero_actual: bool,
) -> None:
    rng = np.random.default_rng(seed)
    actual = np.zeros(n, dtype=float) if all_zero_actual else rng.uniform(0.0, 200.0, size=n)
    pred = np.maximum(0.0, actual + rng.normal(0.0, 15.0, size=n))

    m = _accuracy_metrics(actual, pred)
    assert all(np.isfinite(v) for v in m.values())
    assert m["wape_pct"] >= 0.0
    assert m["mae"] >= 0.0
    assert m["rmse"] >= 0.0
    assert m["rmse"] + 0.01 >= m["mae"]
    assert abs(m["bias"]) <= m["mae"] + 0.01

    m_exact = _accuracy_metrics(actual, actual)
    assert m_exact == {"wape_pct": 0.0, "mae": 0.0, "rmse": 0.0, "bias": 0.0}


@settings(max_examples=ex(15), deadline=None)
@given(
    bad_sl=st.one_of(
        st.floats(max_value=0.0, allow_infinity=True, allow_nan=False),
        st.floats(min_value=1.0, allow_infinity=True, allow_nan=False),
        st.just(float("nan")),
    )
)
def test_prop_run_benchmark_invalid_inputs_rejected(bad_sl: float) -> None:
    with pytest.raises(ValueError):
        run_benchmark(service_level=bad_sl, include_milp=False)
    with pytest.raises(ValueError):
        run_benchmark(forecasters={}, include_milp=False)
