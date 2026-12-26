import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.baseline import solve_heuristic_baseline, solve_silver_meal_baseline
from src.model import DATA_PATH, audit_economic_parameters, compute_override_impact, diagnose_infeasibility, is_operational_feasible, is_plan_feasible, load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import HISTORY_PATH, audit_retail_history, clean_retail_history_df, get_custom_csv_scale_warning, normalize_retail_history_df, run_live_plan, run_predict_then_optimize, validate_retail_history
from src.reporting import (
    _apply_policy,
    _build_procurement_excel_bytes,
    _build_schedule_rows,
    _build_tab4_excel_bytes,
    _from_json,
    _parse_csv_upload as _parse_csv_upload_raw,
    _to_json,
    build_scenario_diff_rows,
    format_milp_cost_label,
    get_low_fill_rate_warning,
)
from src.stress_test import mutate_scenario, run_fill_rate_pareto, run_stress_suite

CACHE_PATH = Path(__file__).resolve().parent / "data" / "precomputed_cache.json"
PRESETS = {"Base Case": (1.0, 1.0, 1800.0, 1.0, 1.0), "Supply Disruption (-50% SUP-1, Wk 5-7)": (0.5, 1.0, 1800.0, 1.0, 1.0), "Peak Demand Surge (+25%, Wk 9-12)": (1.0, 1.25, 1800.0, 1.0, 1.0)}
SCALED_DEMO_MSG = "Scaled Demo Mode active: cluster demand is scaled to the benchmark warehouse capacity. Quantities and benchmark costs are for demonstration only — upload a matching network JSON and disable scaling before exporting production POs."


def _solve_pair(base_data: dict, sup1_cap: float, peak_surge: float, w_max: float, safety_mult: float, fixed_mult: float, mip_gap: float, joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None, time_limit: float = 60.0, pack_mode: str = "strict_milp") -> dict:
    ps_override = None if pack_size is None else (float(pack_size) if pack_size > 0 else 0.0)
    data = mutate_scenario(
        base_data,
        disruption_factor=sup1_cap,
        supplier_id=base_data["suppliers"][0]["id"] if base_data["suppliers"] else None,
        surge_factor=peak_surge,
        w_max=w_max,
        safety_mult=safety_mult,
        fixed_cost_mult=fixed_mult,
        joint_replenishment=bool(joint_rep),
        end_of_horizon_safety=bool(end_safety),
        weekly_budget=float(weekly_budget) if weekly_budget > 0 else 0.0,
        total_budget=float(total_budget) if total_budget > 0 else 0.0,
        cash_outflow_budget=float(cash_outflow_budget) if cash_outflow_budget > 0 else 0.0,
        max_supplier_share=float(max_supplier_share) if max_supplier_share is not None else None,
        pack_size_override=ps_override,
        enforce_peak_receipt_cap=bool(peak_receipt_cap),
        integer_orders=bool(integer_orders) if (integer_orders or "integer_orders" in base_data) else None,
    )
    return {"data": data, "baseline": solve_heuristic_baseline(data), "silver_meal": solve_silver_meal_baseline(data), "milp": solve_milp(data, mip_rel_gap=mip_gap, time_limit=time_limit, pack_mode=pack_mode)}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _code_sha256() -> str:
    src_dir = Path(__file__).resolve().parent / "src"
    h = hashlib.sha256()
    for fname in ("model.py", "baseline.py", "stress_test.py", "predict_optimize.py", "reporting.py"):
        p = src_dir / fname
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def _cache_metadata() -> dict:
    return {"data_sha256": _file_sha256(DATA_PATH), "history_sha256": _file_sha256(HISTORY_PATH), "code_sha256": _code_sha256()}


def build_precomputed_cache(path: Path = CACHE_PATH) -> dict:
    pairs, base_data = {}, load_sc_data()
    for n, p in PRESETS.items():
        for g in (0.0001, 0.001):
            k = f"{n}|{g}"
            res = _solve_pair(base_data, *p, g, time_limit=120.0)
            if not res["milp"].get("success") or not res["milp"].get("optimal", True):
                raise RuntimeError(f"Precompute failed for {k}: {res['milp'].get('message')}")
            pairs[k] = res
    stress_suites = {
        "0.0001": run_stress_suite(base_data, mip_rel_gap=0.0001),
        "0.001": run_stress_suite(base_data, mip_rel_gap=0.001),
    }
    pto_default = run_predict_then_optimize(0.95, 0.005)
    if not pto_default.get("success", True):
        raise RuntimeError(f"Precompute PTO failed: {pto_default.get('message')}")
    live_default = run_live_plan(0.95, 0.005)
    if not live_default.get("success", True):
        raise RuntimeError(f"Precompute Live failed: {live_default.get('message')}")
    pareto_default = run_fill_rate_pareto(base_data, mip_rel_gap=0.001)
    cache = {"metadata": _cache_metadata(), "pairs": pairs, "stress_suite": stress_suites["0.001"], "stress_suites": stress_suites, "pareto_default": pareto_default, "pto_default": pto_default, "live_default": live_default}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_json(cache), f)
    return cache


@st.cache_data(show_spinner=False, max_entries=4, ttl=3600)
def _load_base_data_cached() -> dict:
    return load_sc_data()


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def _parse_json_upload(json_bytes: bytes) -> tuple[bool, dict | str]:
    try:
        data = json.loads(json_bytes.decode("utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON file: {exc}"
    ok, err = validate_sc_data(data)
    return (True, data) if ok else (False, f"Invalid Supply Chain JSON schema: {err}")


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def _parse_csv_upload(csv_bytes: bytes, min_skus: int, min_weeks: int) -> tuple[bool, pd.DataFrame | str]:
    return _parse_csv_upload_raw(csv_bytes, min_skus=min_skus, min_weeks=min_weeks)


@st.cache_data(show_spinner=False, max_entries=4, ttl=3600)
def _load_disk_cache_for_hashes(data_sha: str, history_sha: str, code_sha: str, cache_mtime_ns: int) -> dict:
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    meta = raw.get("metadata")
    if not isinstance(meta, dict) or meta.get("data_sha256") != data_sha or meta.get("history_sha256") != history_sha or meta.get("code_sha256") != code_sha:
        return {}
    return _from_json(raw)


@st.cache_resource(show_spinner=False)
def load_disk_cache() -> dict:
    if not CACHE_PATH.exists():
        return {}
    return _load_disk_cache_for_hashes(_file_sha256(DATA_PATH), _file_sha256(HISTORY_PATH), _code_sha256(), CACHE_PATH.stat().st_mtime_ns)


def _base_from_bytes(json_bytes: bytes) -> dict:
    return _parse_json_upload(json_bytes)[1] if json_bytes else _load_base_data_cached()


def _no_policy(joint_rep: bool, end_safety: bool, pack_size: float | None, weekly_budget: float, peak_receipt_cap: bool, integer_orders: bool, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None) -> bool:
    return not (joint_rep or end_safety or (pack_size is not None and pack_size > 0) or weekly_budget > 0 or total_budget > 0 or cash_outflow_budget > 0 or (max_supplier_share is not None and max_supplier_share < 1.0 - 1e-9) or peak_receipt_cap or integer_orders)


def _is_default_w_max(w_max: float | None) -> bool:
    return w_max is None or abs(float(w_max) - float(_load_base_data_cached()["warehouse_capacity"])) <= 1e-9


def _build_scenario_sig(preset: str, sup1_cap_factor: float, peak_surge_factor: float, w_max: float, safety_mult: float, fixed_cost_mult: float, mip_rel_gap: float, data_key_suffix: str, pair_pack_mode: str, use_joint_rep: bool, use_end_safety: bool, pack_size_val: float | None, weekly_budget_val: float, use_peak_receipt_cap: bool, use_integer_orders: bool, total_budget_val: float, cash_outflow_budget_val: float, max_sup_share_val: float | None) -> tuple:
    return (preset, float(sup1_cap_factor), float(peak_surge_factor), float(w_max), float(safety_mult), float(fixed_cost_mult), float(mip_rel_gap), data_key_suffix, pair_pack_mode, bool(use_joint_rep), bool(use_end_safety), pack_size_val, float(weekly_budget_val), bool(use_peak_receipt_cap), bool(use_integer_orders), float(total_budget_val), float(cash_outflow_budget_val), max_sup_share_val)


def _resolve_po_override_state(ov_state: dict | None, scenario_sig: tuple) -> tuple[dict | None, bool]:
    if ov_state is None:
        return None, False
    if ov_state.get("scenario_sig") != scenario_sig:
        return None, True
    return ov_state, False


def _matches_preset(preset: str, sup1_cap: float, peak_surge: float, w_max: float, safety_mult: float, fixed_mult: float) -> bool:
    if preset not in PRESETS:
        return False
    p = PRESETS[preset]
    return all(abs(float(a) - float(b)) <= 1e-9 for a, b in zip((sup1_cap, peak_surge, w_max, safety_mult, fixed_mult), p))


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def _load_csv_bytes_df(csv_bytes: bytes) -> pd.DataFrame:
    return normalize_retail_history_df(pd.read_csv(io.BytesIO(csv_bytes)))


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def cached_solve_pair(preset: str, sup1_cap: float, peak_surge: float, w_max: float, safety_mult: float, fixed_mult: float, mip_gap: float, json_bytes: bytes = b"", joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None, pack_mode: str = "strict_milp") -> dict:
    if not json_bytes and pack_mode == "strict_milp" and _no_policy(joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders, total_budget, cash_outflow_budget, max_supplier_share) and _matches_preset(preset, sup1_cap, peak_surge, w_max, safety_mult, fixed_mult) and (key := f"{preset}|{mip_gap}") in (pairs := load_disk_cache().get("pairs", {})) and pairs[key]["milp"].get("success"):
        return pairs[key]
    return _solve_pair(_base_from_bytes(json_bytes), sup1_cap, peak_surge, w_max, safety_mult, fixed_mult, mip_gap, joint_rep=joint_rep, end_safety=end_safety, pack_size=pack_size, weekly_budget=weekly_budget, peak_receipt_cap=peak_receipt_cap, integer_orders=integer_orders, total_budget=total_budget, cash_outflow_budget=cash_outflow_budget, max_supplier_share=max_supplier_share, pack_mode=pack_mode)


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def cached_stress_suite(json_bytes: bytes = b"", mip_gap: float = 0.001, joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, w_max: float | None = None, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None) -> dict:
    if not json_bytes and _is_default_w_max(w_max) and _no_policy(joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders, total_budget, cash_outflow_budget, max_supplier_share):
        disk = load_disk_cache()
        if (cached := disk.get("stress_suites", {}).get(f"{mip_gap:g}")) is not None:
            return cached
        if abs(mip_gap - 0.001) < 1e-9 and (cached := disk.get("stress_suite")) is not None:
            return cached
    return run_stress_suite(_apply_policy(_base_from_bytes(json_bytes), joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders=integer_orders, w_max=w_max, total_budget=total_budget, cash_outflow_budget=cash_outflow_budget, max_supplier_share=max_supplier_share), mip_rel_gap=mip_gap)


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def cached_fill_rate_pareto(json_bytes: bytes = b"", mip_gap: float = 0.001, joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, w_max: float | None = None, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None) -> dict:
    if not json_bytes and abs(mip_gap - 0.001) < 1e-9 and _is_default_w_max(w_max) and _no_policy(joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders, total_budget, cash_outflow_budget, max_supplier_share):
        if (cached := load_disk_cache().get("pareto_default")) is not None:
            return cached
    return run_fill_rate_pareto(_apply_policy(_base_from_bytes(json_bytes), joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders=integer_orders, w_max=w_max, total_budget=total_budget, cash_outflow_budget=cash_outflow_budget, max_supplier_share=max_supplier_share), mip_rel_gap=mip_gap)


def _infer_clean_train_weeks(raw_df: pd.DataFrame, horizon: int) -> int | None:
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return None
    norm_df = normalize_retail_history_df(raw_df)
    if "week" not in norm_df.columns or norm_df.empty:
        return None
    wk = pd.to_numeric(norm_df["week"], errors="coerce")
    valid_wk = wk[wk.notna() & np.isfinite(wk) & (wk > 0)]
    if valid_wk.empty:
        return None
    return max(1, int(valid_wk.max() - valid_wk.min() + 1) - int(horizon))


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def cached_pto_pipeline(service_level: float, mip_rel_gap: float, scale_to_base: bool = True, strict_future_exog: bool = True, csv_bytes: bytes = b"", json_bytes: bytes = b"", joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, w_max: float | None = None, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None, auto_clean_csv: bool = False, enforce_sku_lot_rules: bool = False, warehouse_buffer_pct: float = 0.15, add_cost_aware_shift: bool = True, pack_mode: str = "auto", rh_time_limit: float = 4.0) -> dict:
    if not csv_bytes and not json_bytes and _is_default_w_max(w_max) and _no_policy(joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders, total_budget, cash_outflow_budget, max_supplier_share) and scale_to_base and strict_future_exog and not enforce_sku_lot_rules and abs(service_level - 0.95) < 1e-9 and abs(mip_rel_gap - 0.005) < 1e-9 and abs(warehouse_buffer_pct - 0.15) < 1e-9 and add_cost_aware_shift and pack_mode == "auto" and abs(rh_time_limit - 4.0) < 1e-9 and (pto := load_disk_cache().get("pto_default")) is not None:
        return pto
    base_d = _apply_policy(_base_from_bytes(json_bytes), joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders=integer_orders, w_max=w_max, total_budget=total_budget, cash_outflow_budget=cash_outflow_budget, max_supplier_share=max_supplier_share)
    if csv_bytes:
        raw_df = _load_csv_bytes_df(csv_bytes)
        hist_df = clean_retail_history_df(raw_df, train_weeks=_infer_clean_train_weeks(raw_df, int(base_d["horizon"])))[0] if auto_clean_csv else raw_df
    else:
        hist_df = None
    return run_predict_then_optimize(service_level=service_level, mip_rel_gap=mip_rel_gap, history_df=hist_df, base_data=base_d, scale_to_base=scale_to_base, strict_future_exog=strict_future_exog, enforce_sku_lot_rules=enforce_sku_lot_rules, warehouse_buffer_pct=warehouse_buffer_pct, add_cost_aware_shift=add_cost_aware_shift, pack_mode=pack_mode, rh_time_limit=rh_time_limit)


@st.cache_data(show_spinner=False, max_entries=16, ttl=1800)
def cached_live_plan(service_level: float, mip_rel_gap: float, scale_to_base: bool = True, strict_future_exog: bool = True, csv_bytes: bytes = b"", json_bytes: bytes = b"", joint_rep: bool = False, end_safety: bool = False, pack_size: float | None = 0.0, weekly_budget: float = 0.0, peak_receipt_cap: bool = False, integer_orders: bool = False, w_max: float | None = None, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None, auto_clean_csv: bool = False, warehouse_buffer_pct: float = 0.0, enforce_sku_lot_rules: bool = False, pack_mode: str = "strict_milp") -> dict:
    if not csv_bytes and not json_bytes and _is_default_w_max(w_max) and _no_policy(joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders, total_budget, cash_outflow_budget, max_supplier_share) and scale_to_base and strict_future_exog and not enforce_sku_lot_rules and abs(service_level - 0.95) < 1e-9 and abs(mip_rel_gap - 0.005) < 1e-9 and abs(warehouse_buffer_pct) < 1e-9 and pack_mode == "strict_milp" and (live := load_disk_cache().get("live_default")) is not None:
        return live
    base_d = _apply_policy(_base_from_bytes(json_bytes), joint_rep, end_safety, pack_size, weekly_budget, peak_receipt_cap, integer_orders=integer_orders, w_max=w_max, total_budget=total_budget, cash_outflow_budget=cash_outflow_budget, max_supplier_share=max_supplier_share)
    hist_df = (clean_retail_history_df(_load_csv_bytes_df(csv_bytes))[0] if auto_clean_csv else _load_csv_bytes_df(csv_bytes)) if csv_bytes else None
    return run_live_plan(service_level=service_level, mip_rel_gap=mip_rel_gap, history_df=hist_df, base_data=base_d, scale_to_base=scale_to_base, strict_future_exog=strict_future_exog, warehouse_buffer_pct=warehouse_buffer_pct, enforce_sku_lot_rules=enforce_sku_lot_rules, pack_mode=pack_mode)


def _chart(fig: go.Figure, title: str, y_title: str, x_title: str | None = None, r_margin: int = 20, y_tozero: bool = False) -> None:
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), margin=dict(t=60, b=30, l=40, r=r_margin))
    if y_tozero:
        fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")


def _plot_tab4_forecast(fc: dict, start_wk: int, horizon: int, select_label: str, chart_title_tpl: str, service_alpha: float, second_key: str, second_name: str, first_key: str, first_name: str, first_dash: str | None = None, second_dash: str | None = None) -> None:
    selected_sku = st.selectbox(select_label, options=sorted(fc["forecasts"].keys()), index=0)
    fc_weeks = [f"Wk {start_wk + k}" for k in range(len(fc["forecasts"][selected_sku]))]
    traces = []
    if "lower_bounds" in fc and "upper_bounds" in fc and selected_sku in fc["lower_bounds"] and selected_sku in fc["upper_bounds"]:
        traces.append(go.Scatter(x=fc_weeks, y=fc["upper_bounds"][selected_sku], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        traces.append(go.Scatter(x=fc_weeks, y=fc["lower_bounds"][selected_sku], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(15, 118, 110, 0.14)", name=f"{int(round(service_alpha * 100))}% Prediction Band"))
    traces.append(go.Scatter(x=fc_weeks, y=fc[first_key][selected_sku], name=first_name, mode="lines+markers", line=dict(color="#0f172a", width=3, dash=first_dash) if first_dash else dict(color="#0f172a", width=3)))
    traces.append(go.Scatter(x=fc_weeks, y=fc[second_key][selected_sku], name=second_name, mode="lines+markers", line=dict(color="#0f766e", width=3, dash=second_dash) if second_dash else dict(color="#0f766e", width=3)))
    _chart(go.Figure(traces), chart_title_tpl.format(sku=selected_sku, horizon=horizon), "Units", y_tozero=True)


def _render_tab4_tech_details(seg: dict, fc: dict, c_sym: str, heading: str, cluster_file: str, metrics_file: str, cluster_btn: str, metrics_btn: str, extra_title: str, extra_df) -> None:
    with st.expander("Technical Details (Advanced)", expanded=False):
        st.markdown(heading)
        l1_c1, l1_c2 = st.columns(2)
        with l1_c1:
            feat_df = seg["sku_features_df"]
            _chart(go.Figure([go.Scatter(x=sub["pca_1"], y=sub["pca_2"], mode="markers", name=c_id, text=[f"{r['sku_id']} | {r['category']} | {r['abc_xyz']} | Rev: {c_sym}{r['total_revenue']:,.0f}" for _, r in sub.iterrows()], hoverinfo="text", marker=dict(size=9)) for c_id in sorted(feat_df["cluster_sku"].unique()) for sub in [feat_df[feat_df["cluster_sku"] == c_id]]]), f"PCA 2D Projection of {len(feat_df)} Retail SKUs by K-Means Cluster", "PC2", "PC1")
        with l1_c2:
            _df(seg["cluster_summary_df"])
            st.download_button(cluster_btn, data=_to_csv_bytes(feat_df), file_name=cluster_file, mime="text/csv")
        st.markdown("**Model Cross-Validation & Residual Metrics**")
        _df(fc["metrics_df"])
        st.download_button(metrics_btn, data=_to_csv_bytes(fc["metrics_df"]), file_name=metrics_file, mime="text/csv")
        if extra_df is not None:
            st.markdown(extra_title)
            _df(extra_df)


def _grouped_bar(title: str, y_title: str, x_labels: list[str], base_vals: list[float], opt_vals: list[float]) -> None:
    _chart(go.Figure([go.Bar(name="Heuristic Baseline", x=x_labels, y=base_vals, marker_color="#64748b"), go.Bar(name="Optimal MILP", x=x_labels, y=opt_vals, marker_color="#0f766e")]).update_layout(barmode="group"), title, y_title)


def _df(rows) -> None:
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _to_csv_bytes(df_or_rows) -> bytes:
    df = df_or_rows if isinstance(df_or_rows, pd.DataFrame) else pd.DataFrame(df_or_rows)
    return df.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def _cached_procurement_excel_bytes(sc_data: dict, base: dict, opt: dict, schedule_rows: list[dict], wh_inv_rows: list[dict]) -> bytes:
    return _build_procurement_excel_bytes(sc_data, base, opt, schedule_rows, wh_inv_rows)


@st.cache_data(show_spinner=False, max_entries=8, ttl=1800)
def _cached_tab4_excel_bytes(summary_rows: list[dict], sku_po_df: pd.DataFrame) -> bytes:
    return _build_tab4_excel_bytes(summary_rows, sku_po_df)


def _render_econ_warnings(data: dict) -> None:
    for econ_w in audit_economic_parameters(data):
        if "Economic parameter alert" in econ_w:
            st.warning(econ_w)


def _render_solver_error(title: str, res: dict) -> None:
    st.error(f"{title}: {res.get('message', 'Unknown error')}")
    if res.get("blocked_reason") == "scale_mismatch":
        st.info("Upload a Supply Chain JSON matching your enterprise demand/capacity scale, or re-enable 'Scale cluster demand to warehouse capacity'.")
    elif res.get("failed_data") is not None:
        st.warning("Likely binding bottleneck(s): " + "; ".join(diagnose_infeasibility(res["failed_data"])))


def _budget_input(check_label: str, num_label: str, key_prefix: str, init_val, default_val: float, min_floor: float, max_ceil: float, step: float, data_key_suffix: str) -> float:
    enabled = st.checkbox(check_label, value=init_val is not None, key=f"{key_prefix}_on_{data_key_suffix}")
    init_num = float(init_val) if init_val is not None else default_val
    b_min = min(min_floor, init_num) if init_val is not None and init_num > 0 else min_floor
    b_max = max(max_ceil, init_num)
    return float(st.number_input(num_label, min_value=b_min, max_value=b_max, value=max(b_min, init_num), step=step, key=f"{key_prefix}_val_{data_key_suffix}")) if enabled else 0.0


def main() -> None:
    st.set_page_config(page_title="Supply Chain MILP Planner", layout="wide")


    st.title("Multi-Period Supply Chain MILP Planner")

    with st.sidebar:
        with st.expander("Data Source (Optional Upload)", expanded=False):
            uploaded_json = st.file_uploader("Upload Supply Chain JSON", type=["json"])
            st.download_button("Download Sample JSON", data=DATA_PATH.read_bytes(), file_name="supply_chain_dataset.json", mime="application/json")
        with st.expander("Model Assumptions & Scope", expanded=False):
            st.markdown("- Fixed order cost $K_s$ applies per `(supplier, SKU, week)` line by default, or per supplier PO when Joint Replenishment is enabled.\n- Orders arriving past horizon ($t + \\ell_s > T$) are excluded.\n- Ending inventory >= safety stock and Mid-Week Receipt Cap ($I_{t-1} + \\text{arrivals} \\le W_{\\max}$) can be enforced via Operational Policy Controls.\n- Default warehouse cap $W_{\\max}$ constrains ending on-hand volume; Peak Mid-Week Receipt Volume is always tracked.\n- Default network dataset is a synthetic benchmark; default Tab 4 retail history is a semi-synthetic UCI benchmark.\n- WOS & Turnover use Fulfilled COGS (`base_unit_cost` on fulfilled demand); Working Capital & In-Transit Capital use standard-cost valuation. SKU-level PO disaggregation separates `Median Retail Price` from `Est Unit Cost` (Cluster Standard Cost or CSV `unit_cost`).")
        json_bytes, active_base_data = b"", _load_base_data_cached()
        if uploaded_json is not None:
            json_bytes = uploaded_json.getvalue()
            ok_json, parsed = _parse_json_upload(json_bytes)
            if not ok_json:
                st.error(parsed)
                st.stop()
            active_base_data = parsed
        curr = str(active_base_data.get("currency_unit") or "USD")
        vol_u = str(active_base_data.get("volume_unit") or "m3")
        c_sym = "$" if curr.upper() == "USD" else f"{curr} "
        base_w_max = float(active_base_data["warehouse_capacity"])
        st.header("Scenario Controls")
        preset = st.selectbox("Scenario Preset", options=[*PRESETS.keys(), "Custom What-If"], index=0)
        if preset in PRESETS:
            sup1_cap_factor, peak_surge_factor, _, safety_mult, fixed_cost_mult = PRESETS[preset]
            w_max = base_w_max
        else:
            sup1_cap_factor = st.slider("Primary Supplier Capacity Factor (Weeks 5-7)", 0.25, 1.00, 1.00, 0.05)
            peak_surge_factor = st.slider("Peak Demand Surge Factor (Weeks 9-12)", 0.80, 1.50, 1.00, 0.05)
            step = 100 if base_w_max >= 300 else max(1, int(round(base_w_max / 10.0)))
            w_min = max(1, int(round(base_w_max * 2.0 / 3.0 / step) * step))
            w_val = max(w_min, int(round(base_w_max)))
            w_hi = max(w_val + step, int(round(base_w_max * 4.0 / 3.0 / step) * step))
            w_max = float(st.slider(f"Warehouse Capacity W_max ({vol_u})", w_min, w_hi, w_val, step))
            safety_mult, fixed_cost_mult = st.slider("Safety Stock Multiplier", 0.5, 2.0, 1.0, 0.25), st.slider("Fixed Order Cost Multiplier", 0.5, 2.0, 1.0, 0.25)
        mip_rel_gap = st.selectbox("MIP Relative Gap", options=[0.0001, 0.001, 0.01], index=0, format_func=lambda g: f"{g:.4f} ({'Exact Benchmark' if g == 0.0001 else ('Balanced What-If' if g == 0.001 else 'Fast Interactive')})")
        st.caption("Scope: Preset & What-If multipliers apply to Tabs 1-2; Warehouse Capacity W_max and Operational Policy Controls apply across all 4 tabs.")
        data_key_suffix = hashlib.sha256(json_bytes).hexdigest()[:8] if json_bytes else "default"
        with st.expander("Operational Policy Controls (Optional)", expanded=False):
            use_joint_rep = st.checkbox("Joint Replenishment (Supplier PO Consolidation)", value=bool(active_base_data.get("joint_replenishment", False)), key=f"pol_joint_{data_key_suffix}")
            use_end_safety = st.checkbox("Enforce Ending Inventory >= Safety Stock", value=bool(active_base_data.get("end_of_horizon_safety", False)), key=f"pol_end_{data_key_suffix}")
            use_peak_receipt_cap = st.checkbox("Enforce Mid-Week Receipt Cap (I_{t-1} + Arrivals <= W_max)", value=bool(active_base_data.get("enforce_peak_receipt_cap", False)), key=f"pol_peak_{data_key_suffix}")
            use_integer_orders = st.checkbox("Enforce Integer Order Quantities", value=bool(active_base_data.get("integer_orders", False)), key=f"pol_int_{data_key_suffix}")
            init_pack = next((float(s["pack_size"]) for s in active_base_data["skus"] if s.get("pack_size") is not None), 0.0)
            has_json_pack = init_pack > 0
            use_pack_override = st.checkbox("Override Global Case-Pack Size", value=False, key=f"pol_pack_on_{data_key_suffix}")
            init_pack_int = int(round(init_pack)) if has_json_pack else 4
            pack_min = min(2, init_pack_int) if has_json_pack else 2
            pack_max = max(50, init_pack_int)
            if use_pack_override:
                pack_size_val = float(st.number_input("Global Case-Pack Size (Units/Case)", min_value=pack_min, max_value=pack_max, value=init_pack_int, step=1, key=f"pol_pack_val_{data_key_suffix}"))
            elif has_json_pack:
                pack_size_val = None
                st.caption("Case-Pack: Using Per-SKU JSON Pack Size.")
            else:
                pack_size_val = 0.0
            pack_mode_labels = {
                "default": "Default (Strict Tabs 1-2/Live, Auto Tab 4 RH)",
                "auto": "Auto (Strict -> Relax & Round on Timeout)",
                "strict_milp": "Strict MILP (Exact Integer/Pack)",
                "relaxed_round": "Relax & Round (Fast Continuous + Pack Rounding)",
            }
            pack_mode_choice = st.selectbox("Case-Pack / Integer Solver Mode", options=["default", "auto", "strict_milp", "relaxed_round"], index=0, format_func=lambda m: pack_mode_labels[m], key=f"pol_pack_mode_{data_key_suffix}")
            pair_pack_mode = "strict_milp" if pack_mode_choice == "default" else pack_mode_choice
            pto_pack_mode = "auto" if pack_mode_choice == "default" else pack_mode_choice
            live_pack_mode = "strict_milp" if pack_mode_choice == "default" else pack_mode_choice
            weekly_budget_val = _budget_input("Enforce Weekly Spend Budget Cap", f"Weekly Budget Cap ({curr})", "pol_wb", active_base_data.get("weekly_budget"), 15000.0, 1000.0, 500000.0, 1000.0, data_key_suffix)
            total_budget_val = _budget_input("Enforce Total Horizon Spend Budget Cap", f"Total Budget Cap ({curr})", "pol_tb", active_base_data.get("total_budget"), 100000.0, 5000.0, 2000000.0, 5000.0, data_key_suffix)
            cash_outflow_budget_val = _budget_input("Enforce Weekly Cash Outflow Cap (Payment-Terms Lagged)", f"Weekly Cash Outflow Cap ({curr})", "pol_co", active_base_data.get("cash_outflow_budget"), 15000.0, 1000.0, 500000.0, 1000.0, data_key_suffix)
            init_share = active_base_data.get("max_supplier_share")
            use_dual_cap = st.checkbox("Enforce Dual-Sourcing Cap (Max Supplier Share)", value=init_share is not None, key=f"pol_share_on_{data_key_suffix}")
            if use_dual_cap:
                max_sup_share_val: float | None = float(st.slider("Max Volume Share per Supplier", 0.40, 1.00, float(init_share) if init_share is not None else 0.70, 0.05, key=f"pol_share_val_{data_key_suffix}"))
            else:
                max_sup_share_val = 1.0

    st.caption(f"{int(active_base_data['horizon'])}-Week, {len(active_base_data['skus'])}-SKU, {len(active_base_data['suppliers'])}-Supplier Procurement & Inventory Optimization (HiGHS MILP vs. Order-up-to Safety Stock Heuristic)")

    pol_kw = dict(joint_rep=use_joint_rep, end_safety=use_end_safety, pack_size=pack_size_val, weekly_budget=weekly_budget_val, peak_receipt_cap=use_peak_receipt_cap, integer_orders=use_integer_orders, total_budget=total_budget_val, cash_outflow_budget=cash_outflow_budget_val, max_supplier_share=max_sup_share_val)
    scenario_sig = _build_scenario_sig(preset, sup1_cap_factor, peak_surge_factor, w_max, safety_mult, fixed_cost_mult, mip_rel_gap, data_key_suffix, pair_pack_mode, use_joint_rep, use_end_safety, pack_size_val, weekly_budget_val, use_peak_receipt_cap, use_integer_orders, total_budget_val, cash_outflow_budget_val, max_sup_share_val)
    with st.spinner("Solving MILP and Heuristic Baseline..."):
        result = cached_solve_pair(preset, sup1_cap_factor, peak_surge_factor, w_max, safety_mult, fixed_cost_mult, mip_rel_gap, json_bytes, pack_mode=pair_pack_mode, **pol_kw)
    data, base, opt = result["data"], result["baseline"], result["milp"]
    milp_ok = bool(opt.get("success"))
    if not milp_ok:
        st.error(f"MILP solver did not find a feasible solution: {opt.get('message', 'Unknown error')}")
        bottlenecks = diagnose_infeasibility(data)
        st.warning("Likely binding bottleneck(s): " + "; ".join(bottlenecks))
    else:
        if not opt.get("optimal", True):
            gap_str = f" (achieved gap: {opt['achieved_gap'] * 100:.2f}%)" if opt.get("achieved_gap") is not None else ""
            st.info(f"Showing best feasible MILP solution found within time limit{gap_str} ({opt.get('message', '')}).")
        if opt.get("pack_mode_used") == "relaxed_round":
            st.caption("Pack/integer mode: solved via Relax & Round fallback for timely case-pack compliance.")

        savings = base["total_cost"] - opt["total_cost"]
        savings_pct = (savings / base["total_cost"]) * 100.0 if base["total_cost"] > 0 else 0.0
        wh_pct, base_wh_pct = (opt["peak_warehouse"] / w_max) * 100.0 if w_max > 0 else 0.0, (base["peak_warehouse"] / w_max) * 100.0 if w_max > 0 else 0.0
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(format_milp_cost_label(opt), f"{c_sym}{opt['total_cost']:,.2f}", delta=f"{'-' if savings >= 0 else '+'}{c_sym}{abs(savings):,.2f} ({savings_pct:.2f}% vs. Baseline)", delta_color="inverse")
        if use_joint_rep:
            opt_pos = int(opt.get("total_po_shipments", opt["total_orders"]))
            base_pos = int(base.get("total_po_shipments", base["total_orders"]))
            k2.metric("Total Orders (Lines / POs)", f"{opt['total_orders']} / {opt_pos}", delta=f"{opt_pos - base_pos} POs vs. Baseline ({base['total_orders']} / {base_pos})", delta_color="inverse")
        else:
            k2.metric("Total Orders Placed", f"{opt['total_orders']}", delta=f"{opt['total_orders'] - base['total_orders']} vs. Baseline ({base['total_orders']})", delta_color="inverse")
        k3.metric("On-Time Fill Rate (FIFO, MILP)", f"{opt['fill_rate'] * 100:.2f}%", delta=f"{(opt['fill_rate'] - base['fill_rate']) * 100:+.2f} pp vs. Baseline")
        k4.metric("Peak Warehouse Usage", f"{opt['peak_warehouse']:,.1f} {vol_u}", delta=f"{wh_pct:.1f}% of {w_max:,.0f} {vol_u} cap (Base: {base_wh_pct:.1f}%)", delta_color="off")
        (st.warning if wh_pct >= 95.0 else st.success)(f"Warehouse capacity {'alert' if wh_pct >= 95.0 else 'healthy'}: Peak MILP utilization is {wh_pct:.1f}% ({opt['peak_warehouse']:,.1f} / {w_max:,.0f} {vol_u}){'.' if wh_pct >= 95.0 else f', leaving {w_max - opt['peak_warehouse']:,.1f} {vol_u} headroom.'}")
        low_fr_warn = get_low_fill_rate_warning(float(opt["fill_rate"]), use_end_safety)
        if low_fr_warn:
            st.warning(low_fr_warn)
        _render_econ_warnings(data)
        if not base.get("success", True):
            violated_base = [k for k in ("warehouse_ok", "peak_receipt_ok", "supplier_cap_ok", "moq_ok", "end_inv_ok", "budget_ok", "pack_ok") if not base.get(k, True)]
            st.warning(f"Heuristic Baseline violated active policy constraints ({', '.join(violated_base)}). Banner and Tab 1 cost comparisons vs. Baseline are shown for reference only.")

    tab1, tab2, tab3, tab4 = st.tabs(["MILP vs. Baseline", "Inventory, Orders & Warehouse", "Stress-Test & Trade-Off", "Predict-then-Optimize (ML + MILP)"])

    with tab1:
        if not milp_ok:
            st.info("Adjust Scenario Controls or Operational Policy Controls in the sidebar to obtain a feasible MILP plan for Tabs 1-2. Tabs 3 and 4 remain accessible.")
        else:
            cost_labels = [("Purchase Cost", "purchase_cost"), ("Fixed Order Cost", "fixed_order_cost"), ("Holding Cost", "holding_cost"), ("Backorder Penalty", "backorder_cost"), ("Safety Stock Penalty", "safety_stock_penalty")]
            c1, c2 = st.columns(2)
            with c1:
                _grouped_bar("Cost Breakdown: Optimal MILP vs. Heuristic Baseline", f"Cost ({curr})", [l for l, _ in cost_labels], [base[k] for _, k in cost_labels], [opt[k] for _, k in cost_labels])
            with c2:
                sup_ids = [s["id"] for s in data["suppliers"]]
                _grouped_bar("Order Count by Supplier", "Number of Orders", sup_ids, [base["orders_per_supplier"][s] for s in sup_ids], [opt["orders_per_supplier"][s] for s in sup_ids])
            sm = result.get("silver_meal") or solve_silver_meal_baseline(data)
            _df([
                {
                    "Cost Component": lbl,
                    f"Heuristic Baseline ({curr})": round(base[k], 2),
                    f"Silver-Meal Baseline ({curr})": round(sm[k], 2),
                    f"Optimal MILP ({curr})": round(opt[k], 2),
                    f"Diff vs. Heuristic ({curr})": round(opt[k] - base[k], 2),
                    f"Diff vs. Silver-Meal ({curr})": round(opt[k] - sm[k], 2),
                }
                for lbl, k in cost_labels + [("Total Cost", "total_cost")]
            ])
            sm_sav = sm["total_cost"] - opt["total_cost"]
            sm_sav_pct = (sm_sav / sm["total_cost"] * 100.0) if sm["total_cost"] > 0 else 0.0
            sm_status = "feasible" if sm.get("success", True) else "infeasible (policy violation)"
            st.caption(
                f"Dynamic Lot-Sizing Benchmark (Silver-Meal): Total Cost {c_sym}{sm['total_cost']:,.2f}, "
                f"{sm['total_orders']} orders ({sm_status}). Optimal MILP saves {c_sym}{sm_sav:,.2f} "
                f"({sm_sav_pct:.2f}%) vs. Silver-Meal."
            )
            st.subheader("Supply Chain Operational KPIs")
            wc_diff = opt["avg_working_capital"] - base["avg_working_capital"]
            it_diff = opt.get("avg_in_transit_capital", 0.0) - base.get("avg_in_transit_capital", 0.0)
            wos_diff = opt["avg_wos"] - base["avg_wos"]
            turn_diff = opt["inventory_turnover"] - base["inventory_turnover"]
            dio_val, base_dio = float(opt.get("dio_days", opt["avg_wos"] * 7.0)), float(base.get("dio_days", base["avg_wos"] * 7.0))
            dpo_val, base_dpo = float(opt.get("dpo_days", 0.0)), float(base.get("dpo_days", 0.0))
            ccc_val, base_ccc = float(opt.get("ccc_proxy_days", dio_val - dpo_val)), float(base.get("ccc_proxy_days", base_dio - base_dpo))
            dio_diff, dpo_diff, ccc_diff = dio_val - base_dio, dpo_val - base_dpo, ccc_val - base_ccc
            vfill_diff = (opt.get("value_fill_rate", opt["fill_rate"]) - base.get("value_fill_rate", base["fill_rate"])) * 100.0
            cfill_opt = opt.get("cumulative_fill_rate", opt["fill_rate"]) * 100.0
            cfill_base = base.get("cumulative_fill_rate", base["fill_rate"]) * 100.0
            cfill_diff = cfill_opt - cfill_base
            fixed_cut = base["fixed_order_cost"] - opt["fixed_order_cost"]
            st.caption(
                f"Trade-off color guide: Working Capital, WOS, Turnover, and DIO deltas are shown in neutral gray because MILP intentionally carries cycle stock "
                f"({wc_diff:+,.2f} {curr}) to cut Fixed Order Cost by {c_sym}{fixed_cut:,.2f}; DPO and CCC Proxy ({ccc_val:.1f} days) use green/red cash-flow direction."
            )
            op1, op2, op3 = st.columns(3)
            op1.metric("Average Working Capital Tied Up", f"{c_sym}{opt['avg_working_capital']:,.2f}", delta=f"{wc_diff:+,.2f} {curr} vs. Baseline", delta_color="off")
            op2.metric("Average Weeks of Supply (WOS)", f"{opt['avg_wos']:.2f} wks", delta=f"{wos_diff:+.2f} wks vs. Baseline", delta_color="off")
            op3.metric("Annualized Inventory Turnover", f"{opt['inventory_turnover']:.2f}x", delta=f"{turn_diff:+.2f}x vs. Baseline", delta_color="off")
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("Days Inventory Outstanding (DIO)", f"{dio_val:.1f} days", delta=f"{dio_diff:+.1f} days vs. Baseline", delta_color="off")
            cc2.metric("Days Payable Outstanding (DPO)", f"{dpo_val:.1f} days", delta=f"{dpo_diff:+.1f} days vs. Baseline", delta_color="normal")
            cc3.metric("Cash Conversion Cycle Proxy (DIO - DPO)", f"{ccc_val:.1f} days", delta=f"{ccc_diff:+.1f} days vs. Baseline", delta_color="inverse")
            _df([
                {"Operational KPI": f"Average Working Capital Tied Up ({curr})", "Heuristic Baseline": round(base["avg_working_capital"], 2), "Optimal MILP": round(opt["avg_working_capital"], 2), "Difference": round(wc_diff, 2)},
                {"Operational KPI": f"Average In-Transit Capital ({curr})", "Heuristic Baseline": round(base.get("avg_in_transit_capital", 0.0), 2), "Optimal MILP": round(opt.get("avg_in_transit_capital", 0.0), 2), "Difference": round(it_diff, 2)},
                {"Operational KPI": "Average Weeks of Supply (WOS, Shipped COGS)", "Heuristic Baseline": round(base["avg_wos"], 2), "Optimal MILP": round(opt["avg_wos"], 2), "Difference": round(wos_diff, 2)},
                {"Operational KPI": "Annualized Inventory Turnover (x/yr)", "Heuristic Baseline": round(base["inventory_turnover"], 2), "Optimal MILP": round(opt["inventory_turnover"], 2), "Difference": round(turn_diff, 2)},
                {"Operational KPI": "Days Inventory Outstanding (DIO, days)", "Heuristic Baseline": round(base_dio, 2), "Optimal MILP": round(dio_val, 2), "Difference": round(dio_diff, 2)},
                {"Operational KPI": "Days Payable Outstanding (DPO, days)", "Heuristic Baseline": round(base_dpo, 2), "Optimal MILP": round(dpo_val, 2), "Difference": round(dpo_diff, 2)},
                {"Operational KPI": "Cash Conversion Cycle Proxy (DIO - DPO, days)", "Heuristic Baseline": round(base_ccc, 2), "Optimal MILP": round(ccc_val, 2), "Difference": round(ccc_diff, 2)},
                {"Operational KPI": "Value-Weighted On-Time Fill Rate (FIFO, %)", "Heuristic Baseline": round(base.get("value_fill_rate", base["fill_rate"]) * 100.0, 2), "Optimal MILP": round(opt.get("value_fill_rate", opt["fill_rate"]) * 100.0, 2), "Difference": round(vfill_diff, 2)},
                {"Operational KPI": "Cumulative Shipped Fill Rate (%)", "Heuristic Baseline": round(cfill_base, 2), "Optimal MILP": round(cfill_opt, 2), "Difference": round(cfill_diff, 2)},
            ])
            st.caption("Fill Rate definitions: On-Time Fill Rate (FIFO) measures the share of demand met immediately in its due week without backorder, whereas Cumulative Shipped Fill Rate measures total units shipped (including late backorder catch-up) over total demand.")
            val_gap = float(opt.get("valuation_gap_pct", 0.0))
            act_wc = float(opt.get("actual_spend_avg_working_capital", opt["avg_working_capital"]))
            st.caption(f"Valuation Basis: Standard Cost (`base_unit_cost`). Actual-spend weighted-average working capital is {c_sym}{act_wc:,.2f} ({val_gap:+.2f}% vs. Standard Cost).")
            policy_notes = []
            if not use_end_safety:
                policy_notes.append("End-of-Horizon Safety Stock is OFF (ending inventory may draw down to 0)")
            if not use_peak_receipt_cap:
                policy_notes.append("Mid-Week Receipt Cap is OFF (receiving dock peak may exceed W_max)")
            if policy_notes:
                st.caption("Default Policy Status: " + " | ".join(policy_notes) + ".")
            st.subheader("Scenario Snapshot Comparison (A vs. B)")
            snap_c1, snap_c2 = st.columns([1, 1])
            with snap_c1:
                if st.button("Pin Current Run as Snapshot A", key="btn_pin_snap_a"):
                    st.session_state["scenario_snapshot_a"] = {
                        "label": f"{preset} (Gap {mip_rel_gap:.4f})",
                        "opt": {k: opt.get(k) for k in ("total_cost", "purchase_cost", "fixed_order_cost", "holding_cost", "backorder_cost", "fill_rate", "total_orders", "peak_warehouse", "avg_working_capital", "ccc_proxy_days")},
                    }
            with snap_c2:
                if st.session_state.get("scenario_snapshot_a") is not None and st.button("Clear Snapshot A", key="btn_clear_snap_a"):
                    st.session_state.pop("scenario_snapshot_a", None)
            snap_a = st.session_state.get("scenario_snapshot_a")
            if snap_a is not None:
                st.caption(f"Comparing **Current Run (B)** against pinned **Snapshot A**: {snap_a['label']}.")
                _df(build_scenario_diff_rows(snap_a["opt"], opt, curr=curr, vol_u=vol_u))

    with tab2:
        if not milp_ok:
            st.info("Adjust Scenario Controls or Operational Policy Controls in the sidebar to obtain a feasible MILP plan for Tabs 1-2. Tabs 3 and 4 remain accessible.")
        else:
            weeks = [f"Wk {t + 1}" for t in range(int(data["horizon"]))]
            fig_wh = go.Figure([go.Bar(name=f"MILP Warehouse Usage ({vol_u})", x=weeks, y=opt["warehouse_usage"], marker_color="#0f766e"), go.Scatter(name=f"Baseline Warehouse Usage ({vol_u})", x=weeks, y=base["warehouse_usage"], mode="lines+markers", line=dict(color="#64748b", width=2, dash="dot"))])
            fig_wh.add_hline(y=w_max, line_dash="dash", line_color="#dc2626", annotation_text=f"Capacity Cap W_max = {w_max:,.0f} {vol_u}", annotation_position="top left")
            _chart(fig_wh, "Weekly Warehouse Volume Utilization vs. Capacity Cap", f"Volume ({vol_u})")
            peak_mw = float(opt.get("peak_midweek_receipt", opt["peak_warehouse"]))
            if peak_mw > w_max + 1e-6 and not use_peak_receipt_cap:
                st.warning(f"Mid-Week Receiving Dock Peak: `I_{{t-1}} + arrivals` reaches {peak_mw:,.1f} {vol_u} (> {w_max:,.0f} {vol_u} cap) before weekly demand deduction. Enable 'Enforce Mid-Week Receipt Cap' in Operational Policy Controls to constrain receiving peaks.")
            if not use_end_safety and float(np.sum(opt["inventory"][:, -1])) <= 1e-6:
                st.info("End-of-Horizon Drawdown Notice: Final-week ending inventory draws down to 0 because terminal salvage value is zero. Enable 'Enforce Ending Inventory >= Safety Stock' for going-concern buffer preservation.")
            if near_cap := [{"Week": f"Wk {t + 1}", f"MILP Usage ({vol_u})": round(u, 2), f"Capacity ({vol_u})": round(w_max, 2), "Utilization (%)": round(u / w_max * 100.0, 2), "Status": "Near Cap (>=90%)" if u / w_max >= 0.90 else "Elevated (>=75%)"} for t, u in enumerate(opt["warehouse_usage"]) if w_max > 0 and u / w_max >= 0.75]:
                st.subheader("High Warehouse Utilization Weeks (>=75% of Cap)")
                _df(near_cap)
            _chart(go.Figure([go.Scatter(name=f"{sku['id']} ({sku['name']})", x=weeks, y=opt["inventory"][i, :], mode="lines+markers") for i, sku in enumerate(data["skus"])]), "MILP Weekly Ending Inventory by SKU", "Units")
            mw_list = opt.get("midweek_receipt_volume", opt["warehouse_usage"])
            wh_inv_rows = [
                {
                    "Week": f"Wk {t + 1}",
                    f"MILP Warehouse ({vol_u})": round(float(opt["warehouse_usage"][t]), 2),
                    f"Mid-Week Receipt ({vol_u})": round(float(mw_list[t]), 2),
                    f"Capacity ({vol_u})": round(w_max, 2),
                    "Utilization (%)": round(float(opt["warehouse_usage"][t]) / w_max * 100.0, 2) if w_max > 0 else 0.0,
                    f"Working Capital ({curr})": round(float(np.dot([float(s["base_unit_cost"]) for s in data["skus"]], opt["inventory"][:, t])), 2),
                    f"Weekly Spend ({curr})": round(float(opt["weekly_spend"][t]), 2) if "weekly_spend" in opt else None,
                    **{f"{sku['id']} Inv": round(float(opt["inventory"][i, t]), 2) for i, sku in enumerate(data["skus"])},
                }
                for t in range(int(data["horizon"]))
            ]
            st.subheader("SKU-Level Service & Stockout Summary")
            sku_fr = opt.get("sku_fill_rates")
            sku_so = opt.get("sku_stockout_weeks")
            if sku_fr is not None and sku_so is not None:
                _df([
                    {
                        "SKU": sku["id"],
                        "SKU Name": sku.get("name", sku["id"]),
                        "Total Demand": round(float(sum(sku["demand"])), 1),
                        "On-Time Fill Rate (FIFO, %)": round(float(sku_fr[i]) * 100.0, 2),
                        "Stockout Weeks": int(sku_so[i]),
                        "Total Backorder Units": round(float(np.sum(opt["backorder"][i])), 2),
                    }
                    for i, sku in enumerate(data["skus"])
                ])
            sup_util = opt.get("supplier_capacity_util")
            if sup_util is not None:
                st.subheader("Supplier Capacity Utilization & Cash Outflow Schedule")
                sup_c1, sup_c2 = st.columns(2)
                with sup_c1:
                    _df([
                        {
                            "Supplier": f"{sup['id']} ({sup['name']})",
                            "Used Units": round(float(np.sum(opt["supplier_usage"][s_idx])), 1),
                            "Total Capacity": round(float(np.sum(sup["weekly_capacity"])), 1),
                            "Capacity Util (%)": round(float(sup_util[s_idx]) * 100.0, 2),
                            "Payment Terms (Days)": int(sup.get("payment_terms_days", 0)),
                        }
                        for s_idx, sup in enumerate(data["suppliers"])
                    ])
                with sup_c2:
                    if opt.get("weekly_cash_outflow") is not None:
                        fig_cash = go.Figure()
                        fig_cash.add_trace(go.Bar(x=weeks, y=opt["weekly_spend"], name="Committed Spend (Order Week)", marker_color="#94a3b8"))
                        fig_cash.add_trace(go.Scatter(x=weeks, y=opt["weekly_cash_outflow"], name="Cash Outflow (Payment-Terms Lagged)", mode="lines+markers", line=dict(color="#0f766e", width=3)))
                        _chart(fig_cash, "Committed Spend vs. Lagged Cash Outflow", f"Amount ({curr})", "Week", y_tozero=True)
                        st.caption(f"Post-Horizon Accounts Payable due after Week {int(data['horizon'])}: {c_sym}{float(opt.get('post_horizon_payables', 0.0)):,.2f}.")
            st.subheader("MILP Procurement Order Schedule")
            schedule_rows = _build_schedule_rows(opt, data, start_week=1)
            _df(schedule_rows)
            exp_c1, exp_c2, exp_c3 = st.columns(3)
            with exp_c1:
                st.download_button("Export MILP Order Schedule (CSV)", data=_to_csv_bytes(schedule_rows), file_name="milp_order_schedule.csv", mime="text/csv")
            with exp_c2:
                st.download_button("Export Weekly Warehouse & Inventory (CSV)", data=_to_csv_bytes(wh_inv_rows), file_name="milp_warehouse_inventory.csv", mime="text/csv")
            with exp_c3:
                st.download_button("Export Procurement Plan (.xlsx)", data=_cached_procurement_excel_bytes(data, base, opt, schedule_rows, wh_inv_rows), file_name="milp_procurement_plan.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
            st.subheader("Interactive Planner Overrides (Human-in-the-Loop)")
            st.caption("Lock, adjust, or add manual PO commitments below and re-optimize to quantify the exact Cost of Override.")
            sup_id_opts = [s["id"] for s in data["suppliers"]]
            sku_id_opts = [s["id"] for s in data["skus"]]
            default_ov_rows = [
                {
                    "Active": False,
                    "Order Week": int(str(r["Order Week"]).replace("Wk ", "")),
                    "Supplier ID": str(r["Supplier"]).split(" ")[0],
                    "SKU ID": str(r["SKU"]),
                    "Mode": "exact",
                    "Override Qty": float(r["Quantity"]),
                }
                for r in schedule_rows[:6]
            ]
            if not default_ov_rows and sup_id_opts and sku_id_opts:
                default_ov_rows = [{"Active": False, "Order Week": 1, "Supplier ID": sup_id_opts[0], "SKU ID": sku_id_opts[0], "Mode": "exact", "Override Qty": 0.0}]
            ov_df = st.data_editor(
                pd.DataFrame(default_ov_rows),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                key=f"po_override_editor_{data_key_suffix}",
                column_config={
                    "Active": st.column_config.CheckboxColumn("Active", default=True),
                    "Order Week": st.column_config.NumberColumn("Order Week", min_value=1, max_value=int(data["horizon"]), step=1, format="%d"),
                    "Supplier ID": st.column_config.SelectboxColumn("Supplier ID", options=sup_id_opts, required=True),
                    "SKU ID": st.column_config.SelectboxColumn("SKU ID", options=sku_id_opts, required=True),
                    "Mode": st.column_config.SelectboxColumn("Mode", options=["exact", "min", "max"], required=True),
                    "Override Qty": st.column_config.NumberColumn("Override Qty", min_value=0.0, step=1.0, format="%.2f"),
                },
            )
            ov_b1, ov_b2 = st.columns([1, 1])
            with ov_b1:
                run_ov_clicked = st.button("Re-Optimize Around Overrides", type="primary", key="btn_run_po_override")
            with ov_b2:
                if st.session_state.get("po_override_result") is not None and st.button("Reset Overrides", key="btn_reset_po_override"):
                    st.session_state.pop("po_override_result", None)
            if run_ov_clicked:
                active_ov_list = []
                for _, row in ov_df.iterrows():
                    if bool(row.get("Active")) and pd.notna(row.get("Order Week")) and pd.notna(row.get("Override Qty")):
                        active_ov_list.append({
                            "supplier_id": str(row["Supplier ID"]),
                            "sku_id": str(row["SKU ID"]),
                            "week": int(row["Order Week"]),
                            "mode": str(row["Mode"]),
                            "qty": float(row["Override Qty"]),
                        })
                if not active_ov_list:
                    st.info("Check at least one 'Active' row in the override table before re-optimizing.")
                else:
                    ov_data = dict(data)
                    ov_data["po_overrides"] = active_ov_list
                    with st.spinner("Re-optimizing MILP around planner overrides..."):
                        ov_res = solve_milp(ov_data, mip_rel_gap=mip_rel_gap, time_limit=30.0, use_cache=False, pack_mode=pair_pack_mode)
                    st.session_state["po_override_result"] = {"data": ov_data, "res": ov_res, "count": len(active_ov_list), "scenario_sig": scenario_sig}
            ov_state, ov_stale = _resolve_po_override_state(st.session_state.get("po_override_result"), scenario_sig)
            if ov_stale:
                st.session_state.pop("po_override_result", None)
                st.info("Sidebar scenario or policy parameters changed; click 'Re-Optimize Around Overrides' to refresh override impact.")
            if ov_state is not None:
                ov_res, ov_data = ov_state["res"], ov_state["data"]
                if not ov_res.get("success"):
                    st.error(f"Overridden MILP is infeasible: {ov_res.get('message', 'Unknown error')}")
                    st.warning("Likely binding bottleneck(s): " + "; ".join(diagnose_infeasibility(ov_data)))
                else:
                    imp = compute_override_impact(opt, ov_res)
                    om1, om2, om3 = st.columns(3)
                    om1.metric("Cost of Override", f"{imp['cost_of_override']:+,.2f} {curr}", delta=f"{imp['cost_of_override_pct']:+.2f}% vs. Unconstrained MILP", delta_color="inverse")
                    om2.metric("Override On-Time Fill Rate", f"{ov_res['fill_rate'] * 100:.2f}%", delta=f"{imp['fill_rate_diff_pp']:+.2f} pp vs. Unconstrained")
                    om3.metric("Override Total Orders", f"{ov_res['total_orders']}", delta=f"{imp['orders_diff']:+d} vs. Unconstrained ({opt['total_orders']})", delta_color="inverse")
                    _df([
                        {"Impact Dimension": f"Purchase Cost Delta ({curr})", "Delta": round(imp["purchase_diff"], 2)},
                        {"Impact Dimension": f"Fixed Order Cost Delta ({curr})", "Delta": round(imp["fixed_diff"], 2)},
                        {"Impact Dimension": f"Holding Cost Delta ({curr})", "Delta": round(imp["holding_diff"], 2)},
                        {"Impact Dimension": f"Backorder + Safety Penalty Delta ({curr})", "Delta": round(imp["backorder_diff"] + imp["safety_diff"], 2)},
                        {"Impact Dimension": f"Peak Warehouse Delta ({vol_u})", "Delta": round(imp["peak_wh_diff"], 2)},
                        {"Impact Dimension": f"Avg. Working Capital Delta ({curr})", "Delta": round(imp["working_capital_diff"], 2)},
                    ])
                    ov_sched = _build_schedule_rows(ov_res, ov_data, start_week=1)
                    _df(ov_sched)
                    ov_w_max = float(ov_data["warehouse_capacity"])
                    ov_wh_rows = [{"Week": f"Wk {t + 1}", f"MILP Warehouse ({vol_u})": round(float(ov_res["warehouse_usage"][t]), 2), f"Capacity ({vol_u})": round(ov_w_max, 2), "Utilization (%)": round(float(ov_res["warehouse_usage"][t]) / ov_w_max * 100.0, 2) if ov_w_max > 0 else 0.0} for t in range(int(ov_data["horizon"]))]
                    st.download_button("Export Overridden Plan (.xlsx)", data=_cached_procurement_excel_bytes(ov_data, base, ov_res, ov_sched, ov_wh_rows), file_name="milp_overridden_plan.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with tab3:
        st.markdown("Run the full Phase 4 resilience & sensitivity suite on the active base dataset & policy settings (Supply Disruption, Peak Demand Surge, Safety Stock Trade-Off Curve, and Fixed Order Cost Monotonicity).")
        if st.button("Run Stress-Test & Trade-Off Suite", type="primary"):
            st.session_state["stress_suite_ready"] = True
        if st.session_state.get("stress_suite_ready", False):
            with st.spinner("Running full stress-test and trade-off suite..."):
                suite = cached_stress_suite(json_bytes, mip_gap=0.001, w_max=w_max, **pol_kw)
            st.caption("Stress-Test suite runs at 0.1% MIP gap (1e-3) for responsive scenario comparison, matching README benchmarks.")
            dis, surge, t_df, mono = suite["disruption"], suite["surge"], pd.DataFrame(suite["tradeoff"]), suite["monotonicity"]
            st.subheader("1. Disruption & Demand Surge Resilience")
            sup0_id = active_base_data["suppliers"][0]["id"] if active_base_data.get("suppliers") else "SUP-1"
            _df([{"Scenario": lbl, f"Baseline Cost ({curr})": round(r["baseline"]["total_cost"], 2), f"MILP Cost ({curr})": round(r["milp"]["total_cost"], 2), f"Savings ({curr})": round(r["savings"], 2), "Savings (%)": round(r["savings_pct"], 2) if r["savings_pct"] is not None else None, "MILP On-Time Fill Rate (FIFO, %)": round(r["milp"]["fill_rate"] * 100.0, 2), "MILP Orders": r["milp"]["total_orders"], "Optimal": "Yes" if r["milp"].get("optimal", True) else "Suboptimal"} if r.get("success", r["milp"].get("success")) else {"Scenario": lbl, f"Baseline Cost ({curr})": None, f"MILP Cost ({curr})": None, f"Savings ({curr})": None, "Savings (%)": None, "MILP On-Time Fill Rate (FIFO, %)": None, "MILP Orders": None, "Optimal": "Failed"} for lbl, r in [(f"Supply Disruption (-50% {sup0_id}, Wk 5-7)", dis), ("Peak Demand Surge (+25%, Wk 9-12)", surge)]])
            st.subheader("2. Safety Stock vs. Total Cost & On-Time Fill Rate (FIFO) Trade-Off")
            t_ok = t_df[t_df["success"] == True] if "success" in t_df.columns else t_df
            fig_trade = make_subplots(specs=[[{"secondary_y": True}]])
            fig_trade.add_trace(go.Scatter(x=t_ok["safety_multiplier"], y=t_ok["total_cost"], name=f"Total Cost ({curr})", mode="lines+markers", line=dict(color="#0f766e", width=3)), secondary_y=False)
            if "operating_cost" in t_ok.columns:
                fig_trade.add_trace(go.Scatter(x=t_ok["safety_multiplier"], y=t_ok["operating_cost"], name="Operating Cost (excl. SS Penalty)", mode="lines+markers", line=dict(color="#64748b", width=2, dash="dot")), secondary_y=False)
            fig_trade.add_trace(go.Scatter(x=t_ok["safety_multiplier"], y=t_ok["fill_rate"] * 100.0, name="On-Time Fill Rate (FIFO, %)", mode="lines+markers", line=dict(color="#2563eb", width=3, dash="dash")), secondary_y=True)
            fig_trade.update_yaxes(title_text=f"Cost ({curr})", secondary_y=False)
            fig_trade.update_yaxes(title_text="On-Time Fill Rate (FIFO, %)", secondary_y=True)
            _chart(fig_trade, "Service Level vs. Cost Trade-Off Curve", f"Cost ({curr})", "Safety Stock Multiplier", r_margin=40)
            st.subheader("3. Fixed Ordering Cost Monotonicity")
            pts = mono.get("points") or [{"scale": 0.5, "res": mono["low"]}, {"scale": 2.0, "res": mono["high"]}]
            _df([{"Fixed Cost Regime": f"{pt['scale']:.1f}x Fixed Order Cost", "Optimal Orders": r["total_orders"] if ok_m else None, f"Total Cost ({curr})": round(r["total_cost"], 2) if ok_m else None, f"Holding Cost ({curr})": round(r["holding_cost"], 2) if ok_m else None, "Status": "Optimal" if ok_m and r.get("optimal", True) else ("Suboptimal" if ok_m else "Failed")} for pt in pts for r in [pt["res"]] for ok_m in [bool(r.get("success"))]])
            if "monotone_ok" in mono:
                st.caption(f"Monotonicity check (non-increasing order count as fixed cost rises): {'Passed' if mono['monotone_ok'] else 'Not strictly monotone / suboptimal'}.")
            st.subheader("4. Pareto Frontier: Total Cost vs. Minimum Fill Rate (with Knee Point)")
            pareto = cached_fill_rate_pareto(json_bytes, mip_gap=0.001, w_max=w_max, **pol_kw)
            p_pts = [pt for pt in pareto.get("points", []) if pt.get("success")]
            if p_pts:
                fig_par = go.Figure()
                fig_par.add_trace(go.Scatter(x=[pt["fill_rate"] * 100.0 for pt in p_pts], y=[pt["total_cost"] for pt in p_pts], mode="lines+markers", name="Pareto Frontier", line=dict(color="#0f766e", width=3)))
                k_idx = pareto.get("knee_index")
                if k_idx is not None and 0 <= k_idx < len(pareto["points"]) and pareto["points"][k_idx].get("success"):
                    kp = pareto["points"][k_idx]
                    fig_par.add_trace(go.Scatter(x=[kp["fill_rate"] * 100.0], y=[kp["total_cost"]], mode="markers+text", name="Knee Point", text=[f"Knee ({kp['fill_rate']*100:.2f}%, {c_sym}{kp['total_cost']:,.0f})"], textposition="top left", marker=dict(color="#dc2626", size=14, symbol="star")))
                _chart(fig_par, "Pareto Frontier: Total Cost vs. On-Time Fill Rate", f"Total Cost ({curr})", "On-Time Fill Rate (FIFO, %)")
                _df([
                    {
                        "Min Fill Rate Target (%)": round(pt["min_fill_rate_target"] * 100.0, 2),
                        "Realized Fill Rate (%)": round(pt["fill_rate"] * 100.0, 2),
                        f"Total Cost ({curr})": round(pt["total_cost"], 2),
                        "Orders": pt["total_orders"],
                        f"Peak Warehouse ({vol_u})": round(pt["peak_warehouse"], 2),
                        "Knee Point": "Yes" if pareto.get("knee_index") == idx else "",
                    }
                    for idx, pt in enumerate(pareto["points"]) if pt.get("success")
                ])

    with tab4:
        st.markdown("End-to-end **Demand-to-Procurement** workflow on historical retail sales: group SKUs by demand profile, forecast upcoming demand, and generate an actionable SKU-level procurement plan (Backtest or Live Future mode).")
        with st.expander("Custom Historical Demand Data (CSV)", expanded=False):
            uploaded_csv = st.file_uploader("Upload Retail History CSV", type=["csv"])
            st.download_button("Download Sample CSV", data=HISTORY_PATH.read_bytes(), file_name=HISTORY_PATH.name, mime="text/csv")
            st.download_button("Download CSV Template", data="sku_id,category,week_start_date,demand,unit_price,is_promo,is_holiday\nSKU-A,Electronics,2024-01-01,120,25.50,0,0\nSKU-A,Electronics,2024-01-08,135,25.50,1,0\n", file_name="retail_history_template.csv", mime="text/csv")
            scale_to_base = st.checkbox("Scale cluster demand to warehouse capacity", value=True)
            st.caption("Target enterprise profile: mid-sized omnichannel distributor aggregating 50-500 granular SKUs into 6-15 strategic clusters on a weekly 12-week S&OP cycle. Keep enabled for the UCI benchmark unless uploading a matching enterprise network JSON.")
            strict_future_exog = st.checkbox("Strict Future Exog (No Future Price Look-Ahead)", value=True)
            auto_clean_csv = st.checkbox("Auto-clean dirty CSV (clamp negative returns to 0 & impute missing values)", value=False)
            enforce_sku_lot_rules = st.checkbox("Enforce SKU MOQ / Pack-Size Consolidation", value=False, help="Rounds SKU allocations to pack multiples and consolidates sub-MOQ lines into higher-weight SKUs within the cluster.")
        planning_mode = st.radio("Planning Mode", options=["Backtest Evaluation (Holdout)", "Live Future Forecast & Plan"], horizontal=True, index=0)
        min_req_weeks = 24 if planning_mode == "Live Future Forecast & Plan" else int(active_base_data["horizon"]) + 24
        csv_bytes, csv_valid = b"", True
        if uploaded_csv is not None:
            csv_bytes = uploaded_csv.getvalue()
            if auto_clean_csv:
                raw_csv_df = _load_csv_bytes_df(csv_bytes)
                clean_tw = None if planning_mode == "Live Future Forecast & Plan" else _infer_clean_train_weeks(raw_csv_df, int(active_base_data["horizon"]))
                cleaned_csv_df, clean_stats = clean_retail_history_df(raw_csv_df, train_weeks=clean_tw)
                ok_csv, msg_csv = validate_retail_history(cleaned_csv_df, min_skus=len(active_base_data["skus"]), min_weeks=min_req_weeks)
                if not ok_csv:
                    st.error(msg_csv)
                    csv_valid = False
                else:
                    parsed_csv = cleaned_csv_df
                    st.info(f"CSV auto-cleaned: clamped_negative={clean_stats['clamped_negative_rows']}, imputed_prices={clean_stats['imputed_price_rows']}, merged_duplicates={clean_stats['dedup_merged_rows']}, dropped_invalid={clean_stats['dropped_rows']}.")
            else:
                ok_csv, parsed_csv = _parse_csv_upload(csv_bytes, min_skus=len(active_base_data["skus"]), min_weeks=min_req_weeks)
                if not ok_csv:
                    st.error(parsed_csv)
                    csv_valid = False
            if csv_valid:
                audit_tw = None if planning_mode == "Live Future Forecast & Plan" else max(1, int(parsed_csv["week"].max() - parsed_csv["week"].min() + 1) - int(active_base_data["horizon"]))
                data_warnings = audit_retail_history(parsed_csv, train_weeks=audit_tw)
                if data_warnings:
                    with st.expander(f"Data Quality Audit ({len(data_warnings)} notice{'s' if len(data_warnings) != 1 else ''})", expanded=False):
                        st.caption("Informational audit only — the pipeline handles these anomalies automatically (down-weighting closed/zero-demand weeks, using median-based outlier-resistant pricing, and excluding cold-start SKUs from clustering).")
                        for warn_msg in data_warnings:
                            st.markdown(f"- {warn_msg}")
        pto_col1, pto_col2, pto_col3 = st.columns([2, 1, 1])
        with pto_col1:
            service_alpha = st.slider("Target Service Level (alpha)", 0.85, 0.99, 0.95, 0.01)
        with pto_col2:
            tab4_gap = st.selectbox("Tab 4 MILP Gap", options=[0.005, 0.01, 0.001, 0.0001], index=0, format_func=lambda g: f"{g:.4f} ({'Cached Default' if g == 0.005 else ('Fast Uncached' if g == 0.01 else 'Tighter')})")
        with pto_col3:
            st.write("")
            if st.button("Run Predict-then-Optimize Pipeline", type="primary"):
                st.session_state["pto_ready"] = True
        live_wh_buf_pct = 0
        rh_cost_aware_shift, rh_wh_buf_pct, rh_time_limit = True, 15, 4.0
        if planning_mode == "Live Future Forecast & Plan":
            live_wh_buf_pct = st.slider("Live Warehouse Capacity Buffer (%)", min_value=0, max_value=20, value=0, step=5, help="Reserves warehouse capacity headroom in Live Mode to absorb +/-20% demand forecast error.")
        else:
            with st.expander("Rolling-Horizon Tuning (Optional)", expanded=False):
                rh_cost_aware_shift = st.checkbox("Rolling-Horizon Cost-Aware Demand Shift", value=True, help="Applies newsvendor quantile demand shift before weekly re-optimization (preserves >95% Fill Rate; disable to prioritize lower cost and tighter warehouse headroom).")
                rh_wh_buf_pct = st.slider("Rolling-Horizon Warehouse Capacity Buffer (%)", min_value=0, max_value=20, value=15, step=5, help="Reserves warehouse capacity headroom during weekly rolling-horizon re-optimization (default 15%).")
                rh_time_limit = st.slider("RH Weekly Time Limit (s)", min_value=2.0, max_value=15.0, value=4.0, step=1.0, help="Per-week solver time budget for Rolling-Horizon re-optimization (default 4.0s; increase to 8-15s for tighter optimality gaps on complex or case-pack datasets).")
            st.caption(f"Rolling-Horizon subproblems enforce a minimum 1.5% MIP gap and {rh_time_limit:.0f}s/week time cap (configurable in Rolling-Horizon Tuning); Backtest assumes scheduled promo/holiday calendar flags are known in advance (strict_future_exog masks future price changes).")
        custom_scale_warn = get_custom_csv_scale_warning(uploaded_csv is not None and csv_valid, bool(json_bytes), scale_to_base, float(live_wh_buf_pct) / 100.0)
        if custom_scale_warn:
            st.warning(custom_scale_warn)
        if st.session_state.get("pto_ready", False) and csv_valid:
            if planning_mode == "Backtest Evaluation (Holdout)":
                with st.spinner("Running 3-layer ML + MILP backtest pipeline..."):
                    pto_res = cached_pto_pipeline(service_level=float(service_alpha), mip_rel_gap=float(tab4_gap), scale_to_base=scale_to_base, strict_future_exog=strict_future_exog, csv_bytes=csv_bytes, json_bytes=json_bytes, w_max=w_max, auto_clean_csv=auto_clean_csv, enforce_sku_lot_rules=enforce_sku_lot_rules, warehouse_buffer_pct=float(rh_wh_buf_pct) / 100.0, add_cost_aware_shift=rh_cost_aware_shift, pack_mode=pto_pack_mode, rh_time_limit=float(rh_time_limit), **pol_kw)
                if not pto_res.get("success", True):
                    _render_solver_error("Predict-then-Optimize solver error", pto_res)
                else:
                    for sw in pto_res.get("scale_warnings", []):
                        st.warning(sw)
                    seg, fc, pto_base, pto_opt, pto_oracle = pto_res["segmentation"], pto_res["forecasting"], pto_res["baseline_on_actual"], pto_res["pto_on_actual"], pto_res["oracle_on_actual"]
                    st.subheader("Demand Forecast vs. Actual")
                    start_wk = int(pto_res.get("train_weeks", 92)) + 1
                    horizon_bt = int(pto_res.get("horizon", 12))
                    _plot_tab4_forecast(fc, start_wk, horizon_bt, f"Inspect Forecast vs. Actual (Test Weeks {start_wk}-{start_wk + horizon_bt - 1})", "{sku}: {horizon}-Week Out-of-Sample Forecast vs. Actual Demand", service_alpha, "forecasts", "ML Forecast", "actuals", "Actual Demand", second_dash="dash")
                    st.subheader("Realized Financial & Service Performance")
                    pto_rh = pto_res.get("rolling_pto_on_actual")
                    all_feas_keys = ("warehouse_ok", "peak_receipt_ok", "supplier_cap_ok", "moq_ok", "end_inv_ok", "budget_ok", "cash_outflow_ok", "supplier_share_ok", "overrides_ok", "pack_ok", "fill_rate_ok")
                    feas_checks = [("Predict-then-Optimize (Open-Loop)", pto_opt, pto_res.get("pto_feasible", True)), ("Order-up-to Baseline", pto_base, pto_res.get("baseline_feasible", True))]
                    for label_f, plan_f, flag_f in feas_checks:
                        if not flag_f:
                            st.warning(f"{label_f} violated realized constraints on actual demand: {', '.join(k for k in all_feas_keys if not plan_f.get(k, True))}.")
                    if pto_rh is not None:
                        rh_op_ok = bool(pto_res.get("rolling_pto_operational_feasible", is_operational_feasible(pto_rh)))
                        rh_wh_ok = bool(pto_res.get("rolling_pto_warehouse_ok", pto_rh.get("warehouse_ok", True)))
                        rh_end_ok = bool(pto_res.get("rolling_pto_end_inv_ok", pto_rh.get("end_inv_ok", True)))
                        if not pto_res.get("rolling_pto_feasible", True):
                            if rh_op_ok:
                                st.info("Rolling-Horizon Cost-Aware PTO is Operationally Feasible on actual demand (`warehouse_ok`, `fill_rate_ok`, and all active supply/budget/pack constraints satisfied); only the end-of-horizon safety target (`end_inv_ok`) was missed due to final-week forecast error.")
                            else:
                                st.warning(f"Rolling-Horizon Cost-Aware PTO violated realized constraints on actual demand: {', '.join(k for k in all_feas_keys if not pto_rh.get(k, True))}.")
                    if pto_res.get("rh_failed_weeks"):
                        rh_fail_hint = " Consider uploading a matching Supply Chain JSON (and disabling scaling) or using Live Warehouse Capacity Buffer (10%)." if scale_to_base else ""
                        fb_wks = pto_res.get("rh_fallback_weeks", [])
                        fb_msg = f" Heuristic Order-up-to fallback committed in week(s): {fb_wks}." if fb_wks else " Zero order quantities were committed for those week(s)."
                        st.warning(f"Rolling-Horizon subproblem failed to solve in week(s): {pto_res['rh_failed_weeks']}.{fb_msg}{rh_fail_hint}")
                    if pto_res.get("rh_weekly_solve_times"):
                        max_t = float(pto_res.get("rh_max_weekly_solve_time_sec", 0.0))
                        max_g = pto_res.get("rh_max_weekly_achieved_gap")
                        gap_txt = f"{max_g * 100:.3f}%" if max_g is not None else "N/A"
                        st.caption(f"Rolling-Horizon solver SLA: max weekly solve time = {max_t:.3f}s, max achieved MIP gap = {gap_txt}.")
                        if pto_rh is not None:
                            st.caption(f"Rolling-Horizon Feasibility Breakdown: Operational = {'Pass' if rh_op_ok else 'Fail'} | Warehouse = {'Pass' if rh_wh_ok else 'Fail'} | End-of-Horizon Safety = {'Pass' if rh_end_ok else 'Fail'}.")
                    pto_sav = pto_res["savings_vs_baseline"]
                    if pto_rh is not None:
                        rh_sav = pto_res["rolling_savings_vs_baseline"]
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Open-Loop PTO Cost", f"{c_sym}{pto_opt['total_cost']:,.2f}", delta=f"{'-' if pto_sav >= 0 else '+'}{c_sym}{abs(pto_sav):,.2f} ({pto_res['savings_vs_baseline_pct']:.2f}% vs. Baseline)", delta_color="inverse")
                        m2.metric("Rolling-Horizon PTO Cost", f"{c_sym}{pto_rh['total_cost']:,.2f}", delta=f"{'-' if rh_sav >= 0 else '+'}{c_sym}{abs(rh_sav):,.2f} ({pto_res['rolling_savings_vs_baseline_pct']:.2f}% vs. Baseline)", delta_color="inverse")
                        m3.metric("Perfect Foresight Oracle Cost", f"{c_sym}{pto_oracle['total_cost']:,.2f}", delta=f"RH VPI Regret: +{c_sym}{pto_res['rolling_vpi_regret']:,.2f} ({pto_res['rolling_vpi_regret_pct']:.2f}%)", delta_color="off")
                        m4.metric("Realized On-Time Fill Rate (FIFO, RH-PTO)", f"{pto_rh['fill_rate'] * 100:.2f}%", delta=f"Open-Loop: {pto_opt['fill_rate'] * 100:.2f}% | Ord: {pto_rh['total_orders']} vs. {pto_opt['total_orders']}", delta_color="off")
                    else:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Predict-then-Optimize Cost", f"{c_sym}{pto_opt['total_cost']:,.2f}", delta=f"{'-' if pto_sav >= 0 else '+'}{c_sym}{abs(pto_sav):,.2f} ({pto_res['savings_vs_baseline_pct']:.2f}% vs. Baseline)", delta_color="inverse")
                        m2.metric("Perfect Foresight Oracle Cost", f"{c_sym}{pto_oracle['total_cost']:,.2f}", delta=f"VPI Regret: +{c_sym}{pto_res['vpi_regret']:,.2f} ({pto_res['vpi_regret_pct']:.2f}%)", delta_color="off")
                        m3.metric("Realized On-Time Fill Rate (FIFO, PTO)", f"{pto_opt['fill_rate'] * 100:.2f}%", delta=f"Orders: {pto_opt['total_orders']} vs. Baseline {pto_base['total_orders']}", delta_color="off")
                    strategy_rows = [("Order-up-to Baseline (Forecast -> Actual)", pto_base)]
                    if pto_res.get("rolling_baseline_on_actual") is not None:
                        strategy_rows.append(("Rolling-Horizon Order-up-to Baseline (Re-Opt -> Actual)", pto_res["rolling_baseline_on_actual"]))
                    if pto_res.get("rolling_silver_meal_on_actual") is not None:
                        strategy_rows.append(("Rolling-Horizon Silver-Meal Baseline (Re-Opt -> Actual)", pto_res["rolling_silver_meal_on_actual"]))
                    strategy_rows.append(("Predict-then-Optimize (Open-Loop: ML -> MILP -> Actual)", pto_opt))
                    if pto_rh is not None:
                        strategy_rows.append(("Rolling-Horizon Cost-Aware PTO (Re-Opt -> Actual)", pto_rh))
                    strategy_rows.append(("Perfect Foresight Oracle (Actual -> MILP)", pto_oracle))
                    strat_summary_rows = [{"Strategy": lbl, f"Total Cost ({curr})": round(r["total_cost"], 2), f"Purchase ({curr})": round(r["purchase_cost"], 2), f"Fixed Order ({curr})": round(r["fixed_order_cost"], 2), f"Holding ({curr})": round(r["holding_cost"], 2), f"Backorder + SS Penalty ({curr})": round(r["backorder_cost"] + r["safety_stock_penalty"], 2), "On-Time Fill Rate (FIFO, %)": round(r["fill_rate"] * 100.0, 2), "Orders": r["total_orders"], "Feasible (Actual)": "Yes" if is_plan_feasible(r) else "No", "Operational Feasible": "Yes" if is_operational_feasible(r) else "No", "Warehouse OK": "Yes" if r.get("warehouse_ok", True) else "No", "End-Inv OK": "Yes" if r.get("end_inv_ok", True) else "No"} for lbl, r in strategy_rows]
                    _df(strat_summary_rows)
                    if "disaggregated_orders_df" in pto_res:
                        st.subheader("Actionable SKU-Level PO Schedule (Rolling-Horizon)")
                        if pto_res.get("order_mode") == "scaled_demo":
                            st.warning(SCALED_DEMO_MSG)
                        dis_df = pto_res["disaggregated_orders_df"]
                        if "MOQ / Pack Advisory" in dis_df.columns:
                            flagged = int((dis_df["MOQ / Pack Advisory"] != "OK").sum())
                            st.caption(f"SKU disaggregation compliance: {len(dis_df) - flagged}/{len(dis_df)} lines satisfy cluster MOQ/pack checks; {flagged} line(s) flagged for planner review.")
                        if "Margin Warning" in dis_df.columns:
                            neg_margin = int(dis_df["Margin Warning"].astype(str).str.startswith("Negative Margin").sum())
                            if neg_margin > 0:
                                st.warning(f"Negative-margin SKU alert: {neg_margin} PO line(s) have Est Unit Cost > Median Retail Price. Review pricing or promotion terms before committing POs.")
                        _df(dis_df)
                        bt_d1, bt_d2 = st.columns(2)
                        with bt_d1:
                            st.download_button("Export Disaggregated SKU PO Schedule (CSV)", data=_to_csv_bytes(pto_res["disaggregated_orders_df"]), file_name="disaggregated_sku_po_schedule_backtest.csv", mime="text/csv")
                        with bt_d2:
                            st.download_button("Export SKU-Level PO Plan (.xlsx)", data=_cached_tab4_excel_bytes(strat_summary_rows, pto_res["disaggregated_orders_df"]), file_name="tab4_backtest_sku_po_plan.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    _render_tab4_tech_details(seg, fc, c_sym, f"**SKU Segmentation (PCA 2D Explained Variance: {seg['pca_explained_variance'] * 100:.2f}%)**", "sku_cluster_assignments.csv", "cluster_forecast_metrics.csv", "Export SKU Cluster Assignments (CSV)", "Export Forecast Metrics (CSV)", "**Per-SKU Forecast Bias & Realized Penalty Breakdown**", pto_res.get("sku_breakdown_df"))
            else:
                with st.spinner("Running Live Future Forecast & Procurement Plan..."):
                    live_res = cached_live_plan(service_level=float(service_alpha), mip_rel_gap=float(tab4_gap), scale_to_base=scale_to_base, strict_future_exog=strict_future_exog, csv_bytes=csv_bytes, json_bytes=json_bytes, w_max=w_max, auto_clean_csv=auto_clean_csv, warehouse_buffer_pct=float(live_wh_buf_pct) / 100.0, enforce_sku_lot_rules=enforce_sku_lot_rules, pack_mode=live_pack_mode, **pol_kw)
                if not live_res.get("success", True):
                    _render_solver_error("Live Planning solver error", live_res)
                else:
                    for lw in live_res.get("warnings", []):
                        st.info(f"Live Forecast Notice: {lw}")
                    seg, fc, live_data, live_plan = live_res["segmentation"], live_res["forecasting"], live_res["live_data"], live_res["live_plan"]
                    st.subheader("Future Demand Forecast")
                    f_start = int(live_res["forecast_start_week"])
                    horizon_lv = int(live_res["horizon"])
                    _plot_tab4_forecast(fc, f_start, horizon_lv, f"Inspect Live Forecast (Future Weeks {f_start}-{f_start + horizon_lv - 1})", "{sku}: Future {horizon}-Week Demand Forecast", service_alpha, "forecasts", "Point Forecast", "cost_aware_forecasts", "Cost-Aware Plan Demand", first_dash="dash")
                    st.subheader("Recommended Future Procurement Plan")
                    st.info(f"Rolling-Horizon Execution Guide: Commit only **Week {f_start} (Frozen Wk 1)** purchase orders now; treat Weeks {f_start + 1}–{f_start + horizon_lv - 1} as tentative projections to re-optimize next week as actual demand arrives.")
                    lm1, lm2, lm3, lm4 = st.columns(4)
                    lm1.metric("Planned MILP Total Cost", f"{c_sym}{live_plan['total_cost']:,.2f}")
                    lm2.metric("Planned Orders (Lines / POs)", f"{live_plan['total_orders']} / {live_plan.get('total_po_shipments', live_plan['total_orders'])}")
                    lm3.metric("Planned Peak Warehouse", f"{live_plan['peak_warehouse']:,.1f} {vol_u}")
                    lm4.metric("Expected On-Time Fill Rate (FIFO)", f"{live_plan['fill_rate'] * 100:.2f}%")
                    low_live_fr_warn = get_low_fill_rate_warning(float(live_plan["fill_rate"]), use_end_safety, context="Live MILP")
                    if low_live_fr_warn:
                        st.warning(low_live_fr_warn)
                    _render_econ_warnings(live_data)
                    if live_res.get("order_mode") == "scaled_demo":
                        st.warning(SCALED_DEMO_MSG)
                    live_sched = _build_schedule_rows(live_plan, live_data, start_week=f_start)
                    dis_lv_df = live_res["disaggregated_orders_df"]
                    wk1_df = live_res.get("wk1_action_df")
                    if wk1_df is None:
                        wk1_df = dis_lv_df[dis_lv_df["Order Week"] == f"Wk {f_start}"].reset_index(drop=True)
                    st.markdown(f"#### Frozen Week {f_start} Actionable POs (Commit Now)")
                    wk1_spend = float(wk1_df["Est Purchase Spend"].sum()) if not wk1_df.empty else 0.0
                    st.caption(f"Wk {f_start} immediate commitment: {len(wk1_df)} SKU line(s), Est. Purchase Spend {c_sym}{wk1_spend:,.2f}.")
                    if "Margin Warning" in dis_lv_df.columns:
                        neg_wk1 = int(wk1_df["Margin Warning"].astype(str).str.startswith("Negative Margin").sum()) if (not wk1_df.empty and "Margin Warning" in wk1_df.columns) else 0
                        neg_all = int(dis_lv_df["Margin Warning"].astype(str).str.startswith("Negative Margin").sum())
                        if neg_wk1 > 0 or neg_all > 0:
                            st.warning(f"Negative-margin SKU alert: {neg_wk1} line(s) in Frozen Wk {f_start} ({neg_all} across full horizon) have Est Unit Cost > Median Retail Price. Review pricing or promotion terms before committing POs.")
                    _df(wk1_df)
                    st.markdown("#### Disaggregated SKU-Level PO Schedule (Full Horizon)")
                    _df(dis_lv_df)
                    ld1, ld2, ld3 = st.columns(3)
                    with ld1:
                        st.download_button("Export Live Cluster Schedule (CSV)", data=_to_csv_bytes(live_sched), file_name="live_cluster_po_schedule.csv", mime="text/csv")
                    with ld2:
                        st.download_button("Export Live SKU-Level PO Schedule (CSV)", data=_to_csv_bytes(live_res["disaggregated_orders_df"]), file_name="live_sku_po_schedule.csv", mime="text/csv")
                    with ld3:
                        live_summary = [{"Metric": "Planned MILP Total Cost", "Value": round(live_plan["total_cost"], 2)}, {"Metric": "Planned Orders", "Value": int(live_plan["total_orders"])}, {"Metric": f"Planned Peak Warehouse ({vol_u})", "Value": round(live_plan["peak_warehouse"], 2)}, {"Metric": "Expected On-Time Fill Rate (FIFO, %)", "Value": round(live_plan["fill_rate"] * 100.0, 2)}]
                        st.download_button("Export Live SKU PO Plan (.xlsx)", data=_cached_tab4_excel_bytes(live_summary, live_res["disaggregated_orders_df"]), file_name="tab4_live_sku_po_plan.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    _render_tab4_tech_details(seg, fc, c_sym, f"**Full-History SKU Segmentation ({live_res['train_weeks']} Weeks, PCA 2D Var: {seg['pca_explained_variance'] * 100:.2f}%)**", "live_sku_clusters.csv", "live_forecast_metrics.csv", "Export Live SKU Clusters (CSV)", "Export Live Forecast Metrics (CSV)", "**Cluster-Level Procurement Schedule**", live_sched)

if __name__ == "__main__":
    import sys

    if "--rebuild-cache" in sys.argv:
        c = build_precomputed_cache()
        print("CACHE_KEYS:", sorted(c.keys()))
        print("PARETO_KNEE:", c["pareto_default"]["knee_index"])
    else:
        main()
