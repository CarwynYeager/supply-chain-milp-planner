import copy
import json
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "supply_chain_dataset.json"
SAFETY_PENALTY_MULT = 3.0
VALID_PACK_MODES = ("strict_milp", "relaxed_round", "auto")
RECOMMENDED_MAX_DIRECT_SKUS = 60
RECOMMENDED_MAX_BINARY_VARS = 2000
_SOLVE_CACHE: dict[tuple[str, float, bool, str], dict] = {}
_CACHE_LOCK = threading.Lock()


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))


def _nonneg_list(seq: object, min_len: int = 0) -> bool:
    return isinstance(seq, list) and len(seq) >= min_len and all(_is_num(v) and float(v) >= 0 for v in seq)


def _clone(res: dict) -> dict:
    return {k: (v.copy() if isinstance(v, (np.ndarray, list, dict)) else v) for k, v in res.items()}


def _fail(status: int, message: str, dt: float) -> dict:
    return {"success": False, "optimal": False, "status": status, "message": message, "solve_time_sec": float(dt), **{k: None for k in ("total_cost", "fill_rate", "total_orders", "peak_warehouse", "holding_cost", "safety_stock_penalty", "avg_working_capital", "avg_wos", "inventory_turnover", "sku_fill_rates", "sku_stockout_weeks", "supplier_capacity_util", "supplier_weekly_util", "weekly_cash_outflow", "post_horizon_payables", "achieved_gap")}}


def load_sc_data(path: Path = DATA_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_sc_data(data: dict, min_horizon: int = 2, allow_init_over_capacity: bool = False) -> tuple[bool, str]:
    if not isinstance(data, dict) or any(k not in data for k in ("horizon", "warehouse_capacity", "suppliers", "skus")):
        return False, "JSON must be an object with horizon, warehouse_capacity, suppliers, and skus."
    if not _is_int(data["horizon"]) or not _is_num(data["warehouse_capacity"]) or int(data["horizon"]) < min_horizon or float(data["warehouse_capacity"]) <= 0:
        return False, f"'horizon' must be integer >= {min_horizon} and 'warehouse_capacity' must be > 0."
    for opt_b in ("joint_replenishment", "end_of_horizon_safety", "enforce_peak_receipt_cap", "integer_orders"):
        if opt_b in data and data[opt_b] is not None and not isinstance(data[opt_b], bool):
            return False, f"'{opt_b}' must be a boolean."
    for opt_pos in ("weekly_budget", "total_budget", "cash_outflow_budget"):
        if opt_pos in data and data[opt_pos] is not None and (not _is_num(data[opt_pos]) or float(data[opt_pos]) <= 0):
            return False, f"'{opt_pos}' must be a positive number."
    if "max_supplier_share" in data and data["max_supplier_share"] is not None and (not _is_num(data["max_supplier_share"]) or not (0.0 < float(data["max_supplier_share"]) <= 1.0)):
        return False, "'max_supplier_share' must be in (0.0, 1.0]."
    if "min_fill_rate" in data and data["min_fill_rate"] is not None and (not _is_num(data["min_fill_rate"]) or not (0.0 <= float(data["min_fill_rate"]) <= 1.0)):
        return False, "'min_fill_rate' must be between 0.0 and 1.0."
    horizon, w_cap, suppliers, skus = int(data["horizon"]), float(data["warehouse_capacity"]), data["suppliers"], data["skus"]
    if not isinstance(suppliers, list) or not suppliers or not isinstance(skus, list) or not skus:
        return False, "'suppliers' and 'skus' must be non-empty lists."

    sup_req = ("id", "name", "lead_time", "price_multiplier", "fixed_order_cost", "moq_multiplier", "weekly_capacity")
    sup_ids: set[str] = set()
    for sup in suppliers:
        if not isinstance(sup, dict) or any(k not in sup for k in sup_req):
            return False, f"Supplier missing required fields: {sup_req}."
        sid = str(sup["id"]).strip()
        if not sid or sid in sup_ids:
            return False, f"Duplicate or empty supplier id: '{sup['id']}'."
        sup_ids.add(sid)
        if not _is_int(sup["lead_time"]) or int(sup["lead_time"]) < 0 or not _is_num(sup["price_multiplier"]) or float(sup["price_multiplier"]) <= 0:
            return False, f"Supplier '{sid}' has invalid lead_time or price_multiplier."
        if any(not _is_num(sup[f]) or float(sup[f]) < 0 for f in ("fixed_order_cost", "moq_multiplier")) or not _nonneg_list(sup["weekly_capacity"], horizon):
            return False, f"Supplier '{sid}' has invalid costs, MOQ, or weekly_capacity."
        if "line_order_cost" in sup and sup["line_order_cost"] is not None and (not _is_num(sup["line_order_cost"]) or float(sup["line_order_cost"]) < 0):
            return False, f"Supplier '{sid}' has invalid line_order_cost."
        if "payment_terms_days" in sup and sup["payment_terms_days"] is not None and (not _is_num(sup["payment_terms_days"]) or float(sup["payment_terms_days"]) < 0):
            return False, f"Supplier '{sid}' has invalid payment_terms_days."

    sku_req = ("id", "name", "base_unit_cost", "holding_cost", "backorder_penalty", "volume", "safety_stock", "initial_inventory", "base_moq", "demand")
    sku_ids, init_vol = set(), 0.0
    for sku in skus:
        if not isinstance(sku, dict) or any(k not in sku for k in sku_req):
            return False, f"SKU missing required fields: {sku_req}."
        kid = str(sku["id"]).strip()
        if not kid or kid in sku_ids:
            return False, f"Duplicate or empty SKU id: '{sku['id']}'."
        sku_ids.add(kid)
        if any(not _is_num(sku[f]) or float(sku[f]) < 0 for f in sku_req[2:-1]) or not _nonneg_list(sku["demand"], horizon) or ("in_transit" in sku and not _nonneg_list(sku["in_transit"])):
            return False, f"SKU '{kid}' has invalid numeric fields, demand, or in_transit."
        if "pack_size" in sku and sku["pack_size"] is not None and (not _is_num(sku["pack_size"]) or float(sku["pack_size"]) <= 0):
            return False, f"SKU '{kid}' has invalid pack_size."
        if "initial_backorder" in sku and sku["initial_backorder"] is not None and (not _is_num(sku["initial_backorder"]) or float(sku["initial_backorder"]) < 0):
            return False, f"SKU '{kid}' has invalid initial_backorder."
        if float(sku["backorder_penalty"]) + 1e-9 < (SAFETY_PENALTY_MULT - 1.0) * float(sku["holding_cost"]):
            return False, f"SKU '{kid}' backorder_penalty must be >= {(SAFETY_PENALTY_MULT - 1.0):.1f} * holding_cost to prevent simultaneous inventory/backorder inflation."
        init_vol += float(sku["volume"]) * float(sku["initial_inventory"])
    if not allow_init_over_capacity and init_vol > w_cap + 1e-6:
        return False, f"Initial inventory volume ({init_vol:.2f}) exceeds warehouse_capacity ({w_cap:.2f})."
    if "po_overrides" in data and data["po_overrides"] is not None:
        overrides = data["po_overrides"]
        if not isinstance(overrides, list):
            return False, "'po_overrides' must be a list."
        seen_ov: set[tuple[str, str, int, str]] = set()
        for ov in overrides:
            if not isinstance(ov, dict) or any(k not in ov for k in ("supplier_id", "sku_id", "week", "mode", "qty")):
                return False, "Each po_override must contain supplier_id, sku_id, week, mode, and qty."
            sid, kid = str(ov["supplier_id"]).strip(), str(ov["sku_id"]).strip()
            if sid not in sup_ids or kid not in sku_ids:
                return False, f"po_override references unknown supplier '{sid}' or SKU '{kid}'."
            if not _is_int(ov["week"]) or not (1 <= int(ov["week"]) <= horizon):
                return False, f"po_override week must be an integer in 1..{horizon}."
            mode = str(ov["mode"]).strip()
            if mode not in ("exact", "min", "max"):
                return False, f"po_override mode must be 'exact', 'min', or 'max', got '{mode}'."
            if not _is_num(ov["qty"]) or float(ov["qty"]) < 0.0:
                return False, "po_override qty must be a finite number >= 0."
            ov_key = (sid, kid, int(ov["week"]), mode)
            if ov_key in seen_ov:
                return False, f"Duplicate po_override entry for {ov_key}."
            seen_ov.add(ov_key)
    return True, ""


def extract_arrays(data: dict) -> dict:
    T, suppliers, skus = int(data["horizon"]), data["suppliers"], data["skus"]
    S, N = len(suppliers), len(skus)
    in_transit = np.zeros((N, T), dtype=float)
    for i, sku in enumerate(skus):
        if it := sku.get("in_transit", []):
            m = min(len(it), T)
            in_transit[i, :m] = np.asarray(it[:m], dtype=float)
    sup_idx_map = {str(s["id"]).strip(): s_idx for s_idx, s in enumerate(suppliers)}
    sku_idx_map = {str(k["id"]).strip(): i_idx for i_idx, k in enumerate(skus)}
    po_overrides: list[tuple[int, int, int, str, float, str, str]] = []
    for ov in (data.get("po_overrides") or []):
        sid, kid = str(ov["supplier_id"]).strip(), str(ov["sku_id"]).strip()
        po_overrides.append((sup_idx_map[sid], sku_idx_map[kid], int(ov["week"]) - 1, str(ov["mode"]).strip(), float(ov["qty"]), sid, kid))
    return {
        "S": S, "N": N, "T": T, "w_max": float(data["warehouse_capacity"]),
        "joint_replenishment": bool(data.get("joint_replenishment", False)),
        "end_of_horizon_safety": bool(data.get("end_of_horizon_safety", False)),
        "enforce_peak_receipt_cap": bool(data.get("enforce_peak_receipt_cap", False)),
        "integer_orders": bool(data.get("integer_orders", False)),
        "weekly_budget": None if data.get("weekly_budget") is None else float(data["weekly_budget"]),
        "total_budget": None if data.get("total_budget") is None else float(data["total_budget"]),
        "cash_outflow_budget": None if data.get("cash_outflow_budget") is None else float(data["cash_outflow_budget"]),
        "max_supplier_share": None if data.get("max_supplier_share") is None else float(data["max_supplier_share"]),
        "min_fill_rate": None if data.get("min_fill_rate") is None else float(data["min_fill_rate"]),
        "po_overrides": po_overrides,
        "leads": [int(s["lead_time"]) for s in suppliers],
        "p_mults": np.array([float(s["price_multiplier"]) for s in suppliers]),
        "k_costs": np.array([float(s["fixed_order_cost"]) for s in suppliers]),
        "line_costs": np.array([float(s.get("line_order_cost", 0.0) or 0.0) for s in suppliers]),
        "moq_mults": np.array([float(s["moq_multiplier"]) for s in suppliers]),
        "payment_terms": np.array([float(s.get("payment_terms_days", 0.0) or 0.0) for s in suppliers], dtype=float),
        "caps": np.array([s["weekly_capacity"][:T] for s in suppliers], dtype=float),
        "pack_sizes": np.array([float(k["pack_size"]) if k.get("pack_size") not in (None, 0, 0.0) else 0.0 for k in skus]),
        **{k: np.array([float(s[f]) for s in skus]) for k, f in [("base_costs", "base_unit_cost"), ("base_moqs", "base_moq"), ("inits", "initial_inventory"), ("safeties", "safety_stock"), ("h_costs", "holding_cost"), ("b_pens", "backorder_penalty"), ("vols", "volume")]},
        "init_bo": np.array([float(s.get("initial_backorder", 0.0) or 0.0) for s in skus], dtype=float),
        "demands": np.array([k["demand"][:T] for k in skus], dtype=float), "in_transit": in_transit,
    }


def _effective_order_steps(pack_sizes: np.ndarray, integer_orders: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(pack_sizes)
    steps = np.ones(n, dtype=float)
    is_int_ord = np.full(n, bool(integer_orders), dtype=bool)
    for i in range(n):
        ps = float(pack_sizes[i])
        if ps > 0.0:
            if not integer_orders or abs(ps - round(ps)) <= 1e-9:
                steps[i] = ps
                is_int_ord[i] = True
            else:
                frac = Fraction(str(round(ps, 6))).limit_denominator(1_000_000)
                eff_step = float(frac.numerator)
                if eff_step > 0.0 and abs(eff_step / ps - round(eff_step / ps)) <= 1e-4:
                    steps[i] = eff_step
                    is_int_ord[i] = True
    return steps, is_int_ord


def _order_eps(q: np.ndarray, moq: np.ndarray | float = 0.0) -> float:
    q_arr = np.asarray(q, dtype=float)
    q_max = float(np.max(np.abs(q_arr))) if q_arr.size else 0.0
    moq_arr = np.asarray(moq, dtype=float)
    pos_moq = moq_arr[moq_arr > 0.0]
    min_pos_moq = float(np.min(pos_moq)) if pos_moq.size else 0.0
    if q_max > 0.0:
        rel_eps = 1e-9 * q_max
        base_eps = max(1e-6, rel_eps)
        return float(min(base_eps, 0.1 * min_pos_moq)) if min_pos_moq > 0.0 else float(base_eps)
    return 1e-6


def is_plan_feasible(plan: dict) -> bool:
    return bool(
        plan.get("warehouse_ok", False)
        and plan.get("peak_receipt_ok", False)
        and plan.get("supplier_cap_ok", False)
        and plan.get("moq_ok", False)
        and plan.get("end_inv_ok", False)
        and plan.get("budget_ok", False)
        and plan.get("cash_outflow_ok", True)
        and plan.get("supplier_share_ok", True)
        and plan.get("overrides_ok", True)
        and plan.get("pack_ok", False)
        and plan.get("fill_rate_ok", True)
    )


def is_operational_feasible(plan: dict) -> bool:
    return bool(
        plan.get("warehouse_ok", False)
        and plan.get("peak_receipt_ok", False)
        and plan.get("supplier_cap_ok", False)
        and plan.get("moq_ok", False)
        and plan.get("budget_ok", False)
        and plan.get("cash_outflow_ok", True)
        and plan.get("supplier_share_ok", True)
        and plan.get("overrides_ok", True)
        and plan.get("pack_ok", False)
        and plan.get("fill_rate_ok", True)
    )


def evaluate_plan(data: dict, q: np.ndarray, arrays: dict | None = None) -> dict:
    a = extract_arrays(data) if arrays is None else arrays
    S, N, T, w_max = a["S"], a["N"], a["T"], a["w_max"]
    q_arr, valid = np.asarray(q, dtype=float).reshape((S, N, T)), np.zeros((S, N, T), dtype=bool)
    arrivals = a["in_transit"].copy()
    for s_idx, lead in enumerate(a["leads"]):
        if lead < T:
            valid[s_idx, :, : T - lead] = True
            arrivals[:, lead:] += q_arr[s_idx, :, : T - lead]
    q_eff = np.where(valid, q_arr, 0.0)
    moq_mat = a["moq_mults"][:, None] * a["base_moqs"][None, :]
    order_eps = _order_eps(q_eff, moq_mat)
    delta = (q_eff > order_eps).astype(int)
    net_inv = (a["inits"] - a["init_bo"])[:, None] + np.cumsum(arrivals - a["demands"], axis=1)
    inv, bo = np.maximum(0.0, net_inv), np.maximum(0.0, -net_inv)
    ss_short = np.maximum(0.0, a["safeties"][:, None] - inv)
    q_cost = q_eff * (a["p_mults"][:, None] * a["base_costs"][None, :])[:, :, None]
    pc = float(np.sum(q_cost))
    if a["joint_replenishment"]:
        z = (np.sum(delta, axis=1) > 0).astype(int)
        fc = float(np.sum(z * a["k_costs"][:, None]) + np.sum(delta * a["line_costs"][:, None, None]))
        wk_fc = np.sum(z * a["k_costs"][:, None], axis=0) + np.sum(delta * a["line_costs"][:, None, None], axis=(0, 1))
    else:
        z = None
        fc = float(np.sum(delta * a["k_costs"][:, None, None]))
        wk_fc = np.sum(delta * a["k_costs"][:, None, None], axis=(0, 1))
    weekly_spend = (np.sum(q_cost, axis=(0, 1)) + wk_fc).tolist()
    hc = float(np.sum(inv * a["h_costs"][:, None]))
    bc = float(np.sum(bo * a["b_pens"][:, None]))
    sc = float(np.sum(ss_short * (SAFETY_PENALTY_MULT * a["h_costs"])[:, None]))
    wh_u = (a["vols"] @ inv).tolist()
    if T > 0:
        prev_inv = np.concatenate([np.maximum(0.0, a["inits"])[:, None], inv[:, :-1]], axis=1)
        pre_demand_inv = prev_inv + arrivals
        midweek_receipt_vol = (a["vols"] @ pre_demand_inv).tolist()
        peak_midweek_receipt = float(max(midweek_receipt_vol))
        in_transit_mat = np.sum(a["in_transit"], axis=1)[:, None] - np.cumsum(a["in_transit"], axis=1)
        for s_idx, lead in enumerate(a["leads"]):
            if lead > 0:
                c_q = np.cumsum(q_eff[s_idx], axis=1)
                in_transit_mat += c_q
                if lead < T:
                    in_transit_mat[:, lead:] -= c_q[:, : T - lead]
        avg_in_transit_capital = float(np.mean(a["base_costs"] @ in_transit_mat))
    else:
        midweek_receipt_vol = []
        peak_midweek_receipt = 0.0
        avg_in_transit_capital = 0.0
    weekly_inv_val = a["base_costs"] @ inv
    avg_working_capital = float(np.mean(weekly_inv_val)) if T > 0 else 0.0
    tot_q_sku = np.sum(q_eff, axis=(0, 2))
    tot_spend_sku = np.sum(q_cost, axis=(0, 2))
    actual_unit_costs = np.where(tot_q_sku > order_eps, tot_spend_sku / np.maximum(tot_q_sku, 1e-12), a["base_costs"])
    actual_spend_avg_working_capital = float(np.mean(actual_unit_costs @ inv)) if T > 0 else 0.0
    valuation_gap_pct = float((actual_spend_avg_working_capital - avg_working_capital) / avg_working_capital * 100.0) if avg_working_capital > 1e-12 else 0.0
    unmet = np.minimum(a["demands"], bo)
    prev_bo_mat = np.concatenate([a["init_bo"][:, None], bo[:, :-1]], axis=1)
    shipped = np.maximum(a["demands"] + prev_bo_mat - bo, 0.0)
    avg_weekly_fulfilled_cogs = float(np.mean(a["base_costs"] @ shipped)) if T > 0 else 0.0
    avg_wos = float(avg_working_capital / avg_weekly_fulfilled_cogs) if avg_weekly_fulfilled_cogs > 1e-12 else 0.0
    inventory_turnover = float(52.0 / avg_wos) if avg_wos > 1e-12 else 0.0
    dio_days = float(avg_wos * 7.0)
    spend_per_sup = np.sum(q_cost, axis=(1, 2))
    tot_purchase_spend = float(np.sum(spend_per_sup))
    dpo_days = float(np.dot(spend_per_sup, a["payment_terms"]) / tot_purchase_spend) if tot_purchase_spend > 1e-12 else 0.0
    ccc_proxy_days = float(dio_days - dpo_days)
    sup_u, tot_d = np.sum(q_eff, axis=1), float(np.sum(a["demands"]))
    fill = max(0.0, min(1.0, 1.0 - float(np.sum(unmet)) / tot_d)) if tot_d > 0 else 1.0
    tot_oblig = tot_d + float(np.sum(a["init_bo"]))
    cumulative_fill_rate = max(0.0, min(1.0, float(np.sum(shipped)) / tot_oblig)) if tot_oblig > 1e-12 else 1.0
    sku_dem = np.sum(a["demands"], axis=1)
    sku_unmet = np.sum(unmet, axis=1)
    sku_fill_rates = np.where(sku_dem > 1e-9, np.clip(1.0 - sku_unmet / np.maximum(sku_dem, 1e-9), 0.0, 1.0), 1.0)
    sku_stockout_weeks = np.sum(bo > 1e-6, axis=1).astype(int)
    sup_cap_tot = np.sum(a["caps"], axis=1)
    sup_used_tot = np.sum(sup_u, axis=1)
    supplier_capacity_util = np.where(sup_cap_tot > 1e-9, sup_used_tot / np.maximum(sup_cap_tot, 1e-9), 0.0)
    supplier_weekly_util = np.where(a["caps"] > 1e-9, sup_u / np.maximum(a["caps"], 1e-9), 0.0)
    sup_wk_purchase = np.sum(q_cost, axis=1)
    if a["joint_replenishment"]:
        sup_wk_fixed = (np.any(delta, axis=1) * a["k_costs"][:, None]) + np.sum(delta, axis=1) * a["line_costs"][:, None]
    else:
        sup_wk_fixed = np.sum(delta, axis=1) * a["k_costs"][:, None]
    sup_wk_tot = sup_wk_purchase + sup_wk_fixed
    weekly_cash_outflow = np.zeros(T, dtype=float)
    post_horizon_payables = 0.0
    t_idx_arr = np.arange(T)
    for s_idx in range(S):
        lag_wks = int(round(float(a["payment_terms"][s_idx]) / 7.0))
        pay_t = t_idx_arr + lag_wks
        in_hor = (pay_t >= 0) & (pay_t < T)
        np.add.at(weekly_cash_outflow, pay_t[in_hor], sup_wk_tot[s_idx, in_hor])
        post_horizon_payables += float(np.sum(sup_wk_tot[s_idx, ~in_hor]))
    tot_d_val = float(np.sum(a["base_costs"][:, None] * a["demands"]))
    unmet_val = float(np.sum(a["base_costs"][:, None] * unmet))
    value_fill_rate = max(0.0, min(1.0, 1.0 - unmet_val / tot_d_val)) if tot_d_val > 0 else 1.0
    end_inv_ok = bool((not a["end_of_horizon_safety"]) or np.all(inv[:, -1] >= a["safeties"] - 1e-6))
    peak_receipt_ok = bool((not a["enforce_peak_receipt_cap"]) or all(u <= w_max + 1e-6 for u in midweek_receipt_vol))
    budget_ok = bool((a["weekly_budget"] is None or all(sp <= a["weekly_budget"] + 1e-4 for sp in weekly_spend)) and (a["total_budget"] is None or (pc + fc) <= a["total_budget"] + 1e-4))
    cash_outflow_ok = bool(a["cash_outflow_budget"] is None or all(float(co) <= a["cash_outflow_budget"] + 1e-4 for co in weekly_cash_outflow))
    tot_sup_vol = float(np.sum(sup_used_tot))
    supplier_volume_shares = {
        data["suppliers"][s]["id"]: (float(sup_used_tot[s] / tot_sup_vol) if tot_sup_vol > 1e-9 else 0.0)
        for s in range(S)
    }
    supplier_share_ok = bool(
        a["max_supplier_share"] is None
        or tot_sup_vol <= 1e-9
        or all(sh <= a["max_supplier_share"] + 1e-5 for sh in supplier_volume_shares.values())
    )
    overrides_ok = True
    for s_idx, i_idx, t_idx, ov_mode, ov_qty, _, _ in a["po_overrides"]:
        q_val = float(q_eff[s_idx, i_idx, t_idx])
        if ov_mode == "exact" and abs(q_val - ov_qty) > 1e-4:
            overrides_ok = False
            break
        if ov_mode == "min" and q_val < ov_qty - 1e-4:
            overrides_ok = False
            break
        if ov_mode == "max" and q_val > ov_qty + 1e-4:
            overrides_ok = False
            break
    fill_rate_ok = bool(a["min_fill_rate"] is None or fill >= a["min_fill_rate"] - 1e-6)
    pack_ok = bool(all(np.all((q_eff[:, i, :] <= order_eps) | (np.abs(q_eff[:, i, :] / ps - np.round(q_eff[:, i, :] / ps)) <= 1e-4)) for i, ps in enumerate(a["pack_sizes"]) if ps > 0.0))
    if a["integer_orders"]:
        pack_ok = pack_ok and bool(np.all((q_eff <= order_eps) | (np.abs(q_eff - np.round(q_eff)) <= 1e-4)))
    return {
        "q": q_eff, "delta": delta, "inventory": inv, "backorder": bo, "safety_shortfall": ss_short,
        "warehouse_usage": wh_u, "midweek_receipt_volume": midweek_receipt_vol, "peak_midweek_receipt": peak_midweek_receipt,
        "supplier_usage": sup_u, "weekly_spend": weekly_spend, "purchase_cost": pc, "fixed_order_cost": fc,
        "holding_cost": hc, "backorder_cost": bc, "safety_stock_penalty": sc, "total_cost": float(pc + fc + hc + bc + sc),
        "avg_working_capital": avg_working_capital, "actual_spend_avg_working_capital": actual_spend_avg_working_capital,
        "valuation_gap_pct": valuation_gap_pct, "avg_in_transit_capital": avg_in_transit_capital,
        "avg_wos": avg_wos, "inventory_turnover": inventory_turnover,
        "dio_days": dio_days, "dpo_days": dpo_days, "ccc_proxy_days": ccc_proxy_days,
        "weekly_cash_outflow": weekly_cash_outflow.tolist(), "post_horizon_payables": float(post_horizon_payables),
        "total_orders": int(np.sum(delta)), "total_po_shipments": int(np.sum(z)) if z is not None else int(np.sum(delta)),
        "orders_per_supplier": {data["suppliers"][s]["id"]: int(np.sum(delta[s])) for s in range(S)},
        "supplier_volume_shares": supplier_volume_shares,
        "fill_rate": float(fill), "cumulative_fill_rate": float(cumulative_fill_rate), "value_fill_rate": float(value_fill_rate),
        "sku_fill_rates": sku_fill_rates, "sku_stockout_weeks": sku_stockout_weeks,
        "supplier_capacity_util": supplier_capacity_util, "supplier_weekly_util": supplier_weekly_util,
        "peak_warehouse": float(max(wh_u)) if wh_u else 0.0,
        "warehouse_ok": all(u <= w_max + 1e-6 for u in wh_u), "peak_receipt_ok": peak_receipt_ok,
        "supplier_cap_ok": bool(np.all(sup_u <= a["caps"] + 1e-6)),
        "moq_ok": bool(np.all((q_eff <= order_eps) | (q_eff >= moq_mat[:, :, None] - 1e-6))),
        "end_inv_ok": end_inv_ok, "budget_ok": budget_ok, "cash_outflow_ok": cash_outflow_ok,
        "supplier_share_ok": supplier_share_ok, "overrides_ok": overrides_ok,
        "pack_ok": pack_ok, "fill_rate_ok": fill_rate_ok,
    }


def _step_down_order(q: np.ndarray, s: int, i: int, t: int, step_i: float, is_int: bool, moq_val: float, excess: float = 0.0) -> None:
    cur = float(q[s, i, t])
    if cur <= 1e-9:
        return
    if is_int:
        cur_u = int(round(cur / step_i))
        min_u = int(np.ceil(moq_val / step_i - 1e-9)) if moq_val > 1e-12 else 1
        q[s, i, t] = float((cur_u - 1) * step_i) if cur_u > min_u else 0.0
    else:
        nxt = cur - max(excess, 1e-6)
        q[s, i, t] = float(nxt) if nxt >= moq_val - 1e-9 and nxt > 1e-9 else 0.0


def _round_q_to_pack_steps(
    data: dict,
    q_cont: np.ndarray,
    d_raw: np.ndarray,
    a: dict,
    steps: np.ndarray,
    is_int_ord: np.ndarray,
    allow_warehouse_slack: bool,
) -> tuple[np.ndarray, dict] | None:
    S, N, T, w_max = a["S"], a["N"], a["T"], a["w_max"]
    moq_mat = a["moq_mults"][:, None] * a["base_moqs"][None, :]
    order_eps = _order_eps(q_cont, moq_mat)
    q_base = np.where((d_raw > 0.5) & (q_cont > order_eps), q_cont, 0.0)
    leads = a["leads"]
    vols = a["vols"]
    best_cand: tuple[np.ndarray, dict] | None = None

    for mode in ("nearest", "ceil", "floor"):
        q = q_base.copy()
        for s_idx, lead in enumerate(leads):
            for t in range(T):
                if t + lead >= T:
                    q[s_idx, :, t] = 0.0
                    continue
                for i in range(N):
                    if not is_int_ord[i] or q[s_idx, i, t] <= 1e-9:
                        continue
                    step_i = float(steps[i])
                    u_cont = q[s_idx, i, t] / step_i
                    min_u = int(np.ceil(moq_mat[s_idx, i] / step_i - 1e-9)) if moq_mat[s_idx, i] > 1e-12 else 1
                    cap_u = int(np.floor(a["caps"][s_idx, t] / step_i + 1e-9))
                    if cap_u < min_u:
                        q[s_idx, i, t] = 0.0
                        continue
                    if mode == "nearest":
                        u = int(np.round(u_cont))
                    elif mode == "ceil":
                        u = int(np.ceil(u_cont - 1e-9))
                    else:
                        u = int(np.floor(u_cont + 1e-9))
                    q[s_idx, i, t] = float(max(min_u, min(cap_u, u)) * step_i) if u > 0 else 0.0

        for s_idx in range(S):
            for t in range(T):
                for _ in range(N * 4 + 16):
                    excess = float(np.sum(q[s_idx, :, t]) - a["caps"][s_idx, t])
                    if excess <= 1e-6:
                        break
                    active = [i for i in range(N) if q[s_idx, i, t] > 1e-9]
                    if not active:
                        break
                    pick = max(
                        active,
                        key=lambda i: (
                            1 if q[s_idx, i, t] > q_base[s_idx, i, t] + 1e-9 else 0,
                            float(q[s_idx, i, t] - q_base[s_idx, i, t]),
                            float(steps[i] if is_int_ord[i] else q[s_idx, i, t]),
                        ),
                    )
                    _step_down_order(q, s_idx, pick, t, float(steps[pick]), bool(is_int_ord[pick]), float(moq_mat[s_idx, pick]), excess)

        m = evaluate_plan(data, q, arrays=a)
        for _ in range(max(N * T * 2, 32)):
            wh_bad = (not allow_warehouse_slack) and ((not m["warehouse_ok"]) or (a["enforce_peak_receipt_cap"] and not m["peak_receipt_ok"]))
            bud_bad = (not m["budget_ok"]) or (not m.get("cash_outflow_ok", True))
            if not wh_bad and not bud_bad:
                break
            changed = False
            if wh_bad:
                wh_u = m["warehouse_usage"]
                mw_u = m["midweek_receipt_volume"]
                bad_ts = [
                    t for t in range(T)
                    if wh_u[t] > w_max + 1e-6 or (a["enforce_peak_receipt_cap"] and mw_u[t] > w_max + 1e-6)
                ]
                if bad_ts:
                    t_viol = bad_ts[0]
                    cands = [
                        (s_idx, i, t_ord)
                        for s_idx, lead in enumerate(leads)
                        for i in range(N)
                        for t_ord in range(t_viol - lead + 1)
                        if t_ord >= 0 and q[s_idx, i, t_ord] > 1e-9 and vols[i] > 1e-12
                    ]
                    if cands:
                        s_p, i_p, t_p = max(
                            cands,
                            key=lambda idx: (
                                1 if q[idx[0], idx[1], idx[2]] > q_base[idx[0], idx[1], idx[2]] + 1e-9 else 0,
                                float(vols[idx[1]] * (steps[idx[1]] if is_int_ord[idx[1]] else 1.0)),
                                idx[2] + leads[idx[0]],
                            ),
                        )
                        _step_down_order(q, s_p, i_p, t_p, float(steps[i_p]), bool(is_int_ord[i_p]), float(moq_mat[s_p, i_p]))
                        changed = True
            elif bud_bad:
                wb = a["weekly_budget"]
                cob = a["cash_outflow_budget"]
                bad_w = [t for t, sp in enumerate(m["weekly_spend"]) if wb is not None and sp > wb + 1e-4]
                if not bad_w and cob is not None:
                    bad_pay = {p for p, co in enumerate(m["weekly_cash_outflow"]) if co > cob + 1e-4}
                    cands = [
                        (s_idx, i, t)
                        for s_idx in range(S)
                        for i in range(N)
                        for t in range(T)
                        if q[s_idx, i, t] > 1e-9 and (t + int(round(float(a["payment_terms"][s_idx]) / 7.0))) in bad_pay
                    ]
                else:
                    cands = [
                        (s_idx, i, t)
                        for s_idx in range(S)
                        for i in range(N)
                        for t in (bad_w if bad_w else range(T))
                        if q[s_idx, i, t] > 1e-9
                    ]
                if cands:
                    s_p, i_p, t_p = max(
                        cands,
                        key=lambda idx: (
                            1 if q[idx[0], idx[1], idx[2]] > q_base[idx[0], idx[1], idx[2]] + 1e-9 else 0,
                            float(a["base_costs"][idx[1]] * a["p_mults"][idx[0]] * (steps[idx[1]] if is_int_ord[idx[1]] else 1.0)),
                        ),
                    )
                    _step_down_order(q, s_p, i_p, t_p, float(steps[i_p]), bool(is_int_ord[i_p]), float(moq_mat[s_p, i_p]))
                    changed = True
            if not changed:
                break
            m = evaluate_plan(data, q, arrays=a)

        if (not m["end_inv_ok"]) or (not m["fill_rate_ok"]):
            sup_order = sorted(range(S), key=lambda s_idx: (float(a["p_mults"][s_idx]), leads[s_idx]))
            for _ in range(max(N * T, 16)):
                if m["end_inv_ok"] and m["fill_rate_ok"]:
                    break
                if not m["end_inv_ok"]:
                    bad_skus = [i for i in range(N) if m["inventory"][i, -1] < a["safeties"][i] - 1e-6]
                else:
                    bad_skus = sorted(range(N), key=lambda i: float(m["sku_fill_rates"][i]))
                if not bad_skus:
                    break
                i_need = bad_skus[0]
                step_i = float(steps[i_need])
                added = False
                for s_idx in sup_order:
                    lead = leads[s_idx]
                    for t in range(T - lead - 1, -1, -1):
                        cur = float(q[s_idx, i_need, t])
                        min_u = int(np.ceil(moq_mat[s_idx, i_need] / step_i - 1e-9)) if moq_mat[s_idx, i_need] > 1e-12 else 1
                        inc = step_i if (cur > 1e-9 or not is_int_ord[i_need]) else float(min_u * step_i)
                        if cur <= 1e-9 and not is_int_ord[i_need] and moq_mat[s_idx, i_need] > 1e-12:
                            inc = float(moq_mat[s_idx, i_need])
                        if float(np.sum(q[s_idx, :, t])) + inc > a["caps"][s_idx, t] + 1e-6:
                            continue
                        q_try = q.copy()
                        q_try[s_idx, i_need, t] = cur + inc
                        m_try = evaluate_plan(data, q_try, arrays=a)
                        wh_ok = allow_warehouse_slack or (m_try["warehouse_ok"] and m_try["peak_receipt_ok"])
                        if wh_ok and m_try["budget_ok"] and m_try.get("cash_outflow_ok", True) and m_try.get("supplier_share_ok", True) and m_try.get("overrides_ok", True):
                            q, m = q_try, m_try
                            added = True
                            break
                    if added:
                        break
                if not added:
                    break

        feasible_ok = (m["supplier_cap_ok"] and m["moq_ok"] and m["end_inv_ok"] and m["budget_ok"] and m.get("cash_outflow_ok", True) and m.get("supplier_share_ok", True) and m.get("overrides_ok", True) and m["pack_ok"] and m["fill_rate_ok"]) if allow_warehouse_slack else is_plan_feasible(m)
        if feasible_ok and (best_cand is None or float(m["total_cost"]) < float(best_cand[1]["total_cost"])):
            best_cand = (q, m)
    return best_cand


def _solve_milp_core(
    data: dict,
    a: dict,
    steps: np.ndarray,
    is_int_ord: np.ndarray,
    mip_rel_gap: float,
    time_limit: float,
    allow_warehouse_slack: bool,
    relax_q_integrality: bool,
) -> dict:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    t0 = time.perf_counter()
    S, N, T, w_max = a["S"], a["N"], a["T"], a["w_max"]
    n_q, n_inv = S * N * T, N * T
    joint_rep = a["joint_replenishment"]
    n_z = (S * T) if joint_rep else 0
    n_wover = T if allow_warehouse_slack else 0
    off_d, off_inv, off_bo, off_ss = n_q, 2 * n_q, 2 * n_q + n_inv, 2 * n_q + 2 * n_inv
    off_z = 2 * n_q + 3 * n_inv
    off_wover = off_z + n_z
    n_vars = off_wover + n_wover
    c, lb, ub, integrality = np.zeros(n_vars), np.zeros(n_vars), np.full(n_vars, np.inf), np.zeros(n_vars, dtype=int)
    integrality[off_d : off_d + n_q] = 1
    if joint_rep:
        integrality[off_z : off_z + n_z] = 1
    if allow_warehouse_slack:
        max_c = max(float(np.max(a["base_costs"] * np.max(a["p_mults"]))), float(np.max(a["b_pens"])), 1.0)
        pos_vols = a["vols"][a["vols"] > 1e-9]
        min_v = float(np.min(pos_vols)) if len(pos_vols) > 0 else 1.0
        c[off_wover : off_wover + T] = max(5.0 * max_c / min_v, 50.0)
    rows, cols, vals, lb_c, ub_c, rid = [], [], [], [], [], 0

    def add(cl: list[int], vl: list[float], lo: float, hi: float) -> None:
        nonlocal rid
        rows.extend([rid] * len(cl))
        cols.extend(cl)
        vals.extend(vl)
        lb_c.append(lo)
        ub_c.append(hi)
        rid += 1

    if joint_rep:
        for s, lead in enumerate(a["leads"]):
            for t in range(T):
                iz = off_z + s * T + t
                c[iz] = a["k_costs"][s]
                ub[iz] = 0.0 if t + lead >= T else 1.0

    ov_req_max: dict[tuple[int, int, int], float] = {}
    for s_ov, i_ov, t_ov, ov_mode, ov_qty, sid, kid in a["po_overrides"]:
        if ov_mode in ("exact", "min") and ov_qty > 1e-9:
            if t_ov + a["leads"][s_ov] >= T:
                return _fail(-1, f"PO override for {sid} / {kid} at Wk {t_ov + 1} arrives past horizon (lead time {a['leads'][s_ov]}).", time.perf_counter() - t0)
            ov_req_max[(s_ov, i_ov, t_ov)] = max(ov_req_max.get((s_ov, i_ov, t_ov), 0.0), ov_qty)

    for s, lead in enumerate(a["leads"]):
        for i in range(N):
            uc, moq = a["base_costs"][i] * a["p_mults"][s], a["base_moqs"][i] * a["moq_mults"][s]
            ps = float(a["pack_sizes"][i])
            step_i = float(steps[i])
            cum_deficit = np.cumsum(a["demands"][i] - a["in_transit"][i]) + a["safeties"][i] + a["init_bo"][i] - a["inits"][i]
            for t in range(T):
                ix, id_, arr = (s * N + i) * T + t, off_d + (s * N + i) * T + t, t + lead
                if is_int_ord[i] and not relax_q_integrality:
                    integrality[ix] = 1
                c[ix], c[id_] = uc * step_i, a["line_costs"][s] if joint_rep else a["k_costs"][s]
                if arr >= T:
                    ub[ix] = ub[id_] = 0.0
                else:
                    cap_t = a["caps"][s, t]
                    net_req = max(0.0, float(np.max(cum_deficit[arr:])))
                    raw_m = max(net_req, float(np.sum(a["demands"][i, arr:]) + a["safeties"][i] + a["init_bo"][i]), moq, ov_req_max.get((s, i, t), 0.0))
                    if ps > 0.0:
                        raw_m = float(np.ceil(raw_m / step_i - 1e-9) * step_i) if raw_m > 0.0 else 0.0
                        max_cap = float(np.floor(cap_t / step_i + 1e-9) * step_i)
                        big_m = min(max_cap, raw_m)
                    else:
                        big_m = min(cap_t, raw_m)
                    if not allow_warehouse_slack and a["enforce_peak_receipt_cap"] and a["vols"][i] > 1e-12:
                        wh_cap = w_max / float(a["vols"][i])
                        if ps > 0.0:
                            wh_cap = float(np.floor(wh_cap / step_i + 1e-9) * step_i)
                        big_m = min(big_m, wh_cap)
                    moq_u = float(np.ceil(moq / step_i - 1e-9)) if (ps > 0.0 and moq > 1e-12) else (moq / step_i)
                    big_m_u = float(np.floor(big_m / step_i + 1e-9)) if (ps > 0.0 or a["integer_orders"]) else (big_m / step_i)
                    if big_m_u < moq_u - 1e-9 or cap_t < moq - 1e-9 or big_m_u <= 1e-12:
                        ub[ix] = ub[id_] = 0.0
                    else:
                        ub[ix], ub[id_] = big_m_u, 1.0
                        add([id_, ix], [moq_u, -1.0], -np.inf, 0.0)
                        add([ix, id_], [1.0, -big_m_u], -np.inf, 0.0)
                        if joint_rep:
                            add([id_, off_z + s * T + t], [1.0, -1.0], -np.inf, 0.0)

    for i in range(N):
        step_i = float(steps[i])
        for t in range(T):
            ii, ib, iss = off_inv + i * T + t, off_bo + i * T + t, off_ss + i * T + t
            c[ii], c[ib], c[iss] = a["h_costs"][i], a["b_pens"][i], SAFETY_PENALTY_MULT * a["h_costs"][i]
            if a["end_of_horizon_safety"] and t == T - 1:
                lb[ii] = max(lb[ii], a["safeties"][i])
                ub[ib] = 0.0
            rc, rv = [ii, ib], [1.0, -1.0]
            rhs = -a["demands"][i, t] + a["in_transit"][i, t] + (a["inits"][i] - a["init_bo"][i] if t == 0 else 0.0)
            if t > 0:
                rc.extend([ii - 1, ib - 1])
                rv.extend([-1.0, 1.0])
            for s, lead in enumerate(a["leads"]):
                if t - lead >= 0:
                    rc.append((s * N + i) * T + (t - lead))
                    rv.append(-step_i)
            add(rc, rv, rhs, rhs)
            add([ii, iss], [1.0, 1.0], a["safeties"][i], np.inf)

    vols = a["vols"].tolist()
    for t in range(T):
        cl_w = [off_inv + i * T + t for i in range(N)] + ([off_wover + t] if allow_warehouse_slack else [])
        vl_w = vols + ([-1.0] if allow_warehouse_slack else [])
        add(cl_w, vl_w, -np.inf, w_max)
    if a["enforce_peak_receipt_cap"]:
        for t in range(T):
            if t == 0:
                fixed_vol = float(np.dot(a["vols"], np.maximum(0.0, a["inits"]) + a["in_transit"][:, 0]))
                cl_0 = [(s * N + i) * T for s, lead in enumerate(a["leads"]) if lead == 0 for i in range(N)]
                vl_0 = [vols[i] * float(steps[i]) for s, lead in enumerate(a["leads"]) if lead == 0 for i in range(N)]
                if allow_warehouse_slack or cl_0:
                    if allow_warehouse_slack:
                        cl_0, vl_0 = cl_0 + [off_wover], vl_0 + [-1.0]
                    add(cl_0, vl_0, -np.inf, w_max - fixed_vol)
                elif fixed_vol > w_max + 1e-6:
                    return _fail(-1, "Initial inventory plus week-1 in-transit receipts exceed warehouse_capacity.", time.perf_counter() - t0)
            else:
                fixed_vol = float(np.dot(a["vols"], a["in_transit"][:, t]))
                cl_t = [off_inv + i * T + (t - 1) for i in range(N)]
                vl_t = list(vols)
                for s, lead in enumerate(a["leads"]):
                    if t - lead >= 0:
                        cl_t.extend([(s * N + i) * T + (t - lead) for i in range(N)])
                        vl_t.extend([vols[i] * float(steps[i]) for i in range(N)])
                if allow_warehouse_slack:
                    cl_t.append(off_wover + t)
                    vl_t.append(-1.0)
                add(cl_t, vl_t, -np.inf, w_max - fixed_vol)
    step_list = [float(steps[i]) for i in range(N)]
    for s in range(S):
        for t in range(T):
            add([(s * N + i) * T + t for i in range(N)], step_list, -np.inf, a["caps"][s, t])

    if a["weekly_budget"] is not None or a["total_budget"] is not None:
        all_cols, all_vals = [], []
        for t in range(T):
            w_cols, w_vals = [], []
            for s in range(S):
                if joint_rep:
                    w_cols.append(off_z + s * T + t)
                    w_vals.append(float(a["k_costs"][s]))
                for i in range(N):
                    w_cols.append((s * N + i) * T + t)
                    w_vals.append(float(a["base_costs"][i] * a["p_mults"][s] * steps[i]))
                    w_cols.append(off_d + (s * N + i) * T + t)
                    w_vals.append(float(a["line_costs"][s] if joint_rep else a["k_costs"][s]))
            if a["weekly_budget"] is not None:
                add(w_cols, w_vals, -np.inf, float(a["weekly_budget"]))
            if a["total_budget"] is not None:
                all_cols.extend(w_cols)
                all_vals.extend(w_vals)
        if a["total_budget"] is not None:
            add(all_cols, all_vals, -np.inf, float(a["total_budget"]))

    if a["cash_outflow_budget"] is not None:
        pay_cols: list[list[int]] = [[] for _ in range(T)]
        pay_vals: list[list[float]] = [[] for _ in range(T)]
        for s in range(S):
            lag_wks = int(round(float(a["payment_terms"][s]) / 7.0))
            for t in range(T):
                p = t + lag_wks
                if not (0 <= p < T):
                    continue
                if joint_rep:
                    pay_cols[p].append(off_z + s * T + t)
                    pay_vals[p].append(float(a["k_costs"][s]))
                for i in range(N):
                    pay_cols[p].append((s * N + i) * T + t)
                    pay_vals[p].append(float(a["base_costs"][i] * a["p_mults"][s] * steps[i]))
                    pay_cols[p].append(off_d + (s * N + i) * T + t)
                    pay_vals[p].append(float(a["line_costs"][s] if joint_rep else a["k_costs"][s]))
        for p in range(T):
            if pay_cols[p]:
                add(pay_cols[p], pay_vals[p], -np.inf, float(a["cash_outflow_budget"]))

    if a["max_supplier_share"] is not None and float(a["max_supplier_share"]) < 1.0 - 1e-9:
        alpha = float(a["max_supplier_share"])
        for s_target in range(S):
            sh_cols, sh_vals = [], []
            for s in range(S):
                coeff = (1.0 - alpha) if s == s_target else -alpha
                for i in range(N):
                    v_coef = coeff * float(steps[i])
                    for t in range(T):
                        sh_cols.append((s * N + i) * T + t)
                        sh_vals.append(v_coef)
            add(sh_cols, sh_vals, -np.inf, 0.0)

    for s_ov, i_ov, t_ov, ov_mode, ov_qty, _, _ in a["po_overrides"]:
        ix_ov = (s_ov * N + i_ov) * T + t_ov
        id_ov = off_d + ix_ov
        step_ov = float(steps[i_ov])
        if ov_mode == "exact":
            if ov_qty <= 1e-9:
                ub[ix_ov] = ub[id_ov] = 0.0
            else:
                add([ix_ov], [step_ov], ov_qty, ov_qty)
                lb[id_ov] = 1.0
                if joint_rep:
                    lb[off_z + s_ov * T + t_ov] = 1.0
        elif ov_mode == "min":
            if ov_qty > 1e-9:
                add([ix_ov], [step_ov], ov_qty, np.inf)
                lb[id_ov] = 1.0
                if joint_rep:
                    lb[off_z + s_ov * T + t_ov] = 1.0
        elif ov_mode == "max":
            if ov_qty <= 1e-9:
                ub[ix_ov] = ub[id_ov] = 0.0
            else:
                add([ix_ov], [step_ov], -np.inf, ov_qty)

    if a["min_fill_rate"] is not None:
        tot_dem = float(np.sum(a["demands"]))
        if tot_dem > 1e-9:
            add([off_bo + i * T + t for i in range(N) for t in range(T)], [1.0] * n_inv, -np.inf, (1.0 - a["min_fill_rate"]) * tot_dem)

    eff_gap = min(float(mip_rel_gap), 1e-3) if allow_warehouse_slack else float(mip_rel_gap)
    rem_solver_tl = float(time_limit) - (time.perf_counter() - t0)
    if rem_solver_tl <= 0.05:
        return _fail(1, "Time limit reached during model construction.", time.perf_counter() - t0)
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(csc_matrix((vals, (rows, cols)), shape=(rid, n_vars)), np.array(lb_c), np.array(ub_c)), options={"mip_rel_gap": eff_gap, "time_limit": rem_solver_tl})
    dt = time.perf_counter() - t0
    if res.x is None:
        return _fail(int(res.status), str(res.message), dt)
    q_raw = res.x[:n_q].reshape((S, N, T)) * steps[None, :, None]
    d_raw = res.x[off_d : off_d + n_q].reshape((S, N, T))
    w_over_vals = res.x[off_wover : off_wover + T] if allow_warehouse_slack else np.zeros(T)
    dual_bound = getattr(res, "mip_dual_bound", None)

    if relax_q_integrality:
        rounded = _round_q_to_pack_steps(data, q_raw, d_raw, a, steps, is_int_ord, allow_warehouse_slack)
        if rounded is None:
            return _fail(int(res.status), f"Relaxed-pack rounding failed to find feasible integer lot plan: {res.message}", dt)
        _, m = rounded
        if allow_warehouse_slack:
            m_wh = np.array(m["warehouse_usage"], dtype=float)
            slack_used = np.maximum(0.0, m_wh - w_max)
            if a["enforce_peak_receipt_cap"]:
                mw_arr = np.array(m["midweek_receipt_volume"], dtype=float)
                slack_used = np.maximum(slack_used, np.maximum(0.0, mw_arr - w_max))
            max_slack = float(np.max(slack_used)) if len(slack_used) > 0 else 0.0
            any_slack = bool(np.any(slack_used > 1e-5))
            obj_val = float(m["total_cost"]) + float(np.sum(slack_used * c[off_wover : off_wover + T]))
        else:
            max_slack = 0.0
            any_slack = False
            obj_val = float(m["total_cost"])
        if dual_bound is not None and np.isfinite(float(dual_bound)) and np.isfinite(obj_val):
            achieved_gap = float(max(0.0, obj_val - float(dual_bound)) / max(1.0, obj_val))
        else:
            achieved_gap = None
        return {
            "success": True,
            "optimal": False,
            "status": int(res.status),
            "message": f"Relaxed-q MILP with pack-step rounding ({res.message})",
            "objective": obj_val,
            "achieved_gap": achieved_gap,
            "solve_time_sec": float(dt),
            "warehouse_slack_used": any_slack,
            "max_warehouse_slack": max_slack,
            "pack_mode_used": "relaxed_round",
            **m,
        }

    order_eps = _order_eps(q_raw, a["moq_mults"][:, None] * a["base_moqs"][None, :])
    m = evaluate_plan(data, np.where((d_raw > 0.5) & (q_raw > order_eps), q_raw, 0.0), arrays=a)
    feasible_ok = (m["supplier_cap_ok"] and m["moq_ok"] and m["end_inv_ok"] and m["budget_ok"] and m.get("cash_outflow_ok", True) and m.get("supplier_share_ok", True) and m.get("overrides_ok", True) and m["pack_ok"] and m["fill_rate_ok"]) if allow_warehouse_slack else is_plan_feasible(m)
    if not feasible_ok:
        return _fail(int(res.status), f"Solution violated operational constraints: {res.message}", dt)
    if dual_bound is not None and np.isfinite(float(dual_bound)) and np.isfinite(float(res.fun)):
        achieved_gap = float(abs(float(res.fun) - float(dual_bound)) / max(1.0, abs(float(res.fun))))
    else:
        achieved_gap = None
    return {
        "success": True,
        "optimal": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "objective": float(res.fun),
        "achieved_gap": achieved_gap,
        "solve_time_sec": float(dt),
        "warehouse_slack_used": bool(np.any(w_over_vals > 1e-5)),
        "max_warehouse_slack": float(np.max(w_over_vals)) if len(w_over_vals) > 0 else 0.0,
        "pack_mode_used": "strict_milp",
        **m,
    }


def assess_milp_scale(data: dict, arrays: dict | None = None) -> dict:
    a = arrays if arrays is not None else extract_arrays(data)
    n_suppliers = int(a["S"])
    n_skus = int(a["N"])
    horizon = int(a["T"])
    joint_rep = bool(a["joint_replenishment"])
    _, is_int_ord = _effective_order_steps(a["pack_sizes"], a["integer_orders"])
    n_int_q = int(np.sum(is_int_ord)) * n_suppliers * horizon
    n_binary_vars = n_suppliers * n_skus * horizon + (n_suppliers * horizon if joint_rep else 0)
    is_large = (n_skus >= RECOMMENDED_MAX_DIRECT_SKUS) or (n_binary_vars >= RECOMMENDED_MAX_BINARY_VARS)
    warning = (
        f"Large direct MILP scale (N={n_skus}, binary_vars={n_binary_vars}, int_q_vars={n_int_q}): "
        "HiGHS may not converge within short time_limit or may exceed wall-clock limit during presolve. "
        "Consider SKU clustering (segment_skus) or increasing time_limit."
    ) if is_large else None
    return {
        "n_suppliers": n_suppliers,
        "n_skus": n_skus,
        "horizon": horizon,
        "n_binary_vars": n_binary_vars,
        "n_int_q_vars": n_int_q,
        "is_large_scale": is_large,
        "warning": warning,
    }


def solve_milp(data: dict, mip_rel_gap: float = 1e-4, time_limit: float = 30.0, use_cache: bool = True, allow_warehouse_slack: bool = False, pack_mode: str = "strict_milp", max_direct_skus: int | None = None) -> dict:
    if pack_mode not in VALID_PACK_MODES:
        return _fail(-1, f"Invalid pack_mode: {pack_mode!r}. Expected one of {VALID_PACK_MODES}.", 0.0)
    ok, err = validate_sc_data(data, min_horizon=1, allow_init_over_capacity=allow_warehouse_slack)
    if not ok:
        return _fail(-1, f"Invalid input data: {err}", 0.0)
    key = (json.dumps(data, sort_keys=True, separators=(",", ":")), float(mip_rel_gap), bool(allow_warehouse_slack), str(pack_mode)) if use_cache else None
    if key is not None and (max_direct_skus is None or len(data["skus"]) <= int(max_direct_skus)):
        with _CACHE_LOCK:
            if key in _SOLVE_CACHE:
                return _clone(_SOLVE_CACHE[key])

    a = extract_arrays(data)
    scale_info = assess_milp_scale(data, arrays=a)
    if max_direct_skus is not None and int(a["N"]) > int(max_direct_skus):
        out = _fail(-1, f"Direct MILP rejected by scale guard: N={a['N']} exceeds max_direct_skus={max_direct_skus}. Use SKU clustering (segment_skus) before solving.", 0.0)
        out["scale_warning"] = scale_info["warning"]
        return out

    steps, is_int_ord = _effective_order_steps(a["pack_sizes"], a["integer_orders"])
    has_int_q = bool(np.any(is_int_ord))

    if pack_mode == "strict_milp" or not has_int_q:
        out = _solve_milp_core(data, a, steps, is_int_ord, mip_rel_gap, time_limit, allow_warehouse_slack, relax_q_integrality=False)
    elif pack_mode == "relaxed_round":
        out = _solve_milp_core(data, a, steps, is_int_ord, mip_rel_gap, time_limit, allow_warehouse_slack, relax_q_integrality=True)
    elif scale_info["is_large_scale"]:
        out = _solve_milp_core(data, a, steps, is_int_ord, mip_rel_gap, time_limit, allow_warehouse_slack, relax_q_integrality=True)
    else:
        t_start = time.perf_counter()
        strict_tl = max(0.5, 0.70 * float(time_limit))
        strict_out = _solve_milp_core(data, a, steps, is_int_ord, mip_rel_gap, strict_tl, allow_warehouse_slack, relax_q_integrality=False)
        strict_gap = strict_out.get("achieved_gap")
        if strict_out.get("success") and (strict_gap is None or float(strict_gap) <= 0.20):
            out = strict_out
        elif int(strict_out.get("status", -1)) == 2 and not strict_out.get("success"):
            out = strict_out
        else:
            elapsed = time.perf_counter() - t_start
            rem_tl = max(0.5, float(time_limit) - elapsed)
            if float(time_limit) >= 2.0:
                rem_tl = max(rem_tl, min(float(time_limit), 1.5))
            rel_out = _solve_milp_core(data, a, steps, is_int_ord, mip_rel_gap, rem_tl, allow_warehouse_slack, relax_q_integrality=True)
            total_dt = time.perf_counter() - t_start
            if rel_out.get("success") and (not strict_out.get("success") or float(rel_out["total_cost"]) < float(strict_out["total_cost"])):
                out = rel_out
            else:
                out = strict_out
            out["solve_time_sec"] = float(total_dt)

    out["scale_warning"] = scale_info["warning"]
    if key is not None and out.get("optimal"):
        with _CACHE_LOCK:
            if len(_SOLVE_CACHE) >= 256:
                _SOLVE_CACHE.pop(next(iter(_SOLVE_CACHE)))
            _SOLVE_CACHE[key] = _clone(out)
    return out


def _solve_diag_check(args: tuple[str, dict, float, float]) -> tuple[str, dict]:
    kind, rel_data, mip_rel_gap, time_limit = args
    return kind, solve_milp(rel_data, mip_rel_gap=mip_rel_gap, time_limit=time_limit, use_cache=False)


def diagnose_infeasibility(data: dict, mip_rel_gap: float = 1e-2, time_limit: float = 5.0) -> list[str]:
    checks: list[tuple[str, dict]] = []
    for kind, key_name, off_val in (
        ("weekly_budget", "weekly_budget", None),
        ("total_budget", "total_budget", None),
        ("cash_outflow_budget", "cash_outflow_budget", None),
        ("max_supplier_share", "max_supplier_share", None),
        ("po_overrides", "po_overrides", None),
        ("end_safety", "end_of_horizon_safety", False),
        ("peak_receipt", "enforce_peak_receipt_cap", False),
    ):
        if data.get(key_name):
            r = copy.deepcopy(data)
            r[key_name] = off_val
            checks.append((kind, r))
    if any(sku.get("pack_size") is not None for sku in data.get("skus", [])):
        r = copy.deepcopy(data)
        for sku in r["skus"]:
            sku.pop("pack_size", None)
        checks.append(("pack_size", r))
    r_wh = copy.deepcopy(data)
    r_wh["warehouse_capacity"] = max(float(data["warehouse_capacity"]) * 100.0, 1e9)
    checks.append(("warehouse", r_wh))
    r_sup = copy.deepcopy(data)
    tot_req = sum(sum(float(d) for d in sku["demand"]) + float(sku["safety_stock"]) + float(sku.get("initial_backorder") or 0.0) for sku in r_sup["skus"])
    for sup in r_sup["suppliers"]:
        sup["weekly_capacity"] = [max(float(c), tot_req) * 10.0 for c in sup["weekly_capacity"]]
    checks.append(("supplier", r_sup))

    tasks = [(kind, rel_data, mip_rel_gap, time_limit) for kind, rel_data in checks]
    if len(tasks) >= 2:
        try:
            with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 2, 4)) as ex:
                results = list(ex.map(_solve_diag_check, tasks))
        except (OSError, PermissionError, RuntimeError):
            results = [_solve_diag_check(t) for t in tasks]
    else:
        results = [_solve_diag_check(t) for t in tasks]

    bottlenecks: list[str] = []
    for kind, rel_res in results:
        if not rel_res.get("success"):
            continue
        if kind == "weekly_budget":
            peak_sp = float(max(rel_res.get("weekly_spend", [0.0])))
            wb = float(data["weekly_budget"])
            bottlenecks.append(f"weekly_budget ({wb:,.2f}) is too tight (relaxed peak spend {peak_sp:,.2f}, shortfall ~{max(0.0, peak_sp - wb):,.2f})")
        elif kind == "total_budget":
            tot_sp = float(rel_res.get("purchase_cost", 0.0) + rel_res.get("fixed_order_cost", 0.0))
            tb = float(data["total_budget"])
            bottlenecks.append(f"total_budget ({tb:,.2f}) is too tight (relaxed spend {tot_sp:,.2f}, shortfall ~{max(0.0, tot_sp - tb):,.2f})")
        elif kind == "cash_outflow_budget":
            peak_co = float(max(rel_res.get("weekly_cash_outflow", [0.0])))
            cob = float(data["cash_outflow_budget"])
            bottlenecks.append(f"cash_outflow_budget ({cob:,.2f}) is too tight (relaxed peak lagged cash outflow {peak_co:,.2f}, shortfall ~{max(0.0, peak_co - cob):,.2f})")
        elif kind == "max_supplier_share":
            sh_map = rel_res.get("supplier_volume_shares", {})
            peak_sh = max(sh_map.values()) if sh_map else 0.0
            mss = float(data["max_supplier_share"])
            bottlenecks.append(f"max_supplier_share ({mss * 100:.1f}%) is too tight (relaxed max share {peak_sh * 100:.1f}%)")
        elif kind == "po_overrides":
            bottlenecks.append("po_overrides conflict with capacity, MOQ, warehouse, or budget limits")
        elif kind == "end_safety":
            bottlenecks.append("end_of_horizon_safety cannot be satisfied within horizon/lead-time/capacity limits")
        elif kind == "peak_receipt":
            peak_mw = float(rel_res.get("peak_midweek_receipt", 0.0))
            wh = float(data["warehouse_capacity"])
            bottlenecks.append(f"enforce_peak_receipt_cap is too tight (mid-week receipt peaks at {peak_mw:,.1f} vs {wh:,.1f}, excess {max(0.0, peak_mw - wh):,.1f} m3)")
        elif kind == "pack_size":
            bottlenecks.append("case-pack lot multiple (pack_size) blocks a feasible order quantity")
        elif kind == "warehouse":
            peak_wh = float(rel_res.get("peak_warehouse", 0.0))
            wh = float(data["warehouse_capacity"])
            bottlenecks.append(f"warehouse_capacity ({wh:,.2f}) is too small (relaxed peak {peak_wh:,.1f}, excess {max(0.0, peak_wh - wh):,.1f} m3)")
        elif kind == "supplier":
            a_orig = extract_arrays(data)
            sup_u = rel_res.get("supplier_usage")
            max_shortfall, worst_wk = 0.0, 1
            if sup_u is not None:
                diff = sup_u - a_orig["caps"]
                if np.max(diff) > 0:
                    idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
                    max_shortfall, worst_wk = float(diff[idx]), int(idx[1]) + 1
            bottlenecks.append(f"supplier weekly_capacity is insufficient (peak shortfall ~{max_shortfall:,.1f} units at Wk {worst_wk})")
    if not bottlenecks:
        bottlenecks.append("Multiple constraints jointly make the problem infeasible (e.g., lead time + initial inventory + capacity + end-of-horizon safety).")
    return bottlenecks


def audit_economic_parameters(data: dict) -> list[str]:
    warnings: list[str] = []
    suppliers = data.get("suppliers") or []
    min_p_mult = min(float(s["price_multiplier"]) for s in suppliers) if suppliers else 1.0
    for sku in data.get("skus", []):
        min_unit_cost = float(sku["base_unit_cost"]) * min_p_mult
        b_pen = float(sku["backorder_penalty"])
        if b_pen + 1e-9 < min_unit_cost:
            warnings.append(
                f"Economic parameter alert for {sku['id']}: backorder_penalty ({b_pen:,.2f}) < min unit purchase cost ({min_unit_cost:,.2f}). "
                "MILP may rationally skip replenishment (fill_rate -> 0%) unless min_fill_rate or end_of_horizon_safety is enforced."
            )
    if not data.get("end_of_horizon_safety", False) and data.get("min_fill_rate") is None:
        warnings.append(
            "Ending inventory is unprotected at horizon end (end_of_horizon_safety=False and min_fill_rate=None); "
            "MILP may draw ending inventory down to 0."
        )
    return warnings


def compute_override_impact(base_opt: dict, override_opt: dict) -> dict:
    base_cost = float(base_opt["total_cost"])
    ov_cost = float(override_opt["total_cost"])
    diff = ov_cost - base_cost
    pct = (diff / base_cost * 100.0) if base_cost > 1e-12 else 0.0
    return {
        "cost_of_override": diff,
        "cost_of_override_pct": pct,
        "purchase_diff": float(override_opt["purchase_cost"]) - float(base_opt["purchase_cost"]),
        "fixed_diff": float(override_opt["fixed_order_cost"]) - float(base_opt["fixed_order_cost"]),
        "holding_diff": float(override_opt["holding_cost"]) - float(base_opt["holding_cost"]),
        "backorder_diff": float(override_opt["backorder_cost"]) - float(base_opt["backorder_cost"]),
        "safety_diff": float(override_opt["safety_stock_penalty"]) - float(base_opt["safety_stock_penalty"]),
        "orders_diff": int(override_opt["total_orders"]) - int(base_opt["total_orders"]),
        "fill_rate_diff_pp": (float(override_opt["fill_rate"]) - float(base_opt["fill_rate"])) * 100.0,
        "peak_wh_diff": float(override_opt["peak_warehouse"]) - float(base_opt["peak_warehouse"]),
        "working_capital_diff": float(override_opt["avg_working_capital"]) - float(base_opt["avg_working_capital"]),
    }
