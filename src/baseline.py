import time
from fractions import Fraction

import numpy as np

from src.model import evaluate_plan, extract_arrays, is_plan_feasible


def solve_heuristic_baseline(data: dict) -> dict:
    t_start = time.perf_counter()
    a = extract_arrays(data)
    S, N, T, w_max = a["S"], a["N"], a["T"], a["w_max"]
    q = np.zeros((S, N, T), dtype=float)
    sup_order = sorted(range(S), key=lambda idx: float(a["p_mults"][idx]))
    inv_proj = (a["inits"] - a["init_bo"])[:, None] + np.cumsum(a["in_transit"] - a["demands"], axis=1)
    used_vols = a["vols"] @ np.maximum(0.0, inv_proj)
    arrivals_cur = a["in_transit"].copy()
    pre_demand_vol = np.zeros(T, dtype=float)
    for t in range(T):
        prev_pos = np.maximum(0.0, a["inits"]) if t == 0 else np.maximum(0.0, inv_proj[:, t - 1])
        pre_demand_vol[t] = float(np.dot(a["vols"], prev_pos + arrivals_cur[:, t]))

    weekly_budget = a["weekly_budget"]
    total_budget = a["total_budget"]
    weekly_spend = np.zeros(T, dtype=float)
    total_spend = 0.0
    sup_ordered_week = np.zeros((S, T), dtype=bool)
    joint_rep = a["joint_replenishment"]
    enforce_peak = a["enforce_peak_receipt_cap"]

    for t in range(T):
        for s_idx in sup_order:
            arr_t = t + a["leads"][s_idx]
            if arr_t >= T:
                continue
            moq_mult, sup_rem = float(a["moq_mults"][s_idx]), float(a["caps"][s_idx, t]) - float(np.sum(q[s_idx, :, t]))
            for i in range(N):
                moq_val = float(a["base_moqs"][i]) * moq_mult
                if sup_rem < moq_val - 1e-6 or inv_proj[i, arr_t] >= a["safeties"][i] - 1e-6:
                    continue
                desired = max(float(a["safeties"][i] - inv_proj[i, arr_t]), moq_val)
                ps = float(a["pack_sizes"][i])
                if ps > 0.0 and a["integer_orders"]:
                    eff_step = float(Fraction(str(ps)).limit_denominator(10000).numerator)
                elif ps > 0.0:
                    eff_step = ps
                elif a["integer_orders"]:
                    eff_step = 1.0
                else:
                    eff_step = 0.0
                if eff_step > 0.0:
                    desired = float(np.ceil(desired / eff_step - 1e-9) * eff_step)
                if a["vols"][i] <= 1e-12:
                    wh_headroom = float("inf")
                else:
                    wh_headroom = float(np.min(np.maximum(0.0, (w_max - used_vols[arr_t:]) / a["vols"][i])))
                    if enforce_peak:
                        peak_headroom = float(np.min(np.maximum(0.0, (w_max - pre_demand_vol[arr_t:]) / a["vols"][i])))
                        wh_headroom = min(wh_headroom, peak_headroom)

                unit_price = float(a["base_costs"][i] * a["p_mults"][s_idx])
                if joint_rep:
                    fc_inc = float(a["line_costs"][s_idx]) + (0.0 if sup_ordered_week[s_idx, t] else float(a["k_costs"][s_idx]))
                else:
                    fc_inc = float(a["k_costs"][s_idx])

                budget_cap = float("inf")
                if weekly_budget is not None:
                    rem_wb = weekly_budget - weekly_spend[t] - fc_inc
                    if rem_wb < -1e-9:
                        continue
                    if unit_price > 1e-12:
                        budget_cap = min(budget_cap, max(0.0, rem_wb) / unit_price)
                if total_budget is not None:
                    rem_tb = total_budget - total_spend - fc_inc
                    if rem_tb < -1e-9:
                        continue
                    if unit_price > 1e-12:
                        budget_cap = min(budget_cap, max(0.0, rem_tb) / unit_price)

                raw_qty = min(desired, sup_rem, wh_headroom, budget_cap)
                if eff_step > 0.0:
                    qty = float(np.floor(raw_qty / eff_step + 1e-9) * eff_step)
                else:
                    qty = raw_qty
                if qty >= moq_val - 1e-6 and qty > 1e-6:
                    q[s_idx, i, t] = qty
                    old_pos = np.maximum(0.0, inv_proj[i, arr_t:])
                    inv_proj[i, arr_t:] += qty
                    new_pos = np.maximum(0.0, inv_proj[i, arr_t:])
                    delta_pos = new_pos - old_pos
                    used_vols[arr_t:] += a["vols"][i] * delta_pos
                    arrivals_cur[i, arr_t] += qty
                    pre_demand_vol[arr_t] += a["vols"][i] * qty
                    if arr_t + 1 < T:
                        pre_demand_vol[arr_t + 1 :] += a["vols"][i] * delta_pos[:-1]
                    sup_rem -= qty
                    spend_inc = qty * unit_price + fc_inc
                    weekly_spend[t] += spend_inc
                    total_spend += spend_inc
                    sup_ordered_week[s_idx, t] = True

    solve_time = time.perf_counter() - t_start
    metrics = evaluate_plan(data, q, arrays=a)
    return {"success": is_plan_feasible(metrics), "solve_time_sec": float(solve_time), **metrics}
