import time

import numpy as np

from src.model import _effective_order_steps, evaluate_plan, extract_arrays, is_plan_feasible


def _run_greedy_baseline(data: dict, use_silver_meal: bool = False) -> dict:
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
    cash_outflow_budget = a["cash_outflow_budget"]
    weekly_spend = np.zeros(T, dtype=float)
    weekly_cash_out = np.zeros(T, dtype=float)
    total_spend = 0.0
    sup_ordered_week = np.zeros((S, T), dtype=bool)
    joint_rep = a["joint_replenishment"]
    enforce_peak = a["enforce_peak_receipt_cap"]
    steps, _ = _effective_order_steps(a["pack_sizes"], a["integer_orders"])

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
                if joint_rep:
                    fc_inc = float(a["line_costs"][s_idx]) + (0.0 if sup_ordered_week[s_idx, t] else float(a["k_costs"][s_idx]))
                else:
                    fc_inc = float(a["k_costs"][s_idx])

                lot_qty = float(a["safeties"][i] - inv_proj[i, arr_t])
                if use_silver_meal:
                    h_i = float(a["h_costs"][i])
                    hold_acc = 0.0
                    best_avg = fc_inc
                    for m in range(1, T - arr_t):
                        d_m = float(a["demands"][i, arr_t + m])
                        cand_hold = hold_acc + m * h_i * d_m
                        cand_avg = (fc_inc + cand_hold) / (m + 1)
                        if cand_avg <= best_avg + 1e-9:
                            lot_qty += d_m
                            hold_acc = cand_hold
                            best_avg = cand_avg
                        else:
                            break

                desired = max(lot_qty, moq_val)
                eff_step = float(steps[i]) if (a["pack_sizes"][i] > 0.0 or a["integer_orders"]) else 0.0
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
                pay_t = t + int(round(float(a["payment_terms"][s_idx]) / 7.0))
                if cash_outflow_budget is not None and 0 <= pay_t < T:
                    rem_co = cash_outflow_budget - weekly_cash_out[pay_t] - fc_inc
                    if rem_co < -1e-9:
                        continue
                    if unit_price > 1e-12:
                        budget_cap = min(budget_cap, max(0.0, rem_co) / unit_price)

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
                    if 0 <= pay_t < T:
                        weekly_cash_out[pay_t] += spend_inc
                    sup_ordered_week[s_idx, t] = True

    solve_time = time.perf_counter() - t_start
    metrics = evaluate_plan(data, q, arrays=a)
    return {"success": is_plan_feasible(metrics), "solve_time_sec": float(solve_time), **metrics}


def solve_heuristic_baseline(data: dict) -> dict:
    return _run_greedy_baseline(data, use_silver_meal=False)


def solve_silver_meal_baseline(data: dict) -> dict:
    return _run_greedy_baseline(data, use_silver_meal=True)
