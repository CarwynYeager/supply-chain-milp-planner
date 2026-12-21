import copy
import os
from concurrent.futures import ProcessPoolExecutor

from src.baseline import solve_heuristic_baseline
from src.model import load_sc_data, solve_milp


def mutate_scenario(data: dict, disruption_factor: float = 1.0, supplier_id: str | None = "SUP-1", start_week: int = 4, num_weeks: int = 3, surge_factor: float = 1.0, peak_weeks: tuple[int, ...] = (8, 9, 10, 11), w_max: float | None = None, safety_mult: float = 1.0, fixed_cost_mult: float = 1.0, joint_replenishment: bool | None = None, end_of_horizon_safety: bool | None = None, weekly_budget: float | None = None, total_budget: float | None = None, pack_size_override: float | None = None, enforce_peak_receipt_cap: bool | None = None, integer_orders: bool | None = None) -> dict:
    m = copy.deepcopy(data)
    if w_max is not None:
        m["warehouse_capacity"] = float(w_max)
    if joint_replenishment is not None:
        m["joint_replenishment"] = bool(joint_replenishment)
    if end_of_horizon_safety is not None:
        m["end_of_horizon_safety"] = bool(end_of_horizon_safety)
    if enforce_peak_receipt_cap is not None:
        m["enforce_peak_receipt_cap"] = bool(enforce_peak_receipt_cap)
    if integer_orders is not None:
        m["integer_orders"] = bool(integer_orders)
    if weekly_budget is not None:
        m["weekly_budget"] = float(weekly_budget) if weekly_budget > 0 else None
    if total_budget is not None:
        m["total_budget"] = float(total_budget) if total_budget > 0 else None
    for sup in m["suppliers"]:
        if abs(fixed_cost_mult - 1.0) > 1e-9:
            sup["fixed_order_cost"] = round(float(sup["fixed_order_cost"]) * float(fixed_cost_mult), 2)
        if abs(disruption_factor - 1.0) > 1e-9 and (supplier_id is None or sup["id"] == supplier_id):
            for t in range(start_week, min(start_week + num_weeks, len(sup["weekly_capacity"]))):
                sup["weekly_capacity"][t] = round(float(sup["weekly_capacity"][t]) * float(disruption_factor), 2)
    for sku in m["skus"]:
        if pack_size_override is not None:
            if pack_size_override > 0:
                sku["pack_size"] = float(pack_size_override)
            else:
                sku.pop("pack_size", None)
        if abs(safety_mult - 1.0) > 1e-9:
            sku["safety_stock"] = round(float(sku["safety_stock"]) * float(safety_mult), 2)
        if abs(surge_factor - 1.0) > 1e-9:
            for t in peak_weeks:
                if 0 <= t < len(sku["demand"]):
                    sku["demand"][t] = round(float(sku["demand"][t]) * float(surge_factor), 2)
    return m


def _run_pair(stressed: dict, mip_rel_gap: float) -> dict:
    base, opt = solve_heuristic_baseline(stressed), solve_milp(stressed, mip_rel_gap=mip_rel_gap, time_limit=60.0)
    ok = bool(base.get("success")) and bool(opt.get("success"))
    sav = float(base["total_cost"] - opt["total_cost"]) if ok else None
    return {"success": ok, "optimal": bool(opt.get("optimal", False)), "baseline": base, "milp": opt, "savings": sav, "savings_pct": float(sav / base["total_cost"] * 100.0) if ok and base["total_cost"] > 0 else None}


def run_disruption_scenario(data: dict, supplier_id: str = "SUP-1", capacity_factor: float = 0.5, start_week: int = 4, num_weeks: int = 3, mip_rel_gap: float = 1e-3) -> dict:
    return _run_pair(mutate_scenario(data, disruption_factor=capacity_factor, supplier_id=supplier_id, start_week=start_week, num_weeks=num_weeks), mip_rel_gap)


def run_demand_surge_scenario(data: dict, surge_factor: float = 1.25, peak_weeks: tuple[int, ...] = (8, 9, 10, 11), mip_rel_gap: float = 1e-3) -> dict:
    return _run_pair(mutate_scenario(data, surge_factor=surge_factor, peak_weeks=peak_weeks), mip_rel_gap)


def _tradeoff_row(mult: float, res: dict) -> dict:
    ok = bool(res.get("success"))
    return {"safety_multiplier": float(mult), "success": ok, "optimal": bool(res.get("optimal", False)), "total_cost": float(res["total_cost"]) if ok else None, "safety_stock_penalty": float(res["safety_stock_penalty"]) if ok else None, "operating_cost": float(res["total_cost"] - res["safety_stock_penalty"]) if ok else None, "fill_rate": float(res["fill_rate"]) if ok else None, "peak_warehouse": float(res["peak_warehouse"]) if ok else None, "holding_cost": float(res["holding_cost"]) if ok else None, "total_orders": int(res["total_orders"]) if ok else None}


def run_service_cost_tradeoff(data: dict, multipliers: list[float] | None = None, mip_rel_gap: float = 1e-3) -> list[dict]:
    mults = [0.5, 1.0, 1.5, 2.0] if multipliers is None else multipliers
    results = [solve_milp(mutate_scenario(data, safety_mult=m), mip_rel_gap=mip_rel_gap) for m in mults]
    return [_tradeoff_row(m, r) for m, r in zip(mults, results)]


def _mono_result(by_scale: dict[float, dict], scales: list[float], scale_low: float, scale_high: float) -> dict:
    results = [by_scale[s] for s in scales]
    all_opt = all(bool(r.get("success")) and bool(r.get("optimal")) for r in results)
    orders = [int(r["total_orders"]) for r in results] if all_opt else []
    return {"low": by_scale[float(scale_low)], "mid": by_scale[1.0], "high": by_scale[float(scale_high)], "points": [{"scale": s, "res": r} for s, r in zip(scales, results)], "monotone_ok": all_opt and all(orders[i] >= orders[i + 1] for i in range(len(orders) - 1))}


def run_fixed_cost_monotonicity(data: dict, scale_low: float = 0.5, scale_high: float = 2.0, mip_rel_gap: float = 1e-3) -> dict:
    scales = sorted({float(scale_low), 1.0, float(scale_high)})
    results = [solve_milp(mutate_scenario(data, fixed_cost_mult=s), mip_rel_gap=mip_rel_gap) for s in scales]
    return _mono_result(dict(zip(scales, results)), scales, scale_low, scale_high)


def _worker_stress_task(args: tuple[str, dict, float]) -> dict:
    kind, data, mip_rel_gap = args
    if kind == "pair":
        return _run_pair(data, mip_rel_gap)
    return solve_milp(data, mip_rel_gap=mip_rel_gap)


def run_stress_suite(data: dict, mip_rel_gap: float = 1e-3, primary_supplier: str | None = None) -> dict:
    primary, mults, scales = primary_supplier or data["suppliers"][0]["id"], [0.5, 1.0, 1.5, 2.0], [0.5, 1.0, 2.0]
    specs = [
        ("pair", mutate_scenario(data, disruption_factor=0.5, supplier_id=primary, start_week=4, num_weeks=3), mip_rel_gap),
        ("pair", mutate_scenario(data, surge_factor=1.25, peak_weeks=(8, 9, 10, 11)), mip_rel_gap),
        *[("milp", mutate_scenario(data, safety_mult=m), mip_rel_gap) for m in mults],
        *[("milp", mutate_scenario(data, fixed_cost_mult=s), mip_rel_gap) for s in scales if s != 1.0],
    ]
    try:
        with ProcessPoolExecutor(max_workers=min(len(specs), os.cpu_count() or 2, 4)) as ex:
            res = list(ex.map(_worker_stress_task, specs))
    except (OSError, PermissionError, RuntimeError):
        res = [_worker_stress_task(sp) for sp in specs]
    dis, sur = res[0], res[1]
    tr_map = dict(zip(mults, res[2 : 2 + len(mults)]))
    extra_scales = [s for s in scales if s != 1.0]
    mo_map = {1.0: tr_map[1.0], **dict(zip(extra_scales, res[2 + len(mults) :]))}
    return {"disruption": dis, "surge": sur, "tradeoff": [_tradeoff_row(m, tr_map[m]) for m in mults], "monotonicity": _mono_result(mo_map, scales, 0.5, 2.0)}


def main() -> None:
    s = run_stress_suite(load_sc_data())
    for lbl, r in [("Disruption", s["disruption"]), ("Surge", s["surge"])]:
        pct_str = f"{r['savings_pct']:.2f}%" if r["savings_pct"] is not None else "N/A"
        print(f"{lbl}: Base=${r['baseline']['total_cost']:,.2f} MILP=${r['milp']['total_cost']:,.2f} ({pct_str})" if r["success"] else f"{lbl}: FAILED")
    for row in s["tradeoff"]:
        print(f"Safety x{row['safety_multiplier']:.1f}: Total=${row['total_cost']:,.2f} Op=${row['operating_cost']:,.2f} Fill={row['fill_rate']*100:.2f}%" if row["success"] else f"Safety x{row['safety_multiplier']:.1f}: FAILED")
    print(f"Monotonicity ok={s['monotonicity']['monotone_ok']}:", [(pt["scale"], pt["res"].get("total_orders")) for pt in s["monotonicity"]["points"]])


if __name__ == "__main__":
    main()
