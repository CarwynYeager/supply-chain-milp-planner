from src.baseline import solve_heuristic_baseline
from src.model import load_sc_data, solve_milp


def main() -> None:
    data = load_sc_data()
    base, opt = solve_heuristic_baseline(data), solve_milp(data)
    if not base.get("success") or not opt.get("success"):
        print(f"Solve failed -> Baseline: {base.get('message', base.get('success'))} | MILP: {opt.get('message', opt.get('success'))}")
        return
    sav = base["total_cost"] - opt["total_cost"]
    for name, r in [("Heuristic Baseline", base), ("Optimal MILP      ", opt)]:
        print(f"{name} | Total Cost: ${r['total_cost']:,.2f} | Orders: {r['total_orders']} | Fill Rate: {r['fill_rate']*100:.2f}% | Peak WH: {r['peak_warehouse']:.1f} m3 | Time: {r['solve_time_sec']:.3f}s")
    sav_pct = f"{sav / base['total_cost'] * 100.0:.2f}%" if base["total_cost"] > 0 else "N/A"
    print(f"Savings: ${sav:,.2f} ({sav_pct})")
    for lbl, k in [("Purchase", "purchase_cost"), ("Fixed Order", "fixed_order_cost"), ("Holding", "holding_cost"), ("Backorder", "backorder_cost"), ("SS Penalty", "safety_stock_penalty"), ("Total", "total_cost")]:
        print(f"{lbl:<12} | Base: ${base[k]:>10,.2f} | MILP: ${opt[k]:>10,.2f} | Diff: ${opt[k] - base[k]:>+10,.2f}")


if __name__ == "__main__":
    main()
