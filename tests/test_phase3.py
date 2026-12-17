import numpy as np

from src.baseline import solve_heuristic_baseline
from src.model import load_sc_data, solve_milp


def test_milp_optimal_and_evaluator_consistency() -> None:
    data = load_sc_data()
    res = solve_milp(data)
    assert res["success"]
    assert res["warehouse_ok"]
    assert res["supplier_cap_ok"]
    assert res["moq_ok"]
    assert abs(res["objective"] - res["total_cost"]) <= 1e-4


def test_milp_inventory_and_moq_invariants() -> None:
    data = load_sc_data()
    res = solve_milp(data)
    T = int(data["horizon"])
    suppliers = data["suppliers"]
    skus = data["skus"]
    w_max = float(data["warehouse_capacity"])

    q = res["q"]
    inv = res["inventory"]
    bo = res["backorder"]

    for i, sku in enumerate(skus):
        prev_net = float(sku["initial_inventory"])
        in_transit = [float(v) for v in sku.get("in_transit", [])]
        demand = [float(v) for v in sku["demand"]]
        for t in range(T):
            arr = in_transit[t] if t < len(in_transit) else 0.0
            for s_idx, sup in enumerate(suppliers):
                lead = int(sup["lead_time"])
                if t - lead >= 0:
                    arr += float(q[s_idx, i, t - lead])
            curr_net = float(inv[i, t] - bo[i, t])
            assert abs(curr_net - (prev_net + arr - demand[t])) <= 1e-6
            prev_net = curr_net

    for t in range(T):
        vol_t = sum(float(skus[i]["volume"]) * float(inv[i, t]) for i in range(len(skus)))
        assert vol_t <= w_max + 1e-6

    for s_idx, sup in enumerate(suppliers):
        moq_mult = float(sup["moq_multiplier"])
        caps = [float(v) for v in sup["weekly_capacity"]]
        for t in range(T):
            assert float(np.sum(q[s_idx, :, t])) <= caps[t] + 1e-6
            for i, sku in enumerate(skus):
                moq_val = float(sku["base_moq"]) * moq_mult
                qty = float(q[s_idx, i, t])
                assert qty == 0.0 or qty >= moq_val - 1e-6


def test_baseline_feasible_and_milp_outperforms() -> None:
    data = load_sc_data()
    base = solve_heuristic_baseline(data)
    opt = solve_milp(data)
    assert base["success"]
    assert base["warehouse_ok"]
    assert base["supplier_cap_ok"]
    assert base["moq_ok"]
    assert opt["success"]
    savings_pct = (base["total_cost"] - opt["total_cost"]) / base["total_cost"]
    assert savings_pct >= 0.03
