from src.model import load_sc_data
from src.stress_test import (
    run_demand_surge_scenario,
    run_disruption_scenario,
    run_fixed_cost_monotonicity,
    run_service_cost_tradeoff,
)


def test_supplier_disruption_stress() -> None:
    data = load_sc_data()
    res = run_disruption_scenario(data)
    assert res["baseline"]["success"]
    assert res["milp"]["success"]
    assert res["milp"]["warehouse_ok"]
    assert res["milp"]["supplier_cap_ok"]
    assert res["milp"]["moq_ok"]
    assert res["milp"]["total_cost"] < res["baseline"]["total_cost"]


def test_peak_demand_surge_stress() -> None:
    data = load_sc_data()
    res = run_demand_surge_scenario(data)
    assert res["baseline"]["success"]
    assert res["milp"]["success"]
    assert res["milp"]["warehouse_ok"]
    assert res["milp"]["supplier_cap_ok"]
    assert res["milp"]["moq_ok"]
    assert res["milp"]["total_cost"] < res["baseline"]["total_cost"]


def test_service_cost_tradeoff_curve() -> None:
    data = load_sc_data()
    rows = run_service_cost_tradeoff(data, multipliers=[0.5, 1.0, 1.5])
    assert len(rows) == 3
    for row in rows:
        assert row["success"]
    costs = [r["total_cost"] for r in rows]
    assert costs[0] <= costs[1] + 1e-1
    assert costs[1] <= costs[2] + 1e-1


def test_fixed_order_cost_monotonicity() -> None:
    data = load_sc_data()
    res = run_fixed_cost_monotonicity(data, scale_low=0.5, scale_high=2.0)
    assert res["low"]["success"]
    assert res["high"]["success"]
    assert res["high"]["total_orders"] <= res["low"]["total_orders"]
    assert res["high"]["total_cost"] >= res["low"]["total_cost"]
