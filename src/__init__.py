from importlib import import_module

_EXPORT_MAP = {
    "solve_heuristic_baseline": "src.baseline",
    "SAFETY_PENALTY_MULT": "src.model",
    "evaluate_plan": "src.model",
    "is_plan_feasible": "src.model",
    "load_sc_data": "src.model",
    "solve_milp": "src.model",
    "validate_sc_data": "src.model",
    "forecast_cluster_demands": "src.predict_optimize",
    "generate_retail_history": "src.predict_optimize",
    "load_retail_history": "src.predict_optimize",
    "run_predict_then_optimize": "src.predict_optimize",
    "segment_skus": "src.predict_optimize",
    "validate_retail_history": "src.predict_optimize",
    "run_demand_surge_scenario": "src.stress_test",
    "run_disruption_scenario": "src.stress_test",
    "run_fixed_cost_monotonicity": "src.stress_test",
    "run_service_cost_tradeoff": "src.stress_test",
    "run_stress_suite": "src.stress_test",
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str):
    if name in _EXPORT_MAP:
        mod = import_module(_EXPORT_MAP[name])
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
