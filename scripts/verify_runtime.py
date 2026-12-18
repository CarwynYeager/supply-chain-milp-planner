import argparse
import copy
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import _build_procurement_excel_bytes, _build_schedule_rows, load_disk_cache
from openpyxl import load_workbook
from src.baseline import solve_heuristic_baseline
from src.model import diagnose_infeasibility, load_sc_data, solve_milp, validate_sc_data
from src.predict_optimize import load_retail_history, run_predict_then_optimize, validate_retail_history
from src.stress_test import mutate_scenario, run_stress_suite


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def verify_core() -> dict:
    base_data = load_sc_data()
    ok_data, err_data = validate_sc_data(base_data)
    if not ok_data:
        raise AssertionError(f"Base dataset validation failed: {err_data}")

    history_df = load_retail_history()
    ok_hist, err_hist = validate_retail_history(
        history_df,
        min_skus=len(base_data["skus"]),
        min_weeks=int(base_data["horizon"]) + 24,
    )
    if not ok_hist:
        raise AssertionError(f"Retail history validation failed: {err_hist}")

    disk_cache = load_disk_cache()
    required_cache_keys = {"metadata", "pairs", "stress_suite", "stress_suites", "pto_default", "live_default"}
    if not disk_cache or not required_cache_keys.issubset(disk_cache.keys()):
        raise AssertionError("Precomputed disk cache is missing, stale (code/data hash mismatch), or incomplete.")

    base_w_max = float(base_data["warehouse_capacity"])
    sup1_id = base_data["suppliers"][0]["id"]
    scenarios = [
        ("Base Case", mutate_scenario(base_data, disruption_factor=1.0, supplier_id=sup1_id, surge_factor=1.0, w_max=base_w_max, safety_mult=1.0, fixed_cost_mult=1.0)),
        ("Supply Disruption", mutate_scenario(base_data, disruption_factor=0.5, supplier_id=sup1_id, surge_factor=1.0, w_max=base_w_max, safety_mult=1.0, fixed_cost_mult=1.0)),
        ("Peak Surge", mutate_scenario(base_data, disruption_factor=1.0, supplier_id=sup1_id, surge_factor=1.25, w_max=base_w_max, safety_mult=1.0, fixed_cost_mult=1.0)),
        ("Custom What-If", mutate_scenario(base_data, disruption_factor=0.8, supplier_id=sup1_id, surge_factor=1.1, w_max=base_w_max, safety_mult=1.25, fixed_cost_mult=1.0)),
    ]

    scenario_summary = {}
    for label, sc_data in scenarios:
        base_res = solve_heuristic_baseline(sc_data)
        milp_res = solve_milp(sc_data, mip_rel_gap=1e-3, time_limit=30.0)
        if not milp_res.get("success"):
            raise AssertionError(f"{label} MILP failed: {milp_res.get('message')}")
        if not _is_finite(milp_res["total_cost"]) or not _is_finite(base_res["total_cost"]):
            raise AssertionError(f"{label} produced non-finite cost")
        if milp_res["total_cost"] > base_res["total_cost"] + 1e-4:
            raise AssertionError(f"{label} MILP cost {milp_res['total_cost']} exceeded baseline {base_res['total_cost']}")
        if milp_res["peak_warehouse"] > sc_data["warehouse_capacity"] + 1e-4:
            raise AssertionError(f"{label} peak warehouse {milp_res['peak_warehouse']} exceeded cap {sc_data['warehouse_capacity']}")
        for kpi in ("avg_working_capital", "avg_wos", "inventory_turnover"):
            if not _is_finite(milp_res.get(kpi, -1.0)) or float(milp_res[kpi]) < 0.0:
                raise AssertionError(f"{label} invalid operational KPI {kpi}: {milp_res.get(kpi)}")
        scenario_summary[label] = {
            "baseline_cost": round(float(base_res["total_cost"]), 2),
            "milp_cost": round(float(milp_res["total_cost"]), 2),
            "peak_warehouse": round(float(milp_res["peak_warehouse"]), 2),
        }

    base_milp = solve_milp(base_data, mip_rel_gap=1e-3, time_limit=30.0)
    sched_rows = _build_schedule_rows(base_milp, base_data, start_week=1)
    wh_rows = [{"Week": f"Wk {t + 1}", "Warehouse Used": round(float(base_milp["warehouse_usage"][t]), 2)} for t in range(int(base_data["horizon"]))]
    xlsx_bytes = _build_procurement_excel_bytes(base_data, solve_heuristic_baseline(base_data), base_milp, sched_rows, wh_rows)
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    expected_sheets = ["Executive KPIs", "PO Schedule", "Weekly Inventory & Capacity"]
    if wb.sheetnames != expected_sheets:
        raise AssertionError(f"Unexpected Excel sheets: {wb.sheetnames}")

    tight_data = copy.deepcopy(base_data)
    tight_data["end_of_horizon_safety"] = True
    tight_data["weekly_budget"] = 100.0
    bottlenecks = diagnose_infeasibility(tight_data)
    if not any("weekly_budget" in b for b in bottlenecks):
        raise AssertionError(f"diagnose_infeasibility missed weekly_budget: {bottlenecks}")

    suite = run_stress_suite(base_data, mip_rel_gap=1e-3)
    if not suite["disruption"]["milp"]["success"] or not suite["surge"]["milp"]["success"]:
        raise AssertionError("Stress suite disruption/surge failed")
    if len(suite["tradeoff"]) == 0:
        raise AssertionError("Stress suite tradeoff is empty")

    pto = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3, scale_to_base=True)
    if not pto.get("success", True):
        raise AssertionError(f"Predict-then-Optimize failed: {pto.get('message')}")
    if pto["oracle_on_actual"]["total_cost"] > pto["pto_on_actual"]["total_cost"] + 1e-3:
        raise AssertionError("Oracle cost exceeded PTO cost")

    return {
        "disk_cache_keys": len(disk_cache),
        "scenarios": scenario_summary,
        "tradeoff_points": len(suite["tradeoff"]),
        "pto_cost": round(float(pto["pto_on_actual"]["total_cost"]), 2),
        "oracle_cost": round(float(pto["oracle_on_actual"]["total_cost"]), 2),
    }


def verify_ui() -> dict:
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as exc:
        return {"ui_smoke": "SKIPPED", "reason": str(exc)}

    app_file = ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    if len(at.exception) > 0:
        raise AssertionError(f"Streamlit AppTest initial run raised exceptions: {[str(e.value) for e in at.exception]}")
    if len(at.tabs) != 4:
        raise AssertionError(f"Expected 4 tabs in app.py, found {len(at.tabs)}")
    return {"ui_smoke": "PASS", "tabs": len(at.tabs), "metrics": len(at.metric)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Runtime verification harness for Supply Chain MILP Planner")
    parser.add_argument("--mode", choices=["all", "core", "ui"], default="all")
    parser.add_argument("--artifact-out", type=Path, default=None)
    args = parser.parse_args()

    report = {"mode": args.mode}
    if args.mode in ("all", "core"):
        report["core"] = verify_core()
    if args.mode in ("all", "ui"):
        report["ui"] = verify_ui()

    if args.artifact_out is not None:
        args.artifact_out.parent.mkdir(parents=True, exist_ok=True)
        args.artifact_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("RUNTIME_VERIFY_PASS=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
