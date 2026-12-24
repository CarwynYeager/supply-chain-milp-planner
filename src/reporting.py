import io
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.predict_optimize import normalize_retail_history_df, validate_retail_history
from src.stress_test import mutate_scenario


def _to_json(obj):
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": obj.tolist()}
    if isinstance(obj, pd.DataFrame):
        return {"__df__": obj.to_dict(orient="split")}
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    return {k: _to_json(v) for k, v in obj.items()} if isinstance(obj, dict) else ([_to_json(v) for v in obj] if isinstance(obj, list) else obj)


def _from_json(obj):
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return np.asarray(obj["__ndarray__"])
        return pd.DataFrame(**obj["__df__"]) if "__df__" in obj else {k: _from_json(v) for k, v in obj.items()}
    return [_from_json(v) for v in obj] if isinstance(obj, list) else obj


def _apply_policy(data: dict, joint_rep: bool, end_safety: bool, pack_size: float | None, weekly_budget: float, peak_receipt_cap: bool = False, integer_orders: bool = False, w_max: float | None = None, total_budget: float = 0.0, cash_outflow_budget: float = 0.0, max_supplier_share: float | None = None) -> dict:
    ps_override = None if pack_size is None else (float(pack_size) if pack_size > 0 else 0.0)
    return mutate_scenario(
        data,
        w_max=float(w_max) if w_max is not None else None,
        joint_replenishment=bool(joint_rep),
        end_of_horizon_safety=bool(end_safety),
        weekly_budget=float(weekly_budget) if weekly_budget > 0 else 0.0,
        total_budget=float(total_budget) if total_budget > 0 else 0.0,
        cash_outflow_budget=float(cash_outflow_budget) if cash_outflow_budget > 0 else 0.0,
        max_supplier_share=float(max_supplier_share) if max_supplier_share is not None else None,
        pack_size_override=ps_override,
        enforce_peak_receipt_cap=bool(peak_receipt_cap),
        integer_orders=bool(integer_orders) if (integer_orders or "integer_orders" in data) else None,
    )


def _parse_csv_upload(csv_bytes: bytes, min_skus: int, min_weeks: int) -> tuple[bool, pd.DataFrame | str]:
    try:
        df = normalize_retail_history_df(pd.read_csv(io.BytesIO(csv_bytes)))
        ok, err = validate_retail_history(df, min_skus=min_skus, min_weeks=min_weeks)
        if not ok:
            return False, f"Invalid Retail History CSV: {err}"
        df = df.copy()
        df["week"] = pd.to_numeric(df["week"]).astype(int)
        df["demand"] = pd.to_numeric(df["demand"]).astype(float)
        df["unit_price"] = pd.to_numeric(df["unit_price"]).astype(float)
        if "unit_cost" in df.columns:
            df["unit_cost"] = pd.to_numeric(df["unit_cost"]).astype(float)
        return True, df
    except Exception as exc:
        return False, f"Invalid Retail History CSV: {exc}"


def _fit_and_bold(ws) -> None:
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col_idx, col in enumerate(ws.columns, start=1):
        max_len = max((len(str(c.value)) for c in col if c.value is not None and not str(c.value).startswith("=")), default=0)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 42)


def _save_wb(wb) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _new_wb_sheet(title: str):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = title
    return wb, ws


def _append_formula_table(ws, headers: list[str], rows: list[dict] | pd.DataFrame, qty_col: str, unit_col: str, spend_col: str, qty_fmt: str = "#,##0.00", extra_sum_cols: tuple[str, ...] = ()) -> None:
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    ws.append(headers)
    has_formula = all(c in headers for c in (qty_col, unit_col, spend_col))
    if has_formula:
        q_i, u_i, s_i = headers.index(qty_col) + 1, headers.index(unit_col) + 1, headers.index(spend_col) + 1
        q_let, u_let, s_let = get_column_letter(q_i), get_column_letter(u_i), get_column_letter(s_i)
        extra_i = [headers.index(c) + 1 for c in extra_sum_cols if c in headers]
    if isinstance(rows, pd.DataFrame):
        n_rows = len(rows)
        row_iter = ([v.item() if hasattr(v, "item") else v for v in vals] for vals in zip(*(rows[h].tolist() if h in rows.columns else [None] * n_rows for h in headers)))
    else:
        n_rows = len(rows)
        row_iter = ([r[h].item() if hasattr(r.get(h), "item") else r.get(h) for h in headers] for r in rows)
    for row_idx, row_vals in enumerate(row_iter, start=2):
        if has_formula:
            row_vals[s_i - 1] = f"={q_let}{row_idx}*{u_let}{row_idx}"
        ws.append(row_vals)
        if has_formula:
            ws.cell(row=row_idx, column=q_i).number_format = qty_fmt
            ws.cell(row=row_idx, column=u_i).number_format = "#,##0.00"
            ws.cell(row=row_idx, column=s_i).number_format = "#,##0.00"
            for ci in extra_i:
                ws.cell(row=row_idx, column=ci).number_format = "#,##0.00"
    if n_rows and has_formula:
        tot_r = n_rows + 2
        tot_row = [None] * len(headers)
        tot_row[0] = "TOTAL"
        sum_cols = [(q_i, q_let, qty_fmt), (s_i, s_let, "#,##0.00"), *((ci, get_column_letter(ci), "#,##0.00") for ci in extra_i)]
        for ci, clet, _ in sum_cols:
            tot_row[ci - 1] = f"=SUM({clet}2:{clet}{tot_r - 1})"
        ws.append(tot_row)
        ws.cell(row=tot_r, column=1).font = Font(bold=True)
        for ci, _, nfmt in sum_cols:
            c_cell = ws.cell(row=tot_r, column=ci)
            c_cell.font = Font(bold=True)
            c_cell.number_format = nfmt
    _fit_and_bold(ws)


def _build_procurement_excel_bytes(sc_data: dict, base: dict, opt: dict, schedule_rows: list[dict], wh_inv_rows: list[dict]) -> bytes:
    from openpyxl.utils import get_column_letter

    curr = str(sc_data.get("currency_unit") or "USD")
    vol_u = str(sc_data.get("volume_unit") or "m3")
    wb, ws_kpi = _new_wb_sheet("Executive KPIs")
    kpi_defs = [
        (f"Total Cost ({curr})", base["total_cost"], opt["total_cost"], 2),
        (f"Purchase Cost ({curr})", base["purchase_cost"], opt["purchase_cost"], 2),
        (f"Fixed Order Cost ({curr})", base["fixed_order_cost"], opt["fixed_order_cost"], 2),
        (f"Holding Cost ({curr})", base["holding_cost"], opt["holding_cost"], 2),
        (f"Backorder Penalty ({curr})", base["backorder_cost"], opt["backorder_cost"], 2),
        (f"Safety Stock Penalty ({curr})", base["safety_stock_penalty"], opt["safety_stock_penalty"], 2),
        ("Demand Fill Rate (%)", base["fill_rate"] * 100.0, opt["fill_rate"] * 100.0, 2),
        ("Value-Weighted Fill Rate (%)", base.get("value_fill_rate", base["fill_rate"]) * 100.0, opt.get("value_fill_rate", opt["fill_rate"]) * 100.0, 2),
        ("Total Orders Placed", float(base["total_orders"]), float(opt["total_orders"]), 0),
        (f"Peak Warehouse Usage ({vol_u})", base["peak_warehouse"], opt["peak_warehouse"], 2),
        (f"Peak Mid-Week Receipt Volume ({vol_u})", base.get("peak_midweek_receipt", base["peak_warehouse"]), opt.get("peak_midweek_receipt", opt["peak_warehouse"]), 2),
        (f"Average Working Capital Tied Up ({curr})", base["avg_working_capital"], opt["avg_working_capital"], 2),
        (f"Average In-Transit Capital ({curr})", base.get("avg_in_transit_capital", 0.0), opt.get("avg_in_transit_capital", 0.0), 2),
        ("Average Weeks of Supply (WOS)", base["avg_wos"], opt["avg_wos"], 2),
        ("Annualized Inventory Turnover", base["inventory_turnover"], opt["inventory_turnover"], 2),
        ("Days Inventory Outstanding (DIO, days)", base.get("dio_days", base["avg_wos"] * 7.0), opt.get("dio_days", opt["avg_wos"] * 7.0), 2),
        ("Days Payable Outstanding (DPO, days)", base.get("dpo_days", 0.0), opt.get("dpo_days", 0.0), 2),
        ("Cash Conversion Cycle Proxy (DIO - DPO, days)", base.get("ccc_proxy_days", base["avg_wos"] * 7.0), opt.get("ccc_proxy_days", opt["avg_wos"] * 7.0), 2),
        (f"Post-Horizon Accounts Payable ({curr})", base.get("post_horizon_payables", 0.0), opt.get("post_horizon_payables", 0.0), 2),
    ]
    ws_kpi.append(["Metric", "Heuristic Baseline", "Optimal MILP", "Difference"])
    for row_idx, (lbl, bv, ov, prec) in enumerate(kpi_defs, start=2):
        b_val = int(round(bv)) if prec == 0 else round(float(bv), prec)
        o_val = int(round(ov)) if prec == 0 else round(float(ov), prec)
        ws_kpi.append([lbl, b_val, o_val, f"=C{row_idx}-B{row_idx}"])
        num_fmt = "#,##0" if prec == 0 else "#,##0.00"
        for col_i in (2, 3, 4):
            ws_kpi.cell(row=row_idx, column=col_i).number_format = num_fmt
    _fit_and_bold(ws_kpi)

    po_headers = list(schedule_rows[0].keys()) if schedule_rows else [
        "Order Week", "Arrival Week", "Supplier", "SKU", "SKU Name", "Lead Time (wks)",
        "MOQ", "Case-Pack", "PO Status", "Quantity", f"Unit Cost ({curr})",
        f"Purchase Spend ({curr})", f"Fixed Cost ({curr})",
        "PO Ref ID", "Order Date", "Expected Arrival Date", "UoM",
    ]
    _append_formula_table(
        wb.create_sheet("PO Schedule"), po_headers, schedule_rows,
        "Quantity", f"Unit Cost ({curr})", f"Purchase Spend ({curr})",
        qty_fmt="#,##0.00", extra_sum_cols=(f"Fixed Cost ({curr})",),
    )

    ws_wh = wb.create_sheet("Weekly Inventory & Capacity")
    wh_headers = list(wh_inv_rows[0].keys()) if wh_inv_rows else ["Week"]
    ws_wh.append(wh_headers)
    has_util = "Utilization (%)" in wh_headers and f"MILP Warehouse ({vol_u})" in wh_headers and f"Capacity ({vol_u})" in wh_headers
    if has_util:
        wh_col_let = get_column_letter(wh_headers.index(f"MILP Warehouse ({vol_u})") + 1)
        cap_col_let = get_column_letter(wh_headers.index(f"Capacity ({vol_u})") + 1)
        util_idx = wh_headers.index("Utilization (%)") + 1
    for row_idx, r in enumerate(wh_inv_rows, start=2):
        row_vals = [r.get(h) for h in wh_headers]
        if has_util:
            row_vals[util_idx - 1] = f"=IF({cap_col_let}{row_idx}>0,{wh_col_let}{row_idx}/{cap_col_let}{row_idx},0)"
        ws_wh.append(row_vals)
        if has_util:
            ws_wh.cell(row=row_idx, column=util_idx).number_format = "0.0%"
    _fit_and_bold(ws_wh)
    return _save_wb(wb)


def _build_tab4_excel_bytes(summary_rows: list[dict], sku_po_df: pd.DataFrame) -> bytes:
    wb, ws_sum = _new_wb_sheet("Forecast & Realized Summary")
    sum_headers = list(summary_rows[0].keys()) if summary_rows else ["Metric", "Value"]
    ws_sum.append(sum_headers)
    for r in summary_rows:
        ws_sum.append([r.get(h) for h in sum_headers])
    _fit_and_bold(ws_sum)

    sku_headers = list(sku_po_df.columns) if not sku_po_df.empty else [
        "Order Week", "Arrival Week", "Supplier", "Cluster Group", "SKU ID", "Category",
        "Cluster Qty", "Weight (%)", "Allocated Qty", "Median Retail Price",
        "Est Unit Cost", "Cost Basis", "Est Purchase Spend", "MOQ / Pack Advisory",
    ]
    _append_formula_table(
        wb.create_sheet("SKU-Level PO Schedule"), sku_headers, sku_po_df,
        "Allocated Qty", "Est Unit Cost", "Est Purchase Spend", qty_fmt="#,##0",
    )
    return _save_wb(wb)


def _build_schedule_rows(plan: dict, sc_data: dict, start_week: int = 1, plan_start_date: date | None = None) -> list[dict]:
    q_arr = plan["q"]
    curr = str(sc_data.get("currency_unit") or "USD")
    joint_rep = bool(sc_data.get("joint_replenishment", False))
    anchor_date = plan_start_date or date(2026, 1, 5)
    seen_po: set[tuple[int, int]] = set()
    rows: list[dict] = []
    for t in range(int(sc_data["horizon"])):
        ord_date = (anchor_date + timedelta(weeks=t)).isoformat()
        for s_idx, sup in enumerate(sc_data["suppliers"]):
            lead = int(sup["lead_time"])
            arr_date = (anchor_date + timedelta(weeks=t + lead)).isoformat()
            moq_mult = float(sup["moq_multiplier"])
            for i, sku in enumerate(sc_data["skus"]):
                qty = float(q_arr[s_idx, i, t])
                if qty <= 1e-6:
                    continue
                if joint_rep:
                    po_fc = float(sup["fixed_order_cost"]) if (t, s_idx) not in seen_po else 0.0
                    seen_po.add((t, s_idx))
                    line_fc = float(sup.get("line_order_cost") or 0.0)
                    row_fc = round(po_fc + line_fc, 2)
                else:
                    row_fc = round(float(sup["fixed_order_cost"]), 2)
                uc = float(sku["base_unit_cost"]) * float(sup["price_multiplier"])
                moq_val = round(float(sku["base_moq"]) * moq_mult, 2)
                ps_raw = sku.get("pack_size")
                ps_val = int(round(float(ps_raw))) if ps_raw not in (None, 0, 0.0) else None
                rows.append(
                    {
                        "Order Week": f"Wk {start_week + t}",
                        "Arrival Week": f"Wk {start_week + t + lead}",
                        "Supplier": f"{sup['id']} ({sup['name']})",
                        "SKU": sku["id"],
                        "SKU Name": sku.get("name", sku["id"]),
                        "Lead Time (wks)": lead,
                        "MOQ": moq_val,
                        "Case-Pack": ps_val,
                        "PO Status": "Planned",
                        "Quantity": round(qty, 2),
                        f"Unit Cost ({curr})": round(uc, 2),
                        f"Purchase Spend ({curr})": round(qty * uc, 2),
                        f"Fixed Cost ({curr})": row_fc,
                        "PO Ref ID": f"PO-W{start_week + t:02d}-{sup['id']}-{sku['id']}",
                        "Order Date": ord_date,
                        "Expected Arrival Date": arr_date,
                        "UoM": str(sku.get("uom", "EA")),
                    }
                )
    return rows


def format_milp_cost_label(opt: dict) -> str:
    if opt.get("optimal", True):
        return "Optimal MILP Total Cost"
    gap = opt.get("achieved_gap")
    if gap is not None:
        return f"Feasible MILP Cost (Time Limit, gap {float(gap) * 100:.2f}%)"
    return "Feasible MILP Cost (Time Limit)"


def get_low_fill_rate_warning(fill_rate: float, end_of_horizon_safety: bool, threshold: float = 0.80, context: str = "MILP") -> str | None:
    if fill_rate >= threshold:
        return None
    pct = fill_rate * 100.0
    thr_pct = threshold * 100.0
    if not end_of_horizon_safety:
        return (
            f"Low {context} On-Time Fill Rate ({pct:.1f}% < {thr_pct:.0f}%): "
            "when backorder_penalty is close to or lower than base_unit_cost without end-of-horizon inventory protection, "
            "pure cost minimization may under-order late-horizon demand. "
            "Enable 'Enforce Ending Inventory >= Safety Stock' in Operational Policy Controls or raise backorder_penalty."
        )
    return (
        f"Low {context} On-Time Fill Rate ({pct:.1f}% < {thr_pct:.0f}%): "
        "check supplier capacity, warehouse cap, or increase backorder_penalty if higher service is required."
    )


def build_scenario_diff_rows(snap_a: dict, snap_b: dict, curr: str = "USD", vol_u: str = "m3") -> list[dict]:
    metrics = [
        (f"Total Cost ({curr})", "total_cost", 1.0, 2),
        (f"Purchase Cost ({curr})", "purchase_cost", 1.0, 2),
        (f"Fixed Order Cost ({curr})", "fixed_order_cost", 1.0, 2),
        (f"Holding Cost ({curr})", "holding_cost", 1.0, 2),
        (f"Backorder Penalty ({curr})", "backorder_cost", 1.0, 2),
        ("On-Time Fill Rate (FIFO, %)", "fill_rate", 100.0, 2),
        ("Total Orders Placed", "total_orders", 1.0, 0),
        (f"Peak Warehouse Usage ({vol_u})", "peak_warehouse", 1.0, 2),
        (f"Avg. Working Capital Tied Up ({curr})", "avg_working_capital", 1.0, 2),
        ("Cash Conversion Cycle Proxy (days)", "ccc_proxy_days", 1.0, 2),
    ]
    rows: list[dict] = []
    for label, key, scale, prec in metrics:
        va = float(snap_a.get(key, 0.0)) * scale
        vb = float(snap_b.get(key, 0.0)) * scale
        diff = vb - va
        pct = round((diff / abs(va)) * 100.0, 2) if abs(va) > 1e-9 else None
        rows.append(
            {
                "Metric": label,
                "Snapshot A": int(round(va)) if prec == 0 else round(va, prec),
                "Current B": int(round(vb)) if prec == 0 else round(vb, prec),
                "Diff (B - A)": int(round(diff)) if prec == 0 else round(diff, prec),
                "Diff (%)": pct,
            }
        )
    return rows
