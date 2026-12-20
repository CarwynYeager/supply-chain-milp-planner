import argparse
import copy
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import extract_arrays, load_sc_data
from src.predict_optimize import load_retail_history, normalize_retail_history_df, run_predict_then_optimize


STAR_SCHEMA_TABLES = (
    "dim_sku",
    "dim_supplier",
    "dim_calendar",
    "dim_scenario",
    "fact_demand_history",
    "fact_forecast",
    "fact_purchase_orders",
    "fact_weekly_inventory",
)

DDL_STATEMENTS = [
    """
    CREATE TABLE dim_sku (
        sku_id TEXT PRIMARY KEY,
        sku_name TEXT NOT NULL,
        cluster_id TEXT NOT NULL,
        category TEXT NOT NULL,
        abc_class TEXT NOT NULL,
        xyz_class TEXT NOT NULL,
        base_unit_cost REAL NOT NULL,
        unit_volume_m3 REAL NOT NULL,
        safety_stock REAL NOT NULL,
        base_moq REAL NOT NULL,
        pack_size REAL NOT NULL
    )
    """,
    """
    CREATE TABLE dim_supplier (
        supplier_id TEXT PRIMARY KEY,
        supplier_name TEXT NOT NULL,
        tier TEXT NOT NULL,
        lead_time_wks INTEGER NOT NULL,
        price_multiplier REAL NOT NULL,
        fixed_order_cost REAL NOT NULL,
        moq_multiplier REAL NOT NULL,
        payment_terms_days REAL NOT NULL
    )
    """,
    """
    CREATE TABLE dim_calendar (
        week_id INTEGER PRIMARY KEY,
        week_label TEXT NOT NULL,
        year_num INTEGER NOT NULL,
        week_of_year INTEGER NOT NULL,
        is_q4 INTEGER NOT NULL,
        is_holiday INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE dim_scenario (
        scenario_id TEXT PRIMARY KEY,
        scenario_name TEXT NOT NULL,
        strategy_type TEXT NOT NULL,
        w_max_m3 REAL NOT NULL,
        service_level REAL NOT NULL
    )
    """,
    """
    CREATE TABLE fact_demand_history (
        week_id INTEGER NOT NULL,
        sku_id TEXT NOT NULL,
        actual_demand REAL NOT NULL,
        unit_price REAL NOT NULL,
        is_promo INTEGER NOT NULL,
        PRIMARY KEY (week_id, sku_id),
        FOREIGN KEY (week_id) REFERENCES dim_calendar(week_id),
        FOREIGN KEY (sku_id) REFERENCES dim_sku(sku_id)
    )
    """,
    """
    CREATE TABLE fact_forecast (
        scenario_id TEXT NOT NULL,
        week_id INTEGER NOT NULL,
        cluster_id TEXT NOT NULL,
        point_forecast REAL NOT NULL,
        lower_bound REAL NOT NULL,
        upper_bound REAL NOT NULL,
        cost_aware_demand REAL NOT NULL,
        actual_demand_scaled REAL NOT NULL,
        scale_factor REAL NOT NULL,
        PRIMARY KEY (scenario_id, week_id, cluster_id),
        FOREIGN KEY (scenario_id) REFERENCES dim_scenario(scenario_id),
        FOREIGN KEY (week_id) REFERENCES dim_calendar(week_id)
    )
    """,
    """
    CREATE TABLE fact_purchase_orders (
        scenario_id TEXT NOT NULL,
        order_week_id INTEGER NOT NULL,
        arrival_week_id INTEGER NOT NULL,
        supplier_id TEXT NOT NULL,
        sku_id TEXT NOT NULL,
        order_qty REAL NOT NULL,
        unit_cost REAL NOT NULL,
        purchase_spend REAL NOT NULL,
        fixed_cost REAL NOT NULL,
        FOREIGN KEY (scenario_id) REFERENCES dim_scenario(scenario_id),
        FOREIGN KEY (order_week_id) REFERENCES dim_calendar(week_id),
        FOREIGN KEY (supplier_id) REFERENCES dim_supplier(supplier_id)
    )
    """,
    """
    CREATE TABLE fact_weekly_inventory (
        scenario_id TEXT NOT NULL,
        week_id INTEGER NOT NULL,
        cluster_id TEXT NOT NULL,
        ending_inv REAL NOT NULL,
        backorder_qty REAL NOT NULL,
        midweek_receipt_vol REAL NOT NULL,
        warehouse_used_m3 REAL NOT NULL,
        working_capital_usd REAL NOT NULL,
        shipped_cogs_usd REAL NOT NULL,
        demand_qty REAL NOT NULL,
        unmet_demand_qty REAL NOT NULL,
        PRIMARY KEY (scenario_id, week_id, cluster_id),
        FOREIGN KEY (scenario_id) REFERENCES dim_scenario(scenario_id),
        FOREIGN KEY (week_id) REFERENCES dim_calendar(week_id)
    )
    """,
]


def _supplier_tier(lead_time: int) -> str:
    if lead_time >= 2:
        return "Offshore"
    if lead_time == 1:
        return "Regional"
    return "Local Express"


def _build_po_rows(scenario_id: str, plan: dict, act_data: dict, start_week: int, week_ids: list[int] | None = None, arrays: dict | None = None) -> list[tuple]:
    a = extract_arrays(act_data) if arrays is None else arrays
    S, N, T = a["S"], a["N"], a["T"]
    q, delta = plan["q"], plan["delta"]
    joint_rep = a["joint_replenishment"]
    rows: list[tuple] = []
    for t in range(T):
        ord_wk = int(week_ids[t]) if week_ids is not None else start_week + t
        for s_idx, sup in enumerate(act_data["suppliers"]):
            lead = int(sup["lead_time"])
            arr_wk = int(week_ids[t + lead]) if (week_ids is not None and t + lead < len(week_ids)) else ord_wk + lead
            sup_lines = int(np.sum(delta[s_idx, :, t] > 0.5))
            header_charged = False
            for i, sku in enumerate(act_data["skus"]):
                qty = float(q[s_idx, i, t])
                if qty <= 1e-6:
                    continue
                unit_cost = float(sku["base_unit_cost"]) * float(sup["price_multiplier"])
                spend = qty * unit_cost
                if joint_rep:
                    fixed = float(sup.get("line_order_cost", 0.0) or 0.0)
                    if not header_charged and sup_lines > 0:
                        fixed += float(sup["fixed_order_cost"])
                        header_charged = True
                else:
                    fixed = float(sup["fixed_order_cost"])
                rows.append((
                    scenario_id,
                    ord_wk,
                    arr_wk,
                    str(sup["id"]),
                    str(sku["id"]),
                    round(qty, 4),
                    round(unit_cost, 4),
                    round(spend, 4),
                    round(fixed, 4),
                ))
    return rows


def _build_inventory_rows(scenario_id: str, plan: dict, act_data: dict, start_week: int, week_ids: list[int] | None = None, arrays: dict | None = None) -> list[tuple]:
    a = extract_arrays(act_data) if arrays is None else arrays
    N, T = a["N"], a["T"]
    inv, bo = plan["inventory"], plan["backorder"]
    q_eff = plan["q"]
    arrivals = a["in_transit"].copy()
    for s_idx, lead in enumerate(a["leads"]):
        if lead < T:
            arrivals[:, lead:] += q_eff[s_idx, :, : T - lead]
    prev_bo_mat = np.concatenate([a["init_bo"][:, None], bo[:, :-1]], axis=1)
    shipped = np.maximum(a["demands"] + prev_bo_mat - bo, 0.0)
    rows: list[tuple] = []
    for t in range(T):
        wk_id = int(week_ids[t]) if week_ids is not None else start_week + t
        prev_inv = np.maximum(a["inits"], 0.0) if t == 0 else inv[:, t - 1]
        wh_used = float(plan["warehouse_usage"][t])
        for i, sku in enumerate(act_data["skus"]):
            end_i = float(inv[i, t])
            bo_i = float(bo[i, t])
            mw_vol = float((prev_inv[i] + arrivals[i, t]) * a["vols"][i])
            wc_usd = end_i * float(a["base_costs"][i])
            ship_cogs = float(shipped[i, t]) * float(a["base_costs"][i])
            dem_i = float(a["demands"][i, t])
            unmet_i = min(dem_i, bo_i)
            rows.append((
                scenario_id,
                wk_id,
                str(sku["id"]),
                round(end_i, 4),
                round(bo_i, 4),
                round(mw_vol, 4),
                round(wh_used, 4),
                round(wc_usd, 4),
                round(ship_cogs, 4),
                round(dem_i, 4),
                round(unmet_i, 4),
            ))
    return rows


def build_star_schema(
    db_path: str | Path,
    csv_dir: str | Path | None = None,
    history_df: pd.DataFrame | None = None,
    base_data: dict | None = None,
    pto_res: dict | None = None,
    service_level: float = 0.95,
    mip_rel_gap: float = 0.005,
) -> dict:
    hist_raw = load_retail_history() if history_df is None else history_df.copy()
    hist = normalize_retail_history_df(hist_raw)
    sc_base = load_sc_data() if base_data is None else base_data
    res = pto_res if pto_res is not None else run_predict_then_optimize(
        service_level=service_level,
        mip_rel_gap=mip_rel_gap,
        history_df=hist,
        base_data=sc_base,
    )
    if not res.get("success", True):
        raise RuntimeError(f"Cannot build Star Schema because PTO failed: {res.get('message')}")

    seg = res["segmentation"]
    fc = res["forecasting"]
    act_data = copy.deepcopy(sc_base)
    for sa in act_data["skus"]:
        cid = sa["id"]
        sa["demand"] = fc["actuals"][cid].tolist()
        sa["safety_stock"] = float(fc["safety_stocks"][cid])
    train_weeks = int(res["train_weeks"])
    horizon = int(res["horizon"])
    all_weeks = sorted(int(w) for w in hist["week"].unique())
    holdout_weeks = all_weeks[train_weeks : train_weeks + horizon]
    if len(holdout_weeks) == horizon:
        week_ids = holdout_weeks
    else:
        last_w = holdout_weeks[-1] if holdout_weeks else (all_weeks[-1] if all_weeks else train_weeks)
        week_ids = list(holdout_weeks) + [last_w + 1 + k for k in range(horizon - len(holdout_weeks))]
    start_week = week_ids[0] if week_ids else train_weeks + 1
    min_week = min([all_weeks[0]] + week_ids) if all_weeks else min(week_ids, default=1)
    max_week = max([all_weeks[-1]] + week_ids) if all_weeks else max(week_ids, default=start_week + horizon - 1)

    sku_feat = seg["sku_features_df"].set_index("sku_id")
    cluster_by_id = {s["id"]: s for s in act_data["skus"]}

    dim_sku_rows: list[tuple] = []
    known_skus: set[str] = set()
    for kid in sorted(sku_feat.index.astype(str)):
        known_skus.add(kid)
        row = sku_feat.loc[kid]
        cid = str(row["cluster_sku"])
        c_cfg = cluster_by_id[cid]
        abc_xyz = str(row["abc_xyz"])
        abc_cls, xyz_cls = abc_xyz[0], abc_xyz[-1]
        dim_sku_rows.append((
            kid,
            f"{row['category']} ({kid})",
            cid,
            str(row["category"]),
            abc_cls,
            xyz_cls,
            float(c_cfg["base_unit_cost"]),
            float(c_cfg["volume"]),
            float(c_cfg["safety_stock"]),
            float(c_cfg["base_moq"]),
            float(c_cfg.get("pack_size", 0.0) or 0.0),
        ))
    fallback_cid = act_data["skus"][-1]["id"]
    fallback_cfg = cluster_by_id[fallback_cid]
    hist_skus = sorted({str(s) for s in hist["sku_id"].astype(str).unique()} - known_skus)
    if hist_skus:
        cat_by_sku = hist.drop_duplicates("sku_id").set_index(hist.drop_duplicates("sku_id")["sku_id"].astype(str))["category"].to_dict() if "category" in hist.columns else {}
        for kid in hist_skus:
            cat = str(cat_by_sku.get(kid, "Unknown") or "Unknown")
            dim_sku_rows.append((
                kid,
                f"{cat} ({kid})",
                fallback_cid,
                cat,
                "C",
                "Z",
                float(fallback_cfg["base_unit_cost"]),
                float(fallback_cfg["volume"]),
                float(fallback_cfg["safety_stock"]),
                float(fallback_cfg["base_moq"]),
                float(fallback_cfg.get("pack_size", 0.0) or 0.0),
            ))

    dim_supplier_rows = [
        (
            str(s["id"]),
            str(s["name"]),
            _supplier_tier(int(s["lead_time"])),
            int(s["lead_time"]),
            float(s["price_multiplier"]),
            float(s["fixed_order_cost"]),
            float(s["moq_multiplier"]),
            float(s.get("payment_terms_days", 0.0) or 0.0),
        )
        for s in act_data["suppliers"]
    ]

    holiday_by_week: dict[int, int] = {}
    if "is_holiday" in hist.columns:
        holiday_by_week = {
            int(w): int(v > 0)
            for w, v in hist.groupby("week")["is_holiday"].max().items()
        }
    dim_calendar_rows: list[tuple] = []
    for w in range(min_week, max_week + 1):
        year_num = ((w - 1) // 52) + 1
        woy = ((w - 1) % 52) + 1
        is_q4 = 1 if woy >= 40 else 0
        is_hol = int(holiday_by_week.get(w, 1 if woy in (47, 51, 52) else 0))
        dim_calendar_rows.append((w, f"Wk {w:03d}", year_num, woy, is_q4, is_hol))

    w_max = float(act_data["warehouse_capacity"])
    dim_scenario_rows = [
        ("SCEN_BASE", "Order-up-to Baseline", "Baseline", w_max, service_level),
        ("SCEN_OL", "Open-Loop Predict-then-Optimize", "Open-Loop PTO", w_max, service_level),
        ("SCEN_RH", "Rolling-Horizon PTO", "Rolling-Horizon PTO", w_max, service_level),
        ("SCEN_ORA", "Oracle Perfect Foresight", "Oracle", w_max, service_level),
    ]

    prices = hist["unit_price"].astype(float).tolist() if "unit_price" in hist.columns else [0.0] * len(hist)
    promos = hist["is_promo"].astype(int).tolist() if "is_promo" in hist.columns else [0] * len(hist)
    fact_demand_rows = [
        (int(w), str(s), float(d), float(p), int(pr))
        for w, s, d, p, pr in zip(hist["week"], hist["sku_id"], hist["demand"], prices, promos)
    ]

    fact_forecast_rows: list[tuple] = []
    scale_factors = seg.get("cluster_scale_factors", {})
    for scen_id in ("SCEN_OL", "SCEN_RH"):
        for cid, pt in fc["forecasts"].items():
            lo = fc.get("lower_bounds", {}).get(cid, pt)
            hi = fc.get("upper_bounds", {}).get(cid, pt)
            ca = fc.get("cost_aware_forecasts", {}).get(cid, pt)
            act_sc = fc.get("actuals", {}).get(cid, pt)
            sf = float(scale_factors.get(cid, 1.0))
            for k in range(horizon):
                fact_forecast_rows.append((
                    scen_id,
                    week_ids[k],
                    str(cid),
                    round(float(pt[k]), 4),
                    round(float(lo[k]), 4),
                    round(float(hi[k]), 4),
                    round(float(ca[k]), 4),
                    round(float(act_sc[k]), 4),
                    round(sf, 6),
                ))

    scen_plans = [
        ("SCEN_BASE", res["baseline_on_actual"]),
        ("SCEN_OL", res["pto_on_actual"]),
        ("SCEN_RH", res["rolling_pto_on_actual"]),
        ("SCEN_ORA", res["oracle_on_actual"]),
    ]
    a_act = extract_arrays(act_data)
    fact_po_rows: list[tuple] = []
    fact_inv_rows: list[tuple] = []
    for scen_id, plan in scen_plans:
        fact_po_rows.extend(_build_po_rows(scen_id, plan, act_data, start_week, week_ids=week_ids, arrays=a_act))
        fact_inv_rows.extend(_build_inventory_rows(scen_id, plan, act_data, start_week, week_ids=week_ids, arrays=a_act))

    db_str = str(db_path)
    if db_str != ":memory:":
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)
        if Path(db_str).exists():
            Path(db_str).unlink()

    conn = sqlite3.connect(db_str)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        for ddl in DDL_STATEMENTS:
            conn.execute(ddl)
        conn.executemany("INSERT INTO dim_sku VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", dim_sku_rows)
        conn.executemany("INSERT INTO dim_supplier VALUES (?, ?, ?, ?, ?, ?, ?, ?)", dim_supplier_rows)
        conn.executemany("INSERT INTO dim_calendar VALUES (?, ?, ?, ?, ?, ?)", dim_calendar_rows)
        conn.executemany("INSERT INTO dim_scenario VALUES (?, ?, ?, ?, ?)", dim_scenario_rows)
        conn.executemany("INSERT INTO fact_demand_history VALUES (?, ?, ?, ?, ?)", fact_demand_rows)
        conn.executemany("INSERT INTO fact_forecast VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", fact_forecast_rows)
        conn.executemany("INSERT INTO fact_purchase_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", fact_po_rows)
        conn.executemany("INSERT INTO fact_weekly_inventory VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", fact_inv_rows)
        conn.commit()

        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in STAR_SCHEMA_TABLES
        }

        if csv_dir is not None:
            out_dir = Path(csv_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for tbl in STAR_SCHEMA_TABLES:
                pd.read_sql_query(f"SELECT * FROM {tbl}", conn).to_csv(out_dir / f"{tbl}.csv", index=False)
    finally:
        conn.close()

    return {"db_path": db_str, "csv_dir": str(csv_dir) if csv_dir else None, "row_counts": counts}


def run_sql_file(conn: sqlite3.Connection, sql_path: str | Path) -> tuple[list[str], list[tuple]]:
    sql_text = Path(sql_path).read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip()]
    cols: list[str] = []
    rows: list[tuple] = []
    for stmt in statements:
        cur = conn.execute(stmt)
        if cur.description is not None:
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
    conn.commit()
    return cols, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite Star Schema and Power BI CSVs for S&OP.")
    parser.add_argument("--db", default="data/warehouse_sop.db")
    parser.add_argument("--csv-dir", default="data/powerbi_star_schema")
    args = parser.parse_args()
    out = build_star_schema(args.db, csv_dir=args.csv_dir)
    print(f"Star Schema built at {out['db_path']} (CSVs: {out['csv_dir']})")
    for tbl, cnt in out["row_counts"].items():
        print(f"  {tbl}: {cnt} rows")


if __name__ == "__main__":
    main()
