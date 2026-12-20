import argparse
import re
from collections import defaultdict
from pathlib import Path
import pandas as pd


START = pd.Timestamp("2009-12-07")
N_WEEKS = 104
TRAIN_END = 92
END = START + pd.Timedelta(weeks=N_WEEKS)
CUT = START + pd.Timedelta(weeks=TRAIN_END)

RULES = [
    ("Kitchenware", r"TEA BAG PLATE|CAKE CASES|CUTLERY|COOKIE CUTTER|BOWL|\bCUP\b|DOILIES"),
    ("Bags & Accessories", r"\bBAG\b"),
    ("Stationery/Party", r"NAPKINS|TISSUES|PAPER PLATES|BUNTING|PARTY|BIRTHDAY CARD|GREETING CARD|COCKTAIL|CHALK|POPCORN|PAPER CHAIN|RIBBON"),
    ("Lighting/Candles", r"T-LIGHT|CANDLE|TEA GLASS"),
    ("Seasonal/Gifts", r"CARD GAME|SNAP CARDS|DOMINOES|HOT WATER BOTTLE|PARASOL|HAND WARMER|FELTCRAFT"),
    ("Home Decor", r"ORNAMENT|TRINKET|DECORATION|METAL SIGN|TRELLIS|PLACE SETTING|DOORMAT|BUILDING BLOCK"),
]


def is_holiday_week(week: int) -> int:
    mon = START + pd.Timedelta(weeks=week - 1)
    days = pd.date_range(mon, periods=7)
    thu = days[3]
    for y in {days[0].year, days[-1].year}:
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="W-FRI")
        bf = nov[3]
        if bf in days or bf + pd.Timedelta(days=3) in days:
            return 1
    new_year = any(x.month == 1 and x.day == 1 for x in days)
    return int(new_year or (thu.month == 12 and thu.day >= 16))


def assign_category(code: str, desc_map: pd.Series) -> str:
    for name, pat in RULES:
        if re.search(pat, desc_map[code]):
            return name
    return "?"


def build_dataset(src: Path, out_path: Path) -> pd.DataFrame:
    sheets = list(pd.read_excel(src, sheet_name=None).values())
    a, b = sheets[0], sheets[1]
    d = pd.concat([a, b[b.InvoiceDate > a.InvoiceDate.max()]], ignore_index=True)

    d["StockCode"] = d.StockCode.astype(str).str.strip().str.upper()
    d = d[d.StockCode.str.match(r"^\d{5}[A-Z]*$") & (d.Price > 0)].reset_index(drop=True)

    cancel = d.Invoice.astype(str).str.startswith("C")
    m = d[d["Customer ID"].notna()].assign(is_c=cancel, q=d.Quantity.abs())
    m = m.sort_values(["InvoiceDate", "is_c"], kind="stable")
    stack, drop = defaultdict(list), []
    for i, dt, cust, code, q, is_c, qty in zip(
        m.index, m.InvoiceDate, m["Customer ID"], m.StockCode, m.q, m.is_c, m.Quantity
    ):
        key = (cust, code, q, dt >= CUT)
        if not is_c and qty > 0:
            stack[key].append(i)
        elif is_c and qty < 0 and stack[key]:
            drop += [i, stack[key].pop()]

    orig_matched = d.loc[drop[1::2], ["InvoiceDate", "StockCode", "Quantity"]].reset_index(drop=True)
    cancel_matched = d.loc[drop[0::2], "InvoiceDate"].reset_index(drop=True)
    d = d.drop(index=drop)

    w = d[(d.InvoiceDate >= START) & (d.InvoiceDate < END)].copy()
    w["week"] = (w.InvoiceDate - START).dt.days // 7 + 1
    net = w.groupby(["StockCode", "week"]).Quantity.sum().clip(lower=0)

    wk_id = net.index.get_level_values("week")
    tr = net[wk_id <= TRAIN_END]
    active = w[w.week <= TRAIN_END].week.nunique()
    cnt = (tr > 0).groupby(level=0).sum()
    eligible = cnt[cnt == active].index
    top = tr[tr.index.get_level_values(0).isin(eligible)].groupby(level=0).sum().nlargest(60).index

    cross_leak = orig_matched[
        (orig_matched.InvoiceDate >= START)
        & (orig_matched.InvoiceDate < CUT)
        & (cancel_matched >= CUT)
        & orig_matched.StockCode.isin(top)
    ]
    assert len(cross_leak) == 0, f"Cross-boundary cancel leakage detected: {len(cross_leak)}"

    idx = pd.MultiIndex.from_product([sorted(top), range(1, N_WEEKS + 1)], names=["sku_id", "week"])
    out = pd.DataFrame(index=idx)
    out["demand"] = net.rename_axis(["sku_id", "week"]).reindex(idx, fill_value=0).astype(int)

    s = w[w.Quantity > 0].assign(rev=lambda t: t.Quantity * t.Price)
    g = s.groupby(["StockCode", "week"])[["rev", "Quantity"]].sum()
    price = (g.rev / g.Quantity).rename_axis(["sku_id", "week"]).reindex(idx)
    out["unit_price"] = price.where(out.demand > 0).round(2)

    wk_out = out.index.get_level_values("week")
    med_sku = out.unit_price[wk_out <= TRAIN_END].groupby(level="sku_id").median()
    med = pd.Series(out.index.get_level_values("sku_id").map(med_sku), index=out.index)
    out["unit_price"] = out.unit_price.fillna(med).round(2)
    out["is_promo"] = ((out.unit_price <= 0.9 * med + 1e-9) & (out.demand > 0)).astype(int)

    hol = {k: is_holiday_week(k) for k in range(1, N_WEEKS + 1)}
    out = out.reset_index()
    out["is_holiday"] = out.week.map(hol)

    desc = d.dropna(subset=["Description"]).groupby("StockCode").Description.agg(lambda t: t.mode()[0])
    cat = {c: assign_category(c, desc) for c in top}
    out["category"] = out.sku_id.map(cat)

    out = out[["week", "sku_id", "category", "unit_price", "demand", "is_promo", "is_holiday"]]
    assert len(out) == 6240 and out.sku_id.nunique() == 60
    assert not out.isna().any().any()
    assert (out.unit_price > 0).all() and (out.demand >= 0).all()
    assert (out["category"] != "?").all()
    assert (out.groupby("sku_id").week.apply(list).map(lambda v: v == list(range(1, N_WEEKS + 1)))).all()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Built {out_path} ({len(out)} rows, {out.sku_id.nunique()} SKUs, cross_leak={len(cross_leak)}, paired_cancels={len(drop) // 2})")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free weekly UCI Online Retail II benchmark CSV.")
    parser.add_argument("--input", type=Path, default=Path("online_retail_II.xlsx"), help="Path to online_retail_II.xlsx")
    parser.add_argument("--output", type=Path, default=Path("data/online_retail_II_sku_weekly_train92.csv"), help="Output CSV path")
    args = parser.parse_args()
    build_dataset(args.input, args.output)


if __name__ == "__main__":
    main()
