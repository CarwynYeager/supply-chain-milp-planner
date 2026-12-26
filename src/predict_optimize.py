import copy
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.baseline import solve_heuristic_baseline, solve_silver_meal_baseline
from src.model import SAFETY_PENALTY_MULT, _order_eps, evaluate_plan, extract_arrays, is_operational_feasible, is_plan_feasible, load_sc_data, solve_milp

HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "online_retail_II_sku_weekly_train92.csv"
SYNTHETIC_HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sku_history.csv"
EXOG_COLS = ("is_promo", "is_holiday", "promo_discount")
NON_CALENDAR_EXOG_COLS = ("is_promo", "promo_discount")


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
    scale = np.where(std == 0.0, 1.0, std)
    return (x - mean) / scale, mean, scale


def _pca_2d(x_scaled: np.ndarray) -> tuple[np.ndarray, float]:
    x_c = x_scaled - x_scaled.mean(axis=0)
    u, s, _ = np.linalg.svd(x_c, full_matrices=False)
    signs = np.sign(u[np.argmax(np.abs(u), axis=0), np.arange(u.shape[1])])
    u = u * np.where(signs == 0.0, 1.0, signs)
    ev = (s ** 2) / max(x_c.shape[0] - 1, 1)
    return u[:, :2] * s[:2], float(np.sum(ev[:2]) / max(float(np.sum(ev)), 1e-12))


def _kmeans(x: np.ndarray, k: int, n_init: int = 20, seed: int = 42, max_iter: int = 100, min_size: int = 1) -> np.ndarray:
    rng, n, n_trials = np.random.default_rng(seed), x.shape[0], 2 + int(np.log(max(k, 2)))
    best_labels, best_inertia = np.zeros(n, dtype=int), np.inf
    for _ in range(n_init):
        c0 = x[int(rng.integers(n))]
        centers, d2 = [c0], np.sum((x - c0) ** 2, axis=1)
        for _ in range(1, k):
            s = d2.sum()
            cands = rng.choice(n, size=n_trials, p=d2 / s if s > 0 else np.full(n, 1.0 / n))
            cand_d2 = np.minimum(d2[:, None], np.sum((x[:, None, :] - x[cands][None, :, :]) ** 2, axis=2))
            best_c = cands[int(np.argmin(cand_d2.sum(axis=0)))]
            centers.append(x[best_c])
            d2 = np.minimum(d2, np.sum((x - x[best_c]) ** 2, axis=1))
        c_arr, labels = np.asarray(centers), np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dists = np.sum((x[:, None, :] - c_arr[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                m = labels == j
                c_arr[j] = x[m].mean(axis=0) if np.any(m) else x[int(np.argmax(np.min(dists, axis=1)))]
        inertia = float(np.sum((x - c_arr[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels.copy()
    min_sz = max(1, min(min_size, n // k))
    if min_sz > 1:
        centers = np.array([x[best_labels == j].mean(axis=0) for j in range(k)])
        for _ in range(n):
            counts = np.bincount(best_labels, minlength=k)
            small = np.where(counts < min_sz)[0]
            if len(small) == 0:
                break
            j = int(small[np.argmin(counts[small])])
            donors = np.where(counts > min_sz)[0]
            cand_idx = np.where(np.isin(best_labels, donors))[0]
            d_to_j = np.sum((x[cand_idx] - centers[j]) ** 2, axis=1)
            d_cur = np.sum((x[cand_idx] - centers[best_labels[cand_idx]]) ** 2, axis=1)
            best = int(cand_idx[int(np.argmin(d_to_j - d_cur))])
            best_labels[best] = j
            centers = np.array([x[best_labels == c].mean(axis=0) for c in range(k)])
    return best_labels


def _winsorize_train(y: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    med = float(np.median(y_arr))
    mad = float(np.median(np.abs(y_arr - med)))
    if mad > 1e-9:
        return np.minimum(y_arr, med + 3.5 * 1.4826 * mad)
    pos = y_arr[y_arr > 0.0]
    if pos.size >= 3:
        p_med = float(np.median(pos))
        p_mad = float(np.median(np.abs(pos - p_med)))
        cap = p_med + 3.5 * 1.4826 * p_mad if p_mad > 1e-9 else float(np.quantile(pos, 0.95))
        return np.minimum(y_arr, cap)
    return y_arr.copy()


def _w_ridge_fit(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 10.0, weights: np.ndarray | None = None, huber: bool = False, n_irls: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x_s, mean, scale = _standardize(x_tr)
    n, p = x_s.shape
    base_w = np.ones(n, dtype=float) if weights is None else np.maximum(np.asarray(weights, dtype=float), 1e-6)
    w_eff = base_w.copy()
    coef = np.zeros(p, dtype=float)
    intercept = float(np.average(y_tr, weights=w_eff))
    for _ in range(n_irls if huber else 1):
        w_sum = float(np.sum(w_eff))
        x_m = np.sum(x_s * w_eff[:, None], axis=0) / w_sum
        y_m = float(np.sum(y_tr * w_eff) / w_sum)
        x_c = x_s - x_m
        y_c = y_tr - y_m
        xtw = x_c.T * w_eff[None, :]
        coef = np.linalg.solve(xtw @ x_c + alpha * np.eye(p), xtw @ y_c)
        intercept = y_m - float(x_m @ coef)
        if huber:
            res = y_tr - (x_s @ coef + intercept)
            mad = float(np.median(np.abs(res - np.median(res))))
            delta = max(1.35 * 1.4826 * mad, 1e-3)
            abs_r = np.abs(res)
            w_eff = base_w * np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
    return mean, scale, coef, intercept


def _ridge_predict(model: tuple[np.ndarray, np.ndarray, np.ndarray, float], x_te: np.ndarray) -> np.ndarray:
    mean, scale, w, intercept = model
    return ((x_te - mean) / scale) @ w + intercept


def _elastic_net_fit(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float = 0.5,
    l1_ratio: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x_s, mean, scale = _standardize(x_tr)
    n, p = x_s.shape
    y_mean = float(np.mean(y_tr))
    y_c = y_tr - y_mean
    l1 = float(alpha) * float(l1_ratio)
    l2 = float(alpha) * (1.0 - float(l1_ratio))
    col_sq = np.sum(x_s * x_s, axis=0) / max(n, 1)
    coef = np.zeros(p, dtype=float)
    res = y_c.copy()
    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(p):
            if col_sq[j] <= 1e-12:
                continue
            old_w = coef[j]
            xj = x_s[:, j]
            rho = float(np.dot(xj, res)) / max(n, 1) + col_sq[j] * old_w
            if rho > l1:
                new_w = (rho - l1) / (col_sq[j] + l2)
            elif rho < -l1:
                new_w = (rho + l1) / (col_sq[j] + l2)
            else:
                new_w = 0.0
            delta = new_w - old_w
            if delta != 0.0:
                coef[j] = new_w
                res -= xj * delta
                abs_d = abs(delta)
                if abs_d > max_delta:
                    max_delta = abs_d
        if max_delta < tol:
            break
    return mean, scale, coef, y_mean


def generate_retail_history(path: Path = SYNTHETIC_HISTORY_PATH, seed: int = 42) -> pd.DataFrame:
    rng, n_weeks = np.random.default_rng(seed), 104
    weeks = np.arange(1, n_weeks + 1)
    is_holiday = np.isin((weeks - 1) % 52, [46, 47, 50, 51]).astype(int)
    archetypes = [("Electronics", 48.0, 5.2, 0.12, 0.22, 1.00, 0.0020), ("Appliances", 36.0, 4.1, 0.22, 0.34, 1.00, 0.0018), ("Fasteners", 14.0, 9.5, 0.14, 0.18, 1.00, 0.0012), ("Packaging", 12.0, 8.2, 0.26, 0.28, 0.96, 0.0015), ("Sensors", 42.0, 3.6, 0.36, 0.30, 0.90, 0.0016), ("PowerUnits", 22.0, 6.4, 0.44, 0.26, 0.80, 0.0010)]
    frames, sku_c = [], 1
    for cat, bp, bm, n_cv, s_amp, act_p, tr in archetypes:
        for _ in range(10):
            unit_price = round(float(bp * rng.uniform(0.92, 1.08)), 2)
            phase = float(rng.uniform(-0.3, 0.3))
            active = rng.random(n_weeks) < act_p
            sku_mean = float(bm * rng.uniform(0.85, 1.15))
            noise = rng.normal(1.0, n_cv, n_weeks)
            is_promo = (rng.random(n_weeks) < 0.10).astype(int)
            exog_lift = (1.0 + 0.28 * is_promo) * (1.0 + 0.22 * is_holiday)
            seasonal = 1.0 + s_amp * np.sin(2.0 * np.pi * (weeks - 30.0) / 52.0 + phase)
            dem = np.where(active, np.maximum(0.0, sku_mean * seasonal * (1.0 + tr * (weeks - 1.0)) * exog_lift * noise), 0.0)
            frames.append(pd.DataFrame({"week": weeks, "sku_id": f"RET-{sku_c:02d}", "category": cat, "unit_price": unit_price, "demand": np.round(dem, 2), "is_promo": is_promo, "is_holiday": is_holiday}))
            sku_c += 1
    df = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _map_dates_to_weeks(series: pd.Series) -> pd.Series | None:
    dt = pd.to_datetime(series, errors="coerce")
    if not dt.notna().all() or dt.empty:
        return None
    return (((dt - dt.min()).dt.days // 7) + 1).astype(int)


def normalize_retail_history_df(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "week" in df.columns and pd.api.types.is_integer_dtype(df["week"]):
        return df
    out = df.copy()
    if "week" not in out.columns and "week_start_date" in out.columns:
        mapped = _map_dates_to_weeks(out["week_start_date"])
        if mapped is not None:
            out["week"] = mapped
    elif "week" in out.columns and pd.to_numeric(out["week"], errors="coerce").isna().any():
        mapped = _map_dates_to_weeks(out["week"])
        if mapped is not None:
            out["week"] = mapped
    return out


PLACEHOLDER_CATEGORIES = frozenset({"?", "unknown", "n/a", "na", "none", "null", "nan", ""})


def clean_retail_history_df(df: pd.DataFrame, train_weeks: int | None = None) -> tuple[pd.DataFrame, dict]:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df, {"dropped_rows": 0, "clamped_negative_rows": 0, "imputed_price_rows": 0, "dedup_merged_rows": 0, "normalized_category_rows": 0}
    out = normalize_retail_history_df(df.copy())
    if "week" not in out.columns or "sku_id" not in out.columns:
        return out, {"dropped_rows": 0, "clamped_negative_rows": 0, "imputed_price_rows": 0, "dedup_merged_rows": 0, "normalized_category_rows": 0}
    raw_len = len(out)
    out["week"] = pd.to_numeric(out["week"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    out["sku_id"] = out["sku_id"].astype(str).str.strip()
    valid_wk = out["week"].notna() & (out["week"] > 0) & np.isclose(out["week"].fillna(0.0), np.round(out["week"].fillna(0.0)))
    out = out[valid_wk & (out["sku_id"] != "") & (out["sku_id"].str.lower() != "nan")].copy()
    out["week"] = out["week"].round().astype(int)
    dropped_rows = raw_len - len(out)
    if "category" not in out.columns:
        out["category"] = "Unknown"
        normalized_category_rows = len(out)
    else:
        cat_raw = out["category"]
        cat_str = cat_raw.fillna("").astype(str).str.strip()
        is_placeholder = cat_raw.isna() | cat_str.str.lower().isin(PLACEHOLDER_CATEGORIES)
        normalized_category_rows = int((is_placeholder & (cat_str != "Unknown")).sum())
        out["category"] = np.where(is_placeholder, "Unknown", cat_str)
    if "demand" not in out.columns:
        out["demand"] = 0.0
    out["demand"] = pd.to_numeric(out["demand"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "unit_price" not in out.columns:
        out["unit_price"] = 1.0
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad_price = out["unit_price"].isna() | (out["unit_price"] <= 0.0)
    imputed_price_rows = int(bad_price.sum())
    if imputed_price_rows > 0:
        if train_weeks is not None and train_weeks > 0:
            min_w = int(out["week"].min())
            tr_weeks = set(range(min_w, min_w + int(train_weeks)))
            valid_p = out.loc[(~bad_price) & out["week"].isin(tr_weeks)]
            if valid_p.empty:
                valid_p = out.loc[~bad_price]
        else:
            valid_p = out.loc[~bad_price]
        global_med = float(valid_p["unit_price"].median()) if not valid_p.empty else 1.0
        sku_med = valid_p.groupby("sku_id")["unit_price"].median().to_dict() if not valid_p.empty else {}
        out.loc[bad_price, "unit_price"] = out.loc[bad_price, "sku_id"].map(sku_med).fillna(global_med)
    for col in EXOG_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if col in ("is_promo", "is_holiday"):
                out[col] = out[col].clip(0.0, 1.0)
            elif col == "promo_discount":
                pct_mask = (out[col] > 1.0) & (out[col] <= 100.0)
                if pct_mask.any():
                    out.loc[pct_mask, col] = out.loc[pct_mask, col] / 100.0
                out[col] = out[col].clip(0.0, 1.0)
    if "unit_cost" in out.columns:
        out["unit_cost"] = pd.to_numeric(out["unit_cost"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        bad_cost = out["unit_cost"].isna() | (out["unit_cost"] <= 0.0)
        if bad_cost.any():
            out.loc[bad_cost, "unit_cost"] = out.loc[bad_cost, "unit_price"] * 0.6
    pre_dedup = len(out)
    if out.duplicated(subset=["sku_id", "week"]).any():
        agg_spec: dict[str, str] = {"category": "first", "demand": "sum", "unit_price": "median"}
        for col in EXOG_COLS:
            if col in out.columns:
                agg_spec[col] = "max"
        if "unit_cost" in out.columns:
            agg_spec["unit_cost"] = "median"
        for opt_col in ("moq", "pack_size"):
            if opt_col in out.columns:
                agg_spec[opt_col] = "median"
        out = out.groupby(["sku_id", "week"], as_index=False).agg(agg_spec)
    dedup_merged_rows = pre_dedup - len(out)
    neg_mask = out["demand"] < 0.0
    clamped_negative_rows = int(neg_mask.sum())
    if clamped_negative_rows > 0:
        out.loc[neg_mask, "demand"] = 0.0
    return out.sort_values(["sku_id", "week"]).reset_index(drop=True), {
        "dropped_rows": dropped_rows,
        "clamped_negative_rows": clamped_negative_rows,
        "imputed_price_rows": imputed_price_rows,
        "dedup_merged_rows": dedup_merged_rows,
        "normalized_category_rows": normalized_category_rows,
    }


def load_retail_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    df = pd.read_csv(path) if path.exists() else generate_retail_history(path)
    return normalize_retail_history_df(df)


def validate_retail_history(df: pd.DataFrame, min_skus: int = 6, min_weeks: int = 36) -> tuple[bool, str]:
    df = normalize_retail_history_df(df)
    req = {"week", "sku_id", "category", "unit_price", "demand"}
    if not isinstance(df, pd.DataFrame) or not req.issubset(df.columns):
        return False, f"CSV must contain columns: {sorted(req)}."
    if df[["week", "sku_id", "category", "unit_price", "demand"]].isna().any().any():
        return False, "CSV contains missing values in required columns."
    sku_norm = df["sku_id"].astype(str).str.strip()
    if (sku_norm == "").any():
        return False, "CSV contains empty sku_id values."
    wk_num = pd.to_numeric(df["week"], errors="coerce")
    dem_num = pd.to_numeric(df["demand"], errors="coerce")
    prc_num = pd.to_numeric(df["unit_price"], errors="coerce")
    if wk_num.isna().any() or not np.isfinite(wk_num.to_numpy(dtype=float)).all() or (wk_num <= 0).any() or not np.allclose(wk_num.to_numpy(dtype=float), np.round(wk_num.to_numpy(dtype=float))):
        return False, "CSV column 'week' must contain positive integer week indices (e.g. 1..104)."
    if dem_num.isna().any() or not np.isfinite(dem_num.to_numpy(dtype=float)).all() or (dem_num < 0).any():
        return False, "CSV column 'demand' must contain finite non-negative numbers."
    if prc_num.isna().any() or not np.isfinite(prc_num.to_numpy(dtype=float)).all() or (prc_num <= 0).any():
        return False, "CSV column 'unit_price' must contain finite positive numbers."
    if "unit_cost" in df.columns:
        cst_num = pd.to_numeric(df["unit_cost"], errors="coerce")
        if cst_num.isna().any() or not np.isfinite(cst_num.to_numpy(dtype=float)).all() or (cst_num <= 0).any():
            return False, "CSV optional column 'unit_cost' must contain finite positive numbers."
    for opt_col in ("moq", "pack_size"):
        if opt_col in df.columns:
            opt_num = pd.to_numeric(df[opt_col], errors="coerce")
            if opt_num.isna().any() or not np.isfinite(opt_num.to_numpy(dtype=float)).all() or (opt_num <= 0).any():
                return False, f"CSV optional column '{opt_col}' must contain finite positive numbers."
    if df.assign(_wk=wk_num.astype(int), _sku=sku_norm).duplicated(subset=["_sku", "_wk"]).any():
        return False, "CSV contains duplicate (sku_id, week) rows."
    present_exog = [c for c in EXOG_COLS if c in df.columns]
    if present_exog:
        exog_vals = df[present_exog].apply(pd.to_numeric, errors="coerce")
        if exog_vals.isna().any().any() or not np.isfinite(exog_vals.to_numpy(dtype=float)).all():
            return False, f"CSV contains missing or non-finite values in exogenous columns: {present_exog}."
    if sku_norm.nunique() < min_skus or wk_num.astype(int).nunique() < min_weeks:
        return False, f"CSV must contain at least {min_skus} distinct sku_id values and {min_weeks} distinct weeks."
    return True, ""


def audit_retail_history(df: pd.DataFrame, train_weeks: int | None = None) -> list[str]:
    df = normalize_retail_history_df(df)
    warnings: list[str] = []
    if not isinstance(df, pd.DataFrame) or df.empty:
        return warnings
    cat_norm = df["category"].astype(str).str.strip().str.lower()
    bad_cat = df[cat_norm.isin(PLACEHOLDER_CATEGORIES) | df["category"].isna()]
    if not bad_cat.empty:
        warnings.append(f"Detected {int(bad_cat['sku_id'].nunique())} SKU(s) ({len(bad_cat)} rows) with placeholder/missing category labels (e.g. '?').")
    wk_sum = df.groupby("week")["demand"].sum()
    zero_wks = [int(w) for w, tot in wk_sum.items() if float(tot) <= 0.0]
    if zero_wks:
        sample = ", ".join(str(w) for w in zero_wks[:6]) + ("..." if len(zero_wks) > 6 else "")
        warnings.append(f"Detected {len(zero_wks)} full-system zero-demand week(s): [{sample}].")
    sku_med = df.groupby("sku_id")["unit_price"].transform("median")
    ratio = df["unit_price"] / np.maximum(sku_med, 1e-6)
    out_cnt = int(((ratio > 3.0) | (ratio < 0.33)).sum())
    if out_cnt > 0:
        warnings.append(f"Detected {out_cnt} row(s) with extreme unit_price (>3x or <0.33x SKU median).")
    min_w, max_w = int(df["week"].min()), int(df["week"].max())
    n_span = max_w - min_w + 1
    if n_span > 1:
        sku_wk_counts = df.groupby("sku_id")["week"].nunique()
        gap_skus = sku_wk_counts[sku_wk_counts < n_span]
        if not gap_skus.empty:
            missing_slots = int((n_span - gap_skus).sum())
            warnings.append(f"Detected {len(gap_skus)} SKU(s) with {missing_slots} missing week row(s) in [{min_w}, {max_w}] (reindexed as 0 demand).")
    if train_weeks is not None and train_weeks > 0:
        min_w = int(df["week"].min())
        tr_set = set(range(min_w, min_w + int(train_weeks)))
        tr_skus = set(df[df["week"].isin(tr_set)]["sku_id"].unique())
        cold_skus = sorted(set(df["sku_id"].unique()) - tr_skus)
        if cold_skus:
            sample_s = ", ".join(str(s) for s in cold_skus[:5]) + ("..." if len(cold_skus) > 5 else "")
            warnings.append(f"Detected {len(cold_skus)} cold-start SKU(s) absent from training window (excluded from clustering): [{sample_s}].")
    return warnings


def segment_skus(history_df: pd.DataFrame, train_weeks: int = 92, base_data: dict | None = None, scale_to_base: bool = True, min_cluster_size: int = 6, strict_future_exog: bool = True, currency_unit: str | None = None) -> dict:
    base_data = base_data or load_sc_data()
    curr = str(currency_unit or base_data.get("currency_unit", "USD"))
    sku_ids = [sku["id"] for sku in base_data["skus"]]
    all_weeks = list(range(int(history_df["week"].min()), int(history_df["week"].max()) + 1))
    tr = history_df[history_df["week"].isin(set(all_weeks[:train_weeks]))].copy()
    is_q4 = ((tr["week"] - 1) % 52) >= 39
    tr["rev"], tr["q4"], tr["nq4"], tr["act"] = tr["demand"] * tr["unit_price"], np.where(is_q4, tr["demand"], np.nan), np.where(~is_q4, tr["demand"], np.nan), (tr["demand"] > 0.0).astype(float)
    feat = tr.groupby("sku_id", as_index=False).agg(category=("category", "first"), unit_price=("unit_price", "first"), total_revenue=("rev", "sum"), mean_demand=("demand", "mean"), std_demand=("demand", "std"), order_frequency=("act", "mean"), q4_mean=("q4", "mean"), non_q4_mean=("nq4", "mean")).sort_values("total_revenue", ascending=False).reset_index(drop=True)
    feat["std_demand"] = feat["std_demand"].fillna(0.0)
    feat["cv"] = feat["std_demand"] / np.maximum(feat["mean_demand"], 1e-6)
    feat["seasonality_ratio"] = (feat["q4_mean"] / np.maximum(feat["non_q4_mean"], 1e-6)).fillna(1.0).clip(0.0, 10.0)
    feat = feat.drop(columns=["q4_mean", "non_q4_mean"])
    feat["cum_rev_share"] = feat["total_revenue"].cumsum() / max(float(feat["total_revenue"].sum()), 1e-6)
    feat["abc"] = np.where((feat.index == 0) | (feat["cum_rev_share"] <= 0.80), "A", np.where(feat["cum_rev_share"] <= 0.95, "B", "C"))
    feat["xyz"] = np.where(feat["cv"] < 0.20, "X", np.where(feat["cv"] < 0.40, "Y", "Z"))
    feat["abc_xyz"] = feat["abc"] + feat["xyz"]
    x_raw = feat[["total_revenue", "mean_demand", "cv", "order_frequency", "seasonality_ratio"]].to_numpy(dtype=float)
    x_raw[:, 2] = np.clip(x_raw[:, 2], 0.0, 5.0)
    x_s, _, _ = _standardize(x_raw)
    coords, pca_var = _pca_2d(x_s)
    feat["pca_1"], feat["pca_2"] = coords[:, 0], coords[:, 1]
    feat["raw_cluster"] = _kmeans(x_s, len(sku_ids), min_size=min_cluster_size)
    c_order = feat.groupby("raw_cluster")["total_revenue"].mean().sort_values(ascending=False).index.tolist()
    feat["cluster_sku"] = feat["raw_cluster"].map({rc: sku_ids[rk] for rk, rc in enumerate(c_order)})
    base_means = {s["id"]: float(np.mean(s["demand"])) for s in base_data["skus"]}
    merged_hist = history_df.merge(feat[["sku_id", "cluster_sku"]], on="sku_id", how="left")
    wc = merged_hist.groupby(["cluster_sku", "week"])["demand"].sum().unstack(fill_value=0.0)
    exog_cols = [c for c in EXOG_COLS if c in history_df.columns]
    base_mask = [idx for idx, col in enumerate(exog_cols) if col in NON_CALENDAR_EXOG_COLS]
    exog_frames = {col: merged_hist.groupby(["cluster_sku", "week"])[col].mean().unstack(fill_value=0.0) for col in exog_cols}
    wp = merged_hist.groupby(["cluster_sku", "week"])["unit_price"].median().unstack()
    c_series, cluster_exog, rows, scale_factors, exog_price_col_idx, exog_mask_col_idx = {}, {}, [], {}, {}, {}
    for c_id in sku_ids:
        raw_s = wc.loc[c_id].reindex(all_weeks, fill_value=0.0).to_numpy(dtype=float)
        sf = (base_means[c_id] / max(float(np.mean(raw_s[:train_weeks])), 1e-6)) if scale_to_base else 1.0
        scale_factors[c_id] = float(sf)
        c_series[c_id] = np.round(raw_s * sf, 2)
        if exog_cols:
            ex_arr = np.column_stack([exog_frames[col].loc[c_id].reindex(all_weeks, fill_value=0.0).to_numpy(dtype=float) for col in exog_cols])
        else:
            ex_arr = np.zeros((len(all_weeks), 0), dtype=float)
        raw_p = wp.loc[c_id].reindex(all_weeks)
        p_train = raw_p.iloc[:train_weeks].ffill().bfill()
        p_test = raw_p.iloc[train_weeks:].ffill()
        p_s = pd.concat([p_train, p_test]).ffill().to_numpy(dtype=float)
        med_p = max(float(np.median(p_s[:train_weeks])), 1e-6)
        lp = np.clip(np.log(np.maximum(p_s, 1e-6) / med_p), -2.0, 2.0)
        if strict_future_exog and train_weeks < len(lp):
            lp[train_weeks:] = 0.0
        if float(np.std(lp[:train_weeks])) > 1e-4:
            ex_arr = np.column_stack([ex_arr, lp]) if ex_arr.shape[1] > 0 else lp[:, None]
            exog_price_col_idx[c_id] = ex_arr.shape[1] - 1
            exog_mask_col_idx[c_id] = tuple(base_mask + [int(exog_price_col_idx[c_id])])
        else:
            exog_price_col_idx[c_id] = None
            exog_mask_col_idx[c_id] = tuple(base_mask)
        cluster_exog[c_id] = ex_arr
        sub = feat[feat["cluster_sku"] == c_id]
        rows.append({"Cluster Group": c_id, "SKU Count": int(len(sub)), "Dominant ABC-XYZ": str(sub["abc_xyz"].mode().iloc[0]), f"Mean Revenue ({curr})": round(float(sub["total_revenue"].mean()), 2), "Mean CV": round(float(sub["cv"].mean()), 3), "Mean Order Freq": round(float(sub["order_frequency"].mean()), 3)})
    return {"sku_features_df": feat, "cluster_summary_df": pd.DataFrame(rows), "pca_explained_variance": pca_var, "cluster_series": c_series, "cluster_exog": cluster_exog, "cluster_scale_factors": scale_factors, "exog_price_col_idx": exog_price_col_idx, "exog_mask_col_idx": exog_mask_col_idx}


def detect_scale_mismatch(cluster_series: dict, base_data: dict, train_weeks: int, scale_to_base: bool) -> list[str]:
    if scale_to_base:
        return []
    raw_wk_units = sum(
        float(np.mean(np.asarray(cluster_series[s["id"]], dtype=float)[:train_weeks]))
        for s in base_data["skus"]
        if s["id"] in cluster_series
    )
    raw_wk_vol = sum(
        float(np.mean(np.asarray(cluster_series[s["id"]], dtype=float)[:train_weeks])) * float(s["volume"])
        for s in base_data["skus"]
        if s["id"] in cluster_series
    )
    tot_sup_wk_cap = sum(float(np.mean(sup["weekly_capacity"])) for sup in base_data["suppliers"])
    w_max = float(base_data["warehouse_capacity"])
    warnings: list[str] = []
    if tot_sup_wk_cap > 0.0 and raw_wk_units > 1.5 * tot_sup_wk_cap:
        warnings.append(
            f"Scale mismatch: unscaled weekly cluster demand ({raw_wk_units:,.1f} units/wk) is {raw_wk_units / tot_sup_wk_cap:.1f}x total supplier weekly capacity ({tot_sup_wk_cap:,.1f} units/wk). Enable 'Scale cluster demand to warehouse capacity' or upload a network JSON matching your enterprise scale."
        )
    if w_max > 0.0 and raw_wk_vol > w_max:
        warnings.append(
            f"Scale mismatch: unscaled weekly demand volume ({raw_wk_vol:,.1f} m3/wk) exceeds warehouse capacity ({w_max:,.1f} m3). Enable 'Scale cluster demand to warehouse capacity' or upload a matching network JSON."
        )
    return warnings


def get_custom_csv_scale_warning(has_custom_csv: bool, has_custom_json: bool, scale_to_base: bool, warehouse_buffer_pct: float = 0.0) -> str | None:
    if not has_custom_csv or has_custom_json or not scale_to_base:
        return None
    buf_hint = " or set Live Warehouse Capacity Buffer to 10%" if warehouse_buffer_pct < 0.05 else ""
    return (
        "Custom CSV with default network and scaling enabled ('Scale cluster demand to warehouse capacity'): "
        "differing SKU demand distributions can cause Rolling-Horizon infeasibility or warehouse cap violations. "
        f"Upload a matching Supply Chain JSON (and disable scaling){buf_hint}."
    )


def _det_mat(t: np.ndarray, exog: np.ndarray | None = None) -> np.ndarray:
    w2, w4 = 2.0 * np.pi * t / 52.0, 4.0 * np.pi * t / 52.0
    base = np.column_stack([t, np.sin(w2), np.cos(w2), np.sin(w4), np.cos(w4)])
    return np.hstack([base, exog[t]]) if exog is not None and exog.shape[1] > 0 else base


def _lag_mat(s: np.ndarray, t: np.ndarray, exog: np.ndarray | None = None) -> np.ndarray:
    roll4, w2, w4 = (s[t - 4] + s[t - 3] + s[t - 2] + s[t - 1]) * 0.25, 2.0 * np.pi * t / 52.0, 4.0 * np.pi * t / 52.0
    base = np.column_stack([s[t - 1], s[t - 2], s[t - 4], s[t - 12], roll4, t, np.sin(w2), np.cos(w2), np.sin(w4), np.cos(w4)])
    return np.hstack([base, exog[t]]) if exog is not None and exog.shape[1] > 0 else base


def _build_robust_candidates() -> list[dict]:
    cands = []
    for alpha in (1.0, 10.0):
        for decay in (1.0, 0.98):
            for use_exog in (True, False):
                cands.append({"kind": "trend_fourier", "alpha": float(alpha), "decay": float(decay), "use_exog": bool(use_exog), "huber": True, "winz": True, "downweight_zero": bool(decay < 1.0)})
                cands.append({"kind": "log_trend_fourier", "alpha": float(alpha), "decay": float(decay), "use_exog": bool(use_exog), "huber": True, "winz": True, "downweight_zero": True})
    for alpha in (3.0, 10.0, 30.0):
        cands.append({"kind": "lag_fourier", "alpha": float(alpha), "decay": 1.0, "use_exog": True, "huber": True, "winz": True, "downweight_zero": True})
    for alpha in (0.5, 2.0):
        for winz in (False, True):
            cands.append({"kind": "elastic_net", "alpha": float(alpha), "l1_ratio": 0.5, "decay": 1.0, "use_exog": True, "huber": False, "winz": bool(winz), "downweight_zero": False})
    return cands


def _resolve_future_exog_mask_cols(
    c_id: str,
    strict_future_exog: bool,
    exog_mask_col_idx: dict[str, tuple[int, ...]] | None = None,
    price_col_idx: dict[str, int | None] | None = None,
) -> tuple[int, ...]:
    """Resolve future exogenous column indices to zero-mask (assumes no promo/price deviation beyond known weeks)."""
    if not strict_future_exog:
        return ()
    if exog_mask_col_idx is not None:
        return tuple(int(i) for i in exog_mask_col_idx.get(c_id, ()))
    if price_col_idx is not None:
        warnings.warn(
            "exog_mask_col_idx was not provided; falling back to masking price_col_idx only.",
            UserWarning,
            stacklevel=3,
        )
        p_idx = price_col_idx.get(c_id)
        return (int(p_idx),) if p_idx is not None else ()
    return ()


def _prepare_exog(exog: np.ndarray | None, train_end: int, step_h: int, mask_future_exog_cols: tuple[int, ...]) -> np.ndarray | None:
    """Zero-mask future non-calendar exogenous columns over [train_end, train_end + step_h), assuming no promos or price deviations beyond known weeks."""
    if exog is None:
        return None
    if not mask_future_exog_cols:
        return exog
    ex = exog.copy()
    for col_idx in mask_future_exog_cols:
        if 0 <= col_idx < ex.shape[1]:
            ex[train_end : train_end + step_h, col_idx] = 0.0
    return ex


def _build_orig_precomp(s: np.ndarray, train_end: int, step_h: int, exog: np.ndarray | None, mask_future_exog_cols: tuple[int, ...]) -> dict:
    y_raw = s[:train_end].copy()
    y_winz = _winsorize_train(y_raw)
    t_tr, t_te = np.arange(train_end), np.arange(train_end, train_end + step_h)
    ex_masked = _prepare_exog(exog, train_end, step_h, mask_future_exog_cols)
    s_winz = s.copy()
    s_winz[:train_end] = y_winz
    t_lag = np.arange(12, train_end)
    return {
        "y_raw": y_raw,
        "y_winz": y_winz,
        "y_log_winz": np.log1p(np.maximum(0.0, y_winz)),
        "t_tr": t_tr,
        "t_te": t_te,
        "ex_masked": ex_masked,
        "det_tr": {False: _det_mat(t_tr, None), True: _det_mat(t_tr, ex_masked)},
        "det_te": {False: _det_mat(t_te, None), True: _det_mat(t_te, ex_masked)},
        "s_winz": s_winz,
        "t_lag": t_lag,
        "lag_tr": _lag_mat(s_winz, t_lag, ex_masked),
    }


def _fit_forecast_candidate(s: np.ndarray, train_end: int, step_h: int, spec: dict, exog: np.ndarray | None = None, mask_future_exog_cols: tuple[int, ...] = (), precomp: dict | None = None) -> np.ndarray:
    kind, alpha, decay = str(spec["kind"]), float(spec["alpha"]), float(spec["decay"])
    use_exog, huber, winz, dw_zero = bool(spec["use_exog"]), bool(spec["huber"]), bool(spec["winz"]), bool(spec["downweight_zero"])
    use_pc = precomp is not None and winz
    ex = (precomp["ex_masked"] if use_pc else _prepare_exog(exog, train_end, step_h, mask_future_exog_cols)) if use_exog else None
    y_raw = precomp["y_raw"] if use_pc else s[:train_end].copy()
    y_fit = precomp["y_winz"] if use_pc else (_winsorize_train(y_raw) if winz else y_raw)
    if kind in ("trend_fourier", "log_trend_fourier"):
        t_tr = precomp["t_tr"] if use_pc else np.arange(train_end)
        t_te = precomp["t_te"] if use_pc else np.arange(train_end, train_end + step_h)
        w = decay ** (train_end - 1 - t_tr)
        if dw_zero:
            w = np.where(y_raw <= 1e-6, w * 0.1, w)
        x_tr = precomp["det_tr"][use_exog] if use_pc else _det_mat(t_tr, ex)
        x_te = precomp["det_te"][use_exog] if use_pc else _det_mat(t_te, ex)
        if kind == "trend_fourier":
            return np.maximum(0.0, _ridge_predict(_w_ridge_fit(x_tr, y_fit, alpha=alpha, weights=w, huber=huber), x_te))
        y_log = precomp["y_log_winz"] if use_pc else np.log1p(np.maximum(0.0, y_fit))
        pred_log = np.minimum(20.0, _ridge_predict(_w_ridge_fit(x_tr, y_log, alpha=alpha, weights=w, huber=huber), x_te))
        return np.maximum(0.0, np.expm1(pred_log))
    if kind == "elastic_net":
        s_fit = precomp["s_winz"] if use_pc else s.copy()
        if not use_pc and winz:
            s_fit[:train_end] = y_fit
        t_lag = precomp["t_lag"] if use_pc else np.arange(12, train_end)
        x_lag = precomp["lag_tr"] if (use_pc and use_exog) else _lag_mat(s_fit, t_lag, ex)
        m = _elastic_net_fit(x_lag, s_fit[12:train_end], alpha=alpha, l1_ratio=float(spec.get("l1_ratio", 0.5)))
        buf = np.empty(train_end + step_h, dtype=float)
        buf[:train_end] = y_fit
        for step in range(step_h):
            idx = train_end + step
            buf[idx] = max(0.0, float(_ridge_predict(m, _lag_mat(buf, np.array([idx]), ex))[0]))
        return buf[train_end:]
    s_fit = precomp["s_winz"] if use_pc else s.copy()
    if not use_pc and winz:
        s_fit[:train_end] = y_fit
    t_lag = precomp["t_lag"] if use_pc else np.arange(12, train_end)
    w = decay ** (train_end - 1 - t_lag)
    if dw_zero:
        w = np.where(s[12:train_end] <= 1e-6, w * 0.1, w)
    x_lag = precomp["lag_tr"] if (use_pc and use_exog) else _lag_mat(s_fit, t_lag, ex)
    m = _w_ridge_fit(x_lag, s_fit[12:train_end], alpha=alpha, weights=w, huber=huber)
    buf = np.empty(train_end + step_h, dtype=float)
    buf[:train_end] = y_fit
    for step in range(step_h):
        idx = train_end + step
        buf[idx] = max(0.0, float(_ridge_predict(m, _lag_mat(buf, np.array([idx]), ex))[0]))
    return buf[train_end:]


def forecast_cluster_demands(cluster_series: dict, train_weeks: int = 92, horizon: int = 12, service_level: float = 0.95, lead_times: dict[str, float] | None = None, cluster_exog: dict[str, np.ndarray] | None = None, cost_ratios: dict[str, float] | None = None, live_mode: bool = False, strict_future_exog: bool = True, price_col_idx: dict[str, int | None] | None = None, exog_mask_col_idx: dict[str, tuple[int, ...]] | None = None) -> dict:
    forecasts, actuals, lower_bounds, upper_bounds, safety_stocks, selected_models, rows = {}, {}, {}, {}, {}, {}, []
    model_specs, cost_aware_shifts, cost_aware_forecasts = {}, {}, {}
    if not (0.0 < float(service_level) < 1.0):
        raise ValueError("service_level must be strictly between 0 and 1.")
    z_val = float(NormalDist().inv_cdf(service_level))
    val_h = min(horizon, max(4, (train_weeks - 16) // 3)) if train_weeks >= 20 else min(horizon, max(1, train_weeks - 13))
    min_train = max(18, train_weeks - 4 * val_h) if train_weeks >= 20 else max(13, train_weeks - val_h)
    origins = list(range(min_train, train_weeks - val_h + 1, val_h))
    if not origins:
        origins = [max(13, train_weeks - val_h)]
    if origins[0] + val_h > train_weeks:
        val_h = max(1, train_weeks - origins[0])
    candidates = _build_robust_candidates()
    for c_id in sorted(cluster_series):
        s = np.asarray(cluster_series[c_id], dtype=float)
        exog = np.asarray(cluster_exog[c_id], dtype=float) if cluster_exog and c_id in cluster_exog else None
        mask_cols = _resolve_future_exog_mask_cols(c_id, strict_future_exog, exog_mask_col_idx=exog_mask_col_idx, price_col_idx=price_col_idx)
        oof_t = np.concatenate([s[orig : orig + val_h] for orig in origins])
        orig_precomps = {orig: _build_orig_precomp(s, orig, val_h, exog, mask_cols) for orig in origins}
        best_mae, best_spec, best_oof_p = np.inf, candidates[0], oof_t
        for spec in candidates:
            oof_p = np.concatenate([_fit_forecast_candidate(s, orig, val_h, spec, exog=exog, mask_future_exog_cols=mask_cols, precomp=orig_precomps[orig]) for orig in origins])
            mae = float(np.mean(np.abs(oof_t - oof_p)))
            if mae < best_mae:
                best_mae, best_spec, best_oof_p = mae, spec, oof_p
        res = oof_t - best_oof_p
        raw_std = float(np.std(res, ddof=1)) if len(res) > 1 else 0.0
        sigma_hat = max(raw_std if np.isfinite(raw_std) else 0.0, 1e-3)
        mad_r = float(np.median(np.abs(res - np.median(res))))
        sigma_rob = max(min(sigma_hat, 1.4826 * mad_r) if mad_r > 1e-9 else sigma_hat, 1e-3)
        fc_arr = np.round(_fit_forecast_candidate(s, train_weeks, horizon, best_spec, exog=exog, mask_future_exog_cols=mask_cols), 2)
        act_h = None if live_mode else np.round(s[train_weeks : train_weeks + horizon], 2)
        q_emp = max(0.0, float(np.quantile(res, service_level)))
        q_norm = z_val * sigma_rob
        ss_unit = 0.50 * min(q_emp, 1.5 * q_norm) + 0.50 * q_norm
        lt_factor = float(np.sqrt(max(1.0, float(lead_times.get(c_id, 2.0))) if lead_times else 2.0))
        ss_val = round(ss_unit * lt_factor, 2)
        if cost_ratios and c_id in cost_ratios:
            cr = float(cost_ratios[c_id])
            q_lvl = min(0.80, 0.50 + 0.30 * max(0.0, (cr - 0.50) / 0.50))
            ca_shift = round(max(0.0, float(np.quantile(res, q_lvl))), 2)
        else:
            ca_shift = 0.0
        n_res = len(res)
        conf_level = min(1.0, float(np.ceil((n_res + 1) * service_level) / max(n_res, 1)))
        q_conf = float(np.quantile(np.abs(res), conf_level))
        lower_bounds[c_id] = np.round(np.maximum(0.0, fc_arr - q_conf), 2)
        upper_bounds[c_id] = np.round(fc_arr + q_conf, 2)
        forecasts[c_id], actuals[c_id], safety_stocks[c_id] = fc_arr, act_h, ss_val
        model_specs[c_id] = dict(best_spec)
        cost_aware_shifts[c_id] = ca_shift
        cost_aware_forecasts[c_id] = np.round(fc_arr + ca_shift, 2)
        model_label = f"{best_spec['kind']} (a={best_spec['alpha']:g}, d={best_spec['decay']:g}, ex={'Y' if best_spec['use_exog'] else 'N'})"
        selected_models[c_id] = model_label
        row_m = {"Cluster Group": c_id, "Selected Model": model_label, "CV MAE": round(float(np.mean(np.abs(res))), 2), "CV WAPE (%)": round(float(np.sum(np.abs(res)) / max(np.sum(np.abs(oof_t)), 1e-6)) * 100.0, 2)}
        if not live_mode and act_h is not None:
            row_m["Test MAE"] = round(float(np.mean(np.abs(act_h - fc_arr))), 2)
            row_m["Test WAPE (%)"] = round(float(np.sum(np.abs(act_h - fc_arr)) / max(np.sum(np.abs(act_h)), 1e-6)) * 100.0, 2)
        row_m.update({"Residual Std": round(sigma_hat, 2), "ML Safety Stock": ss_val, "Cost-Aware Shift": ca_shift})
        rows.append(row_m)
    return {"forecasts": forecasts, "actuals": actuals, "lower_bounds": lower_bounds, "upper_bounds": upper_bounds, "safety_stocks": safety_stocks, "selected_models": selected_models, "model_specs": model_specs, "cost_aware_shifts": cost_aware_shifts, "cost_aware_forecasts": cost_aware_forecasts, "metrics_df": pd.DataFrame(rows)}


def _compute_warehouse_shift_scale(
    act_data: dict,
    t: int,
    net_inv: np.ndarray,
    arrivals_sched: np.ndarray,
    raw_preds: list[list[float]],
    raw_shifts: np.ndarray,
) -> float:
    w_nom = float(act_data.get("warehouse_capacity", 0.0))
    vols = np.array([float(s.get("volume_per_unit", s.get("unit_volume", 1.0))) for s in act_data["skus"]], dtype=float)
    shift_vol = float(np.dot(vols, np.maximum(0.0, raw_shifts)))
    if w_nom <= 1e-9 or shift_vol <= 1e-9:
        return 0.0
    init_vol = float(np.dot(vols, np.maximum(0.0, net_inv)))
    min_lead = min(int(s["lead_time"]) for s in act_data["suppliers"])
    T = int(act_data["horizon"])
    win_end = min(T, t + max(1, min_lead))
    in_transit_vol = float(np.dot(vols, np.sum(arrivals_sched[:, t:win_end], axis=1)))
    if init_vol / w_nom >= 0.70 or (init_vol + in_transit_vol) / w_nom >= 0.90:
        return 0.0
    safeties = np.array([float(s["safety_stock"]) for s in act_data["skus"]], dtype=float)
    ss_vol = float(np.dot(vols, safeties))
    wk_dem_vol = float(np.dot(vols, [float(np.mean(p)) if p else 0.0 for p in raw_preds]))
    target_cap = 0.85 * w_nom
    headroom = max(0.0, target_cap - max(init_vol, ss_vol + wk_dem_vol))
    eff_lt = max(1.0, float(min_lead))
    return float(min(1.0, max(0.0, headroom / max(eff_lt * shift_vol, 1e-9))))


def _prepare_rh_subproblem(act_data: dict, t: int, net_inv: np.ndarray, arrivals_sched: np.ndarray, cluster_series: dict, cluster_exog: dict, fc: dict, train_weeks: int, strict_future_exog: bool, price_col_idx: dict[str, int | None] | None, rem_budget: float | None = None, add_cost_aware_shift: bool = False, exog_mask_col_idx: dict[str, tuple[int, ...]] | None = None, series_arrays: dict[str, np.ndarray] | None = None, exog_arrays: dict[str, np.ndarray | None] | None = None, mask_cols_map: dict[str, tuple[int, ...]] | None = None) -> tuple[dict, list[list[float]]]:
    T = int(act_data["horizon"])
    rem = T - t
    sub = dict(act_data)
    sub["horizon"] = rem
    if rem_budget is not None:
        sub["total_budget"] = rem_budget
    sub["suppliers"] = [{**sup, "weekly_capacity": sup["weekly_capacity"][t:T]} for sup in act_data["suppliers"]]
    sub["skus"] = [dict(sku) for sku in act_data["skus"]]
    raw_preds: list[list[float]] = []
    pred_arrays: list[np.ndarray] = []
    for sku in sub["skus"]:
        cid = sku["id"]
        spec = fc["model_specs"][cid]
        exog = exog_arrays[cid] if exog_arrays is not None else (np.asarray(cluster_exog[cid], dtype=float) if cluster_exog and cid in cluster_exog else None)
        mask_cols = mask_cols_map[cid] if mask_cols_map is not None else _resolve_future_exog_mask_cols(cid, strict_future_exog, exog_mask_col_idx=exog_mask_col_idx, price_col_idx=price_col_idx)
        s_arr = series_arrays[cid] if series_arrays is not None else np.asarray(cluster_series[cid], dtype=float)
        pred_rem = _fit_forecast_candidate(s_arr, train_weeks + t, rem, spec, exog=exog, mask_future_exog_cols=mask_cols)
        pred_arrays.append(pred_rem)
        raw_preds.append(np.round(pred_rem, 2).tolist())
    raw_shifts = np.array([float(fc["cost_aware_shifts"].get(sku["id"], 0.0)) if add_cost_aware_shift else 0.0 for sku in sub["skus"]], dtype=float)
    shift_scale = _compute_warehouse_shift_scale(act_data, t, net_inv, arrivals_sched, raw_preds, raw_shifts) if add_cost_aware_shift else 0.0
    for i, sku in enumerate(sub["skus"]):
        shift = float(raw_shifts[i]) * shift_scale if add_cost_aware_shift else 0.0
        sku["demand"] = np.round(pred_arrays[i] + shift, 2).tolist() if add_cost_aware_shift and shift > 0.0 else raw_preds[i]
        sku["initial_inventory"] = max(0.0, float(net_inv[i]))
        sku["initial_backorder"] = max(0.0, float(-net_inv[i]))
        sku["in_transit"] = arrivals_sched[i, t:T].tolist()
    return sub, raw_preds


def _commit_rh_week(q_t: np.ndarray, t: int, a_act: dict, moq_mat: np.ndarray, arrivals_sched: np.ndarray) -> float:
    T = a_act["T"]
    purchase_t = float(np.sum(q_t * (a_act["p_mults"][:, None] * a_act["base_costs"][None, :])))
    eps_t = _order_eps(q_t, moq_mat)
    delta_t = (q_t > eps_t).astype(float)
    if a_act["joint_replenishment"]:
        z_t = (np.sum(delta_t, axis=1) > 0).astype(float)
        fixed_t = float(np.dot(z_t, a_act["k_costs"]) + np.sum(delta_t * a_act["line_costs"][:, None]))
    else:
        fixed_t = float(np.sum(delta_t * a_act["k_costs"][:, None]))
    for s_idx, lead in enumerate(a_act["leads"]):
        if t + lead < T:
            arrivals_sched[:, t + lead] += q_t[s_idx]
    return purchase_t + fixed_t


def solve_rolling_horizon_pto(act_data: dict, cluster_series: dict, cluster_exog: dict, fc: dict, train_weeks: int, mip_rel_gap: float = 0.015, time_limit: float = 10.0, strict_future_exog: bool = True, price_col_idx: dict[str, int | None] | None = None, warehouse_buffer_pct: float = 0.15, exog_mask_col_idx: dict[str, tuple[int, ...]] | None = None, add_cost_aware_shift: bool = True, pack_mode: str = "auto") -> dict:
    a_act = extract_arrays(act_data)
    S, N, T = a_act["S"], a_act["N"], a_act["T"]
    min_lead = min(a_act["leads"])
    q_rh = np.zeros((S, N, T), dtype=float)
    net_inv = a_act["inits"] - a_act["init_bo"]
    arrivals_sched = a_act["in_transit"].copy()
    failed_weeks: list[int] = []
    fallback_weeks: list[int] = []
    soft_slack_weeks: list[int] = []
    relaxed_eoh_weeks: list[int] = []
    weekly_solve_times: list[float] = []
    weekly_achieved_gaps: list[float | None] = []
    cum_spend = 0.0
    tot_budget = act_data.get("total_budget")
    moq_mat = a_act["moq_mults"][:, None] * a_act["base_moqs"][None, :]
    series_arrays = {sku["id"]: np.asarray(cluster_series[sku["id"]], dtype=float) for sku in act_data["skus"]}
    exog_arrays = {sku["id"]: (np.asarray(cluster_exog[sku["id"]], dtype=float) if cluster_exog and sku["id"] in cluster_exog else None) for sku in act_data["skus"]}
    mask_cols_map = {sku["id"]: _resolve_future_exog_mask_cols(sku["id"], strict_future_exog, exog_mask_col_idx=exog_mask_col_idx, price_col_idx=price_col_idx) for sku in act_data["skus"]}
    for t in range(T):
        if t + min_lead < T:
            rem_budget = None if tot_budget is None else float(tot_budget) - cum_spend
            sub = None
            raw_preds: list[list[float]] = []
            wk_solve_time = 0.0
            wk_gap: float | None = None
            if rem_budget is not None and rem_budget <= 1e-6:
                sub_res = {"success": False}
            else:
                sub, raw_preds = _prepare_rh_subproblem(act_data, t, net_inv, arrivals_sched, cluster_series, cluster_exog, fc, train_weeks, strict_future_exog, price_col_idx, rem_budget=rem_budget, add_cost_aware_shift=add_cost_aware_shift, exog_mask_col_idx=exog_mask_col_idx, series_arrays=series_arrays, exog_arrays=exog_arrays, mask_cols_map=mask_cols_map)
                w_nom = float(act_data["warehouse_capacity"])
                init_vol_t = float(np.dot(a_act["vols"], np.maximum(0.0, net_inv)))
                buf = min(max(float(warehouse_buffer_pct), 0.0), 0.50)
                if buf > 0.0 and init_vol_t <= w_nom + 1e-6:
                    target_wh = w_nom * (1.0 - buf)
                    sub["warehouse_capacity"] = max(target_wh, min(w_nom, init_vol_t + 1e-3))
                wk_budget = float(time_limit)
                sub_res = solve_milp(sub, max(mip_rel_gap, 0.015), wk_budget, use_cache=False, pack_mode=pack_mode)
                wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                if not sub_res.get("success") and float(sub["warehouse_capacity"]) < w_nom - 1e-6:
                    rem_wk = wk_budget - wk_solve_time
                    if rem_wk >= 0.25:
                        sub["warehouse_capacity"] = w_nom
                        sub_res = solve_milp(sub, max(mip_rel_gap, 0.015), rem_wk, use_cache=False, pack_mode=pack_mode)
                        wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                sub_noshift = None
                if add_cost_aware_shift:
                    sub_noshift = copy.deepcopy(sub)
                    sub_noshift["warehouse_capacity"] = w_nom
                    for sku, raw_d in zip(sub_noshift["skus"], raw_preds):
                        sku["demand"] = raw_d
                if not sub_res.get("success") and sub_noshift is not None:
                    rem_wk = wk_budget - wk_solve_time
                    if rem_wk >= 0.25:
                        sub_res = solve_milp(sub_noshift, max(mip_rel_gap, 0.015), rem_wk, use_cache=False, pack_mode=pack_mode)
                        wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                if not sub_res.get("success"):
                    rem_wk = wk_budget - wk_solve_time
                    if rem_wk >= 0.25:
                        slack_sub = sub_noshift if sub_noshift is not None else sub
                        slack_sub["warehouse_capacity"] = w_nom
                        sub_res = solve_milp(slack_sub, max(mip_rel_gap, 0.015), rem_wk, use_cache=False, allow_warehouse_slack=True, pack_mode=pack_mode)
                        wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                        if sub_res.get("success"):
                            soft_slack_weeks.append(t + 1)
                if not sub_res.get("success") and bool(sub.get("end_of_horizon_safety", False)) and (t + min_lead == T - 1):
                    rem_wk = wk_budget - wk_solve_time
                    if rem_wk >= 0.25:
                        eoh_sub = copy.deepcopy(sub_noshift if sub_noshift is not None else sub)
                        eoh_sub["warehouse_capacity"] = w_nom
                        eoh_sub["end_of_horizon_safety"] = False
                        sub_res = solve_milp(eoh_sub, max(mip_rel_gap, 0.015), rem_wk, use_cache=False, pack_mode=pack_mode)
                        wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                        if not sub_res.get("success"):
                            rem_wk = wk_budget - wk_solve_time
                            if rem_wk >= 0.25:
                                sub_res = solve_milp(eoh_sub, max(mip_rel_gap, 0.015), rem_wk, use_cache=False, allow_warehouse_slack=True, pack_mode=pack_mode)
                                wk_solve_time += float(sub_res.get("solve_time_sec") or 0.0)
                                if sub_res.get("success"):
                                    soft_slack_weeks.append(t + 1)
                        if sub_res.get("success"):
                            relaxed_eoh_weeks.append(t + 1)
                if sub_res.get("achieved_gap") is not None:
                    wk_gap = float(sub_res["achieved_gap"])
            weekly_solve_times.append(round(wk_solve_time, 6))
            weekly_achieved_gaps.append(wk_gap)
            q_t = None
            if sub_res.get("success"):
                q_t = sub_res["q"][:, :, 0]
            else:
                failed_weeks.append(t + 1)
                if sub is not None and (rem_budget is None or rem_budget > 1e-6):
                    fb_sub = copy.deepcopy(sub)
                    fb_sub["warehouse_capacity"] = w_nom
                    fb_sub["end_of_horizon_safety"] = False
                    for sku, raw_d in zip(fb_sub["skus"], raw_preds):
                        sku["demand"] = raw_d
                    fb_res = solve_heuristic_baseline(fb_sub)
                    if fb_res.get("success") and fb_res.get("q") is not None and float(np.sum(fb_res["q"][:, :, 0])) > 0.0:
                        q_t = fb_res["q"][:, :, 0]
                        fallback_weeks.append(t + 1)
            if q_t is not None:
                q_rh[:, :, t] = q_t
                cum_spend += _commit_rh_week(q_t, t, a_act, moq_mat, arrivals_sched)
        else:
            weekly_solve_times.append(0.0)
            weekly_achieved_gaps.append(None)
        net_inv = net_inv + arrivals_sched[:, t] - a_act["demands"][:, t]
    valid_gaps = [g for g in weekly_achieved_gaps if g is not None]
    return {
        **evaluate_plan(act_data, q_rh, arrays=a_act),
        "failed_weeks": failed_weeks,
        "fallback_weeks": fallback_weeks,
        "soft_slack_weeks": soft_slack_weeks,
        "relaxed_eoh_weeks": relaxed_eoh_weeks,
        "weekly_solve_times": weekly_solve_times,
        "weekly_achieved_gaps": weekly_achieved_gaps,
        "max_weekly_solve_time_sec": float(max(weekly_solve_times)) if weekly_solve_times else 0.0,
        "max_weekly_achieved_gap": float(max(valid_gaps)) if valid_gaps else None,
    }


def solve_rolling_horizon_baseline(act_data: dict, cluster_series: dict, cluster_exog: dict, fc: dict, train_weeks: int, use_silver_meal: bool = False, strict_future_exog: bool = True, price_col_idx: dict[str, int | None] | None = None, exog_mask_col_idx: dict[str, tuple[int, ...]] | None = None) -> dict:
    a_act = extract_arrays(act_data)
    S, N, T = a_act["S"], a_act["N"], a_act["T"]
    min_lead = min(a_act["leads"])
    q_rh = np.zeros((S, N, T), dtype=float)
    net_inv = a_act["inits"] - a_act["init_bo"]
    arrivals_sched = a_act["in_transit"].copy()
    cum_spend = 0.0
    tot_budget = act_data.get("total_budget")
    moq_mat = a_act["moq_mults"][:, None] * a_act["base_moqs"][None, :]
    solver_fn = solve_silver_meal_baseline if use_silver_meal else solve_heuristic_baseline
    series_arrays = {sku["id"]: np.asarray(cluster_series[sku["id"]], dtype=float) for sku in act_data["skus"]}
    exog_arrays = {sku["id"]: (np.asarray(cluster_exog[sku["id"]], dtype=float) if cluster_exog and sku["id"] in cluster_exog else None) for sku in act_data["skus"]}
    mask_cols_map = {sku["id"]: _resolve_future_exog_mask_cols(sku["id"], strict_future_exog, exog_mask_col_idx=exog_mask_col_idx, price_col_idx=price_col_idx) for sku in act_data["skus"]}
    for t in range(T):
        if t + min_lead < T:
            rem_budget = None if tot_budget is None else float(tot_budget) - cum_spend
            if rem_budget is None or rem_budget > 1e-6:
                sub, _ = _prepare_rh_subproblem(act_data, t, net_inv, arrivals_sched, cluster_series, cluster_exog, fc, train_weeks, strict_future_exog, price_col_idx, rem_budget=rem_budget, add_cost_aware_shift=False, exog_mask_col_idx=exog_mask_col_idx, series_arrays=series_arrays, exog_arrays=exog_arrays, mask_cols_map=mask_cols_map)
                sub_res = solver_fn(sub)
                if sub_res.get("q") is not None:
                    q_t = sub_res["q"][:, :, 0]
                    q_rh[:, :, t] = q_t
                    cum_spend += _commit_rh_week(q_t, t, a_act, moq_mat, arrivals_sched)
        net_inv = net_inv + arrivals_sched[:, t] - a_act["demands"][:, t]
    return evaluate_plan(act_data, q_rh, arrays=a_act)


def _build_sku_breakdown(act_data: dict, fc: dict, pto_act: dict, rh_act: dict, currency_unit: str | None = None) -> pd.DataFrame:
    a = extract_arrays(act_data)
    curr = str(currency_unit or act_data.get("currency_unit", "USD"))
    tot_ol_pen = max(float(pto_act["backorder_cost"] + pto_act["safety_stock_penalty"]), 1e-6)
    rows = []
    for i, sku in enumerate(act_data["skus"]):
        cid = sku["id"]
        act_sum = float(np.sum(fc["actuals"][cid]))
        fc_sum = float(np.sum(fc["forecasts"][cid]))
        ol_bo = float(np.sum(pto_act["backorder"][i]) * a["b_pens"][i])
        ol_ss = float(np.sum(pto_act["safety_shortfall"][i]) * SAFETY_PENALTY_MULT * a["h_costs"][i])
        rh_bo = float(np.sum(rh_act["backorder"][i]) * a["b_pens"][i])
        rh_ss = float(np.sum(rh_act["safety_shortfall"][i]) * SAFETY_PENALTY_MULT * a["h_costs"][i])
        bias_val = fc_sum - act_sum
        bias_pct = (bias_val / act_sum * 100.0) if act_sum > 1e-6 else 0.0
        rows.append({"Cluster Group": cid, "Actual Demand": round(act_sum, 2), "Forecast Demand": round(fc_sum, 2), "Bias (Fc - Act)": round(bias_val, 2), "Bias (%)": round(bias_pct, 2), f"Open-Loop BO Pen ({curr})": round(ol_bo, 2), f"Open-Loop SS Pen ({curr})": round(ol_ss, 2), "Open-Loop Pen Share (%)": round((ol_bo + ol_ss) / tot_ol_pen * 100.0, 2), f"Rolling-Horizon BO Pen ({curr})": round(rh_bo, 2), f"Rolling-Horizon SS Pen ({curr})": round(rh_ss, 2)})
    return pd.DataFrame(rows)


def _consolidate_sku_allocs(allocs: list[int], weights: list[float], eff_moqs: list[float], eff_packs: list[int], target_int: int) -> list[int]:
    out = [int(a) for a in allocs]
    n = len(out)
    for idx in range(n):
        ps = eff_packs[idx]
        if ps > 0 and out[idx] > 0:
            out[idx] = (out[idx] // ps) * ps
    for _ in range(n):
        viol = [idx for idx in range(n) if 0 < out[idx] < eff_moqs[idx] - 1e-6]
        if not viol:
            break
        src = min(viol, key=lambda idx: (out[idx], weights[idx]))
        freed = out[src]
        out[src] = 0
        rem_cap = target_int - sum(out)
        if rem_cap <= 0 or freed <= 0:
            continue
        donors = sorted([idx for idx in range(n) if idx != src and out[idx] > 0], key=lambda idx: (-weights[idx], idx))
        if not donors:
            donors = sorted([idx for idx in range(n) if idx != src and out[idx] + rem_cap >= eff_moqs[idx] - 1e-6], key=lambda idx: (-weights[idx], idx))
        for dst in donors:
            if rem_cap <= 0:
                break
            ps = eff_packs[dst]
            add_qty = (rem_cap // ps) * ps if ps > 0 else rem_cap
            if add_qty <= 0:
                continue
            if out[dst] + add_qty >= eff_moqs[dst] - 1e-6:
                out[dst] += add_qty
                rem_cap -= add_qty
    rem_cap = target_int - sum(out)
    if rem_cap > 0:
        for dst in sorted([idx for idx in range(n) if out[idx] > 0], key=lambda idx: (-weights[idx], idx)):
            if rem_cap <= 0:
                break
            ps = eff_packs[dst]
            add_qty = (rem_cap // ps) * ps if ps > 0 else rem_cap
            if add_qty > 0 and out[dst] + add_qty >= eff_moqs[dst] - 1e-6:
                out[dst] += add_qty
                rem_cap -= add_qty
    if rem_cap > 0:
        for dst in sorted([idx for idx in range(n) if out[idx] == 0], key=lambda idx: (-weights[idx], idx)):
            if rem_cap <= 0:
                break
            ps = eff_packs[dst]
            add_qty = (rem_cap // ps) * ps if ps > 0 else rem_cap
            if add_qty > 0 and add_qty >= eff_moqs[dst] - 1e-6:
                out[dst] += add_qty
                rem_cap -= add_qty
    return out


def disaggregate_cluster_orders(q: np.ndarray, data: dict, history_df: pd.DataFrame, seg: dict, train_weeks: int, start_week: int = 1, recent_window: int = 12, scale_to_base: bool | None = None, enforce_sku_lot_rules: bool = False) -> pd.DataFrame:
    feat_df = seg["sku_features_df"]
    scale_factors = seg.get("cluster_scale_factors", {})
    has_nonunit_scale = any(abs(float(v) - 1.0) > 1e-6 for v in scale_factors.values())
    is_scaled = has_nonunit_scale if scale_to_base is None else (bool(scale_to_base) and has_nonunit_scale)
    order_mode_label = "Scaled Demo" if is_scaled else "Production PO"
    min_w = int(history_df["week"].min())
    tr_end = min_w + int(train_weeks)
    tr_df = history_df[(history_df["week"] >= min_w) & (history_df["week"] < tr_end)]
    has_unit_cost, has_sku_moq, has_sku_pack = "unit_cost" in tr_df.columns, "moq" in tr_df.columns, "pack_size" in tr_df.columns
    med_cols = ["unit_price"] + [c for c, ok in (("unit_cost", has_unit_cost), ("moq", has_sku_moq), ("pack_size", has_sku_pack)) if ok]
    sku_med_df = tr_df.groupby("sku_id")[med_cols].median()
    sku_med_prices = sku_med_df["unit_price"].dropna().to_dict()
    sku_med_costs = sku_med_df["unit_cost"].dropna().to_dict() if has_unit_cost else {}
    sku_med_moqs = sku_med_df["moq"].dropna().to_dict() if has_sku_moq else {}
    sku_med_packs = sku_med_df["pack_size"].dropna().to_dict() if has_sku_pack else {}
    rec_start = max(min_w, tr_end - min(int(recent_window), int(train_weeks)))
    rec_df = history_df[(history_df["week"] >= rec_start) & (history_df["week"] < tr_end)]
    rec_means = rec_df.groupby("sku_id")["demand"].mean().to_dict()
    cluster_weights: dict[str, list[tuple[str, str, float, float, float | None, float | None, int | None]]] = {}
    cluster_weighted_price: dict[str, float] = {}
    for c_id in [s["id"] for s in data["skus"]]:
        sub = feat_df[feat_df["cluster_sku"] == c_id]
        if sub.empty:
            cluster_weights[c_id] = []
            cluster_weighted_price[c_id] = 0.0
            continue
        raw_w = [max(0.0, float(rec_means.get(r["sku_id"], r["mean_demand"]))) for _, r in sub.iterrows()]
        if sum(raw_w) <= 1e-9:
            raw_w = [max(0.0, float(r["mean_demand"])) for _, r in sub.iterrows()]
        tot_w = sum(raw_w)
        n_sub = len(sub)
        weights = [w / tot_w if tot_w > 1e-9 else 1.0 / n_sub for w in raw_w]
        cluster_weights[c_id] = [
            (
                str(r["sku_id"]),
                str(r["category"]),
                w,
                float(sku_med_prices.get(r["sku_id"], r["unit_price"])),
                float(sku_med_costs[r["sku_id"]]) if has_unit_cost and r["sku_id"] in sku_med_costs else None,
                float(sku_med_moqs[r["sku_id"]]) if has_sku_moq and r["sku_id"] in sku_med_moqs else None,
                int(round(float(sku_med_packs[r["sku_id"]]))) if has_sku_pack and r["sku_id"] in sku_med_packs and float(sku_med_packs[r["sku_id"]]) > 0 else None,
            )
            for (_, r), w in zip(sub.iterrows(), weights)
        ]
        cluster_weighted_price[c_id] = sum(w * sp for (_, _, w, sp, _, _, _) in cluster_weights[c_id])
    rows = []
    q_arr = np.asarray(q, dtype=float)
    horizon = int(data["horizon"])
    for t in range(horizon):
        for s_idx, sup in enumerate(data["suppliers"]):
            lead = int(sup["lead_time"])
            moq_mult = float(sup["moq_multiplier"])
            for i, sku in enumerate(data["skus"]):
                qty = float(q_arr[s_idx, i, t])
                if qty <= 1e-6:
                    continue
                target_int = int(round(qty))
                if target_int <= 0:
                    continue
                c_id = sku["id"]
                cluster_moq = float(sku["base_moq"]) * moq_mult
                ps_raw = sku.get("pack_size")
                ps_int = int(round(float(ps_raw))) if ps_raw not in (None, 0, 0.0) else 0
                items = cluster_weights.get(c_id, [])
                if not items:
                    continue
                exact = [target_int * w for _, _, w, _, _, _, _ in items]
                allocs = [int(np.floor(x)) for x in exact]
                rem = target_int - sum(allocs)
                if rem > 0:
                    order_idx = sorted(range(len(items)), key=lambda idx: (-(exact[idx] - allocs[idx]), -items[idx][2], items[idx][0]))
                    for idx in order_idx[:rem]:
                        allocs[idx] += 1
                eff_moqs = [float(item[5]) if item[5] is not None else cluster_moq for item in items]
                eff_packs = [int(item[6]) if item[6] is not None else ps_int for item in items]
                if enforce_sku_lot_rules:
                    allocs = _consolidate_sku_allocs(allocs, [item[2] for item in items], eff_moqs, eff_packs, target_int)
                for (kid, cat, w, sku_price, sku_cost, _, _), aq, eff_moq, eff_pack in zip(items, allocs, eff_moqs, eff_packs):
                    if aq > 0:
                        sf = float(scale_factors.get(c_id, 1.0))
                        unscaled_est_qty = int(round(aq / sf)) if sf > 1e-9 else int(aq)
                        sku_price_r = round(sku_price, 2)
                        if sku_cost is not None:
                            uc = round(sku_cost * float(sup["price_multiplier"]), 2)
                            cost_basis = "CSV unit_cost"
                            margin_warn = "Negative Margin (Cost > Price)" if uc > sku_price_r + 1e-9 else "OK"
                        elif is_scaled:
                            uc = round(float(sku["base_unit_cost"]) * float(sup["price_multiplier"]), 2)
                            cost_basis = "Scaled Demo Benchmark (Non-Comparable)"
                            margin_warn = "N/A (Scaled Demo Mode)"
                        else:
                            c_price = cluster_weighted_price.get(c_id, 0.0)
                            if c_price > 1e-9 and sku_price > 1e-9:
                                cost_ratio_c = float(sku["base_unit_cost"]) / c_price
                                uc = round(sku_price * cost_ratio_c * float(sup["price_multiplier"]), 2)
                                cost_basis = "Estimated (Cluster Cost-to-Price Ratio)"
                                margin_warn = "Negative Margin (Estimated Cost > Price)" if uc > sku_price_r + 1e-9 else "Estimated (No CSV unit_cost)"
                            else:
                                uc = round(float(sku["base_unit_cost"]) * float(sup["price_multiplier"]), 2)
                                cost_basis = "Cluster Standard Cost"
                                margin_warn = "N/A (No CSV unit_cost)"
                        advisories = []
                        if aq < eff_moq - 1e-6:
                            advisories.append(f"SKU qty < Cluster MOQ ({eff_moq:.0f})")
                        if eff_pack > 0 and (aq % eff_pack != 0):
                            advisories.append(f"Not multiple of Pack ({eff_pack})")
                        if advisories:
                            advisory_str = ("Scaled Demo: " if is_scaled else "") + "; ".join(advisories)
                        else:
                            advisory_str = "OK"
                        rows.append({
                            "Order Week": f"Wk {start_week + t}",
                            "Arrival Week": f"Wk {start_week + t + lead}",
                            "Supplier": f"{sup['id']} ({sup['name']})",
                            "Cluster Group": c_id,
                            "SKU ID": kid,
                            "Category": cat,
                            "Order Mode": order_mode_label,
                            "Scale Factor": round(sf, 6),
                            "Cluster Qty": target_int,
                            "Weight (%)": round(w * 100.0, 2),
                            "Allocated Qty": int(aq),
                            "Unscaled Est Qty": unscaled_est_qty,
                            "Median Retail Price": sku_price_r,
                            "Est Unit Cost": uc,
                            "Cost Basis": cost_basis,
                            "Est Purchase Spend": round(aq * uc, 2),
                            "MOQ / Pack Advisory": advisory_str,
                            "Margin Warning": margin_warn,
                        })
    cols = ["Order Week", "Arrival Week", "Supplier", "Cluster Group", "SKU ID", "Category", "Order Mode", "Scale Factor", "Cluster Qty", "Weight (%)", "Allocated Qty", "Unscaled Est Qty", "Median Retail Price", "Est Unit Cost", "Cost Basis", "Est Purchase Spend", "MOQ / Pack Advisory", "Margin Warning"]
    return pd.DataFrame(rows, columns=cols)


def _prepare_pto_inputs(history_df: pd.DataFrame | None, base_data: dict | None) -> tuple[pd.DataFrame, dict, int, int, float, dict[str, float]]:
    df = normalize_retail_history_df(load_retail_history() if history_df is None else history_df)
    data = load_sc_data() if base_data is None else base_data
    horizon, total_weeks = int(data["horizon"]), int(df["week"].max() - df["week"].min() + 1)
    p_lead = max(1.0, float(min(data["suppliers"], key=lambda s: float(s["price_multiplier"]))["lead_time"]))
    cost_ratios = {s["id"]: float(s["backorder_penalty"]) / max(float(s["backorder_penalty"]) + float(s["holding_cost"]), 1e-6) for s in data["skus"]}
    return df, data, horizon, total_weeks, p_lead, cost_ratios


def _check_scale_block(cluster_series: dict, base_data: dict, train_weeks: int, scale_to_base: bool, block_on_scale_mismatch: bool, label: str) -> tuple[list[str], dict | None]:
    scale_warnings = detect_scale_mismatch(cluster_series, base_data, train_weeks=train_weeks, scale_to_base=scale_to_base)
    if not scale_to_base and block_on_scale_mismatch and scale_warnings:
        return scale_warnings, {"success": False, "blocked_reason": "scale_mismatch", "message": f"{label} blocked due to scale mismatch: " + " | ".join(scale_warnings), "scale_warnings": scale_warnings}
    return scale_warnings, None


def _worker_pto_branch(args: tuple) -> tuple[str, dict]:
    kind = args[0]
    if kind == "milp":
        _, name, data, gap, tl, pack_mode = args
        return name, solve_milp(data, gap, tl, pack_mode=pack_mode)
    _, name, act_data, cluster_series, cluster_exog, fc, train_weeks, rh_gap, eff_rh_tl, strict_future_exog, price_col_idx, exog_mask_col_idx, warehouse_buffer_pct, add_cost_aware_shift, pack_mode = args
    return name, solve_rolling_horizon_pto(act_data, cluster_series, cluster_exog, fc, train_weeks=train_weeks, mip_rel_gap=rh_gap, time_limit=eff_rh_tl, strict_future_exog=strict_future_exog, price_col_idx=price_col_idx, warehouse_buffer_pct=warehouse_buffer_pct, exog_mask_col_idx=exog_mask_col_idx, add_cost_aware_shift=add_cost_aware_shift, pack_mode=pack_mode)


def run_predict_then_optimize(service_level: float = 0.95, mip_rel_gap: float = 5e-3, time_limit: float = 60.0, history_df: pd.DataFrame | None = None, base_data: dict | None = None, scale_to_base: bool = True, strict_future_exog: bool = True, block_on_scale_mismatch: bool = True, enforce_sku_lot_rules: bool = False, rh_time_limit: float | None = None, warehouse_buffer_pct: float = 0.15, add_cost_aware_shift: bool = True, pack_mode: str = "auto") -> dict:
    history_df, base_data, horizon, total_weeks, p_lead, cost_ratios = _prepare_pto_inputs(history_df, base_data)
    train_weeks = total_weeks - horizon
    if train_weeks < 24:
        return {"success": False, "message": f"History needs at least {horizon + 24} weeks (got {total_weeks})."}
    seg = segment_skus(history_df, train_weeks=train_weeks, base_data=base_data, scale_to_base=scale_to_base, strict_future_exog=strict_future_exog)
    scale_warnings, blocked = _check_scale_block(seg["cluster_series"], base_data, train_weeks, scale_to_base, block_on_scale_mismatch, "Production PO")
    if blocked is not None:
        return blocked
    fc = forecast_cluster_demands(seg["cluster_series"], train_weeks=train_weeks, horizon=horizon, service_level=service_level, lead_times={s["id"]: p_lead for s in base_data["skus"]}, cluster_exog=seg.get("cluster_exog"), cost_ratios=cost_ratios, strict_future_exog=strict_future_exog, price_col_idx=seg.get("exog_price_col_idx"), exog_mask_col_idx=seg.get("exog_mask_col_idx"))
    fc_data, act_data = copy.deepcopy(base_data), copy.deepcopy(base_data)
    for sf, sa in zip(fc_data["skus"], act_data["skus"]):
        cid = sf["id"]
        sf["demand"], sa["demand"], sf["safety_stock"] = fc["forecasts"][cid].tolist(), fc["actuals"][cid].tolist(), float(fc["safety_stocks"][cid])
        sa["safety_stock"] = sf["safety_stock"]
    base_act = evaluate_plan(act_data, solve_heuristic_baseline(fc_data)["q"])
    eff_rh_tl = float(rh_time_limit) if rh_time_limit is not None else min(float(time_limit), 4.0)
    jobs = [
        ("milp", "pto", fc_data, mip_rel_gap, time_limit, pack_mode),
        ("milp", "oracle", act_data, mip_rel_gap, time_limit, pack_mode),
        ("rh", "rh", act_data, seg["cluster_series"], seg.get("cluster_exog", {}), fc, train_weeks, max(mip_rel_gap, 0.015), eff_rh_tl, strict_future_exog, seg.get("exog_price_col_idx"), seg.get("exog_mask_col_idx"), warehouse_buffer_pct, add_cost_aware_shift, pack_mode),
    ]
    try:
        with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 2)) as ex:
            branch_res = dict(ex.map(_worker_pto_branch, jobs))
    except (OSError, PermissionError, RuntimeError):
        branch_res = dict(_worker_pto_branch(j) for j in jobs)
    pto_plan, oracle_act, rh_act = branch_res["pto"], branch_res["oracle"], branch_res["rh"]
    if not pto_plan.get("success") or not oracle_act.get("success"):
        failed_data = fc_data if not pto_plan.get("success") else act_data
        return {"success": False, "message": pto_plan.get("message") or oracle_act.get("message") or "MILP solve failed", "failed_data": failed_data}
    pto_act = evaluate_plan(act_data, pto_plan["q"])
    rh_base_act = solve_rolling_horizon_baseline(act_data, seg["cluster_series"], seg.get("cluster_exog", {}), fc, train_weeks=train_weeks, use_silver_meal=False, strict_future_exog=strict_future_exog, price_col_idx=seg.get("exog_price_col_idx"), exog_mask_col_idx=seg.get("exog_mask_col_idx"))
    rh_sm_act = solve_rolling_horizon_baseline(act_data, seg["cluster_series"], seg.get("cluster_exog", {}), fc, train_weeks=train_weeks, use_silver_meal=True, strict_future_exog=strict_future_exog, price_col_idx=seg.get("exog_price_col_idx"), exog_mask_col_idx=seg.get("exog_mask_col_idx"))
    sku_breakdown_df = _build_sku_breakdown(act_data, fc, pto_act, rh_act)
    disaggregated_orders_df = disaggregate_cluster_orders(rh_act["q"], act_data, history_df, seg, train_weeks=train_weeks, start_week=train_weeks + 1, scale_to_base=scale_to_base, enforce_sku_lot_rules=enforce_sku_lot_rules)
    order_mode = "scaled_demo" if (scale_to_base and any(abs(float(v) - 1.0) > 1e-6 for v in seg["cluster_scale_factors"].values())) else "production_po"
    sav, vpi = base_act["total_cost"] - pto_act["total_cost"], pto_act["total_cost"] - oracle_act["total_cost"]
    rh_sav, rh_vpi = base_act["total_cost"] - rh_act["total_cost"], rh_act["total_cost"] - oracle_act["total_cost"]
    rh_sav_base = rh_base_act["total_cost"] - rh_act["total_cost"]
    rh_sav_sm = rh_sm_act["total_cost"] - rh_act["total_cost"]
    return {
        "success": True, "train_weeks": train_weeks, "horizon": horizon, "order_mode": order_mode, "segmentation": seg, "forecasting": fc,
        "baseline_on_actual": base_act, "pto_on_actual": pto_act, "rolling_pto_on_actual": rh_act,
        "rolling_baseline_on_actual": rh_base_act, "rolling_silver_meal_on_actual": rh_sm_act,
        "oracle_on_actual": oracle_act,
        "pto_feasible": is_plan_feasible(pto_act),
        "rolling_pto_feasible": is_plan_feasible(rh_act),
        "rolling_pto_operational_feasible": is_operational_feasible(rh_act),
        "rolling_pto_end_inv_ok": bool(rh_act.get("end_inv_ok", True)),
        "rolling_pto_warehouse_ok": bool(rh_act.get("warehouse_ok", True)),
        "baseline_feasible": is_plan_feasible(base_act),
        "rolling_baseline_feasible": is_plan_feasible(rh_base_act),
        "rolling_silver_meal_feasible": is_plan_feasible(rh_sm_act),
        "rh_failed_weeks": list(rh_act.get("failed_weeks", [])),
        "rh_fallback_weeks": list(rh_act.get("fallback_weeks", [])),
        "rh_soft_slack_weeks": list(rh_act.get("soft_slack_weeks", [])),
        "rh_weekly_solve_times": list(rh_act.get("weekly_solve_times", [])),
        "rh_weekly_achieved_gaps": list(rh_act.get("weekly_achieved_gaps", [])),
        "rh_max_weekly_solve_time_sec": rh_act.get("max_weekly_solve_time_sec", 0.0),
        "rh_max_weekly_achieved_gap": rh_act.get("max_weekly_achieved_gap"),
        "savings_vs_baseline": float(sav), "savings_vs_baseline_pct": float(sav / base_act["total_cost"] * 100.0) if base_act["total_cost"] > 0 else 0.0,
        "vpi_regret": float(vpi), "vpi_regret_pct": float(vpi / oracle_act["total_cost"] * 100.0) if oracle_act["total_cost"] > 0 else 0.0,
        "rolling_savings_vs_baseline": float(rh_sav), "rolling_savings_vs_baseline_pct": float(rh_sav / base_act["total_cost"] * 100.0) if base_act["total_cost"] > 0 else 0.0,
        "rolling_savings_vs_rh_baseline": float(rh_sav_base), "rolling_savings_vs_rh_baseline_pct": float(rh_sav_base / rh_base_act["total_cost"] * 100.0) if rh_base_act["total_cost"] > 0 else 0.0,
        "rolling_savings_vs_rh_silver_meal": float(rh_sav_sm), "rolling_savings_vs_rh_silver_meal_pct": float(rh_sav_sm / rh_sm_act["total_cost"] * 100.0) if rh_sm_act["total_cost"] > 0 else 0.0,
        "rolling_vpi_regret": float(rh_vpi), "rolling_vpi_regret_pct": float(rh_vpi / oracle_act["total_cost"] * 100.0) if oracle_act["total_cost"] > 0 else 0.0,
        "sku_breakdown_df": sku_breakdown_df,
        "disaggregated_orders_df": disaggregated_orders_df,
        "data_warnings": audit_retail_history(history_df, train_weeks=train_weeks),
        "scale_warnings": scale_warnings,
    }


def run_live_plan(service_level: float = 0.95, mip_rel_gap: float = 5e-3, time_limit: float = 60.0, history_df: pd.DataFrame | None = None, base_data: dict | None = None, scale_to_base: bool = True, strict_future_exog: bool = True, warehouse_buffer_pct: float = 0.0, block_on_scale_mismatch: bool = True, enforce_sku_lot_rules: bool = False, pack_mode: str = "strict_milp") -> dict:
    history_df, base_data, horizon, total_weeks, p_lead, cost_ratios = _prepare_pto_inputs(history_df, base_data)
    if total_weeks < 24:
        return {"success": False, "message": f"History needs at least 24 weeks for live planning (got {total_weeks})."}
    buf = min(max(float(warehouse_buffer_pct), 0.0), 0.50)
    seg = segment_skus(history_df, train_weeks=total_weeks, base_data=base_data, scale_to_base=scale_to_base, strict_future_exog=strict_future_exog)
    scale_warnings, blocked = _check_scale_block(seg["cluster_series"], base_data, total_weeks, scale_to_base, block_on_scale_mismatch, "Live Production PO")
    if blocked is not None:
        return blocked
    exog_cols = [c for c in EXOG_COLS if c in history_df.columns]
    hol_idx = exog_cols.index("is_holiday") if "is_holiday" in exog_cols else -1
    ext_series, ext_exog = {}, {}
    warnings: list[str] = []
    if hol_idx >= 0 and total_weeks < 52:
        warnings.append(f"History has {total_weeks} weeks (< 52); future is_holiday flags default to 0 because a full prior-year cycle is unavailable.")
    for c_id, s_arr in seg["cluster_series"].items():
        ext_series[c_id] = np.concatenate([s_arr, np.zeros(horizon, dtype=float)])
        ex = seg["cluster_exog"][c_id]
        fut_ex = np.zeros((horizon, ex.shape[1]), dtype=float)
        if hol_idx >= 0 and len(ex) >= 52:
            for k in range(horizon):
                src = len(ex) - 52 + (k % 52)
                if 0 <= src < len(ex):
                    fut_ex[k, hol_idx] = ex[src, hol_idx]
        ext_exog[c_id] = np.vstack([ex, fut_ex]) if ex.shape[1] > 0 else np.zeros((total_weeks + horizon, 0), dtype=float)
    fc = forecast_cluster_demands(ext_series, train_weeks=total_weeks, horizon=horizon, service_level=service_level, lead_times={s["id"]: p_lead for s in base_data["skus"]}, cluster_exog=ext_exog, cost_ratios=cost_ratios, live_mode=True, strict_future_exog=strict_future_exog, price_col_idx=seg.get("exog_price_col_idx"), exog_mask_col_idx=seg.get("exog_mask_col_idx"))
    live_data = copy.deepcopy(base_data)
    if buf > 0.0:
        nominal_w_max = float(live_data["warehouse_capacity"])
        live_data["warehouse_capacity"] = round(nominal_w_max * (1.0 - buf), 2)
        warnings.append(
            f"Live warehouse buffer ({buf * 100:.0f}%) active: planning cap reduced from {nominal_w_max:,.1f} to {live_data['warehouse_capacity']:,.1f} {live_data.get('volume_unit', 'm3')} to absorb forecast error."
        )
    for sku in live_data["skus"]:
        cid = sku["id"]
        sku["demand"] = fc["cost_aware_forecasts"][cid].tolist()
        sku["safety_stock"] = float(fc["safety_stocks"][cid])
    live_plan = solve_milp(live_data, mip_rel_gap=mip_rel_gap, time_limit=time_limit, pack_mode=pack_mode)
    if not live_plan.get("success"):
        return {"success": False, "message": live_plan.get("message") or "Live MILP solve failed", "failed_data": live_data}
    disaggregated_orders_df = disaggregate_cluster_orders(live_plan["q"], live_data, history_df, seg, train_weeks=total_weeks, start_week=total_weeks + 1, scale_to_base=scale_to_base, enforce_sku_lot_rules=enforce_sku_lot_rules)
    order_mode = "scaled_demo" if (scale_to_base and any(abs(float(v) - 1.0) > 1e-6 for v in seg["cluster_scale_factors"].values())) else "production_po"
    wk1_label = f"Wk {total_weeks + 1}"
    wk1_action_df = disaggregated_orders_df[disaggregated_orders_df["Order Week"] == wk1_label].reset_index(drop=True)
    return {
        "success": True, "train_weeks": total_weeks, "horizon": horizon, "forecast_start_week": total_weeks + 1, "order_mode": order_mode,
        "warehouse_buffer_pct": buf, "effective_warehouse_capacity": float(live_data["warehouse_capacity"]),
        "segmentation": seg, "forecasting": fc, "live_data": live_data, "live_plan": live_plan,
        "disaggregated_orders_df": disaggregated_orders_df, "wk1_action_df": wk1_action_df,
        "data_warnings": audit_retail_history(history_df), "warnings": warnings + scale_warnings, "scale_warnings": scale_warnings,
    }


def main() -> None:
    res = run_predict_then_optimize(service_level=0.95, mip_rel_gap=5e-3)
    print(f"PCA 2D Var: {res['segmentation']['pca_explained_variance']*100:.2f}%\n{res['segmentation']['cluster_summary_df'].to_string(index=False)}\n{res['forecasting']['metrics_df'].to_string(index=False)}")
    print(f"Baseline: ${res['baseline_on_actual']['total_cost']:,.2f} | Open-Loop PTO: ${res['pto_on_actual']['total_cost']:,.2f} | RH-PTO: ${res['rolling_pto_on_actual']['total_cost']:,.2f} | Oracle: ${res['oracle_on_actual']['total_cost']:,.2f} | RH Savings: {res['rolling_savings_vs_baseline_pct']:.2f}%")


if __name__ == "__main__":
    main()
