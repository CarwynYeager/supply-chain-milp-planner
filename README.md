# Multi-Period Supply Chain MILP Planner

> **Live Demo:** [Launch Interactive Dashboard on Streamlit Cloud](https://supply-chain-milp-planner-hz9vmj4n3iggop6pm7sdsy.streamlit.app/) · **Positioning:** Tactical Planning & What-If Optimization Tool (MILP + Supply Chain KPIs + Excel `.xlsx` Export)

An end-to-end **Mixed-Integer Linear Programming (MILP)** procurement, inventory, and multi-supplier allocation engine built with Python and the **HiGHS** solver (`scipy.optimize.milp`), benchmarked against an **Order-up-to Safety Stock Heuristic Baseline** and backed by automated stress-testing and an interactive **Streamlit + Plotly** decision dashboard.

---

## Dashboard Preview

| 1. Executive KPIs & Cost Breakdown (Tab 1) | 2. Warehouse Capacity, PO Schedule & Excel Export (Tab 2) | 3. Rolling-Horizon & SKU-Level PO Plan (Tab 4) |
| :---: | :---: | :---: |
| ![Tab 1 KPI Overview](docs/images/tab1_kpi_overview.png) | ![Tab 2 Warehouse & Excel Export](docs/images/tab2_warehouse_po_excel.png) | ![Tab 4 Rolling-Horizon & SKU PO](docs/images/tab4_rolling_horizon_sku_po.png) |

---

## Executive Summary & Business Impact

Manual spreadsheet planning typically relies on greedy *Order-up-to Safety Stock* replenishment rules: whenever projected inventory dips below safety stock, planners trigger an immediate order from the cheapest available supplier. While intuitive, this myopic rule ignores fixed ordering costs and fails to consolidate replenishment batches across time.

On a 12-week, 6-SKU, 3-supplier supply chain network (`W_max = 1,800 m³` warehouse capacity), replacing the heuristic rule with a global MILP formulation delivers:

- **23.44% Total Cost Reduction (`$29,528.89` saved):** Total 12-week operating cost drops from **`$125,951.08`** (Baseline) to **`$96,422.19`** (Optimal MILP).
- **79.0% Order Consolidation (`62 -> 13` orders):** Fixed ordering costs fall by **`$29,120.00`** (`$36,360.00 -> $7,240.00`), trading a controlled increase in cycle-stock working capital (`1.76 wks` WOS / `29.49x` annualized turnover, still within `78.8%` peak warehouse utilization) for massive setup-cost savings and **`$4,149.44`** lower purchase spend.
- **Planner-Ready Outputs & Operational KPIs:** Tracks **Average Working Capital Tied Up**, **Average Weeks of Supply (WOS)**, and **Annualized Inventory Turnover** alongside one-click **Export Procurement Plan (`.xlsx`)** (3 formatted sheets: *Executive KPIs*, *PO Schedule*, *Weekly Inventory & Capacity*).
- **Resilience Under Shock & Rolling-Horizon Demand Uncertainty:** Saves **`21.78%`** under a `-50%` primary supplier capacity disruption and **`22.31%`** under a `+25%` peak demand surge; in 12-week out-of-sample retail rolling-horizon planning, weekly re-optimization cuts realized cost by **`18.17%`** (`$25,076.36` vs. Open-Loop Baseline, and **`20.68%`** / **`20.64%`** vs. Rolling-Horizon Order-up-to / Silver-Meal) while keeping peak warehouse usage feasible (`1,716.2 / 1,800 m³`).

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Static Network Data<br/>(12 Weeks, 6 SKUs, 3 Suppliers)"] --> B["Order-up-to Safety Stock<br/>Heuristic Baseline"]
    A --> C["MILP Formulation<br/>(scipy.optimize.milp / HiGHS)"]
    C --> D["Global Optimal Plan<br/>(Orders, Inventory, Backorders)"]
    B --> E["Quantitative Benchmark<br/>(% Cost Reduction & Order Count)"]
    D --> E
    D --> F["Stress-Test Suite<br/>(Disruption, Surge, Trade-Off)"]
    E --> G["Streamlit + Plotly<br/>Interactive Dashboard"]
    F --> G
```

---

## Business Problem & Dataset Structure

### Target Enterprise Profile & Operating Envelope
- **Target Profile:** Mid-sized omnichannel distributor / wholesaler aggregating **50–500 granular SKUs** into **6–15 strategic SKU clusters** on a weekly **12-week S&OP** replenishment cadence.
- **Operating Modes (`Scaled Demo` vs. `Production PO`):** `Scaled Demo` (`scale_to_base=True`, default for retail CSV benchmarks) aligns cluster demand to the `1,800 m³` reference warehouse; `Production PO` (`scale_to_base=False`) preserves raw SKU demand against a scale-matched enterprise network JSON.
- **Scale Alignment:** When `scale_to_base=False` is used on unscaled retail CSVs without a matching enterprise network JSON, the pipeline emits an automatic `scale_warnings` alert comparing unscaled weekly demand against supplier and warehouse capacities. Conversely, when `scale_to_base=True` is active on a custom CSV without a matching `Supply Chain JSON`, the dashboard raises a dedicated `get_custom_csv_scale_warning` advisory recommending either uploading a scale-matched JSON (and disabling scaling) or enabling a `10%` `Live Warehouse Capacity Buffer` (plus actionable recovery guidance if `rh_failed_weeks` or `rh_fallback_weeks` occur).

#### Solver Scalability Benchmark (`1x / 10x / 100x`)
Measured directly via `solve_milp(..., mip_rel_gap=1e-3, time_limit=30.0, use_cache=False)` by replicating the 6-SKU base network (`T = 12`, `S = 3`) and scaling supplier/warehouse capacities proportionally:

| Scale | SKUs ($N$) | Binary Vars ($S \cdot N \cdot T$) | Solver Status | Wall Time | `achieved_gap` | Total Cost | Orders |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`1x`** | `6` | `216` | `Optimal` (HiGHS Status 7) | `8.74s` | `0.10%` | `$96,481.71` | `13` |
| **`10x`** | `60` | `2,160` | `Feasible` (30s Time Limit) | `30.23s` | `0.97%` | `$968,570.63` | `141` |
| **`100x`** | `600` | `21,600` | `Feasible` (30s Time Limit) | `33.61s` | `32.31%` | `$13,137,555.32` | `4,092` |

*Scaling Break-Point:* Direct monolithic MILP reaches `0.10%` optimality at `1x` (`6` SKUs), hits the `30s` time limit by `10x` (`60` SKUs, `0.97%` gap), and degrades to a `32.31%` optimality gap at `100x` (`600` SKUs)—motivating Tab 4's PCA/K-Means aggregation of large catalogs into 6–15 strategic clusters.

The planner coordinates replenishment over a **$T = 12$-week** horizon for **$N = 6$ SKUs** sourced from **$S = 3$ suppliers** with distinct cost, lead-time, and MOQ profiles, subject to a shared warehouse volume limit **$W_{\max} = 1,800\text{ m}^3$**.

### Supplier Profiles (`data/supply_chain_dataset.json`)

| Supplier ID | Tier | Lead Time (Weeks) | Price Multiplier | Fixed Order Cost | MOQ Multiplier | Weekly Capacity (Units) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `SUP-1` | Offshore Value | 2 | `1.00x` | `$600.00` | `1.5x` | `420` |
| `SUP-2` | Regional Balanced | 1 | `1.12x` | `$320.00` | `1.0x` | `300` |
| `SUP-3` | Express Local | 0 | `1.28x` | `$150.00` | `0.5x` | `200` |

### SKU Portfolio (`N = 6`)

| SKU ID | Description | Base Unit Cost | Holding Cost (`/wk`) | Backorder Penalty | Volume (`m³/unit`) | Safety Stock | Base MOQ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SKU-01` | Consumer Electronics Pack | `$48.00` | `$1.10` | `$55.00` | `1.8` | `20` | `24` |
| `SKU-02` | Home Kitchen Appliance | `$36.00` | `$0.85` | `$42.00` | `2.4` | `18` | `20` |
| `SKU-03` | Industrial Fastener Kit | `$14.00` | `$0.35` | `$18.00` | `0.8` | `35` | `40` |
| `SKU-04` | Modular Packaging Unit | `$12.00` | `$0.40` | `$15.00` | `1.2` | `30` | `36` |
| `SKU-05` | Precision Sensor Module | `$42.00` | `$0.95` | `$48.00` | `1.0` | `15` | `20` |
| `SKU-06` | Power Adapter Assembly | `$22.00` | `$0.55` | `$26.00` | `1.5` | `25` | `30` |

---

## Mathematical Formulation

### Sets & Decision Variables
- Suppliers $s \in \{1,\dots,S\}$, SKUs $i \in \{1,\dots,N\}$, weeks $t \in \{1,\dots,T\}$.
- $q_{s,i,t} \ge 0$: order quantity placed with supplier $s$ for SKU $i$ in week $t$ (arrives in week $t + \ell_s$).
- $\delta_{s,i,t} \in \{0,1\}$: binary setup variable equal to $1$ if an order is placed ($q_{s,i,t} > 0$).
- $I_{i,t} \ge 0$, $B_{i,t} \ge 0$: ending on-hand inventory and backorder level of SKU $i$ in week $t$.
- $U_{i,t} \ge 0$: soft safety-stock shortfall below $S_i$ (penalized at $3 h_i$ per unit-week).

### Objective Function
$$\min \sum_{s,i,t} \left( c_{s,i} q_{s,i,t} + K_s \delta_{s,i,t} \right) + \sum_{i,t} \left( h_i I_{i,t} + p_i^{\text{bo}} B_{i,t} + 3 h_i U_{i,t} \right)$$

### Core Operational Constraints
1. **Inventory & Backorder Balance (with Lead Times $\ell_s$ and In-Transit Receipts $R_{i,t}$):**
   $$I_{i,t} - B_{i,t} = I_{i,t-1} - B_{i,t-1} + R_{i,t} + \sum_{s: t - \ell_s \ge 1} q_{s,i,t-\ell_s} - D_{i,t}, \quad \forall i, t$$
2. **Minimum Order Quantity (MOQ) & Big-$M$ Linking:**
   $$\text{MOQ}_{s,i}\, \delta_{s,i,t} \le q_{s,i,t} \le C_{s,t}\, \delta_{s,i,t}, \quad \forall s, i, t$$
   *(Orders with $t + \ell_s > T$ are fixed to $0$ so only deliveries arriving within the planning horizon are paid for.)*
3. **Weekly Supplier Capacity:** $\sum_{i=1}^{N} q_{s,i,t} \le C_{s,t}, \quad \forall s, t$.
4. **Shared Warehouse Volume Capacity:** $\sum_{i=1}^{N} v_i I_{i,t} \le W_{\max}, \quad \forall t$.
5. **Soft Safety Stock Buffer:** $I_{i,t} + U_{i,t} \ge S_i, \quad \forall i, t$.

### Model Assumptions
- **Per-line Fixed Cost (Default):** Setup cost $K_s$ is incurred per `(supplier, SKU, week)` order line by default; enabling **Joint Replenishment** consolidates shared fixed costs across SKUs ordered from the same supplier in the same week.
- **Horizon Boundary & End-of-Horizon Inventory (Default):** Orders with $t + \ell_s > T$ are excluded and terminal salvage value is zero by default; enabling **Enforce Ending Inventory >= Safety Stock** preserves end-of-horizon buffer stock and disallows terminal backorders.
- **Optional Operational Policies & Dynamic Units:** Case-pack lot multiples (`pack_size`), weekly/total spend budget caps, **Weekly Cash Outflow Cap** (lagged by supplier `payment_terms_days`), **Dual-Sourcing Cap** (`max_supplier_share`), **Human-in-the-Loop PO Overrides** (`exact`/`min`/`max`), **Mid-Week Receipt Cap** ($I_{t-1} + \text{arrivals} \le W_{\max}$), and custom `currency_unit` / `volume_unit` metadata in uploaded JSON datasets are supported (all optional policy constraints default to OFF to preserve baseline benchmark comparability).
- **Warehouse Cap & Receiving Peak:** $W_{\max}$ constrains ending on-hand inventory volume $\sum_i v_i I_{i,t}$ by default, while `Peak Mid-Week Receipt Volume` is tracked and can be constrained via `enforce_peak_receipt_cap`; an optional `allow_warehouse_slack` soft-cap fallback keeps rolling-horizon re-optimization feasible when warehouse capacity is tight.
- **KPI Valuation, SKU Disaggregation & Star Schema Safety:** WOS and Inventory Turnover use **Fulfilled COGS** (`base_unit_cost` on fulfilled demand); Tab 4 SKU disaggregation separates `Median Retail Price` from `Est Unit Cost` (using CSV `unit_cost` when provided, falling back to `Estimated (Cluster Cost-to-Price Ratio)` when `unit_price > 0`, and otherwise `Cluster Standard Cost` consistent with the MILP), flags rows where `Est Unit Cost > Median Retail Price` with `"Negative Margin (Cost > Price)"` in the `"Margin Warning"` column, and ensures cold-start SKUs are registered in `dim_sku` to preserve Star Schema foreign-key integrity.
- **Economic Parameter Audit & Fill-Rate Floor:** `audit_economic_parameters` flags cases where `backorder_penalty` falls below landed procurement cost or ending inventory is unprotected; an optional `min_fill_rate` floor constraint prevents rational zero-replenishment solutions.
- **Tightened Big-$M$ & Scale-Aware Order Threshold:** MILP Big-$M$ upper bounds tighten to `w_max / volume` when `enforce_peak_receipt_cap=True`, fixing infeasible `big_m < moq` or `cap_t < moq` order lines to `0`, and active-order counting uses scale-aware `_order_eps` (`max(1e-6, 1e-9 * q_max)` capped at `0.1 * min_pos_moq`).
- **Benchmark Data:** Default `supply_chain_dataset.json` and `retail_sku_history.csv` are synthetic benchmarks, while `online_retail_II_sku_weekly_train92.csv` is a **semi-synthetic retail benchmark** built on the top-60 SKUs of UCI Online Retail II filtered on training weeks 1–92 across active transaction weeks (90 active weeks, excluding zero-transaction weeks 4 and 56, with order–cancellation pairing partitioned at the Week-92 train/test cutoff so holdout cancellations never leak into training weeks; engineered `category`, `is_promo`, and `is_holiday` flags and demand scaled to warehouse capacity).

---

## Benchmark Results: Optimal MILP vs. Heuristic Baseline

Executed via `python -m src.run_comparison` (`mip_rel_gap = 1e-4`):

| Metric | Order-up-to Baseline | Silver-Meal Baseline | Optimal MILP (HiGHS) | MILP vs. Order-up-to |
| :--- | :---: | :---: | :---: | :---: |
| **Total Operating Cost** | `$125,951.08` | `$111,112.02` | **`$96,422.19`** | **`-$29,528.89` (`-23.44%`)** |
| **Total Orders Placed** | `62` (`59` SUP-1, `3` SUP-2) | `20` | **`13`** (`11` SUP-1, `2` SUP-2) | **`-49` orders (`-79.0%`)** |
| **On-Time Fill Rate (FIFO)** | `100.00%` | `100.00%` | `99.80%` | `-0.20 pp` |
| **Peak Warehouse Usage** | `410.3 m³` (`22.8%` of cap) | `1,800.0 m³` (`100.0%` of cap) | `1,419.2 m³` (`78.8%` of cap) | Uses `1,008.9 m³` buffer for batching |
| **Avg. Working Capital Tied Up** | `$4,905.00` | `$21,329.97` | `$15,089.67` | `+$10,184.67` (cycle-stock batching) |
| **Avg. Weeks of Supply (WOS)** | `0.57 wks` | `2.49 wks` | `1.76 wks` | `+1.19 wks` |
| **Inventory Turnover (Annualized)** | `90.81x` | `20.88x` | `29.49x` | `-61.32x` |
| **Solve Time** | `0.016s` | `—` | `7.816s` | Exact global MILP within `0.01%` gap |

*Supply Chain Trade-off Note:* Higher Inventory Turnover (`90.81x`) in the Order-up-to heuristic baseline is an artifact of frequent small orders (`62` POs) that inflate fixed setup spend (`$36,360.00`). Even against the dynamic **Silver-Meal Baseline** (`$111,112.02`, `20` orders, `100.0%` peak warehouse), MILP saves **`$14,689.83` (`-13.22%`)** while keeping peak warehouse usage at `78.8%`.

### Cost Breakdown (USD)

| Cost Component | Order-up-to Baseline | Silver-Meal Baseline | Optimal MILP | Diff vs. Order-up-to |
| :--- | ---: | ---: | ---: | ---: |
| Purchase Cost | `$88,143.68` | `$95,032.58` | `$83,994.24` | `-$4,149.44` |
| Fixed Order Cost | `$36,360.00` | `$9,700.00` | `$7,240.00` | `-$29,120.00` |
| Holding Cost | `$1,447.40` | `$6,379.44` | `$4,433.30` | `+$2,985.90` |
| Backorder Penalty | `$0.00` | `$0.00` | `$120.00` | `+$120.00` |
| Safety Stock Penalty | `$0.00` | `$0.00` | `$634.65` | `+$634.65` |
| **Total Cost** | **`$125,951.08`** | **`$111,112.02`** | **`$96,422.19`** | **`-$29,528.89`** |

---

## Stress-Test & Sensitivity Insights

Executed via `python -m src.stress_test` (`mip_rel_gap = 1e-3`):

### 1. Disruption & Peak Demand Resilience

| Stress Scenario | Baseline Cost | MILP Cost | Savings (`$`) | Savings (`%`) | MILP Fill Rate | MILP Orders |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Supply Disruption** (`-50%` `SUP-1` capacity, Weeks 5–7) | `$124,242.57` | `$97,186.38` | `$27,056.19` | **`21.78%`** | `98.57%` | `15` |
| **Peak Demand Surge** (`+25%` demand, Weeks 9–12) | `$139,319.92` | `$108,238.25` | `$31,081.66` | **`22.31%`** | `98.42%` | `14` |

### 2. Safety Stock vs. Total Cost Trade-Off Curve

| Safety Stock Multiplier | Total Cost | Operating Cost (excl. SS Penalty) | Fill Rate | Peak Warehouse |
| :---: | :---: | :---: | :---: | :---: |
| `0.5x` | `$96,120.18` | `$95,768.35` | `98.39%` | `1,383.7 m³` |
| `1.0x` | `$96,481.71` | `$95,826.21` | `98.32%` | `1,373.5 m³` |
| `1.5x` | `$96,830.74` | `$95,907.34` | `99.80%` | `1,411.8 m³` |
| `2.0x` | `$97,247.30` | `$95,895.20` | `99.63%` | `1,429.6 m³` |

### 3. Fixed Ordering Cost Monotonicity

- **`0.5x` Fixed Order Cost:** `15` orders placed, Total Cost `$92,530.26`
- **`1.0x` Fixed Order Cost:** `13` orders placed, Total Cost `$96,481.71`
- **`2.0x` Fixed Order Cost:** `11` orders placed, Total Cost `$102,618.24`

*(Verified `monotone_ok=True`: higher setup costs drive non-increasing order counts and larger replenishment batches.)*

---

## Interactive Streamlit Dashboard (`app.py`)

The Streamlit + Plotly application provides interactive decision support across four tabs, backed by a sidebar with custom JSON upload (dynamic `currency_unit` / `volume_unit`), scenario presets/sliders, `MIP Relative Gap`, and **`Operational Policy Controls (Optional)`** (Joint Replenishment, End-of-Horizon Safety Stock, Mid-Week Receipt Cap, Enforce Integer Order Quantities, Case-Pack Lot Multiple, **`Case-Pack / Integer Solver Mode`** (`strict_milp` / `relaxed_round` / `auto`), Weekly & Total Spend Budget Caps, **Weekly Cash Outflow Cap (Payment-Terms Lagged)**, and **Dual-Sourcing Cap (Max Supplier Share)** — all optional policies OFF by default, propagated across Tabs 1–4):

1. **MILP vs. Baseline:** Main KPI card dynamically displays solver status (`Optimal MILP Total Cost` vs. `Feasible MILP Cost (Time Limit, gap X.XX%)` via `format_milp_cost_label`) and surfaces an automatic banner alert (`get_low_fill_rate_warning`) whenever `On-Time Fill Rate < 80%` (recommending `Enforce Ending Inventory >= Safety Stock` or higher `backorder_penalty`), alongside cost breakdown bar chart, supplier order allocation chart, side-by-side financial table comparing **Order-up-to Baseline**, **Silver-Meal Baseline**, and **Optimal MILP**, **Scenario Snapshot Comparison (A vs. B)** (`Pin Current Run as Snapshot A`), and Supply Chain & Cash Conversion KPIs (*Avg. Working Capital Tied Up*, *Avg. In-Transit Capital*, *Avg. WOS (Shipped COGS)*, *Annualized Inventory Turnover*, *Days Inventory Outstanding (DIO)*, *Days Payable Outstanding (DPO)*, *Cash Conversion Cycle Proxy (DIO - DPO)*, *Value-Weighted On-Time Fill Rate (FIFO)*, *Cumulative Shipped Fill Rate*).
2. **Inventory, Orders & Warehouse:** Weekly warehouse utilization vs. `W_max` threshold line, mid-week receiving peak & end-of-horizon drawdown alerts, high-utilization alert table (`>= 75%` / `>= 90%`), SKU ending-inventory trajectories, **SKU-Level Service & Stockout Summary**, **Supplier Capacity Utilization & Payment-Terms Lagged Cash Outflow Schedule**, full ERP-ready procurement order schedule (`SKU Name`, `Lead Time`, `MOQ`, `Case-Pack`, `PO Status`, `PO Ref ID`, `Order Date`, `Expected Arrival Date`, `UoM`), CSV exports, one-click **Export Procurement Plan (`.xlsx`)** (3 formula-driven sheets: *Executive KPIs*, *PO Schedule*, *Weekly Inventory & Capacity*), and **Interactive Planner Overrides (Human-in-the-Loop)** (`st.data_editor` to lock/adjust/add `exact`/`min`/`max` PO lines and quantify the exact **Cost of Override**).
3. **Stress-Test & Trade-Off:** One-click execution of the full Phase 4 resilience & sensitivity suite (at `0.1%` MIP gap matching README benchmarks) with an interactive dual-axis *Service Level vs. Total Cost* curve and an automated **Pareto Frontier: Total Cost vs. Minimum Fill Rate (with Knee Point)**.
4. **Predict-then-Optimize (ML + MILP):** End-to-end 3-layer retail planning workflow (`60` SKUs $\times$ `104` weeks) supporting both **Backtest Evaluation (Holdout)** and **Live Future Forecast & Plan** modes (featuring **`Live Warehouse Capacity Buffer (%)`** `0–20%`, **`Rolling-Horizon Tuning (Optional)`** for `Rolling-Horizon Cost-Aware Demand Shift`, `Rolling-Horizon Warehouse Capacity Buffer (%)`, and `RH Weekly Time Limit (s)` (`2–15s`, default `4s`), a Rolling-Horizon commitment guide, low fill-rate alerts `< 80%` in Live Mode, and a dedicated **`Frozen Week N Actionable POs (Commit Now)`** table), strict CSV schema validation (normalizing `week` / `week_start_date` before inferring `train_weeks`, locking train boundaries to the continuous calendar window `[min_w, min_w + train_weeks)` to prevent holdout leakage across calendar gaps, plus optional **Auto-clean dirty CSV** toggle for negative returns/missing prices), automatic **Data Quality Notice** (including `missing week row(s)` detection in `audit_retail_history`), **`scale_warnings`**, and **custom CSV `scale_to_base=True` without matching JSON** alerts (including `rh_failed_weeks` / `rh_fallback_weeks` guidance), **Strict Future Exog** enabled by default (masks future price look-ahead both in holdout and per-fold CV validation windows), Rolling-Horizon subproblem bounds (`>= 1.5%` gap, `<= 4s/week`, `pack_mode="auto"` default with `warehouse_buffer_pct=0.15`; `_solve_milp_core` deducts model-construction time from `time_limit`, `solve_rolling_horizon_pto` enforces a shared per-week `wk_budget` across retries, automatic retry at nominal `W_max` using unshifted `raw_preds` (`sub_noshift`) before enabling `allow_warehouse_slack=True` on `sub_noshift`, and heuristic fallback at nominal `W_max` with `end_of_horizon_safety=False` preserving all other operational constraints if MILP still fails), separated **Operational Feasibility** (`is_operational_feasible`, enforcing `warehouse_ok`, `fill_rate_ok`, and all active supply/budget/pack constraints) vs. end-of-horizon safety stock (`end_inv_ok`, surfacing an informational banner when operationally feasible and only missing `end_inv_ok`, a `Rolling-Horizon Feasibility Breakdown: Operational | Warehouse | End-of-Horizon Safety` caption, and `Operational Feasible`, `Warehouse OK`, and `End-Inv OK` columns in the realized strategy table), Forecast vs. Actual chart, 6-way realized cost comparison (including **Rolling-Horizon Order-up-to** and **Rolling-Horizon Silver-Meal** baselines), disaggregated **SKU-Level PO Schedule** (with `pack_size` remainder redistribution and **`Lot-rule shortfall`** warning if infeasible) with **MOQ / Pack Advisory** and **`Margin Warning`** (`"Negative Margin (Cost > Price)"` summary alerts in both Backtest and Live Mode), CSV + **`.xlsx`** exports, and a collapsed **`Technical Details (Advanced)`** expander for model diagnostics.

---

## Predict-then-Optimize Extension (Demand-to-Procurement)

Executed via `python -m src.predict_optimize` (`service_level = 0.95`, `strict_future_exog = True`) on `data/online_retail_II_sku_weekly_train92.csv` (`60` SKUs $\times$ `104` weeks, 12-week holdout):

1. **SKU Grouping:** Consolidates 60 individual SKUs into 6 planning groups (`SKU-01..06`, `6`–`21` SKUs/group) based on historical revenue, demand level, and variability (`Weeks 1–92` only, zero holdout leakage).
2. **Leak-Free Demand Forecasting & Safety Buffer:** Generates 12-week demand forecasts while zero-masking non-calendar future exogenous signals (`is_promo`, `promo_discount`, `log_price`) when `strict_future_exog = True` (assuming no unannounced promotions or price deviations beyond known weeks, retaining only fixed calendar `is_holiday` flags) and applying service-level safety stock buffers (`alpha = 0.95`).
3. **Rolling-Horizon Re-Optimization & SKU Disaggregation:** Weekly re-optimization absorbs forecast errors to prevent warehouse overflow (`1,716.2 / 1,800 m³` vs. `2,005.4 m³` in Open-Loop), then disaggregates cluster orders back to individual SKUs using historical median SKU prices and the **Largest Remainder Method** (`sum(Allocated Qty) == Cluster Qty`).

<details>
<summary>Technical Forecasting & Segmentation Details (Expand)</summary>

- **Segmentation:** `ABC-XYZ` (`CV < 0.20` X, `< 0.40` Y, `>= 0.40` Z, synchronized with SQL) + `PCA(2)` (`74.48%` variance explained) + `Balanced K-Means (min_cluster_size=6)`, all 6 clusters classified as Z-class (`CV 0.556–1.314`).
- **Forecasting Model Pool & Leakage Guard:** Config E (19 candidates across `trend_fourier`, `log_trend_fourier` with `0.1` closure down-weighting, and `lag_fourier`, plus Winsorization, Huber-IRLS, exponential decay, and 95% Conformal bands) selected via 4-fold `TimeSeriesSplit` with per-fold CV zero-masking of non-calendar future exogenous features (`is_promo`, `promo_discount`, `log_price`) under `strict_future_exog=True` (retaining calendar `is_holiday`), achieving **Mean CV WAPE `30.41%`** and **Mean Test WAPE `27.39%`** (`Gap = -3.02 pp`, run `2026-12-21`, `service_level=0.95`, `strict_future_exog=True`, `scale_to_base=True`, `mip_rel_gap=5e-3`, `warehouse_buffer_pct=0.15`), with `Bias = Forecast - Actual` (`Fc - Act`), train-only `.bfill()` preventing holdout price leakage, and continuous calendar-window locking `[min_w, min_w + train_weeks)` across auto-clean, audit, and SKU disaggregation (zero holdout leakage of non-calendar signals even with missing weeks or `week_start_date` inputs).

</details>

### Out-of-Sample Realized Financial Performance (Test Weeks 93–104)

| Strategy (Evaluated on Realized Actual Demand) | Realized Total Cost | Orders | Fill Rate | Peak Warehouse | Feasible |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Order-up-to Baseline (Open-Loop)** (Forecast $\to$ Order-up-to $\to$ Actual) | `$137,993.87` | `66` | `100.00%` | `1,083.7 m³` | `Yes` |
| **Rolling-Horizon Order-up-to Baseline** (Weekly Re-Opt) | `$142,351.59` | `82` | `99.13%` | `979.0 m³` | `Yes` |
| **Rolling-Horizon Silver-Meal Baseline** (Weekly Re-Opt) | `$142,281.73` | `32` | `85.94%` | `2,005.7 / 1,800 m³` | `No` |
| **Open-Loop PTO** (ML $\to$ MILP $\to$ Actual) | `$105,964.01` | `15` | `99.32%` | `2,005.4 / 1,800 m³` | **`No`** |
| **Rolling-Horizon Cost-Aware PTO** (Weekly Re-Opt) | **`$112,917.51`** (`-18.17%` vs. Open-Loop Baseline) | `19` | `95.83%` | **`1,716.2 / 1,800 m³`** | **`Yes`** |
| **Perfect Foresight Oracle** (Actual $\to$ MILP) | `$100,101.55` | `15` | `99.75%` | `1,615.6 m³` | `Yes` |

*(Run `2026-12-21`, `service_level=0.95`, `strict_future_exog=True`, `scale_to_base=True`, `mip_rel_gap=5e-3`, `warehouse_buffer_pct=0.15`: Rolling-Horizon Cost-Aware PTO resolves Open-Loop warehouse overflow with `0` failed/fallback weeks, saving `$25,076.36` (`-18.17%`) vs. Open-Loop Baseline, `$29,434.08` (`-20.68%`) vs. RH Order-up-to, and `$29,364.22` (`-20.64%`) vs. RH Silver-Meal, while keeping RH VPI Regret at `+$12,815.96` / `+12.80%` vs. Oracle.)*

### Unscaled Retail Scale & Rolling-Horizon A/B Benchmark

Measured on `data/online_retail_II_sku_weekly_train92.csv` (`scale_to_base=False`, unscaled retail demand against enterprise-matched network parameters; captured prior to commit `1e5bb97`, which added shared per-week `wk_budget` and unshifted `sub_noshift` slack fallback—a 6-scenario ablation on `1e5bb97` measured `-0.29%` to `+4.29%` cost variance while cutting Week-1 peak solve time from `12.526s` to `3.822s` and restoring `op_feasible=True` on `M20_F5_Tight_Slow|shift=False`):

- **Case-Pack Scaling (`pack_size=12`, `time_limit=10s`, `1x / 10x / 100x`):** `strict_milp` hits the `10s` time limit without a primal solution across all 3 scales, whereas `relaxed_round` and `auto` produce feasible, pack-compliant (`pack_ok=True`) plans at all 3 scales (`1x`: `7.31s` / `10.02s`, saving `+25.44%` vs. Order-up-to and `+11.68%` vs. Silver-Meal at `99.97%` Fill Rate; `10x` and `100x` finish in `10.4s–12.7s` with wider monolithic gaps, reinforcing Tab 4's cluster aggregation).
- **18-Scenario Rolling-Horizon A/B Grid (`time_limit=2.5s/wk`, `scale_to_base=False`):**

| Configuration | Wins vs. OUT | Wins vs. SM | Mean Sav. vs. OUT | Mean Sav. vs. SM | Mean Fill Rate | WH Feasible | Failed Weeks | Mean Time / Wk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0` (Old: `strict_milp`, `shift=On`, `buf=15%`)** | `4 / 18` | `6 / 18` | `-11.59%` | `-9.81%` | `96.83%` | `14 / 18` | `6` | `2.807s` |
| **`C1` (Default: `auto`, `shift=On`, `buf=15%`)** | **`18 / 18`** | **`18 / 18`** | **`+17.52%`** | **`+20.13%`** | **`97.07%`** | `10 / 18` | **`0`** | `1.881s` |
| **`C2` (`auto`, `shift=Off`, `buf=5%`)** | `18 / 18` | `16 / 18` | `+20.64%` | `+22.82%` | `92.04%` | `12 / 18` | `0` | `1.883s` |
| **`C3` (`auto`, `shift=Off`, `buf=0%`)** | `18 / 18` | `18 / 18` | `+21.21%` | `+23.37%` | `92.39%` | `13 / 18` | `0` | `1.866s` |
| **`C4` (`relaxed_round`, `shift=Off`, `buf=0%`)** | `18 / 18` | `17 / 18` | `+22.09%` | `+24.26%` | `92.21%` | `12 / 18` | `0` | `0.759s` |

#### Independent Real-Demand & Parametric Sensitivity Verification (Path B)

Measured on `data/online_retail_II_sku_weekly_train92.csv` (`scale_to_base=False`, `strict_future_exog=True`, `end_of_horizon_safety=True`; 20-scenario sweep and 30-seed Monte Carlo tables were captured prior to commit `1e5bb97`):

- **20-Scenario Parametric Sweep:** On the 18-scenario core grid, `RH MILP (shift=True)` wins `18/18` vs. RH Order-up-to (`+21.80%` mean savings) and `18/18` vs. RH Silver-Meal (`+26.05%` mean savings, `97.83%` mean Fill Rate); `RH MILP (shift=False)` wins `18/18` vs. RH Order-up-to (`+24.67%`) and `17/18` vs. RH Silver-Meal (`+28.66%`, `94.11%` mean Fill Rate). On the 2 split `2x2` cases, `M35_FC-med_Slow_Loose` saves `+30.76%` vs. RH Silver-Meal (`67.26%` Peak WH) and `M35_FC-med_Fast_Tight` saves `+0.67%` (`99.17%` Fill Rate). After adding the nominal-capacity retry without `cost_aware_shift`, the tightest case `M35_FC-high_Slow_Tight` reduces `failed_weeks` from `[10]` to `[]` (`Peak WH 142.24% -> 116.78%`, `Fill Rate 92.80% -> 95.66%`).
- **30-Seed Monte Carlo Static PO Replay (Lead-Time & Demand Perturbation):** On `M35_FC-med_Slow_Tight`, `RH MILP (shift=True)` achieves `$189,135.67` mean realized cost (`P90 $193,428.28`, `-1.91 pp` mean fill drop) vs. RH Silver-Meal `$405,730.91` (`P90 $416,644.96`, `-3.38 pp`); on `M20_FC-low_Fast_Loose`, `RH MILP (shift=True)` achieves `$216,986.77` mean vs. RH Silver-Meal `$222,248.60`.
- **Monolithic Scaling (`N = 6 / 60 / 300`, `time_limit = 10s`, `end_of_horizon_safety=True`):** At `N = 6`, `continuous_no_pack` reaches optimality in `7.69s` (`0.999%` gap) and `pack12_auto` succeeds via `relaxed_round` in `10.05s` (`1.642%` gap); at `N = 60` (`continuous` `82.30%` gap, `pack12` timeout) and `N = 300` (all 3 modes timeout at `10s`), confirming the practical monolithic operating envelope of `6–15` clusters in Tab 4.

### Validation Scope & Production Limitations

- **Step A (ERP Inventory Ledger & Historical PO Reconciliation):** Unverified due to lack of internal enterprise ERP inventory and purchase order history.
- **Step D (Shadow-Mode Field Trial with Live Buyers):** Unverified due to lack of live buyer shadow-mode deployment.
- **Closed-Loop Stochastic Lead-Time Rolling Horizon:** Unverified (current Monte Carlo tests evaluate static PO replay under lead-time and demand perturbations rather than closed-loop stochastic lead-time re-optimization).

---

## Repository Structure

```text
supply-chain-milp-planner/
├── app.py                                      # Interactive Streamlit + Plotly dashboard (4 tabs + .xlsx export)
├── LICENSE                                     # MIT License
├── requirements.txt                            # Runtime dependencies (Streamlit Cloud)
├── requirements-dev.txt                        # Dev & testing dependencies (pytest, hypothesis)
├── runtime.txt                                 # Python 3.12 runtime pin
├── pyproject.toml                              # Package & pytest configuration
├── docs/
│   └── images/                                 # Dashboard screenshots & manual/ guide figures
├── data/
│   ├── supply_chain_dataset.json               # 12-week, 6-SKU, 3-supplier static dataset
│   ├── retail_sku_history.csv                  # Synthetic 60 SKUs x 104 weeks history
│   ├── online_retail_II_sku_weekly_train92.csv # Semi-synthetic UCI Online Retail II (60 x 104)
│   └── precomputed_cache.json                  # SHA-256 verified dashboard cache
│                                               # (plus generated warehouse_sop.db & powerbi_star_schema/ via src.star_schema)
├── scripts/
│   ├── build_uci_benchmark.py                  # Leak-free UCI Online Retail II -> 60x104 CSV builder
│   └── verify_runtime.py                       # End-to-end runtime & UI smoke verification CLI
├── src/
│   ├── __init__.py
│   ├── model.py                                # MILP formulation (HiGHS), KPIs (WOS/DIO/DPO/CCC) & plan evaluator
│   ├── baseline.py                             # Order-up-to safety stock & Silver-Meal dynamic lot-sizing baselines
│   ├── benchmark_forecasters.py                # 2-tier forecaster benchmark harness (Config E vs. baseline pools)
│   ├── reporting.py                            # CSV normalization, data quality audit & .xlsx export builders
│   ├── star_schema.py                          # SQLite Star Schema (4 Dim, 4 Fact) & Power BI CSV exporter
│   ├── run_comparison.py                       # CLI benchmark script
│   ├── stress_test.py                          # Disruption, surge, trade-off & monotonicity suite
│   └── predict_optimize.py                     # 3-layer Demand-to-Procurement & Rolling-Horizon pipeline
├── sql/
│   ├── 01_data_quality_audit.sql               # Missing category, zero-demand weeks, price outliers & cold-start SKUs
│   ├── 02_abc_xyz_segmentation.sql             # SQL CTE & Window Function ABC-XYZ classification
│   ├── 03_rolling_demand_and_seasonality.sql   # 4-week rolling average (LAG/AVG OVER) & Q4 seasonality ratio
│   ├── 04_inventory_wos_and_turnover.sql       # Working capital, WOS, Turnover, DIO, DPO & CCC Proxy by scenario
│   ├── 05_supplier_spend_and_leadtime.sql      # Supplier spend share (%), PO lines & fixed cost efficiency
│   ├── 06_warehouse_bottleneck_weeks.sql       # Warehouse >=75% utilization & mid-week receipt peak alerts
│   ├── 07_forecast_accuracy_wape_bias.sql      # Cluster-level WAPE (%) & Forecast Bias diagnostics
│   └── 08_scenario_comparison_view.sql         # Power BI-ready vw_scenario_comparison summary view
├── powerbi/
│   ├── dax_measures.dax                        # Calculated dim_cluster table & S&OP DAX measures (WOS, DIO/DPO/CCC, WAPE)
│   └── POWERBI_DASHBOARD_BLUEPRINT.md          # 3-page Power BI S&OP dashboard design & sanity check table
└── tests/
    ├── __init__.py
    ├── conftest.py                             # Shared pytest fixtures
    ├── _hyp.py                                 # Shared Hypothesis dev/CI profile configuration
    ├── fixtures/                               # Static test datasets (retail_sku_history_test.csv, supply_chain_dataset_test.json)
    ├── test_model.py                           # MILP solver, heuristic baseline, stress-test & policy constraint tests
    ├── test_benchmark_forecasters.py           # Benchmark harness unit & regression tests
    ├── test_predict_optimize.py                # Config E forecasting, anti-leakage, rolling-horizon PTO & UCI tests
    ├── test_sql_and_reporting.py               # Supply Chain KPIs, SQL Star Schema, Excel exports & Streamlit UI tests
    ├── test_properties.py                      # Hypothesis property-based MILP invariants
    └── test_property_invariants.py             # Hypothesis property-based invariants across solver, pipeline & UI
```

---

## Quickstart & Verification

Run from inside `supply-chain-milp-planner/`:

```powershell
pip install -r requirements-dev.txt

# 1. Run MILP vs. Heuristic Baseline benchmark
python -m src.run_comparison

# 2. Run Stress-Test & Trade-Off suite
python -m src.stress_test

# 3. Run 3-layer Predict-then-Optimize ML + MILP pipeline
python -m src.predict_optimize

# 4. Launch Interactive Streamlit Dashboard
python -m streamlit run app.py

# 5. Build SQLite Star Schema & Power BI CSVs (4 Dim, 4 Fact tables)
python -m src.star_schema

# 6. Run Automated Verification Suite (175 pytest cases: unit, integration & Hypothesis property-based invariants)
python -m pytest tests -v
# Fast local Hypothesis property-test run (dev profile):
python -m pytest --hypothesis-profile=dev tests/test_properties.py tests/test_property_invariants.py -q

# 7. Run End-to-End Runtime & UI Smoke Check (RUNTIME_VERIFY_PASS=True)
python scripts/verify_runtime.py
```

---

## Data Attribution & License

- **Code License:** This repository is released under the [MIT License](LICENSE).
- **Semi-Synthetic Retail Benchmark (`data/online_retail_II_sku_weekly_train92.csv`):** Derived from the **Online Retail II** dataset by Daqing Chen (2015), UCI Machine Learning Repository (DOI: `10.24432/C5CG6D`), licensed under **CC BY 4.0**. Transformations applied for this planning benchmark: filtered on training weeks 1–92 across active transaction weeks (90 active weeks, excluding zero-transaction weeks 4 and 56, with order–cancellation pairing partitioned at the Week-92 train/test cutoff) to select the top-60 SKUs over 104 weekly buckets, with engineered `category`, `is_promo`, and `is_holiday` indicators and cluster demand scaled to fit the `1,800 m³` warehouse capacity. Reproducible from the raw UCI workbook via `python scripts/build_uci_benchmark.py --input path/to/online_retail_II.xlsx --output data/online_retail_II_sku_weekly_train92.csv`.
- **Synthetic Network & History Datasets (`data/supply_chain_dataset.json`, `data/retail_sku_history.csv`):** Fully synthetic benchmark datasets created for reproducible optimization testing.
