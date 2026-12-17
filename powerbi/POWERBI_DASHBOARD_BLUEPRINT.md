# Power BI S&OP Dashboard Blueprint (3-Page Executive Report)

Tài liệu này hướng dẫn dựng báo cáo Power BI (`.pbix`) 3 trang kết nối trực tiếp với Star Schema được xuất từ `python -m src.star_schema`.

---

## 1. Kết nối Dữ liệu (Data Ingestion)

### Phương án A — Khuyên dùng (CSV Star Schema, không cần cài driver)
1. Chạy `python -m src.star_schema` để sinh 8 tệp CSV tại `data/powerbi_star_schema/`.
2. Trong Power BI Desktop: **Get Data -> Text/CSV** và nạp đủ 8 bảng:
   - Dimension: `dim_sku`, `dim_supplier`, `dim_calendar`, `dim_scenario`
   - Fact: `fact_demand_history`, `fact_forecast`, `fact_purchase_orders`, `fact_weekly_inventory`
3. Trong **Power Query**, kiểm tra **Use First Row as Headers** và kiểu dữ liệu số (`Decimal Number` cho tiền/khối lượng, `Whole Number` cho `week_id`, `lead_time_wks`, `is_q4`, `is_holiday`, `is_promo`).

### Phương án B — Kết nối SQLite trực tiếp
- Cài SQLite ODBC Driver và trỏ tới `data/warehouse_sop.db` (có thể đọc thêm view `vw_scenario_comparison` đã tạo sẵn bởi `sql/08_scenario_comparison_view.sql`).

---

## 2. Mô hình Dữ liệu (Star Schema + Bridge `dim_cluster`)

Trong dữ liệu thực nghiệm, `fact_demand_history` ghi nhận cầu ở cấp **60 SKU riêng lẻ** (`dim_sku[sku_id]`), còn `fact_forecast`, `fact_weekly_inventory` và `fact_purchase_orders` ghi nhận ở cấp **6 cụm quy hoạch** (`SKU-01`..`SKU-06`, cột `cluster_id` / `sku_id`).

Vì vậy, tạo thêm bảng tính `dim_cluster` từ [`dax_measures.dax`](dax_measures.dax) để mọi quan hệ đều là **`1:*` một chiều (Single Cross-Filter)**:

```mermaid
erDiagram
    dim_cluster ||--o{ dim_sku : "cluster_id"
    dim_cluster ||--o{ fact_forecast : "cluster_id"
    dim_cluster ||--o{ fact_weekly_inventory : "cluster_id"
    dim_cluster ||--o{ fact_purchase_orders : "cluster_id = sku_id"
    dim_sku ||--o{ fact_demand_history : "sku_id"
    dim_supplier ||--o{ fact_purchase_orders : "supplier_id"
    dim_calendar ||--o{ fact_demand_history : "week_id"
    dim_calendar ||--o{ fact_forecast : "week_id"
    dim_calendar ||--o{ fact_weekly_inventory : "week_id"
    dim_calendar ||--o{ fact_purchase_orders : "order_week_id"
    dim_scenario ||--o{ fact_forecast : "scenario_id"
    dim_scenario ||--o{ fact_weekly_inventory : "scenario_id"
    dim_scenario ||--o{ fact_purchase_orders : "scenario_id"
```

> **Lưu ý chống đếm trùng (Double-Counting Guardrail):** Cột `fact_weekly_inventory[warehouse_used_m3]` lưu tổng thể tích kho toàn mạng lưới ở tuần đó và được lặp lại trên cả 6 dòng cụm. Tuyệt đối **không** kéo trực tiếp `SUM(warehouse_used_m3)`; luôn dùng measure `[Weekly Warehouse Used (m3)]` hoặc `[Peak Warehouse Used (m3)]` (dùng `MAXX` theo `week_id`) trong [`dax_measures.dax`](dax_measures.dax).

---

## 3. Bảng Đối chiếu Số liệu Chuẩn (Sanity Check)

Sau khi nạp toàn bộ Measures từ [`dax_measures.dax`](dax_measures.dax), tạo một Table visual theo `dim_scenario[scenario_id]` để đối chiếu khớp 100% với đầu ra thực tế từ `vw_scenario_comparison` (`data/warehouse_sop.db`):

| `scenario_id` | Strategy Type | PO Lines | Purchase Spend (`$`) | Fixed Cost (`$`) | Peak WH (`m³`) | Peak WH Util (%) | Avg WC (`$`) | WOS (wks) | DIO (days) | DPO (days) | CCC Proxy (days) | Backorder Units |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SCEN_BASE` | Baseline | `66` | `$105,489.29` | `$35,730.00` | `1,292.87` | `71.83%` | `$17,162.60` | `1.96` | `13.72` | `42.52` | `-28.79` | `0.0` |
| `SCEN_OL` | Open-Loop PTO | `17` | `$99,552.49` | `$7,790.00` | `2,354.09` | `130.78%` | `$24,972.87` | `2.85` | `19.97` | `41.45` | `-21.48` | `9.2` |
| `SCEN_RH` | Rolling-Horizon PTO | `22` | `$94,664.08` | `$9,720.00` | `1,735.38` | `96.41%` | `$21,466.03` | `2.53` | `17.70` | `39.62` | `-21.92` | `104.9` |
| `SCEN_ORA` | Oracle | `16` | `$86,903.60` | `$7,860.00` | `1,643.86` | `91.33%` | `$14,224.55` | `1.62` | `11.37` | `43.15` | `-31.77` | `0.0` |

*(Ghi chú: Bảng trên đối chiếu phần chi tiêu mua hàng + chi phí đặt hàng từ `fact_purchase_orders` và vốn lưu động/vòng quay từ `fact_weekly_inventory` trên tập holdout Tuần 93–104.)*

---

## 4. Thiết kế Bố cục 3 Trang Báo cáo S&OP

### Trang 1 — Executive S&OP Overview
- **Slicers (trên cùng):** `dim_scenario[strategy_type]` (mặc định chọn `Rolling-Horizon PTO` hoặc chế độ so sánh), `dim_supplier[supplier_name]`, `dim_calendar[week_label]` (Tuần 93–104).
- **Hàng KPI Cards (6 thẻ):**
  1. `Total Procurement Spend ($)`
  2. `Procurement Savings (%)` (kèm callout `Procurement Savings ($)`)
  3. `Peak Warehouse Utilization (%)` (định dạng có điều kiện đỏ nếu `> 100%`, vàng nếu `>= 90%`)
  4. `Avg Working Capital ($)`
  5. `WOS (Weeks of Supply)` & `Annualized Inventory Turnover`
  6. `CCC Proxy (Days)` (kèm `DIO (Days)` / `DPO (Days)`)
- **Visuals chính:**
  - *Clustered Column Chart:* So sánh `Purchase Spend ($)` và `Fixed Order Cost ($)` theo `dim_scenario[strategy_type]` (thấy rõ `SCEN_RH` cắt giảm mạnh chi phí cố định so với `SCEN_BASE`).
  - *Line & Clustered Column Chart:* `Weekly Warehouse Used (m3)` (cột) theo `dim_calendar[week_label]`, đặt đường hằng số `Warehouse Capacity (m3)` = `1,800` và đường `Peak Mid-Week Receipt (m3)` để chỉ ra `SCEN_OL` tràn kho `130.78%` còn `SCEN_RH` giữ an toàn `96.41%`.
  - *Summary Matrix:* Bảng đối chiếu 4 kịch bản (`SCEN_BASE`, `SCEN_OL`, `SCEN_RH`, `SCEN_ORA`) với đầy đủ chỉ số chi phí, kho và dòng tiền.

### Trang 2 — Inventory Health & ABC-XYZ Matrix
- **Slicers:** `dim_scenario[strategy_type]`, `dim_sku[abc_class]`, `dim_sku[xyz_class]`, `dim_sku[category]`.
- **Visuals chính:**
  - *Matrix 3×3 (Heatmap):* Hàng `dim_sku[abc_class]` (`A/B/C`), cột `dim_sku[xyz_class]` (`X/Y/Z`), giá trị `Actual Demand (Units)`, `Historical Revenue ($)` và `WAPE (%)` (tô màu nền theo `Historical Revenue ($)`).
  - *Line Chart:* `Actual Demand (Units)` vs. `Point Forecast (Units)` vs. `Cost-Aware Demand (Units)` theo `dim_calendar[week_label]` (lọc theo `dim_cluster[cluster_id]`).
  - *Table cảnh báo kho:* Lọc `dim_calendar[week_label]` có `[Weekly Warehouse Used (m3)] / [Warehouse Capacity (m3)] >= 0.75`, hiển thị `Weekly Warehouse Used (m3)`, `Peak Mid-Week Receipt (m3)` và `Total Backorder Units`.

### Trang 3 — Procurement & Supplier Trade-Off
- **Slicers:** `dim_scenario[strategy_type]`, `dim_supplier[tier]`, `dim_cluster[cluster_id]`.
- **Visuals chính:**
  - *Donut / Stacked Bar Chart:* `Supplier Spend Share (%)` và `Total PO Lines` theo `dim_supplier[supplier_name]` (`SUP-1 Offshore`, `SUP-2 Regional`, `SUP-3 Local Express`).
  - *Scatter Plot (Trade-Off):* Trục X = `Total Backorder Units`, trục Y = `Total Procurement Spend ($)`, Legend = `dim_scenario[strategy_type]`, Size = `Avg Working Capital ($)` — trực quan hóa biên đánh đổi giữa chi phí, mức dịch vụ và tồn kho.
  - *Actionable PO Schedule Table (Drill-through):* Các cột `order_week_id`, `arrival_week_id`, `dim_supplier[supplier_name]`, `dim_cluster[cluster_id]`, `order_qty`, `unit_cost`, `purchase_spend`, `fixed_cost`, `dim_supplier[payment_terms_days]`.

---

## 5. Hoàn thiện Ảnh chụp cho Portfolio
Sau khi dựng file `.pbix` trên Power BI Desktop theo bố cục 3 trang trên:
1. Lưu file tại `powerbi/Supply_Chain_SOP_Dashboard.pbix` (hoặc xuất ảnh 3 trang vào `docs/images/powerbi_page1_overview.png`, `powerbi_page2_abc_xyz.png`, `powerbi_page3_procurement.png`).
2. Chèn bảng 3 ảnh vào `README.md` ngay dưới phần **Dashboard Preview** để hoàn thiện hồ sơ **Python + MILP + SQL + Power BI**.
