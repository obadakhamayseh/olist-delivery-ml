# Technical Documentation: Data Preparation, Leakage Prevention & Feature Engineering

**Project:** Predicting Late E-Commerce Order Deliveries Using Machine Learning  
**Course:** Machine Learning  
**Group:** Group 6  
**Prepared By:** Obada Salem Mousa Al-Khamayseh (`120242222083`)  
**Role:** Team Lead — Data Preparation & Feature Engineering  
**Source Notebook:** `notebooks/01_data_prep_features.ipynb`

---

## 1. Executive Summary

This document details the complete data preparation, relational integration, target construction, data-leakage audit, domain-driven feature engineering, and dataset splitting pipeline implemented for **Group 6**. Starting from the **9 raw relational CSV files** of the Brazilian E-Commerce Public Dataset by Olist (`99,441` orders), the pipeline produces a leakage-free, order-level modeling dataset of **`96,470` labeled delivered orders** described by **`63` engineered features** (`57` numerical and `6` low-cardinality categorical).

All processing steps are fully reproducible (`RANDOM_STATE = 42`), verified by automated quality assertions, and exported cleanly for downstream Exploratory Data Analysis (**Muzaffar**), Model Training & Explainability (**Noor Al-Huda**), and Final Report Writing (**Ashar**).

---

## 2. Raw Dataset Inventory & Integrity Verification

All 9 original Olist CSV tables were loaded directly from `data/` and audited for primary-key uniqueness and missingness prior to merging.

| # | Table Name | CSV Filename | Rows | Columns | Missing Cells | Role in Pipeline |
|---|---|---|---:|---:|---:|---|
| 1 | `orders` | `olist_orders_dataset.csv` | 99,441 | 8 | 4,908 | Defines master grain (`1 row = 1 order`), timestamps & target |
| 2 | `customers` | `olist_customers_dataset.csv` | 99,441 | 5 | 0 | Customer state, city, and zip-code prefix |
| 3 | `order_items` | `olist_order_items_dataset.csv` | 112,650 | 7 | 0 | Item prices, freight values, seller/product links, shipping limit dates |
| 4 | `order_payments` | `olist_order_payments_dataset.csv` | 103,886 | 5 | 0 | Payment methods, installments, payment values |
| 5 | `products` | `olist_products_dataset.csv` | 32,951 | 9 | 2,448 | Product weight, dimensions (L/H/W), photos, description length, category |
| 6 | `sellers` | `olist_sellers_dataset.csv` | 3,095 | 4 | 0 | Seller state, city, and zip-code prefix |
| 7 | `geolocation` | `olist_geolocation_dataset.csv` | 1,000,163 | 5 | 0 | Brazilian zip-code latitude/longitude for Haversine distance |
| 8 | `category_translation` | `product_category_name_translation.csv` | 71 | 2 | 0 | Maps Portuguese category names to English |
| 9 | `order_reviews` | `olist_order_reviews_dataset.csv` | 99,224 | 7 | 145,903 | **Excluded from modeling** (post-delivery target leakage) |

### Primary Key Integrity Checks (All Passed)
- `orders.order_id`: `99,441` unique non-null keys
- `customers.customer_id`: `99,441` unique non-null keys
- `products.product_id`: `32,951` unique non-null keys
- `sellers.seller_id`: `3,095` unique non-null keys

---

## 3. Geolocation Cleaning & Order-Level Data Integration

### 3.1 Geolocation Centroid Cleaning
The raw `geolocation` table contains `1,000,163` GPS observations with multiple entries per zip-code prefix and a small number of corrupted coordinates outside Brazil. To prevent distance distortion:
1. Coordinates were filtered to Brazil's valid geographic bounding box: latitude `[-34.0, 5.5]` and longitude `[-74.0, -34.0]`, removing **`42` GPS outliers**.
2. Remaining coordinates were aggregated by `geolocation_zip_code_prefix` using the **median** latitude and longitude, yielding **`19,010` clean zip-code centroids**.

### 3.2 Enforcing Strict Order-Level Grain (`1 Row = 1 Order`)
Because `orders` has a **one-to-many** relationship with `order_items` (`112,650` rows) and `order_payments` (`103,886` rows), direct joins would cause row multiplication and distort training weights and metrics. Therefore, each child table was enriched and aggregated to the `order_id` level before left-joining onto `orders`:

- **Items + Products + Category Translation + Sellers + Seller Coordinates (`98,666` unique orders):**
  - Computed per-item product volume (`length × height × width`).
  - Selected the **primary item** per order (highest item `price`, tie-broken by `order_item_id`) to assign `primary_product_category`, `primary_seller_id`, `primary_seller_state`, `primary_seller_zip_prefix`, and seller coordinates.
  - Aggregated order-level counts (`item_count`, `unique_product_count`, `unique_seller_count`), monetary totals/means/maxima (`price`, `freight_value`), package totals/maxima (weight, volume, L/H/W dimensions), listing metadata, and `min`/`max` `shipping_limit_date`.
  - Preserved true `NaN` values when all items in an order lacked weight or volume measurements (avoiding false `0` sums).
- **Payments (`99,440` unique orders):**
  - Selected `primary_payment_type` by highest `payment_value`.
  - Aggregated `payment_count`, `total_payment_value`, `max_payment_installments`, and binary flags `used_boleto` and `used_voucher`.
- **Customers + Customer Coordinates (`99,441` unique orders):**
  - Joined `customers` onto `orders` and mapped `customer_zip_code_prefix` to median zip centroids (`customer_lat`, `customer_lng`).

**Verification:** The merged master table preserved exact `1:1` order grain (**`99,441` rows × `44` columns**, zero duplicate `order_id`s).

---

## 4. Target Variable Creation & Class Imbalance

An order is defined as **late (`is_late = 1`)** if its actual delivery timestamp strictly exceeds the estimated delivery date communicated to the customer at checkout:

$$\text{is\_late} = \mathbb{I}\left(\text{order\_delivered\_customer\_date} > \text{order\_estimated\_delivery\_date}\right)$$

### Filtering Funnel
Only orders with `order_status == "delivered"` and valid (non-null) actual and estimated delivery dates can be reliably labeled:

| Filtering Step | Order Count | Share of Raw Orders |
|---|---:|---:|
| Total Raw Orders | 99,441 | 100.00% |
| Excluded (non-delivered statuses: shipped, canceled, unavailable, invoiced, processing, etc., plus 8 delivered orders missing actual delivery timestamp) | 2,971 | 2.99% |
| **Final Labeled Dataset** | **96,470** | **97.01%** |
| — On-Time Orders (`is_late = 0`) | 88,644 | 91.89% of labeled |
| — Late Orders (`is_late = 1`) | 7,826 | 8.11% of labeled |

**Class Imbalance Ratio:** **`11.33 : 1`** (On-Time : Late). Because a naive classifier predicting "on-time" for every order achieves `91.89%` accuracy while missing `100%` of late deliveries, downstream modeling must use imbalance-aware techniques (`class_weight`, `SMOTE`, threshold tuning) and prioritize **PR-AUC**, **ROC-AUC**, and **F1-score** over accuracy.

---

## 5. Data Leakage Prevention Audit

Because the system predicts delivery risk **at the moment of order placement**, any variable recorded *after* checkout would introduce severe target leakage and produce unrealistically inflated performance that fails in real use.

| Excluded Attribute / Table | Lifecycle Timing | Reason for Exclusion |
|---|---|---|
| `order_delivered_customer_date` | Upon delivery | Directly used to construct the `is_late` target label. |
| `days_late` | Derived from delivery date | Continuous form of target; kept **only** in `orders_eda.parquet` for EDA, strictly dropped from all modeling splits. |
| `order_delivered_carrier_date` | Days after purchase | Occurs after order placement when seller hands package to carrier. |
| `order_approved_at` | Minutes–days after purchase | Payment clearance (especially boleto) occurs post-checkout; excluded for strict purchase-time validity. |
| `order_status` | Post-order lifecycle | Constant (`"delivered"`) after filtering and reflects final outcome. |
| `order_reviews` (`review_score`, comments) | After delivery | Customer satisfaction ratings are heavily correlated with whether the order already arrived late. |
| `purchase_year` | Purchase timestamp | Excluded from modeling features to prevent tree models from overfitting historical year boundaries under chronological splitting. |

---

## 6. Domain-Driven Feature Engineering (`63` Modeling Features)

Instead of naive one-hot encoding of high-cardinality identifiers such as `customer_city` (which previously expanded the feature space to thousands of sparse columns and caused overfitting), we engineered **`63` compact, domain-informed features** (`57` numerical + `6` categorical):

### 6.1 Feature Groups Summary

| Feature Group | Count | Key Engineered Features | Domain Rationale |
|---|---:|---|---|
| **Order & Pricing Aggregates** | 12 | `item_count`, `unique_product_count`, `unique_seller_count`, `total_price`, `avg_price`, `max_price`, `total_freight`, `avg_freight`, `price_per_item`, `freight_per_item`, `freight_ratio`, `freight_to_payment_ratio` | Larger, multi-item, multi-seller, and higher-freight orders involve more complex fulfillment and longer shipping paths. |
| **Product Physical & Logistics** | 14 | `total_weight_g`, `max_weight_g`, `avg_weight_g`, `total_volume_cm3`, `volumetric_weight_g`, `billable_weight_g`, `max_product_length_cm`, `max_product_height_cm`, `max_product_width_cm`, `avg_product_photos_qty`, `avg_product_desc_len`, `is_heavy_package` ($\ge 5\text{ kg}$), `is_multi_item`, `is_multi_seller` | Oversized and heavy packages require specialized handling. `volumetric_weight_g = volume_cm3 / 6.0` follows the Brazilian Correios dimensional weight standard; `billable_weight_g = max(actual, volumetric)`. |
| **Payment Characteristics** | 5 | `payment_count`, `total_payment_value`, `max_payment_installments`, `used_boleto`, `used_voucher` | Bank-slip (`boleto`) payments introduce 1–3 business days of bank clearing delay before sellers ship orders. |
| **Geospatial & Logistics Corridors** | 5 num + 4 cat | `seller_customer_distance_km` (Haversine), `same_state`, `same_zip_region` (1st CEP digit), `is_cross_region`, `freight_per_km`, `customer_state`, `primary_seller_state`, `customer_region`, `seller_region` | Captures exact travel distance (median **`433.8 km`**; only `0.49%` missing), intra-state shipping (`35.96%`), and regional Brazilian infrastructure disparities (`Sudeste`, `Sul`, `Nordeste`, `Centro-Oeste`, `Norte`). |
| **Delivery Window & Lead Time** | 4 | `estimated_delivery_days`, `seller_shipping_limit_days`, `estimated_transit_days`, `distance_per_estimated_day` | Measures how tight the promised schedule is relative to physical distance (`distance_per_estimated_day`) and seller dispatch allowance. |
| **Purchase Time & Seasonality** | 13 | `purchase_month`, `purchase_day`, `purchase_dayofweek`, `purchase_hour`, `is_weekend`, `is_month_end`, `is_holiday_season` (Nov–Dec), plus cyclical encodings (`month_sin/cos`, `dow_sin/cos`, `hour_sin/cos`) | Captures weekend backlog, month-end volume spikes, and Black Friday/Christmas congestion without leaking year boundaries. |
| **Train-Only Historical & Frequency Encodings** | 4 num + 2 cat | `customer_city_freq_log`, `seller_order_volume_log`, `seller_historical_late_rate`, `route_historical_late_rate`, `primary_product_category_grouped` (Top 20 + `"other"`), `primary_payment_type` | Captures urban vs. remote city density, seller operational reliability, and corridor congestion **strictly fitted on the training fold**. Uses **Causal Expanding-Window Encoding** on the Chronological split (past-only, zero look-ahead) and **5-fold Out-of-Fold (OOF) Bayesian smoothing** (`m = 20` for sellers, `m = 30` for routes) on the Stratified split. |

### 6.2 Key Mathematical Formulas
- **Haversine Distance (km):**
  $$d = 2R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta \lambda}{2}\right)}\right), \quad R = 6371\text{ km}$$
- **Bayesian-Smoothed Historical Late Rate (Train-Only, Split-Aware):**
  - **Chronological Split (Causal Expanding-Window):** For any query order placed at timestamp $t$, only training orders $j \in \mathcal{D}_{\text{train}}$ whose promised delivery deadline had already passed ($\text{est\_delivery}_j < t$) are eligible:
    $$\hat{p}_g(t) = \frac{\sum_{j \in \mathcal{D}_{\text{train}}(g, t)} y_j + m \cdot \bar{y}_{\text{train}}(t)}{n_g(t) + m}, \qquad \bar{y}_{\text{train}}(t) = \frac{\sum_{j \in \mathcal{D}_{\text{train}}(t)} y_j + 1}{N_{\text{train}}(t) + 11}$$
    Using $\text{est\_delivery}_j < t$ guarantees **zero intra-train look-ahead leakage**, **zero right-censoring bias** (on-time and late outcomes from the same cohort become known together), and **zero train-to-validation boundary label-maturity leakage**. Likewise, `customer_city_freq_log` and `seller_order_volume_log` count strictly prior training purchases ($\text{purchase}_j < t$).
  - **Stratified Split (5-Fold OOF Bayesian Smoothing):** Uses 5-fold out-of-fold encoding on `stratified_train` and full `stratified_train` statistics on `stratified_val`/`stratified_test` with smoothing prior weight $m$ (`20` for sellers, `30` for routes). Unseen sellers or routes fall back safely to $\bar{y}_{\text{train}}$.

---

## 7. Data Splitting Strategy & Quality Verification

To rigorously evaluate both **real-world future generalization** and **in-distribution model capacity**, two complementary `70% / 15% / 15%` splits were constructed, with all historical/frequency encoders fit independently inside each split's training set:

| Split Stage | Rows | On-Time (`0`) | Late (`1`) | Late Rate | Date Range |
|---|---:|---:|---:|---:|---|
| **Chronological Train (70%)** | 67,529 | 61,433 | 6,096 | **9.03%** | `2016-09-15` to `2018-04-15` |
| **Chronological Validation (15%)** | 14,470 | 13,697 | 773 | **5.34%** | `2018-04-15` to `2018-06-21` |
| **Chronological Test (15%)** | 14,471 | 13,514 | 957 | **6.61%** | `2018-06-21` to `2018-08-29` |
| **Stratified Train (70%)** | 67,529 | 62,051 | 5,478 | **8.11%** | `2016-09` to `2018-08` (Stratified) |
| **Stratified Validation (15%)** | 14,470 | 13,296 | 1,174 | **8.11%** | `2016-09` to `2018-08` (Stratified) |
| **Stratified Test (15%)** | 14,471 | 13,297 | 1,174 | **8.11%** | `2016-09` to `2018-08` (Stratified) |

**Key Observation on Temporal Drift:** Under the chronological split, the late delivery rate drops from **`9.03%`** in Train to **`5.34%`** in Validation and **`6.61%`** in Test—reflecting real-world operational shifts in Brazilian e-commerce logistics during 2018. Providing both splits enables **Noor Al-Huda** and **Ashar** to quantify and discuss the exact impact of temporal distribution shift in the Final Report.

### Automated Verification Checks (All Passed)
1. **Zero Temporal Overlap:** Confirmed `max(train_time) <= min(val_time)` and `max(val_time) <= min(test_time)`.
2. **Zero Causal Look-Ahead Leakage:** Confirmed via brute-force spot checks across `chrono_train`, `chrono_val`, and `chrono_test` that `seller_historical_late_rate`, `route_historical_late_rate`, and `seller_order_volume_log` match strictly past-only training history (`atol = 1e-12`).
3. **Zero Leakage Columns:** Confirmed none of the 7 excluded post-order columns appear in any modeling file.
4. **Exact Schema Consistency:** Confirmed all 6 split files contain the exact same 66 columns (`2` ID/time + `57` numerical + `6` categorical + `1` target).
5. **Numeric Cleanliness:** Confirmed zero `inf` / `-inf` values and strictly binary non-null targets (`{0, 1}`).
6. **Low Missingness:** Highest missing rates in Chronological Train are `avg_product_photos_qty` / `avg_product_desc_len` (`1.77%`), `seller_customer_distance_km` (`0.51%`), and physical weight/volume (`0.02%`)—all ready for train-only median imputation during modeling.

---

## 8. Exported Artifacts & Team Handoff Guide

| File Path | Size | Consumer | Purpose |
|---|---:|---|---|
| `notebooks/01_data_prep_features.ipynb` | Executed | All Members | Fully reproducible end-to-end preparation & feature engineering code |
| `outputs/processed/orders_eda.parquet` | ~25.9 MB | **Muzaffar (`02_eda.ipynb`)** | Complete `96,470`-row order table with readable raw columns, `days_late`, engineered features, and `chrono_split` tag |
| `outputs/processed/train.parquet`, `val.parquet`, `test.parquet` | ~14.2 MB total | **Noor Al-Huda (`03_modeling_evaluation.ipynb`)** | Primary Chronological Split modeling tables (`63` clean features + `is_late`) |
| `outputs/processed/stratified_train/val/test.parquet` | ~15.0 MB total | **Noor Al-Huda (`03_modeling_evaluation.ipynb`)** | Secondary Stratified Split benchmark tables (`63` clean features + `is_late`) |
| `outputs/processed/feature_metadata.json` | 3.5 KB | **Noor Al-Huda** | Machine-readable lists of numerical/categorical features, leakage exclusions, and split statistics |
| `outputs/tables/dataset_summary.csv` | 0.6 KB | **Ashar (`Final Report`)** | Ready-to-use dataset filtering funnel and split summary table |
