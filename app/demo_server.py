"""
Olist Delivery Risk Workbench — Live ML Demo Server (Group 6)

Serves a local interactive web interface backed by the actual trained pipelines
from Notebook 03 (`outputs/models/selected_*.joblib`), held-out test splits,
and exported benchmark tables.
"""

from __future__ import annotations

import json
import math
import threading
import webbrowser
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "outputs" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

STATE_REGIONS: dict[str, str] = {
    "AC": "Norte", "AL": "Nordeste", "AM": "Norte", "AP": "Norte",
    "BA": "Nordeste", "CE": "Nordeste", "DF": "Centro-Oeste", "ES": "Sudeste",
    "GO": "Centro-Oeste", "MA": "Nordeste", "MG": "Sudeste", "MS": "Centro-Oeste",
    "MT": "Centro-Oeste", "PA": "Norte", "PB": "Nordeste", "PE": "Nordeste",
    "PI": "Nordeste", "PR": "Sul", "RJ": "Sudeste", "RN": "Nordeste",
    "RO": "Norte", "RR": "Norte", "RS": "Sul", "SC": "Sul",
    "SE": "Nordeste", "SP": "Sudeste", "TO": "Norte",
}

STATE_NAMES: dict[str, str] = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapa",
    "BA": "Bahia", "CE": "Ceara", "DF": "Distrito Federal", "ES": "Espirito Santo",
    "GO": "Goias", "MA": "Maranhao", "MG": "Minas Gerais", "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso", "PA": "Para", "PB": "Paraiba", "PE": "Pernambuco",
    "PI": "Piaui", "PR": "Parana", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RO": "Rondonia", "RR": "Roraima", "RS": "Rio Grande do Sul", "SC": "Santa Catarina",
    "SE": "Sergipe", "SP": "Sao Paulo", "TO": "Tocantins",
}

# Approximate Brazilian state centroids (lat, lng) for realistic corridor distance suggestions
STATE_CENTROIDS: dict[str, tuple[float, float]] = {
    "AC": (-9.97, -67.81), "AL": (-9.63, -35.75), "AM": (-3.10, -60.02), "AP": (0.03, -51.06),
    "BA": (-12.95, -38.79), "CE": (-3.76, -38.55), "DF": (-15.80, -47.92), "ES": (-20.30, -40.32),
    "GO": (-16.68, -49.26), "MA": (-2.55, -44.28), "MG": (-19.92, -43.94), "MS": (-20.47, -54.62),
    "MT": (-15.60, -56.10), "PA": (-1.45, -48.50), "PB": (-7.12, -34.86), "PE": (-8.06, -34.90),
    "PI": (-5.09, -42.80), "PR": (-25.43, -49.27), "RJ": (-22.89, -43.24), "RN": (-5.80, -35.21),
    "RO": (-8.76, -63.90), "RR": (2.82, -60.67), "RS": (-30.03, -51.23), "SC": (-27.59, -48.55),
    "SE": (-10.91, -37.07), "SP": (-23.51, -46.69), "TO": (-10.18, -48.33),
}

FEATURE_LABELS: dict[str, str] = {
    "estimated_delivery_days": "Promised Delivery Window (days)",
    "estimated_transit_days": "Estimated Carrier Transit (days)",
    "distance_per_estimated_day": "Required Speed (km / est. day)",
    "seller_customer_distance_km": "Seller-Customer Distance (km)",
    "route_historical_late_rate": "Route Historical Late Rate",
    "seller_historical_late_rate": "Seller Historical Late Rate",
    "seller_shipping_limit_days": "Seller Dispatch SLA (days)",
    "total_weight_g": "Total Package Weight (g)",
    "max_weight_g": "Heaviest Item Weight (g)",
    "avg_weight_g": "Average Item Weight (g)",
    "billable_weight_g": "Billable Weight (g)",
    "volumetric_weight_g": "Volumetric Weight (g)",
    "total_volume_cm3": "Package Volume (cm3)",
    "total_price": "Order Subtotal (R$)",
    "max_price": "Max Item Price (R$)",
    "avg_price": "Average Item Price (R$)",
    "price_per_item": "Price per Item (R$)",
    "total_freight": "Total Freight Cost (R$)",
    "freight_per_km": "Freight per km (R$/km)",
    "freight_ratio": "Freight / Price Ratio",
    "total_payment_value": "Total Payment (R$)",
    "item_count": "Item Count",
    "is_multi_item": "Multi-Item Order",
    "is_multi_seller": "Multi-Seller Order",
    "unique_seller_count": "Distinct Sellers",
    "same_state": "Intra-State Shipment",
    "is_cross_region": "Cross-Region Corridor",
    "customer_state": "Customer State",
    "primary_seller_state": "Seller State",
    "customer_region": "Customer Region",
    "seller_region": "Seller Region",
    "primary_payment_type": "Payment Method",
    "used_boleto": "Boleto Bank Slip Used",
    "used_voucher": "Voucher Used",
    "primary_product_category_grouped": "Product Category",
    "purchase_month": "Purchase Month",
    "month_cos": "Seasonality (Month cos)",
    "month_sin": "Seasonality (Month sin)",
    "purchase_day": "Day of Month",
    "purchase_dayofweek": "Day of Week",
    "is_holiday_season": "Holiday Peak (Nov-Dec)",
    "is_weekend": "Weekend Purchase",
    "customer_city_freq_log": "Customer City Density (log)",
    "seller_order_volume_log": "Seller Order Volume (log)",
}

PRESET_SCENARIOS = [
    {
        "id": "sp_local_fast",
        "label": "SP -> SP Local Express",
        "summary": "Short intra-state courier route, credit card, light parcel, reliable seller.",
        "payload": {
            "customer_state": "SP",
            "primary_seller_state": "SP",
            "seller_customer_distance_km": 42,
            "estimated_delivery_days": 14,
            "seller_shipping_limit_days": 5,
            "total_weight_g": 450,
            "total_price": 89.9,
            "total_freight": 12.5,
            "item_count": 1,
            "unique_seller_count": 1,
            "primary_payment_type": "credit_card",
            "max_payment_installments": 2,
            "primary_product_category_grouped": "health_beauty",
            "purchase_month": 6,
            "purchase_dayofweek": 2,
            "purchase_hour": 14,
            "seller_historical_late_rate": 0.03,
            "route_historical_late_rate": 0.04,
        },
    },
    {
        "id": "ne_heavy_boleto",
        "label": "SP -> AL Cross-Region (Nov)",
        "summary": "2,150 km Sudeste-to-Nordeste corridor, heavy parcel, Boleto slip, Black Friday peak.",
        "payload": {
            "customer_state": "AL",
            "primary_seller_state": "SP",
            "seller_customer_distance_km": 2150,
            "estimated_delivery_days": 18,
            "seller_shipping_limit_days": 7,
            "total_weight_g": 11500,
            "total_price": 420.0,
            "total_freight": 68.5,
            "item_count": 2,
            "unique_seller_count": 1,
            "primary_payment_type": "boleto",
            "max_payment_installments": 1,
            "primary_product_category_grouped": "furniture_decor",
            "purchase_month": 11,
            "purchase_dayofweek": 5,
            "purchase_hour": 21,
            "seller_historical_late_rate": 0.16,
            "route_historical_late_rate": 0.21,
        },
    },
    {
        "id": "tight_sla_rj",
        "label": "SP -> RJ Tight Deadline (Mar)",
        "summary": "Compressed promised delivery window during March congestion with elevated seller delay history.",
        "payload": {
            "customer_state": "RJ",
            "primary_seller_state": "SP",
            "seller_customer_distance_km": 410,
            "estimated_delivery_days": 9,
            "seller_shipping_limit_days": 4,
            "total_weight_g": 3200,
            "total_price": 195.0,
            "total_freight": 24.8,
            "item_count": 2,
            "unique_seller_count": 2,
            "primary_payment_type": "credit_card",
            "max_payment_installments": 6,
            "primary_product_category_grouped": "computers_accessories",
            "purchase_month": 3,
            "purchase_dayofweek": 4,
            "purchase_hour": 19,
            "seller_historical_late_rate": 0.22,
            "route_historical_late_rate": 0.15,
        },
    },
]


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class OrderInput(BaseModel):
    split: str = Field(default="Stratified", description="Chronological or Stratified")
    customer_state: str = "SP"
    primary_seller_state: str = "SP"
    seller_customer_distance_km: float = Field(default=448.0, ge=0.0, le=5000.0)
    estimated_delivery_days: float = Field(default=23.0, ge=3.0, le=120.0)
    seller_shipping_limit_days: float = Field(default=6.0, ge=1.0, le=60.0)
    total_weight_g: float = Field(default=800.0, ge=10.0, le=200000.0)
    total_price: float = Field(default=85.0, ge=1.0, le=20000.0)
    total_freight: float = Field(default=17.0, ge=0.0, le=1500.0)
    item_count: int = Field(default=1, ge=1, le=25)
    unique_seller_count: int = Field(default=1, ge=1, le=5)
    primary_payment_type: str = "credit_card"
    max_payment_installments: int = Field(default=2, ge=1, le=24)
    primary_product_category_grouped: str = "bed_bath_table"
    purchase_month: int = Field(default=6, ge=1, le=12)
    purchase_dayofweek: int = Field(default=2, ge=0, le=6)
    purchase_hour: int = Field(default=14, ge=0, le=23)
    seller_historical_late_rate: float = Field(default=0.05, ge=0.0, le=0.6)
    route_historical_late_rate: float = Field(default=0.05, ge=0.0, le=0.6)


class WorkbenchState:
    def __init__(self) -> None:
        self.meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
        self.num_features: list[str] = self.meta["numerical_features"]
        self.cat_features: list[str] = self.meta["categorical_features"]
        self.features: list[str] = self.num_features + self.cat_features
        self.target: str = self.meta["target"]

        self.models = {
            "Chronological": joblib.load(MODELS_DIR / "selected_chronological.joblib"),
            "Stratified": joblib.load(MODELS_DIR / "selected_stratified.joblib"),
        }

        val_thresh = pd.read_csv(TABLES_DIR / "validation_thresholds.csv").set_index("Split")
        self.split_info = {}
        for split in ["Chronological", "Stratified"]:
            row = val_thresh.loc[split]
            self.split_info[split] = {
                "model_name": str(row["Model"]),
                "threshold": float(row["Threshold"]),
                "val_pr_auc": float(row["PR_AUC"]),
                "val_roc_auc": float(row["ROC_AUC"]),
                "val_f1": float(row["F1"]),
            }

        # Training baselines for neutral defaults & RF ablation explainability
        train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
        strat_train_df = pd.read_parquet(PROCESSED_DIR / "stratified_train.parquet")
        self.baselines: dict[str, dict[str, Any]] = {}
        for split, df_tr in [("Chronological", train_df), ("Stratified", strat_train_df)]:
            base: dict[str, Any] = {}
            for c in self.num_features:
                base[c] = float(df_tr[c].median())
            for c in self.cat_features:
                base[c] = str(df_tr[c].mode(dropna=True).iloc[0])
            self.baselines[split] = base

        self.categories = sorted(train_df["primary_product_category_grouped"].dropna().unique().tolist())

        # Held-out test datasets + pre-scored probabilities for instant filtering
        self.test_dfs = {
            "Chronological": pd.read_parquet(PROCESSED_DIR / "test.parquet").reset_index(drop=True),
            "Stratified": pd.read_parquet(PROCESSED_DIR / "stratified_test.parquet").reset_index(drop=True),
        }
        demo_scores = json.loads((PROJECT_ROOT / "outputs" / "demo_scores.json").read_text(encoding="utf-8"))
        self.test_scores = {
            split: np.asarray(demo_scores[split]["scores"], dtype=float)
            for split in ["Chronological", "Stratified"]
        }

        # Exported benchmark CSV tables
        self.tables = {
            "model_comparison": pd.read_csv(TABLES_DIR / "model_comparison.csv").to_dict(orient="records"),
            "final_test_results": pd.read_csv(TABLES_DIR / "final_test_results.csv").to_dict(orient="records"),
            "generalization_results": pd.read_csv(TABLES_DIR / "generalization_results.csv").to_dict(orient="records"),
            "confusion_matrix_counts": pd.read_csv(TABLES_DIR / "confusion_matrix_counts.csv").to_dict(orient="records"),
            "imbalance_comparison": pd.read_csv(TABLES_DIR / "imbalance_comparison.csv").to_dict(orient="records"),
            "tuning_results": pd.read_csv(TABLES_DIR / "tuning_results.csv").to_dict(orient="records"),
        }

    def synthesize_feature_row(self, req: OrderInput, split: str) -> pd.DataFrame:
        """Build the full 63-feature row using the exact Notebook 01 formulas."""
        row = dict(self.baselines[split])

        c_state = req.customer_state if req.customer_state in STATE_REGIONS else "SP"
        s_state = req.primary_seller_state if req.primary_seller_state in STATE_REGIONS else "SP"
        c_region = STATE_REGIONS[c_state]
        s_region = STATE_REGIONS[s_state]

        items = max(1, int(req.item_count))
        sellers = min(items, max(1, int(req.unique_seller_count)))
        price = float(req.total_price)
        freight = float(req.total_freight)
        weight = float(req.total_weight_g)
        dist = float(req.seller_customer_distance_km)
        est_days = float(req.estimated_delivery_days)
        ship_limit = float(req.seller_shipping_limit_days)
        total_payment = price + freight

        # Estimate realistic parcel dimensions/volume from weight (cube root scaling)
        est_volume_cm3 = max(500.0, weight * 7.5)
        side_cm = est_volume_cm3 ** (1.0 / 3.0)
        volumetric_weight_g = est_volume_cm3 / 6.0
        billable_weight_g = max(weight, volumetric_weight_g)

        avg_price = price / items
        avg_freight = freight / items
        avg_weight = weight / items
        max_price = avg_price if items == 1 else avg_price * 1.15
        max_weight = avg_weight if items == 1 else avg_weight * 1.15

        same_state = 1.0 if c_state == s_state else 0.0
        is_cross_region = 0.0 if c_region == s_region else 1.0
        est_transit_days = max(0.5, est_days - ship_limit)

        month = int(req.purchase_month)
        dow = int(req.purchase_dayofweek)
        hour = int(req.purchase_hour)

        row.update({
            "item_count": float(items),
            "unique_product_count": float(items),
            "unique_seller_count": float(sellers),
            "total_price": price,
            "avg_price": avg_price,
            "max_price": max_price,
            "total_freight": freight,
            "avg_freight": avg_freight,
            "price_per_item": avg_price,
            "freight_per_item": avg_freight,
            "freight_ratio": freight / (price + 1e-6),
            "freight_to_payment_ratio": freight / (total_payment + 1e-6),
            "total_weight_g": weight,
            "max_weight_g": max_weight,
            "avg_weight_g": avg_weight,
            "total_volume_cm3": est_volume_cm3,
            "volumetric_weight_g": volumetric_weight_g,
            "billable_weight_g": billable_weight_g,
            "max_product_length_cm": side_cm * 1.25,
            "max_product_height_cm": side_cm * 0.80,
            "max_product_width_cm": side_cm * 1.00,
            "is_heavy_package": 1.0 if weight >= 5000.0 else 0.0,
            "is_multi_item": 1.0 if items > 1 else 0.0,
            "is_multi_seller": 1.0 if sellers > 1 else 0.0,
            "payment_count": 1.0,
            "total_payment_value": total_payment,
            "max_payment_installments": float(req.max_payment_installments),
            "used_boleto": 1.0 if req.primary_payment_type == "boleto" else 0.0,
            "used_voucher": 1.0 if req.primary_payment_type == "voucher" else 0.0,
            "seller_customer_distance_km": dist,
            "same_state": same_state,
            "same_zip_region": 1.0 if (same_state == 1.0 and dist < 120.0) else 0.0,
            "is_cross_region": is_cross_region,
            "freight_per_km": freight / (dist + 1.0),
            "estimated_delivery_days": est_days,
            "seller_shipping_limit_days": ship_limit,
            "estimated_transit_days": est_transit_days,
            "distance_per_estimated_day": dist / max(est_days, 1.0),
            "purchase_month": float(month),
            "purchase_day": 15.0,
            "purchase_dayofweek": float(dow),
            "purchase_hour": float(hour),
            "is_weekend": 1.0 if dow >= 5 else 0.0,
            "is_month_end": 0.0,
            "is_holiday_season": 1.0 if month in (11, 12) else 0.0,
            "month_sin": math.sin(2.0 * math.pi * month / 12.0),
            "month_cos": math.cos(2.0 * math.pi * month / 12.0),
            "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
            "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
            "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
            "seller_historical_late_rate": float(req.seller_historical_late_rate),
            "route_historical_late_rate": float(req.route_historical_late_rate),
            "customer_state": c_state,
            "primary_seller_state": s_state,
            "customer_region": c_region,
            "seller_region": s_region,
            "primary_payment_type": req.primary_payment_type,
            "primary_product_category_grouped": req.primary_product_category_grouped,
        })

        return pd.DataFrame([row], columns=self.features)

    def explain_order(self, split: str, x_df: pd.DataFrame, prob: float) -> list[dict[str, Any]]:
        """Compute genuine per-order feature drivers (fast, real model attribution)."""
        pipe = self.models[split]
        model = pipe["model"]
        raw_row = x_df.iloc[0]

        if hasattr(model, "coef_"):
            # Exact linear log-odds contribution grouped back to original features
            X_trans = pipe["preprocess"].transform(x_df)
            coefs = model.coef_[0]
            vals = X_trans.iloc[0].to_numpy(dtype=float)
            names = list(X_trans.columns)

            grouped: dict[str, float] = {}
            for col_name, c, v in zip(names, coefs, vals):
                contrib = float(c * v)
                if col_name.startswith("num__"):
                    base_feat = col_name[5:]
                elif col_name.startswith("cat__"):
                    rest = col_name[5:]
                    base_feat = next((cf for cf in self.cat_features if rest.startswith(cf + "_")), rest)
                else:
                    base_feat = col_name
                grouped[base_feat] = grouped.get(base_feat, 0.0) + contrib

            # Exact log-odds contribution (matches SHAP LinearExplainer space)
            items = []
            for feat, log_delta in grouped.items():
                if abs(log_delta) < 0.02:
                    continue
                items.append({
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": self._format_raw_value(feat, raw_row.get(feat)),
                    "impact": round(log_delta, 2),
                    "unit": "log-odds",
                })
            items.sort(key=lambda d: abs(d["impact"]), reverse=True)
            return items[:8]

        # Tree ensemble (Random Forest): vectorized single-feature ablation vs training baseline
        candidate_groups = [
            ("route_historical_late_rate", ["route_historical_late_rate"]),
            ("seller_historical_late_rate", ["seller_historical_late_rate"]),
            ("estimated_delivery_days", ["estimated_delivery_days", "estimated_transit_days", "distance_per_estimated_day"]),
            ("seller_customer_distance_km", ["seller_customer_distance_km", "distance_per_estimated_day", "freight_per_km"]),
            ("purchase_month", ["purchase_month", "month_sin", "month_cos", "is_holiday_season"]),
            ("total_weight_g", ["total_weight_g", "max_weight_g", "avg_weight_g", "billable_weight_g", "volumetric_weight_g", "total_volume_cm3", "is_heavy_package"]),
            ("total_freight", ["total_freight", "avg_freight", "freight_per_item", "freight_ratio", "freight_per_km"]),
            ("total_price", ["total_price", "avg_price", "max_price", "price_per_item", "total_payment_value"]),
            ("customer_state", ["customer_state", "customer_region", "same_state", "is_cross_region"]),
            ("primary_seller_state", ["primary_seller_state", "seller_region", "same_state", "is_cross_region"]),
            ("seller_shipping_limit_days", ["seller_shipping_limit_days", "estimated_transit_days"]),
            ("primary_payment_type", ["primary_payment_type", "used_boleto", "used_voucher"]),
            ("item_count", ["item_count", "unique_product_count", "is_multi_item", "is_multi_seller", "unique_seller_count"]),
            ("primary_product_category_grouped", ["primary_product_category_grouped"]),
        ]

        baseline = self.baselines[split]
        base_dict = raw_row.to_dict()
        batch_rows = []
        for _, cols in candidate_groups:
            mutated = dict(base_dict)
            for c in cols:
                if c in baseline:
                    mutated[c] = baseline[c]
            batch_rows.append(mutated)

        batch_df = pd.DataFrame(batch_rows, columns=self.features)
        ablated_probs = pipe.predict_proba(batch_df)[:, 1]

        items = []
        for (lead_feat, _), p_without in zip(candidate_groups, ablated_probs):
            delta_pts = round((prob - float(p_without)) * 100.0, 2)
            if abs(delta_pts) < 0.05:
                continue
            items.append({
                "feature": lead_feat,
                "label": FEATURE_LABELS.get(lead_feat, lead_feat),
                "value": self._format_raw_value(lead_feat, raw_row.get(lead_feat)),
                "impact": delta_pts,
                "unit": "pts",
            })
        items.sort(key=lambda d: abs(d["impact"]), reverse=True)
        return items[:8]

    @staticmethod
    def _format_raw_value(feat: str, val: Any) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "N/A"
        if isinstance(val, str):
            return val.replace("_", " ")
        fval = float(val)
        if "rate" in feat or "ratio" in feat:
            return f"{fval * 100:.1f}%"
        if "distance" in feat and "day" not in feat:
            return f"{fval:,.0f} km"
        if "distance_per_estimated_day" in feat:
            return f"{fval:,.1f} km/d"
        if "weight" in feat:
            return f"{fval:,.0f} g"
        if "price" in feat or "freight" in feat or "payment_value" in feat:
            return f"R$ {fval:,.2f}"
        if "days" in feat:
            return f"{fval:.1f} d"
        if feat == "purchase_month":
            months = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            idx = int(round(fval))
            return months[idx] if 1 <= idx <= 12 else str(idx)
        if feat.startswith(("is_", "same_", "used_")):
            return "Yes" if fval >= 0.5 else "No"
        return f"{fval:,.2f}"

    def score_single(self, split: str, x_df: pd.DataFrame) -> dict[str, Any]:
        pipe = self.models[split]
        info = self.split_info[split]
        prob = float(pipe.predict_proba(x_df)[:, 1][0])
        threshold = info["threshold"]
        predicted_late = prob >= threshold
        margin_pts = round((prob - threshold) * 100.0, 2)
        return {
            "split": split,
            "model_name": info["model_name"],
            "probability": prob,
            "probability_pct": round(prob * 100.0, 2),
            "threshold": threshold,
            "threshold_pct": round(threshold * 100.0, 2),
            "predicted_late": predicted_late,
            "margin_pts": margin_pts,
        }


app = FastAPI(title="Olist Delivery Risk Workbench — Group 6")
state = WorkbenchState()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/bootstrap")
def get_bootstrap() -> dict[str, Any]:
    states_list = [
        {
            "code": code,
            "name": STATE_NAMES[code],
            "region": STATE_REGIONS[code],
            "lat": STATE_CENTROIDS[code][0],
            "lng": STATE_CENTROIDS[code][1],
        }
        for code in sorted(STATE_REGIONS.keys())
    ]
    return {
        "splits": state.split_info,
        "states": states_list,
        "categories": state.categories,
        "payment_types": ["credit_card", "boleto", "voucher", "debit_card"],
        "presets": PRESET_SCENARIOS,
        "test_counts": {k: len(v) for k, v in state.test_dfs.items()},
        "n_features": len(state.features),
    }


@app.get("/api/distance")
def calc_distance(seller_state: str, customer_state: str) -> dict[str, Any]:
    s = seller_state if seller_state in STATE_CENTROIDS else "SP"
    c = customer_state if customer_state in STATE_CENTROIDS else "SP"
    if s == c:
        km = 65.0
    else:
        lat1, lng1 = STATE_CENTROIDS[s]
        lat2, lng2 = STATE_CENTROIDS[c]
        km = round(haversine_km(lat1, lng1, lat2, lng2), 0)
    return {
        "distance_km": km,
        "seller_region": STATE_REGIONS[s],
        "customer_region": STATE_REGIONS[c],
        "same_state": s == c,
    }


@app.post("/api/predict")
def predict_order(req: OrderInput) -> dict[str, Any]:
    split = req.split if req.split in state.models else "Stratified"
    other_split = "Chronological" if split == "Stratified" else "Stratified"

    x_primary = state.synthesize_feature_row(req, split)
    x_other = state.synthesize_feature_row(req, other_split)

    primary_res = state.score_single(split, x_primary)
    other_res = state.score_single(other_split, x_other)
    drivers = state.explain_order(split, x_primary, primary_res["probability"])

    row0 = x_primary.iloc[0]
    derived = {
        "distance_per_estimated_day": f"{row0['distance_per_estimated_day']:.1f} km/day",
        "billable_weight_g": f"{row0['billable_weight_g']:,.0f} g",
        "estimated_transit_days": f"{row0['estimated_transit_days']:.1f} days",
        "freight_ratio": f"{row0['freight_ratio'] * 100:.1f}%",
        "corridor": f"{row0['seller_region']} -> {row0['customer_region']}",
        "holiday_flag": "Peak (Nov-Dec)" if row0["is_holiday_season"] >= 0.5 else "Regular",
    }

    return {
        "primary": primary_res,
        "comparison": other_res,
        "drivers": drivers,
        "derived": derived,
    }


@app.get("/api/test-order")
def get_test_order(
    split: str = Query(default="Stratified"),
    index: int | None = Query(default=None),
    mode: str = Query(default="exact"),
) -> dict[str, Any]:
    if split not in state.test_dfs:
        raise HTTPException(status_code=400, detail="Invalid split name.")

    df = state.test_dfs[split]
    scores = state.test_scores[split]
    thresh = state.split_info[split]["threshold"]
    y_true = df[state.target].to_numpy(dtype=int)
    y_pred = (scores >= thresh).astype(int)

    n = len(df)
    rng = np.random.default_rng()

    if mode == "exact" and index is not None:
        if not (0 <= index < n):
            raise HTTPException(status_code=400, detail=f"Index must be between 0 and {n - 1}.")
        idx = int(index)
    elif mode == "random":
        idx = int(rng.integers(0, n))
    elif mode == "predicted_late":
        pool = np.flatnonzero(y_pred == 1)
        idx = int(rng.choice(pool)) if len(pool) else 0
    elif mode == "actual_late":
        pool = np.flatnonzero(y_true == 1)
        idx = int(rng.choice(pool)) if len(pool) else 0
    elif mode == "true_positive":
        pool = np.flatnonzero((y_true == 1) & (y_pred == 1))
        idx = int(rng.choice(pool)) if len(pool) else 0
    elif mode == "borderline":
        pool = np.flatnonzero(np.abs(scores - thresh) <= 0.03)
        idx = int(rng.choice(pool)) if len(pool) else int(np.argmin(np.abs(scores - thresh)))
    else:
        idx = 0

    row = df.iloc[idx]
    x_df = df.iloc[[idx]][state.features]
    live_res = state.score_single(split, x_df)
    drivers = state.explain_order(split, x_df, live_res["probability"])

    def safe_num(v: Any, digits: int = 2) -> float | None:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return round(float(v), digits)

    actual_late = bool(int(row[state.target]) == 1)
    pred_late = live_res["predicted_late"]
    if actual_late and pred_late:
        outcome_tag = "True Positive"
    elif (not actual_late) and (not pred_late):
        outcome_tag = "True Negative"
    elif (not actual_late) and pred_late:
        outcome_tag = "False Positive"
    else:
        outcome_tag = "False Negative"

    manifest = {
        "index": idx,
        "order_id_short": str(row["order_id"])[:12].upper(),
        "purchase_timestamp": str(row["order_purchase_timestamp"])[:16],
        "seller_state": str(row["primary_seller_state"]),
        "customer_state": str(row["customer_state"]),
        "seller_region": str(row["seller_region"]),
        "customer_region": str(row["customer_region"]),
        "distance_km": safe_num(row["seller_customer_distance_km"], 1),
        "estimated_delivery_days": safe_num(row["estimated_delivery_days"], 1),
        "seller_shipping_limit_days": safe_num(row["seller_shipping_limit_days"], 1),
        "total_weight_g": safe_num(row["total_weight_g"], 0),
        "total_price": safe_num(row["total_price"], 2),
        "total_freight": safe_num(row["total_freight"], 2),
        "item_count": int(row["item_count"]),
        "payment_type": str(row["primary_payment_type"]).replace("_", " "),
        "category": str(row["primary_product_category_grouped"]).replace("_", " "),
        "seller_late_rate_pct": safe_num(row["seller_historical_late_rate"] * 100.0, 2),
        "route_late_rate_pct": safe_num(row["route_historical_late_rate"] * 100.0, 2),
    }

    return {
        "manifest": manifest,
        "prediction": live_res,
        "drivers": drivers,
        "ground_truth": {
            "actual_late": actual_late,
            "outcome_tag": outcome_tag,
        },
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    return state.tables


def main() -> None:
    import sys
    host = "127.0.0.1"
    port = 8050
    url = f"http://{host}:{port}"
    print(f"\n  Olist Delivery Risk Workbench (Group 6)")
    print(f"  Running live models on {url}\n", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
