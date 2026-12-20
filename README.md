# Predicting Late E-Commerce Order Deliveries Using Machine Learning

**Course:** Machine Learning  
**Team:** Group 6  
- **Obada Salem Mousa Al-Khamayseh** (`120242222083`) — Team Lead, Data Preparation & Feature Engineering  
- **Muzaffar Hikmat Abdulhamid Al-Adayleh** (`120242222029`) — Exploratory Data Analysis & Visualizations  
- **Noor Al-Huda Tariq Sabri Al-Tarawneh** (`120232222147`) — Modeling, Tuning & Explainability  
- **Ashar Radwan Mohammad Qaraqe** (`420242222503`) — Final Report, Results Discussion & Presentation  

---

## Project Structure

```text
olist-delivery-ml/
├── data/                              # Raw 9 Olist CSV datasets
├── docs/                              # Submitted Abstract (PDF/DOCX) & Team Action Plan
├── notebooks/
│   ├── 01_data_prep_features.ipynb    # [DONE] Obada: Merging, labeling, leakage audit, FE & splits
│   ├── 02_eda.ipynb                   # [TODO] Muzaffar: EDA & high-res figures
│   └── 03_modeling_evaluation.ipynb   # [TODO] Noor Al-Huda: 6 models, imbalance handling & SHAP
├── outputs/
│   ├── processed/
│   │   ├── orders_eda.parquet         # Full 96,470 labeled orders + engineered features (for EDA)
│   │   ├── train.parquet              # Chronological Train (70% — 67,529 rows)
│   │   ├── val.parquet                # Chronological Validation (15% — 14,470 rows)
│   │   ├── test.parquet               # Chronological Test (15% — 14,471 rows)
│   │   ├── stratified_train.parquet   # Stratified Train (70% — 67,529 rows)
│   │   ├── stratified_val.parquet     # Stratified Validation (15% — 14,470 rows)
│   │   ├── stratified_test.parquet    # Stratified Test (15% — 14,471 rows)
│   │   └── feature_metadata.json      # Feature lists, leakage exclusions & split stats
│   ├── figures/                       # Report-ready figures (300 DPI): eda_*.png, model_*.png
│   └── tables/
│       └── dataset_summary.csv        # Filtering funnel & split summary table
├── report/
│   ├── Obada_Data_Prep_Documentation.docx  # [DONE] Obada's Methodology & FE documentation
│   └── Obada_Data_Prep_Documentation.md
├── presentation/                      # Discussion Slides (.pptx)
└── requirements.txt                   # Python dependencies
```

---

## Getting Started (For Team Members)

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/obadakhamayseh/olist-delivery-ml.git
cd olist-delivery-ml
pip install -r requirements.txt
```

### 2. Where Each Member Works (No Merge Conflicts!)

- **Muzaffar (`02_eda.ipynb`):**
  - Load `outputs/processed/orders_eda.parquet` directly.
  - Create `notebooks/02_eda.ipynb` and save all figures to `outputs/figures/eda_*.png` (300 DPI).
- **Noor Al-Huda (`03_modeling_evaluation.ipynb`):**
  - Read `outputs/processed/feature_metadata.json` (`57` numerical + `6` categorical = `63` clean features, zero leakage).
  - Load `train.parquet`, `val.parquet`, `test.parquet` (Chronological) and `stratified_*.parquet` (Stratified).
  - Create `notebooks/03_modeling_evaluation.ipynb`, save comparison tables to `outputs/tables/`, and plots/SHAP to `outputs/figures/model_*.png`.
- **Ashar (`report/` & `presentation/`):**
  - Start from `report/Obada_Data_Prep_Documentation.docx` and `outputs/tables/dataset_summary.csv`.
  - Save the combined report as `report/Final_Report_Group6.docx` & `.pdf`, and slides as `presentation/Presentation_Group6.pptx`.

### 3. Pushing Your Changes
```bash
git pull origin main
git add .
git commit -m "Add EDA notebook and figures"   # use a clear message for your part
git push origin main
```
