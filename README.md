# Predicting Late E-Commerce Order Deliveries Using Machine Learning

**Course:** Machine Learning (Supervised by Dr. Ahmad Tarawneh) — Mutah University  
**Team:** Group 6  
- **Obada Salem Mousa Al-Khamayseh** (`120242222083`) — Team Lead, Data Preparation, Feature Engineering & Demo Workbench  
- **Muzaffar Hikmat Abdulhamid Al-Adayleh** (`120242222029`) — Exploratory Data Analysis & Visualizations  
- **Noor Al-Huda Tariq Sabri Al-Tarawneh** (`120232222147`) — Modeling, Tuning & Explainability (SHAP)  
- **Ashar Radwan Mohammad Qaraqe** (`420242222503`) — Final Report, Results Discussion & Presentation  

---

## Project Structure

```text
olist-delivery-ml/
├── data/                                    # 9 raw Brazilian Olist CSV datasets
├── notebooks/                               # Reproducible end-to-end Jupyter notebooks
│   ├── 01_data_prep_features.ipynb          # Obada: Merging, labeling, leakage audit, 63 features & splits
│   ├── 02_eda.ipynb                         # Muzaffar: EDA & 300 DPI visualizations
│   └── 03_modeling_evaluation.ipynb         # Noor Al-Huda: 7 models, imbalance handling, tuning & SHAP
├── outputs/
│   ├── processed/                           # orders_eda.parquet, 6 train/val/test parquets, feature_metadata.json
│   ├── models/                              # Saved winning pipelines (selected_*.joblib)
│   ├── figures/                             # 14 report-ready figures (eda_*.png, model_*.png)
│   ├── tables/                              # 13 exported summary & evaluation CSVs
│   └── demo_scores.json                     # Precomputed test-set scores loaded by demo server
├── report/                                  # Final submission report
│   ├── Final_Report_Group6.pdf              # Official PDF submission
│   └── Final_Report_Group6.docx             # Editable Word source
├── presentation/                            # Final defense slides & online web demo
│   ├── Presentation_Group6_Team_Defense.pptx # 14-slide team defense deck (with Arabic speaker notes)
│   ├── Group6_Interface_Online.html         # Standalone web demo (Test Set Audit + Benchmark Tables)
│   └── google_apps_script/                  # Google Apps Script wrappers (Code.gs, Code_GitHubFetch.gs)
├── app/                                     # Local offline FastAPI demo workbench
│   ├── demo_server.py
│   └── static/                              # index.html, styles.css, app.js
├── docs/                                    # Submitted abstract & team action plan
├── archive/                                 # Superseded versions & individual member drafts (backup)
│   ├── old_presentation/                    # Previous 8-slide deck
│   └── individual_drafts/                   # Individual data prep & EDA draft reports
├── run_demo.bat                             # One-click Windows launcher for the local demo
├── requirements.txt                         # Python dependencies
└── README.md
```

---

## Key Results Summary

- **Dataset:** `96,470` delivered orders (`8.11%` late — `7,826` late vs. `88,644` on-time), `63` leakage-free features (`57` numerical + `6` categorical).
- **Stratified Test Set (`14,471` orders) — Random Forest:** `PR-AUC = 0.3248` (4.00× baseline), `ROC-AUC = 0.8032`, `529 / 1,174` late orders detected (`Recall = 45.1%`).
- **Chronological Test Set (`14,471` orders) — Logistic Regression + SMOTE:** `PR-AUC = 0.1195` (1.81× baseline), `ROC-AUC = 0.6542`, `201 / 957` future late orders detected (`Recall = 21.0%`).

---

## Running the Interactive Demo

### Option 1 — Local Offline Workbench (Recommended for Live Defense)
Double-click **`run_demo.bat`** in the project root (or run manually):
```bash
python app/demo_server.py
```
Then open **http://127.0.0.1:8050** in your browser. It runs 100% offline using the saved `.joblib` pipelines and held-out test splits.

### Option 2 — Online Standalone Demo (Google Apps Script)
Open `presentation/Group6_Interface_Online.html` directly in any browser, or deploy it to [Google Apps Script](https://script.google.com/) using `presentation/google_apps_script/Code.gs` (pasting `Group6_Interface_Online.html` as `Index.html`) or `Code_GitHubFetch.gs`.

---

## Setup

```bash
git clone https://github.com/obadakhamayseh/olist-delivery-ml.git
cd olist-delivery-ml
pip install -r requirements.txt
```
