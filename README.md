# Stock Market Manipulation Detection
### Anomaly Detection & Risk Surveillance for Small-Cap Equities (Russell 2000)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Status](https://img.shields.io/badge/Status-V2%20Complete%20%7C%20V3%20In%20Development-green)

---

## Problem

Market manipulation in small-cap equities is hard to catch. Compliance teams rely on slow, manual review of trading data, and rule-based alerting systems generate too many false positives to be useful. This framework replaces both with a continuous, evidence-based risk engine.

**Dataset:** 467,000+ end-of-day trading records from the Russell 2000 index (2024).

---

## What It Does

A full analytics pipeline from raw CSV to decision-ready risk console:

1. **Ingestion Shield** — regex-sanitised data pipeline with telemetry logs and mandatory-field enforcement
2. **Feature Engineering** — median imputation, Z-score standardisation across 4 signal features (Close Change %, Volume Change %, Volatility %, CP-MA20%)
3. **Distribution Diagnostics** — proves non-normality (skewness up to 215.74, kurtosis up to 48,789) to justify non-parametric modelling
4. **Isolation Forest Engine** — 5% contamination rate, continuous 0–100 risk scoring, F1-optimised threshold tuner
5. **Risk Tier Classification** — 442,691 Low | 17,447 Medium | 7,661 Critical
6. **Explainability Layer** — labels each alert with a driver tag (VOLUME_LIQUIDITY_INJECTION / PRICE_VELOCITY_DISLOCATION / SYSTEMIC_VOLATILITY_SHOCK)
7. **Live Alert Console** — top 50 most recent critical alerts, styled HTML dashboard via ipywidgets
8. **Price Forecasting** — Random Forest per-ticker forecasts at 7-day, 28-day, 3-month, and 6-month horizons with interactive dropdown UI

---

## Results

| Tier | Count | % of Total |
|------|-------|------------|
| Low Risk | 442,691 | 94.2% |
| Medium Risk | 17,447 | 3.7% |
| **Critical Risk** | **7,661** | **1.6%** |

Model selection rationale: Isolation Forest was chosen over parametric Z-score (assumes normality — rejected by skewness/kurtosis proof) and K-Means (assumes spherical clusters — distorted by extreme values).

---

## Tech Stack

`Python` `pandas` `scikit-learn` `NumPy` `ipywidgets` `matplotlib` `scipy` `Jupyter`

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/kotnala-harshit/stock-manipulation-detection.git
cd stock-manipulation-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get the dataset
The dataset (`Latest_6611_Dataset.csv`) is ~95MB and not included in the repo.

**Option A — Download directly:**
> [Russell 2000 Dataset — Google Drive](https://drive.google.com/file/d/1E7fIVX3Oj_NMUylCYLwg5mDEEq2d5wKL/view?usp=drive_link)
> *(Upload to Google Drive and paste the link here)*

Place the file in the `data/` folder:
```
data/Latest_6611_Dataset.csv
```

### 4. Run the notebook
```bash
jupyter notebook notebooks/stock_manipulation_detection.ipynb
```
Update the file path in Cell 1 to point to `data/Latest_6611_Dataset.csv`.

---

## Repo Structure

```
stock-manipulation-detection/
├── notebooks/
│   └── stock_manipulation_detection.ipynb   # Full pipeline
├── data/
│   └── .gitkeep                             # Dataset goes here (not tracked)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Version Roadmap

| Version | Status | Key Features |
|---------|--------|-------------|
| V1 | ✅ Complete | Prototype pipeline, basic anomaly detection |
| V2 | ✅ Complete | Full pipeline, F1-optimised thresholds, interactive console, price forecasting |
| V3 | 🔨 In Development | FinBERT sentiment analysis, XGBoost supervised classification, Explainable AI, real-time streaming |

---

## Academic Context

Developed as part of **IS6611 — Applied Research in Business Analytics**, MSc Business Analytics, University College Cork.
This is a group research project. My contributions: data pipeline architecture, Isolation Forest modelling, risk scoring system, F1 threshold optimisation, and explainability layer.

---

## SDG Alignment

SDG 8 (Decent Work) · SDG 10 (Reduced Inequalities) · SDG 16 (Peace, Justice and Strong Institutions) · SDG 17 (Partnerships for the Goals)
