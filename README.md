# Stock Market Manipulation Detection

### Anomaly Detection, Sentiment Analysis & Explainable Risk Surveillance for Small-Cap Equities (Russell 2000)

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-orange)](https://scikit-learn.org)
[![FinBERT](https://img.shields.io/badge/FinBERT-ProsusAI-green)](https://huggingface.co/ProsusAI/finbert)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP%20%2F%20LIME-purple)](https://shap.readthedocs.io)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org)
[![Status](https://img.shields.io/badge/Status-V3%20Complete-brightgreen)](https://github.com/kotnala-harshit/stock-manipulation-detection)

---

## Problem

Market manipulation in small-cap equities is hard to catch. Compliance teams rely on slow, manual review of trading data, and rule-based alerting systems generate too many false positives to be useful. This framework replaces both with a continuous, evidence-based risk engine that is **explainable by design** — every alert carries a driver tag and a SHAP or LIME explanation a compliance officer or trader can act on.

**Dataset:** 467,799 end-of-day trading records across 1,881 Russell 2000 tickers, full 2024 calendar year.

---

## What It Does (V3 Pipeline)

A full analytics pipeline from raw CSV to decision-ready, role-segmented risk console — built through the Data Value Map (Acquire → Integrate → Analyse → Deliver):

### Acquire
- 467,799 OHLCV records via Yahoo Finance (Russell 2000, 2024)
- SEC EDGAR 8-K filings for FinBERT sentiment analysis (Alpha Vantage cross-check)

### Integrate
- **Ingestion Shield** — regex-sanitised pipeline with telemetry logs and mandatory-field enforcement
- **Feature Engineering** — median imputation, Z-score standardisation across 4 signal features: `Close Change %`, `Volume Change %`, `Volatility %`, `CP-MA20%`
- **Distribution Diagnostics** — proves non-normality (Volume Change % skewness = 354.71, kurtosis = 156,856.32) to justify non-parametric modelling; normalisation explicitly rejected
- **FinBERT Sentiment** — ProsusAI/finbert applied to SEC EDGAR 8-K filings; sentiment score merged at ticker level

### Analyse
- **Isolation Forest** — contamination = 0.05, continuous 0–100 risk scoring, F1-optimised threshold (threshold = 60)
- **Composite Risk Score** — Final Score = (0.80 × Isolation Forest) + (0.20 × FinBERT Sentiment) + 5 pts if overnight sentiment flip detected
- **Risk Tier Classification** — CRITICAL ≥60 / MEDIUM ≥39 / LOW <39
- **Explainability Layer (tier-dependent)**:
  - Compliance tier (60–85): SHAP TreeExplainer — auditable feature attribution, 10–30s per alert
  - Trader tier (85+): LIME — local interpretable approximations, 1–2s per alert
  - Driver tags: `VOLUME_LIQUIDITY_INJECTION` / `PRICE_VELOCITY_DISLOCATION` / `SYSTEMIC_VOLATILITY_SHOCK` / `SENTIMENT_DETERIORATION` / `SENTIMENT_FLIP_DETECTED`
- **Price Forecasting** — Random Forest per-ticker forecasts at 7-day, 28-day, 3-month, and 6-month horizons

### Deliver
- **3 role-segmented Power BI dashboards**: Compliance (alert queue, F1/precision/recall, Top 10 Riskiest Tickers), Executive (headline KPIs, SDG alignment), Trader (risk thresholds, volume-vs-risk scatter, multi-horizon forecasts)
- **AAMI Live Validation**: anomaly day score = 86.32 vs normal day score = 0.00
- **BZAI Alert Console Example**: BZAI scored CRITICAL with +5,532.12% volume change — a textbook `VOLUME_LIQUIDITY_INJECTION` event invisible to any threshold-based approach

---

## Results

### Model Performance

| Metric    | Value  |
|-----------|--------|
| F1 Score  | 0.7579 |
| Precision | 0.75   |
| Recall    | 0.77   |
| Threshold | 60     |
| Contamination | 5% |

### Risk Distribution

| Tier              | Count     | % of Total |
|-------------------|-----------|------------|
| Low Risk          | 442,691   | 94.6%      |
| Medium Risk       | 17,447    | 3.7%       |
| **Critical Risk** | **7,661** | **1.6%**   |

**Model selection rationale:** Isolation Forest chosen over parametric Z-score (assumes normality — rejected by skewness/kurtosis proof), Local Outlier Factor (computationally prohibitive at 467,799-record scale), One-Class SVM (sensitive to extreme volume values), DBSCAN (binary only, no continuous score), and supervised XGBoost (no labelled manipulation dataset exists for Russell 2000).

> **FinBERT coverage note:** FinBERT currently covers 50 tickers (150 curated SEC EDGAR 8-K sentences). For the remaining ~97.5% of the Russell 2000, the composite score effectively reduces to the Isolation Forest signal. The 80/20 weighting will increase as the sentiment corpus expands.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | `yfinance`, `pandas`, `NumPy` |
| ML | `scikit-learn` (Isolation Forest, Random Forest) |
| NLP / Sentiment | `transformers` (ProsusAI/finbert), `torch` |
| Explainability | `shap`, `lime` |
| Visualisation | `matplotlib`, `seaborn`, `ipywidgets` |
| Automation | SSIS (Package.dtsx) — zero-touch ETL pipeline |
| Dashboards | Power BI (3 role-segmented dashboards) |
| Environment | `Jupyter`, `Python 3.10+` |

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

> FinBERT requires `torch` and `transformers`. Install PyTorch first if not already present: https://pytorch.org/get-started

### 3. Get the dataset

The dataset (`Latest_6611_Dataset.csv`) is ~95 MB and not tracked in the repo.

**Download here:**
> [Russell 2000 Dataset — Google Drive](https://drive.google.com/file/d/1E7fIVX3Oj_NMUylCYLwg5mDEEq2d5wKL/view?usp=drive_link)

Place the file in the `data/` folder:

```
data/Latest_6611_Dataset.csv
```

### 4. Run the notebooks

```bash
# Full V3 integrated pipeline (Isolation Forest + FinBERT + SHAP/LIME)
jupyter notebook notebooks/IS6611_Group9_V3_Integrated_Risk_Sentiment_Pipeline.ipynb

# Sentiment-only pipeline (FinBERT on SEC EDGAR 8-K)
jupyter notebook notebooks/IS6611_Group9_V3_Sentiment_Pipeline.ipynb
```

Update the file path in Cell 1 to point to `data/Latest_6611_Dataset.csv`.

---

## Repo Structure

```
stock-manipulation-detection/
├── notebooks/
│   ├── IS6611_Group9_V3_Integrated_Risk_Sentiment_Pipeline.ipynb  # Full V3 pipeline
│   └── IS6611_Group9_V3_Sentiment_Pipeline.ipynb                  # FinBERT sentiment module
├── data/
│   └── .gitkeep                    # Dataset goes here (not tracked)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Version History

| Version | Status        | Key Additions                                                                                    |
|---------|---------------|--------------------------------------------------------------------------------------------------|
| V1      | ✅ Complete   | Rule-based prototype — pattern matching on price and volume signals                              |
| V2      | ✅ Complete   | Isolation Forest, F1-optimised thresholds, interactive alert console, price forecasting          |
| V3      | ✅ Complete   | FinBERT sentiment (SEC EDGAR 8-K), SHAP/LIME explainability, SSIS zero-touch automation, Power BI dashboards |

---

## Academic Context

Developed as part of **IS6611 — Applied Research in Business Analytics**, MSc Business Analytics, University College Cork (2025–26).

**Team:** Group 9 | **My role:** Team Lead, idea originator, data pipeline architecture, Isolation Forest modelling, FinBERT integration, SHAP/LIME explainability layer, F1 threshold optimisation, SSIS automation, Power BI delivery.

**Industry mentor:** Mahima Rao K., Data Scientist, Deloitte.

---

## SDG Alignment

**SDG 16** (Peace, Justice & Strong Institutions) — immutable evidence trails enable prosecution-ready regulatory documentation · **SDG 8** (Decent Work & Economic Growth) — genuine price discovery before retail capital is destroyed · **SDG 9** (Industry, Innovation & Infrastructure) — SSIS/Azure-ready pipeline scalable to full US equity universe with a single configuration change
