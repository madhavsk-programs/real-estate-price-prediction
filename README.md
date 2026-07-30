# Gurgaon Real Estate Analytics

### An end-to-end data science pipeline for residential property price prediction, analytics, and recommendations

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-EB0028)
![R²](https://img.shields.io/badge/R²-0.9024-brightgreen)

**Domain:** Residential real estate, Gurgaon, Haryana, India

---

## Overview

A complete data science pipeline built on **~4,000 scraped residential property listings**
(flats + independent houses/villas) from Gurgaon, sourced from 99acres.com. Raw scraped CSVs
are carried through cleaning, merging, feature engineering, outlier treatment, missing-value
imputation, feature selection, model selection, and hyperparameter tuning — with **every stage
persisted as its own versioned CSV**, so any step in the pipeline is independently reproducible.

The project delivers three distinct data products:

| # | Module | Purpose | Core Technique |
|---|---|---|---|
| 1 | **Price Predictor** | Predicts sale price (₹ Crores) from property attributes | Random Forest / XGBoost / Extra Trees on a log-transformed target |
| 2 | **Analytics / Insights Module** | Explains *why* a price is what it is — geo + visual analytics on sectors | OLS/Ridge coefficient interpretation, Plotly geo-maps, word clouds |
| 3 | **Recommender System** | Recommends similar apartment projects to a user | 3 independent cosine-similarity matrices (TF-IDF + one-hot + geo-distance), weighted-blended |

**Best model:** Random Forest Regressor in an sklearn `Pipeline` with target-encoded `sector` —
**R² ≈ 0.9024** (10-fold CV), **MAE ≈ 0.4536 Crores** (~₹45 lakh) on held-out test data.

---

## Table of Contents

- [Pipeline](#pipeline)
- [Notebooks](#notebooks-17-total-in-pipeline-order)
- [Model Selection Results](#model-selection-results)
- [Recommender System](#recommender-system)
- [Tech Stack](#tech-stack)
- [Data](#data)
- [Key Techniques Demonstrated](#key-techniques-demonstrated)
- [Getting Started](#getting-started)

---

## Pipeline

```
Raw scraped CSVs (flats.csv, houses.csv, appartments.csv, latlong.csv)
        │
        ▼
  Base Cleaning  ──►  Merge  ──►  Sector Normalisation
        │
        ▼
  Feature Engineering  (area extraction, room flags, furnishing clusters, luxury score)
        │
        ▼
  EDA  (univariate · multivariate · automated profiling)
        │
        ▼
  Outlier Treatment  (IQR + domain rules)
        │
        ▼
  Missing Value Imputation  (ratio-based + mode-based)
        │
        ▼
  Feature Selection  (8-technique importance ensemble)
        │
        ▼
  Model Selection  (11 algorithms × 4 encoding strategies = 44 experiments)
        │
        ▼
  Hyperparameter Tuning  ──►  Final Model Export
```

## Notebooks (17 total, in pipeline order)

| # | Notebook | Role |
|---|---|---|
| 1 | `data-preprocessing-flats.ipynb` | Clean the raw flats dataset |
| 2 | `data-preprocessing-houses.ipynb` | Clean the raw houses dataset |
| 3 | `merge-flats-and-house.ipynb` | Concatenate + shuffle both into one dataset |
| 4 | `data-preprocessing-level-2.ipynb` | Derive & normalise the `sector` column; drop free-text columns |
| 5 | `eda-univariate-analysis.ipynb` | Column-by-column distribution analysis |
| 6 | `eda-multivariate-analysis.ipynb` | Relationships between features and price |
| 7 | `eda-pandas-profiling.ipynb` | Auto-generated profiling report |
| 8 | `feature-engineering.ipynb` | Area extraction, room flags, furnishing clusters, luxury score |
| 9 | `outlier-treatment.ipynb` | IQR + domain-rule outlier detection & correction |
| 10 | `missing-value-imputation.ipynb` | Ratio-based + mode-based imputation |
| 11 | `feature-selection-and-feature-engineering.ipynb` | Quick correlation scan |
| 12 | `feature-selection.ipynb` | 8-technique feature importance ensemble → drop weak features |
| 13 | `baseline model.ipynb` | First end-to-end model (OHE + SVR) as a benchmark |
| 14 | `model-selection.ipynb` | 11 algorithms × 4 encoding strategies + GridSearchCV + export |
| 15 | `insights-module.ipynb` | Interpretable Ridge/OLS model for "what drives price" |
| 16 | `data-visualization.ipynb` | Geo-map, word cloud, interactive charts |
| 17 | `recommender-system.ipynb` | Three-signal content-based recommender |

---

## Model Selection Results

**Design:** a reusable `scorer(model_name, model)` function builds a `Pipeline`, runs 10-fold CV
for R², does an 80/20 split, fits, predicts, reverses the log transform (`np.expm1`), and reports
**MAE in real Crores**. Run across **11 algorithms** × **4 encoding strategies** = **44 experiments**.

### Strategy D — Target Encoding on `sector` (winner)
`ce.TargetEncoder()` on `sector` + `OneHotEncoder` on `agePossession` + `OrdinalEncoder` on the rest.

| Model | R² | MAE (Cr) |
|---|:---:|:---:|
| **Random Forest** | 0.9005 | **0.4536** |
| Extra Trees | **0.9023** | 0.4572 |
| XGBoost | 0.9006 | 0.4834 |
| Gradient Boosting | 0.8891 | 0.5094 |
| Decision Tree | 0.8307 | 0.5438 |
| MLP (Neural Net) | 0.8529 | 0.6297 |
| AdaBoost | 0.8200 | 0.6815 |
| Linear Regression | 0.8295 | 0.7130 |
| Ridge | 0.8295 | 0.7135 |
| SVR | 0.7829 | 0.8189 |
| LASSO | 0.0594 | 1.5289 |

### Other encoding strategies tested
| Strategy | Best model | Best R² | Best MAE (Cr) |
|---|---|:---:|:---:|
| Ordinal Encoding | XGBoost | 0.8917 | 0.5113 |
| One-Hot Encoding | Extra Trees | 0.8950 | 0.4667 |
| One-Hot + PCA (95% variance) | Random Forest | 0.7629 | 0.6538 |
| **Target Encoding (winner)** | **Extra Trees / Random Forest** | **0.9023** | **0.4536** |

PCA notably *destroyed* the sparse one-hot structure — a clear negative result, documented rather
than hidden. Target encoding on the high-cardinality `sector` column (104 levels) is what produced
the winning model.

---

## Recommender System

Three independent similarity signals, weighted-blended into a single recommendation score:

| Signal | Basis | Method |
|---|---|---|
| `cosine_sim1` | Facilities (text similarity) | TF-IDF vectorization |
| `cosine_sim2` | Price & configuration | One-hot encoded numeric features |
| `cosine_sim3` | Location advantages | Geographic proximity |

---

## Tech Stack

| Layer | Libraries |
|---|---|
| **Data** | pandas, NumPy, re, ast, json |
| **Visualization** | Matplotlib, Seaborn, Plotly Express, WordCloud, pandas-profiling |
| **ML — scikit-learn** | Pipeline, ColumnTransformer, StandardScaler, OneHotEncoder, OrdinalEncoder, RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor, MLPRegressor, SVR, KMeans, PCA, RFE, TfidfVectorizer |
| **ML — third-party** | XGBoost, category_encoders (Target Encoding), SHAP (feature attribution), statsmodels (OLS regression summary) |
| **Persistence** | pickle (trained pipeline, feature dataframe export) |

---

## Data

- **Source:** 99acres.com property listings (Gurgaon) — visible in the `link` column of raw files
- **Sector coordinates:** collected separately into `latlong.csv`
- **Scale:** ~4,000 raw listings (3,017 flats + 1,044 houses), narrowing to 3,554 rows after
  cleaning, outlier treatment, and imputation
- **Note:** the scraping code itself is not part of this repository — only the scraped output CSVs

### Data files (13 CSVs, pipeline stages)
| Stage | File | Rows × Cols |
|---|---|---|
| Raw | `flats.csv`, `houses.csv`, `appartments.csv`, `latlong.csv` | 3,017 / 1,044 / 247 / 129 |
| Stage 1 — Cleaned | `flats_cleaned.csv`, `house_cleaned.csv` | 2,997 × 20 / 964 × 20 |
| Stage 2 — Merged | `gurgaon_properties.csv` | 3,961 × 20 |
| Stage 3 — Sector normalised | `gurgaon_properties_cleaned_v1.csv` | 3,803 × 17 |
| Stage 4 — Feature engineered | `gurgaon_properties_cleaned_v2.csv` | 3,803 × 23 |
| Stage 5 — Outlier treated | `gurgaon_properties_outlier_treated.csv` | 3,555 × 24 |
| Stage 6 — Imputed | `gurgaon_properties_missing_value_imputation.csv` | 3,554 × 18 |
| Stage 7 — Final (modelling dataset) | `gurgaon_properties_post_feature_selection_v2.csv` | 3,554 × 13 |

---

## Key Techniques Demonstrated

- Full reproducible pipeline with versioned intermediate outputs at every stage
- 8-technique feature importance ensemble for feature selection (including SHAP)
- Systematic 44-experiment model comparison across encoding strategies — including a
  documented **negative result** (PCA degrading performance)
- Target encoding for high-cardinality categorical features (104-level `sector` column)
- 3-signal weighted-blend recommender system combining text, numeric, and geographic similarity
- Interpretable modelling (OLS/Ridge) alongside black-box modelling (Random Forest/XGBoost) —
  prediction accuracy and explainability treated as separate, both-necessary goals

---

## Getting Started

```bash
git clone https://github.com/<your-username>/gurgaon-real-estate-price-prediction.git
cd gurgaon-real-estate-price-prediction
pip install pandas numpy scikit-learn xgboost category_encoders shap statsmodels \
            matplotlib seaborn plotly wordcloud pandas-profiling jupyter
jupyter notebook
```

Run notebooks in the pipeline order listed above — each stage reads the previous stage's output
CSV, so notebooks are not designed to be run out of order on a fresh clone (intermediate CSVs
from prior runs are already included in the repo).

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for the full technical writeup: complete schema
walkthrough, stage-by-stage pipeline details, and identified gaps/next steps.
