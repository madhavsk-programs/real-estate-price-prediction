# Gurgaon Real Estate Analytics — Detailed Project Report

**Project location:** `C:\Real_estate_project`
**Domain:** Residential real estate (Gurgaon, Haryana, India)
**Type:** End-to-end Data Science / Machine Learning project (Jupyter-notebook based)
**Report generated:** 2026-07-31

---

## 1. Executive Summary

This project is a complete, end-to-end data science pipeline built on ~4,000 scraped residential
property listings (flats + independent houses/villas) from Gurgaon, sourced from 99acres.com.

It delivers **three distinct data products**:

| # | Module | Purpose | Core technique |
|---|--------|---------|----------------|
| 1 | **Price Predictor** | Predict the sale price (in ₹ Crores) of a property from its attributes | Regression (Random Forest / XGBoost / Extra Trees) on log-transformed target |
| 2 | **Analytics / Insights Module** | Explain *why* a price is what it is; geo + visual analytics on sectors | OLS / Ridge coefficient interpretation, Plotly geo-maps, word clouds |
| 3 | **Recommender System** | Recommend similar apartment projects to a user | 3 independent cosine-similarity matrices (TF-IDF + one-hot + geo-distance), weighted-blended |

The pipeline moves raw scraped HTML-derived CSVs through **cleaning → merging → feature engineering
→ outlier treatment → missing-value imputation → feature selection → model selection →
hyperparameter tuning → model export**, with each stage persisted as its own versioned CSV so any
step is reproducible in isolation.

**Best model achieved:** Random Forest Regressor inside an sklearn `Pipeline` with
Target-Encoded `sector`, **R² ≈ 0.9024** (10-fold CV) and **MAE ≈ 0.4536 Crores** (~₹45 lakh) on the
held-out test set.

---

## 2. Complete Technology Stack

### 2.1 Language & Runtime
| Component | Detail |
|-----------|--------|
| **Language** | Python 3.x |
| **Environment** | Jupyter Notebook / JupyterLab (`.ipynb`, with `.ipynb_checkpoints/` present) |
| **OS during development** | Windows |

### 2.2 Core Data Stack
| Library | Where it's used | What it does here |
|---------|-----------------|-------------------|
| **pandas** | Every notebook | All dataframe I/O, cleaning, `merge`, `concat`, `groupby`, `pivot_table`, `crosstab`, `get_dummies`, `update()`-based partial-frame writes |
| **NumPy** | Every notebook | `np.log1p` / `np.expm1` target transform, NaN handling, array math |
| **re (regex)** | Preprocessing + feature engineering | Stripping `★` ratings from society names, extracting `Super Built up area`, `Carpet area`, `Plot area`, floor numbers, sector numbers |
| **ast** | Feature engineering, viz, recommender | `literal_eval` to parse stringified Python lists in `features`, `LocationAdvantages` |
| **json** | Recommender | Parsing the `PriceDetails` nested JSON-ish column |
| **pickle** | Model export, viz | Serialising the trained pipeline, the feature dataframe, and the word-cloud text |

### 2.3 Visualization Stack
| Library | Used for |
|---------|----------|
| **Matplotlib** | Base plotting, subplots, elbow-method curves, pie-chart grids |
| **Seaborn** | `distplot`/`histplot`, `boxplot`, `barplot`, `scatterplot`, `heatmap`, `pairplot`, crosstab & pivot heatmaps |
| **Plotly Express** | Interactive: `scatter_mapbox` (geo map of Gurgaon sectors), `scatter`, `pie`, `box`, `sunburst` |
| **WordCloud** | Word cloud of property amenities/features text |
| **pandas-profiling** (`ProfileReport`) | Automated full EDA report → `output_report.html` (6.7 MB) |

### 2.4 Machine Learning Stack — scikit-learn
| Module | Classes used |
|--------|--------------|
| `sklearn.pipeline` | `Pipeline` |
| `sklearn.compose` | `ColumnTransformer` |
| `sklearn.preprocessing` | `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `MultiLabelBinarizer` |
| `sklearn.model_selection` | `train_test_split`, `KFold`, `cross_val_score`, `GridSearchCV` |
| `sklearn.linear_model` | `LinearRegression`, `Ridge`, `Lasso` |
| `sklearn.svm` | `SVR` (RBF kernel) |
| `sklearn.tree` | `DecisionTreeRegressor` |
| `sklearn.ensemble` | `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `AdaBoostRegressor` |
| `sklearn.neural_network` | `MLPRegressor` |
| `sklearn.cluster` | `KMeans` (k-means++, elbow method) |
| `sklearn.decomposition` | `PCA` (`n_components=0.95`) |
| `sklearn.feature_selection` | `RFE` |
| `sklearn.inspection` | `permutation_importance` |
| `sklearn.feature_extraction.text` | `TfidfVectorizer` |
| `sklearn.metrics` | `mean_absolute_error` |
| `sklearn.metrics.pairwise` | `cosine_similarity` |

### 2.5 Third-party ML / Stats Libraries
| Library | Purpose |
|---------|---------|
| **XGBoost** (`XGBRegressor`) | Gradient-boosted trees — one of the top-3 performers |
| **category_encoders** (`ce.TargetEncoder`) | Target/mean encoding of the high-cardinality `sector` column (104 levels) — this is what produced the winning model |
| **SHAP** (`shap.TreeExplainer`) | Model-agnostic feature attribution, used as one of 8 feature-importance techniques |
| **statsmodels** (`sm.OLS`) | Full regression summary (p-values, R², coefficient CIs) for the interpretability/insights module |

### 2.6 Data Source
- **99acres.com** property listings (Gurgaon) — evident from the `link` column, e.g.
  `https://www.99acres.com/2-bhk-bedroom-apartment-flat-for-sale-in-krishna-colony-gurgaon-...-spid-C68850746`
- Sector latitude/longitude collected separately into `latlong.csv`.
- *Note:* the scraping code itself is **not** part of this repository — only the scraped output CSVs.

---

## 3. File Inventory

### 3.1 Notebooks (17 total) — in pipeline order

| Order | Notebook | Role |
|-------|----------|------|
| 1 | `data-preprocessing-flats.ipynb` | Clean the raw flats dataset |
| 2 | `data-preprocessing-houses.ipynb` | Clean the raw houses dataset |
| 3 | `merge-flats-and-house.ipynb` | Concatenate + shuffle both into one dataset |
| 4 | `data-preprocessing-level-2.ipynb` | Derive & normalise the `sector` column; drop free-text cols |
| 5 | `eda-univariate-analysis.ipynb` | Column-by-column distribution analysis (111 cells) |
| 6 | `eda-multivariate-analysis.ipynb` | Relationships between features and price |
| 7 | `eda-pandas-profiling.ipynb` | Auto-generated profiling report |
| 8 | `feature-engineering.ipynb` | Area extraction, room flags, furnishing clusters, luxury score |
| 9 | `outlier-treatment.ipynb` | IQR + domain-rule outlier detection & correction |
| 10 | `missing-value-imputation.ipynb` | Ratio-based + mode-based imputation |
| 11 | `feature-selection-and-feature-engineering.ipynb` | Quick correlation scan (short scratch notebook) |
| 12 | `feature-selection.ipynb` | 8-technique feature importance ensemble → drop weak features |
| 13 | `baseline model.ipynb` | First end-to-end model (OHE + SVR) as a benchmark |
| 14 | `model-selection.ipynb` | 11 algorithms × 4 encoding strategies + GridSearchCV + export |
| 15 | `insights-module.ipynb` | Interpretable Ridge/OLS model for "what drives price" |
| 16 | `data-visualization.ipynb` | Geo-map, word cloud, interactive charts for the app layer |
| 17 | `recommender-system.ipynb` | Three-signal content-based recommender |

### 3.2 Data files (13 CSVs)

| File | Rows × Cols | Size | Stage |
|------|-------------|------|-------|
| `flats.csv` | 3,017 × 20 | 5.72 MB | **Raw** — scraped flats |
| `houses.csv` | 1,044 × 21 | 2.00 MB | **Raw** — scraped houses/villas |
| `appartments.csv` | 247 × 7 | 0.27 MB | **Raw** — society/project-level data (facilities, price bands, nearby locations) |
| `latlong.csv` | 129 × 2 | 0.005 MB | **Raw** — sector → `"28.4738° N, 77.0107° E"` coordinates |
| `flats_cleaned.csv` | 2,997 × 20 | 5.15 MB | Stage 1 output |
| `house_cleaned.csv` | 964 × 20 | 1.67 MB | Stage 1 output |
| `gurgaon_properties.csv` | 3,961 × 20 | 6.82 MB | Stage 2 — merged & shuffled |
| `gurgaon_properties_cleaned_v1.csv` | 3,803 × 17 | 3.84 MB | Stage 3 — sector normalised |
| `gurgaon_properties_cleaned_v2.csv` | 3,803 × 23 | 0.63 MB | Stage 4 — feature engineered |
| `gurgaon_properties_outlier_treated.csv` | 3,555 × 24 | 0.69 MB | Stage 5 |
| `gurgaon_properties_missing_value_imputation.csv` | 3,554 × 18 | 0.40 MB | Stage 6 |
| `gurgaon_properties_post_feature_selection.csv` | 3,554 × 13 | 0.16 MB | Stage 7 — fully ordinal-encoded (numeric) |
| `gurgaon_properties_post_feature_selection_v2.csv` | 3,554 × 13 | 0.29 MB | Stage 7b — human-readable labels, **this is the modelling dataset** |

### 3.3 Other artifacts
| File | Description |
|------|-------------|
| `output_report.html` | 6.7 MB pandas-profiling HTML report on `gurgaon_properties_cleaned_v2.csv` |
| `.ipynb_checkpoints/` | Jupyter autosave folder (4 checkpoint notebooks) |

---

## 4. The Data — Schema Walkthrough

### 4.1 Raw schema (`flats.csv` / `houses.csv`)
```
property_name, link, society, price, area/rate, areaWithType, bedRoom, bathroom,
balcony, additionalRoom, address, floorNum/noOfFloor, facing, agePossession,
nearbyLocations, description, furnishDetails, features, rating, property_id
```
All fields arrive as **messy strings**:
- `price` → `"45 Lac"`, `"5.25 Crore"`, `"Price on Request"`
- `area`/`rate` → `"₹ 5,000/sq.ft."`
- `areaWithType` → `"Super Built up area 1081(100.43 sq.m.)Carpet area: 650 sq.ft. (60.39 sq.m.)"`
- `bedRoom` → `"2 Bedrooms"`, `balcony` → `"3+ Balconies"` / `"No Balcony"`
- `floorNum` → `"4th of 4 Floors"`, `"Ground"`, `"Basement"`, `"Lower"`
- `society` → `"Bptp Visionnaire 4.2 ★"`
- `nearbyLocations`, `features`, `furnishDetails` → stringified Python lists
- `agePossession` → `"1 to 5 Year Old"`, `"Under Construction"`, `"May 2024"`, `"Within 6 months"`

### 4.2 Final modelling schema (`gurgaon_properties_post_feature_selection_v2.csv`)

| Column | Type | Description | Levels / Range |
|--------|------|-------------|----------------|
| `property_type` | categorical | flat vs house | `flat` (2,804), `house` (750) |
| `sector` | categorical | Normalised Gurgaon sector | 104 unique |
| `bedRoom` | numeric | Bedrooms | 1–10 |
| `bathroom` | numeric | Bathrooms | — |
| `balcony` | ordinal (str) | Balconies | `0`,`1`,`2`,`3`,`3+` |
| `agePossession` | categorical | Age bucket | `New Property`, `Relatively New`, `Moderately Old`, `Old Property`, `Under Construction` |
| `built_up_area` | numeric | Built-up area (sq.ft.) | — |
| `servant room` | binary | Has servant room | 0/1 |
| `store room` | binary | Has store room | 0/1 |
| `furnishing_type` | ordinal | KMeans-derived | 0=unfurnished, 1=semifurnished, 2=furnished |
| `luxury_category` | ordinal | Binned luxury score | `Low`, `Medium`, `High` |
| `floor_category` | ordinal | Binned floor number | `Low Floor`, `Mid Floor`, `High Floor` |
| **`price`** | **numeric (target)** | **Price in ₹ Crores** | **0.07 – 31.5, mean 2.44, median 1.51** |

---

## 5. Pipeline Stage-by-Stage

### Stage 1 — Base Cleaning (`data-preprocessing-flats.ipynb`, `data-preprocessing-houses.ipynb`)

Applied to both datasets in parallel:

1. Drop `link`, `property_id`; drop exact duplicates.
2. **`society`** — regex `r'\d+(\.\d+)?\s?★'` strips the embedded star rating; lowercase.
   In houses, `nan` society → `"independent"`.
3. **`price`** — rows with `"Price on Request"` removed; custom `treat_price()` converts
   `"45 Lac"` → `0.45` and `"5.25 Crore"` → `5.25`, normalising **everything to Crores**.
4. **`price_per_sqft`** — `"₹ 5,000/sq.ft."` → `5000.0` (strip `₹`, commas, unit).
5. **`bedRoom` / `bathroom`** — `"2 Bedrooms"` → `2` (int); null-bedroom rows dropped.
6. **`balcony`** — `"No Balcony"` → `"0"`, `"3+ Balconies"` → `"3+"`.
7. **`additionalRoom`** — fill NA with `"not available"`, lowercase.
8. **`floorNum`** — `Ground`→0, `Basement`→−1, `Lower`→0, then regex-extract the digits.
   (Houses: `noOfFloor` renamed to `floorNum`.)
9. **`facing`** — fill NA with `"NA"`.
10. **Derived `area`** = `round(price × 10,000,000 / price_per_sqft)` — recovers total sq.ft.
11. Insert a `property_type` literal column (`flat` / `house`).

**Output:** `flats_cleaned.csv` (2,997), `house_cleaned.csv` (964)

### Stage 2 — Merge (`merge-flats-and-house.ipynb`)
`pd.concat` both frames → `df.sample(frac=1)` shuffle → `gurgaon_properties.csv` (3,961 rows).

### Stage 3 — Sector Normalisation (`data-preprocessing-level-2.ipynb`)

The hardest cleaning task. `sector` is extracted from `property_name` by splitting on `"in"`
and removing `"Gurgaon"`. This yields a long tail of colony/locality names instead of sectors.

- **~50 manual mappings** collapse colony names onto their true sector:
  `dharam colony→sector 12`, `dlf phase 1→sector 26`, `sushant lok phase 1→sector 43`,
  `suncity→sector 54`, `mg road→sector 28`, `malibu town→sector 47`, `nirvana country→sector 50`, …
- **Sub-sector merges:** `sector 95a→sector 95`, `a/b/c block sector 43→sector 43`,
  `sector 1 manesar→manesar`, etc.
- **Rare-sector filter:** any sector with `< 3` listings dropped.
- **Row-level fixes** by index for stragglers labelled `"new"` / `"new sector 2"`.
- Drop free-text columns: `property_name`, `address`, `description`, `rating`.

**Output:** `gurgaon_properties_cleaned_v1.csv` (3,803 × 17)

### Stage 4 — Feature Engineering (`feature-engineering.ipynb`)

This is the highest-value notebook. Five separate engineering tracks:

**4.1 `areaWithType` → three numeric area columns**
Three regex extractors pull `Super Built up area`, `Built Up area`, `Carpet area`.
A `convert_to_sqft()` helper detects `(xxx sq.m.)` and multiplies by **10.7639**.
For plot-based listings where all three are null, `Plot area` is extracted, then a
`convert_scale()` heuristic checks the `area / built_up_area` ratio — if it rounds to
**9** (sq.yd → sq.ft) it multiplies by 9; if **11** it multiplies by 10.7 (sq.m → sq.ft).

**4.2 `additionalRoom` → 5 binary flags**
`study room`, `servant room`, `store room`, `pooja room`, `others` via substring match.

**4.3 `agePossession` → 5 clean buckets**
`categorize_age_possession()` maps ~15 raw variants:
- `0 to 1 Year Old` / `Within 6 months` / `Within 3 months` → **New Property**
- `1 to 5 Year Old` → **Relatively New**
- `5 to 10 Year Old` → **Moderately Old**
- `10+ Year Old` → **Old Property**
- `Under Construction` / `"By <date>"` / any `"Month YYYY"` string → **Under Construction**
- else → **Undefined** (resolved later in imputation)

**4.4 `furnishDetails` → `furnishing_type` via KMeans**
Parses the furnishing list, builds a **count matrix** for each unique furnishing item
(`get_furnishing_count` handles `"No AC"`→0, `"3 Fan"`→3, bare mention→1), applies
`StandardScaler`, runs the **elbow method** over k=1..10, and settles on **k=3 clusters** →
`0 = unfurnished`, `1 = semifurnished`, `2 = furnished`. The 18 intermediate count columns are
then dropped.

**4.5 `features` → `luxury_score`**
- Missing `features` are **back-filled by joining to `appartments.csv`** on `society ↔ PropertyName`,
  pulling that project's `TopFacilities`.
- `MultiLabelBinarizer` converts the amenity lists into a binary matrix (~105 amenity columns).
- A **hand-curated weight dictionary** assigns a luxury weight 4–10 to every amenity
  (e.g. `Golf Course: 10`, `Infinity Pool: 9`, `Spa: 9`, `Concierge Service: 9`,
  `Swimming Pool: 8`, `Car Parking: 6`, `Milk Booth: 4`, `ATM: 4`).
- `luxury_score = Σ (amenity_present × weight)`.

Then drops `nearbyLocations`, `furnishDetails`, `features`, `features_list`, `additionalRoom`.

**Output:** `gurgaon_properties_cleaned_v2.csv` (3,803 × 23)

### Stage 5 — EDA (3 notebooks)

**Univariate** (`eda-univariate-analysis.ipynb`) — key documented findings:
- **property_type:** ~75% flats, ~25% houses.
- **society:** 675 unique; ~13% are `independent`; the **top 75 societies hold 50% of listings**,
  the remaining 600 hold the other half. 308 societies appear exactly once.
- **sector:** 104 unique; 3 sectors have >100 listings, 25 have 50–100, 60 have 10–49.
- **price:** mean ₹2.53 Cr, median ₹1.52 Cr, σ 2.98, range 0.07–31.5 Cr, IQR 0.95–2.75 Cr.
  **Skewness 3.28, Kurtosis 14.93** → strongly right-skewed, heavy tails.
  1% below 0.25 Cr; 95% below 8.5 Cr; 99% below 15.26 Cr.
  IQR method flags **425 outliers** averaging ₹9.24 Cr.
  → **Justifies the `log1p` target transform** used in every model.
- **floorNum:** most properties on floors 0–25; floors 1–4 most common (3rd floor peak).
- **super_built_up_area:** IQR ≈ 1,480–2,215 sq.ft.
- **luxury_score:** multi-modal — one mass at 0–50, a second peak at 110–130; IQR ≈ 30–110.

**Multivariate** (`eda-multivariate-analysis.ipynb`) — property_type vs price/area/price_per_sqft
barplots & boxplots, `crosstab` heatmaps (type × bedroom, type × age, type × furnishing),
`pivot_table` mean-price heatmaps, per-sector average price / price-per-sqft / luxury-score
heatmaps (sorted by extracted sector number), area-vs-price scatter coloured by BHK / age /
furnishing, and a full correlation heatmap + `pairplot`.

**Profiling** (`eda-pandas-profiling.ipynb`) — 2 lines of code producing the 6.7 MB
`output_report.html` with `explorative=True`.

### Stage 6 — Outlier Treatment (`outlier-treatment.ipynb`)

Column-by-column IQR analysis with `distplot` + `boxplot`, then **domain-informed correction
rather than blind deletion**:

- **`price_per_sqft`:** for IQR-flagged rows, any `area < 1000` is assumed to be in **sq.yd** and
  multiplied by 9, then `price_per_sqft` is **recomputed**. Rows still > ₹50,000/sq.ft. dropped.
- **`area`:** rows > 100,000 sq.ft. dropped; 9 specific bad indices removed;
  8 rows manually corrected by index (e.g. `df.loc[300,'area'] = 7250`).
- **`bedRoom`:** capped at ≤ 10.
- **`carpet_area`:** one manual fix.
- Finally `price_per_sqft` is recomputed globally from the corrected `area`.
- A derived `area_room_ratio` (`area / bedRoom`) is used as a sanity check
  (2nd percentile ≈ 183 sq.ft/room).

**Output:** `gurgaon_properties_outlier_treated.csv` (3,555 × 24)

### Stage 7 — Missing Value Imputation (`missing-value-imputation.ipynb`)

**`built_up_area` — ratio-based imputation.** From rows where all three area types exist:
- `super_built_up / built_up` median ratio = **1.1053**
- `carpet / built_up` median ratio = **0.90**

Three imputation cases:
| Case | Formula |
|------|---------|
| super + carpet present, built-up null | `((super/1.105) + (carpet/0.9)) / 2` |
| only super present | `super / 1.105` |
| only carpet present | `carpet / 0.9` |

**Anomaly correction:** rows with `built_up_area < 2000` but `price > 2.5 Cr` had their
`built_up_area` replaced by the derived `area` (scatter plot confirmed the fix).

**`floorNum`** — filled with the house-median (**2.0**).
**`facing`** — dropped entirely (too sparse / low signal; verified by pie chart).
**`agePossession`** — a **three-tier cascading mode imputation** for `Undefined`:
1. mode of (same sector **AND** same property_type)
2. mode of (same sector)
3. mode of (same property_type)

Then drops `area`, `areaWithType`, `super_built_up_area`, `carpet_area`, `area_room_ratio`.

**Output:** `gurgaon_properties_missing_value_imputation.csv` (3,554 × 18)

### Stage 8 — Feature Selection (`feature-selection.ipynb`)

First, two more engineered features:
- **`luxury_category`** from `luxury_score`: `0–49 → Low`, `50–149 → Medium`, `150–175 → High`
- **`floor_category`** from `floorNum`: `0–2 → Low Floor`, `3–10 → Mid Floor`, `11–51 → High Floor`

Then `society` and `price_per_sqft` are dropped (the latter is **target leakage** — it is
derived from price).

**Eight independent feature-importance techniques**, all run on the ordinal-encoded frame:

| # | Technique | Library |
|---|-----------|---------|
| 1 | Pearson correlation with `price` | pandas `.corr()` |
| 2 | Random Forest `feature_importances_` | sklearn |
| 3 | Gradient Boosting `feature_importances_` | sklearn |
| 4 | Permutation Importance (`n_repeats=30`) | `sklearn.inspection` |
| 5 | LASSO coefficients (`alpha=0.01`, standardized) | sklearn |
| 6 | RFE ranking | `sklearn.feature_selection` |
| 7 | Linear Regression weights | sklearn |
| 8 | **SHAP** values (`TreeExplainer`, mean abs) | shap |

All eight are merged into one dataframe, **normalised column-wise**, and the mean of the five
tree/model-based scores gives the final ranking:

```
built_up_area      0.7141   ← dominant driver
sector             0.1424
bathroom           0.0344
bedRoom            0.0286
servant room       0.0274
agePossession      0.0111
balcony            0.0098
store room         0.0080
floor_category     0.0057
furnishing_type    0.0056
luxury_category    0.0050
pooja room         0.0035   ← dropped
study room         0.0023   ← dropped
others             0.0022   ← dropped
```

**Validation of the drop:** 5-fold CV R² with **all** features = **0.8193**; after dropping
`pooja room`, `study room`, `others` = **0.8197**. Slight *improvement* → drop confirmed.

**Output:** `gurgaon_properties_post_feature_selection.csv` (encoded) and
`..._v2.csv` (readable labels, 3,554 × 13)

---

## 6. Modelling

### 6.1 Baseline (`baseline model.ipynb`)
`ColumnTransformer(StandardScaler on numerics, OneHotEncoder(drop='first') on categoricals)`
→ `SVR(kernel='rbf')`, target = `log1p(price)`, 10-fold `KFold(shuffle=True, random_state=42)`.

| Metric | Value |
|--------|-------|
| CV R² (mean) | **0.8845** |
| CV R² (std) | 0.0148 |
| Test MAE | **0.5325 Cr** |

### 6.2 Full Model Selection (`model-selection.ipynb`)

**Design:** a reusable `scorer(model_name, model)` function builds a `Pipeline`, runs
10-fold CV for R², then does an 80/20 split, fits, predicts, applies `np.expm1` to reverse the
log transform, and reports **MAE in real Crores**. This is run for **11 algorithms** across
**4 encoding strategies** = **44 experiments**.

**Algorithms:** Linear Regression, SVR, Ridge, LASSO, Decision Tree, Random Forest,
Extra Trees, Gradient Boosting, AdaBoost, MLP (neural net), XGBoost.

#### Strategy A — Ordinal Encoding
| Model | R² | MAE (Cr) |
|-------|-----|---------|
| **XGBoost** | **0.8917** | **0.5113** |
| Random Forest | 0.8803 | 0.5299 |
| Extra Trees | 0.8668 | 0.5588 |
| Gradient Boosting | 0.8727 | 0.5770 |
| MLP | 0.8049 | 0.6898 |
| Decision Tree | 0.7734 | 0.7327 |
| SVR | 0.7642 | 0.8473 |
| AdaBoost | 0.7591 | 0.8600 |
| Ridge | 0.7363 | 0.9463 |
| Linear Regression | 0.7363 | 0.9464 |
| LASSO | 0.0594 | 1.5289 |

#### Strategy B — One-Hot Encoding (sector, agePossession, furnishing_type)
| Model | R² | MAE (Cr) |
|-------|-----|---------|
| **Extra Trees** | 0.8950 | **0.4667** |
| XGBoost | **0.8962** | 0.4888 |
| Random Forest | 0.8911 | 0.5006 |
| MLP | 0.8792 | 0.5484 |
| Gradient Boosting | 0.8768 | 0.5691 |
| Linear Regression | 0.8546 | 0.6497 |
| Ridge | 0.8547 | 0.6530 |
| Decision Tree | 0.8076 | 0.6915 |
| AdaBoost | 0.7530 | 0.8143 |
| SVR | 0.7697 | 0.8341 |
| LASSO | 0.0594 | 1.5289 |

#### Strategy C — One-Hot + PCA (`n_components=0.95`) — **worst**
| Model | R² | MAE (Cr) |
|-------|-----|---------|
| Random Forest | 0.7629 | 0.6538 |
| XGBoost | 0.7699 | 0.6799 |
| Extra Trees | 0.7396 | 0.7000 |
| Linear Regression | 0.0623 | 1.5267 |
| … | … | … |

PCA destroyed the sparse one-hot structure — a clear negative result, correctly documented.

#### Strategy D — Target Encoding on `sector` (**winner**)
`ce.TargetEncoder()` on `sector` + `OneHotEncoder` on `agePossession` + `OrdinalEncoder` on the rest.

| Model | R² | MAE (Cr) |
|-------|-----|---------|
| **Random Forest** | 0.9005 | **0.4536** |
| Extra Trees | **0.9023** | 0.4572 |
| XGBoost | 0.9006 | 0.4834 |
| Gradient Boosting | 0.8891 | 0.5094 |
| Decision Tree | 0.8307 | 0.5438 |
| MLP | 0.8529 | 0.6297 |
| AdaBoost | 0.8200 | 0.6815 |
| Linear Regression | 0.8295 | 0.7130 |
| Ridge | 0.8295 | 0.7135 |
| SVR | 0.7829 | 0.8189 |
| LASSO | 0.0594 | 1.5289 |

### 6.3 Hyperparameter Tuning
`GridSearchCV` over a Random Forest inside the Target-Encoding pipeline
(`cv=KFold(10, shuffle=True, random_state=42)`, `scoring='r2'`, `n_jobs=-1`):

```python
param_grid = {
    'regressor__n_estimators' : [50, 100, 200, 300],
    'regressor__max_depth'    : [None, 10, 20, 30],
    'regressor__max_samples'  : [0.1, 0.25, 0.5, 1.0],
    'regressor__max_features' : ['auto', 'sqrt'],
}
```
**Best params:** `max_depth=20, max_features='sqrt', max_samples=1.0, n_estimators=300`
**Best CV R²:** **0.90237**

### 6.4 Final Exported Model
The exported artefact uses the **One-Hot** preprocessor (`sector` + `agePossession`) with
`RandomForestRegressor(n_estimators=500)`, fitted on the **full dataset**:

```python
pipeline = Pipeline([('preprocessor', preprocessor),
                     ('regressor', RandomForestRegressor(n_estimators=500))])
pipeline.fit(X, y_transformed)
pickle.dump(pipeline, open('pipeline.pkl','wb'))
pickle.dump(X,        open('df.pkl','wb'))
```

**Prediction contract** — the model expects a 12-column dataframe and returns `log1p(price)`,
so callers must apply `np.expm1`:
```python
data = [['house','sector 102', 4, 3, '3+', 'New Property', 2750, 0, 0,
         'unfurnished', 'Low', 'Low Floor']]
np.expm1(pipeline.predict(one_df))   # → array([3.2293])  i.e. ₹3.23 Crores
```

---

## 7. Insights / Interpretability Module (`insights-module.ipynb`)

Purpose: not accuracy but **explainability** — answering "how much does one extra bedroom
actually add to the price?"

- Drops `store room`, `floor_category`, `balcony` for a leaner interpretable model.
- **Manual encoding scheme:**
  - Ordinal: `property_type` (flat=0, house=1), `luxury_category` (Low=0/Medium=1/High=2)
  - `agePossession` simplified to 3 levels: `new`, `old`, `under construction`
  - One-hot: `sector`, `agePossession` (via `pd.get_dummies(drop_first=True)`)
- All 112 resulting features `StandardScaler`-scaled; target = `log1p(price)`.
- `LinearRegression` + `Ridge(alpha=0.0001)`; 10-fold CV **R² = 0.8513 ± 0.0170**.
- Ridge coefficients reshaped into a tidy `feature → coef` table.
- **`statsmodels.OLS`** fitted with a constant to get the full regression summary
  (p-values, confidence intervals, adjusted R², F-statistic).
- Because both X and y are transformed, coefficients are converted back to interpretable
  percentage price effects via `np.expm1(coef)`.

---

## 8. Visualization / Analytics Module (`data-visualization.ipynb`)

Prepares the assets an interactive dashboard would consume:

1. **Geospatial map** — `latlong.csv` coordinate strings (`"28.4738° N, 77.0107° E"`) are split
   into `latitude` / `longitude` floats and merged on `sector`. Sectors are aggregated
   (`groupby('sector').mean()`) and rendered as a **Plotly `scatter_mapbox`**
   (`mapbox_style="open-street-map"`, `zoom=10`) where **colour = avg price per sq.ft.** and
   **bubble size = avg built-up area**. Persisted as `data_viz1.csv`.
2. **Word cloud** — all `features` lists flattened via `ast.literal_eval`, joined into one text
   blob, pickled to `feature_text.pkl`, and rendered as an 800×800 `WordCloud`.
3. **Interactive charts** — `px.scatter` (area vs price, coloured by BHK),
   `px.pie` (BHK distribution), `px.box` (BHK price range for ≤4 BHK), `px.sunburst`,
   and overlaid `distplot`s comparing house vs flat price distributions.

The commented-out `# st.pyplot()` and the `'overall'` sector-list insertion indicate this module
was written to be lifted into a **Streamlit** app.

---

## 9. Recommender System (`recommender-system.ipynb`)

A **content-based recommender** over the 247 apartment projects in `appartments.csv`,
built from **three independent similarity signals**, then blended.

### Signal 1 — `cosine_sim1`: Facilities (text similarity)
- `TopFacilities` parsed with `re.findall(r"'(.*?)'", s)` → list → joined into a string.
- `TfidfVectorizer(stop_words='english', ngram_range=(1,2))` → TF-IDF matrix.
- `cosine_similarity` → **247 × 247** matrix.

### Signal 2 — `cosine_sim2`: Price & Configuration
- The nested `PriceDetails` column is parsed with `json.loads` (after `'`→`"` repair) by a
  custom `refined_parse_modified_v2()` that, **for each BHK configuration**
  (`1 BHK` … `6 BHK`, `1 RK`, `Land`), extracts:
  - `building type_<config>`
  - `area low <config>` / `area high <config>` (handles both `"1,200 sq.ft."` and ranges)
  - `price low <config>` / `price high <config>` (handles `₹`, `Cr` vs `L` — lakhs divided by 100)
- → 40 engineered columns → `pd.get_dummies` on categoricals → `fillna(0)` →
  `StandardScaler` → `cosine_similarity` → **247 × 247**.

### Signal 3 — `cosine_sim3`: Location Advantages (geographic proximity)
- `LocationAdvantages` (`{'Bajghera Road': '800 Meter', 'Dwarka Expy': '1.2 KM', ...}`)
  parsed with `ast.literal_eval`; `distance_to_meters()` normalises `KM`/`Meter` → metres.
- Pivoted into a **project × landmark distance matrix**; missing landmarks filled with
  **54,000 m** (a large sentinel meaning "very far / not nearby").
- `StandardScaler` → `cosine_similarity` → **247 × 247**.

### Blending
```python
cosine_sim_matrix = 30*cosine_sim1 + 20*cosine_sim2 + 8*cosine_sim3
```
Facilities are weighted heaviest (30), then price/config (20), then location (8).
`recommend_properties_with_scores(property_name, top_n)` sorts, skips index 0 (the property
itself), and returns a `PropertyName` / `SimilarityScore` dataframe.

---

## 10. Key Techniques Demonstrated

| Category | Techniques used in this project |
|----------|--------------------------------|
| **Data cleaning** | Regex extraction, unit normalisation (Lac↔Crore, sq.m↔sq.ft↔sq.yd), string→numeric parsing, duplicate removal, manual index-level fixes, entity resolution (colony→sector) |
| **Feature engineering** | Derived area, binary room flags, rule-based categorisation, **KMeans clustering as a feature** (furnishing type), **weighted domain scoring** (luxury score), `MultiLabelBinarizer`, binning to ordinal categories, cross-dataset back-fill join |
| **Outlier handling** | IQR bounds, distribution/box plots, **unit-error detection via ratio checks**, recomputation instead of deletion, manual domain correction |
| **Missing values** | Median-ratio-based imputation between correlated columns, cascading group-mode imputation, column dropping when uninformative |
| **Feature selection** | 8-technique ensemble (correlation, RF, GB, permutation, LASSO, RFE, linear weights, SHAP), score normalisation & averaging, CV-validated drop |
| **Encoding** | Ordinal, One-Hot (`drop='first'`), **Target/mean encoding** (`category_encoders`), manual mapping |
| **Modelling** | `log1p`/`expm1` target transform for skew, `Pipeline` + `ColumnTransformer` (no leakage), 10-fold `KFold` CV, 11-algorithm bake-off × 4 encoding strategies, `GridSearchCV` |
| **Dim. reduction** | PCA at 95% variance (tested and rejected — documented negative result) |
| **Interpretability** | SHAP, permutation importance, `statsmodels` OLS summary, Ridge coefficient analysis |
| **Recommenders** | TF-IDF + cosine similarity, one-hot + scaled cosine similarity, distance-matrix cosine similarity, weighted hybrid blending |
| **Visualization** | Static (matplotlib/seaborn), interactive (Plotly), geospatial (Mapbox), text (WordCloud), automated (pandas-profiling) |
| **Deployment prep** | `pickle` serialisation of the full pipeline + reference dataframe |

---

## 11. Results Summary

| Milestone | Metric |
|-----------|--------|
| Baseline (OHE + SVR) | R² 0.8845 · MAE ₹0.5325 Cr |
| Best ordinal encoding (XGBoost) | R² 0.8917 · MAE ₹0.5113 Cr |
| Best one-hot encoding (Extra Trees) | R² 0.8950 · MAE ₹0.4667 Cr |
| One-hot + PCA (best: XGBoost) | R² 0.7699 · MAE ₹0.6799 Cr ← **rejected** |
| **Best overall (Target Enc. + Random Forest)** | **R² 0.9005 · MAE ₹0.4536 Cr** |
| Tuned RF (GridSearchCV best CV score) | **R² 0.9024** |
| Interpretable Ridge model | R² 0.8513 ± 0.0170 |

**Interpretation:** the final model explains ~90% of the variance in log-price, with an average
absolute error of roughly **₹45 lakh** on properties averaging **₹2.44 Cr** — about **18% mean
relative error**, reasonable for a market where identical-spec units vary widely by micro-location
and builder reputation.

**Data attrition:** 4,061 raw listings (3,017 flats + 1,044 houses) → **3,554 modelling rows**
(≈12.5% loss) from duplicates, `Price on Request` rows, null bedrooms, rare sectors, and outliers.

---

## 12. Project Structure Diagram

```
flats.csv (3,017)          houses.csv (1,044)        appartments.csv (247)   latlong.csv (129)
      │                          │                          │                      │
data-preprocessing-       data-preprocessing-               │                      │
     flats.ipynb              houses.ipynb                  │                      │
      │                          │                          │                      │
flats_cleaned.csv         house_cleaned.csv                 │                      │
      └────────────┬─────────────┘                          │                      │
                   ▼                                        │                      │
        merge-flats-and-house.ipynb                          │                      │
                   ▼                                        │                      │
        gurgaon_properties.csv (3,961)                       │                      │
                   ▼                                        │                      │
        data-preprocessing-level-2.ipynb  (sector normalisation)                    │
                   ▼                                        │                      │
        gurgaon_properties_cleaned_v1.csv (3,803)            │                      │
                   ▼                                        │                      │
        feature-engineering.ipynb ◄──── features back-fill ──┘                      │
        (areas · room flags · age buckets · KMeans furnishing · luxury score)       │
                   ▼                                                                │
        gurgaon_properties_cleaned_v2.csv (3,803) ──► eda-*.ipynb ──► output_report.html
                   ▼                                                                │
        outlier-treatment.ipynb                                                     │
                   ▼                                                                │
        gurgaon_properties_outlier_treated.csv (3,555)                              │
                   ▼                                                                │
        missing-value-imputation.ipynb                                              │
                   ▼                                                                │
        gurgaon_properties_missing_value_imputation.csv (3,554) ──► data-visualization.ipynb ◄┘
                   ▼                                                    ▼
        feature-selection.ipynb (8 techniques)              data_viz1.csv · feature_text.pkl
                   ▼
        gurgaon_properties_post_feature_selection[_v2].csv (3,554 × 13)
                   ├──► baseline model.ipynb
                   ├──► model-selection.ipynb ──► pipeline.pkl · df.pkl
                   └──► insights-module.ipynb

        appartments.csv ──► recommender-system.ipynb ──► cosine_sim1 + cosine_sim2 + cosine_sim3
```

---

## 13. Gaps & Recommended Next Steps

These are observations about the current state of the folder, not defects in the analysis:

**Missing artifacts** — the following are *written* by notebooks but are **not present** in
`C:\Real_estate_project`, so the notebooks must be re-run before anything downstream will work:
- `pipeline.pkl`, `df.pkl` (from `model-selection.ipynb`)
- `feature_text.pkl`, `data_viz1.csv` (from `data-visualization.ipynb`)

**No application layer.** There are no `.py` files. The commented `# st.pyplot()` calls and the
pickled-pipeline export show a **Streamlit** app was the intended endpoint, but it hasn't been
written. The three modules (price predictor / analytics / recommender) map naturally onto three
Streamlit pages.

**No `requirements.txt` / environment file.** Dependencies are installed ad-hoc via in-notebook
`!pip install shap` and `!pip install category_encoders`. Pinning versions matters here:
`pandas_profiling` has since been renamed `ydata-profiling`, `sns.distplot` is deprecated,
`RandomForestRegressor(max_features='auto')` was removed in scikit-learn 1.3, and
`OneHotEncoder(sparse_output=...)` requires sklearn ≥ 1.2.

**No version control.** The folder is not a git repository; `.ipynb_checkpoints/` is the only
history. `git init` plus a `.gitignore` for checkpoints and large CSVs would help.

**Modelling notes worth revisiting:**
- The **exported** pipeline uses One-Hot + `RandomForestRegressor(n_estimators=500)`, while the
  **best measured** configuration was Target Encoding + tuned RF (`max_depth=20`,
  `max_features='sqrt'`, `n_estimators=300`). Aligning the export with the tuned winner would
  capture the extra performance.
- `gurgaon_properties_post_feature_selection_v2.csv` is consumed by `model-selection.ipynb` but no
  notebook in the folder produces it — the generating step appears to have been done outside the
  saved notebooks. Worth reconstructing for full reproducibility.
- The manual `df.loc[index, col] = value` fixes in outlier treatment are tied to specific row
  indices, so they will silently mis-target if any upstream stage changes row ordering.
- ~50 hardcoded colony→sector mappings encode real domain knowledge; moving them into a
  documented mapping file would make them reviewable and reusable.
