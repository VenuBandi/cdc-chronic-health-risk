# CDC PLACES Chronic Health Risk Analysis

**Predicting 10 chronic disease rates across 78,445 US census tracts — state-holdout validated Random Forest — Composite Health Risk Index (CHRI) via PCA — SHAP explainability**

**Author:** Venu Bandi · MPS Data Science, UMBC  
**Data:** CDC PLACES 2024 (Census Tract, GIS Friendly Format)

---

## Overview

This project uses CDC PLACES 2024 data covering all US census tracts to:

1. **Predict** 10 chronic disease prevalence rates from 25 behavioral, preventive-care, and social-determinant predictors using state-holdout validated Random Forest models.
2. **Construct** a Composite Health Risk Index (CHRI) via PCA on the 10 disease rates.
3. **Validate** CHRI against external outcomes (life expectancy, age) and identify tracts where disease burden and social vulnerability diverge.

---

## Fundamental Limitation — BRFSS Co-Estimation

> **All 25 predictors and all 10 disease targets are CDC PLACES/BRFSS model-based estimates generated through the same multilevel regression and poststratification (MrP) pipeline.** The models are predicting BRFSS-derived estimates from other BRFSS-derived estimates. R² values partly reflect shared estimation structure — not purely epidemiological signal. This is a systematic limitation disclosed throughout.

---

## Repository Structure

```
├── 01_prediction_models.ipynb    # RF pipeline, state-holdout, bootstrap CIs, feature importance
├── 02_chri_construction.ipynb    # PCA CHRI, Bartlett/KMO, loadings, SVI divergence
├── 03_validation_analysis.ipynb  # LE validation, age confounding, Moran's I, reviewer responses
├── requirements.txt
├── data/README.md                # Data sources and download instructions
└── outputs/                      # Generated CSVs and figures (run notebooks to populate)
```

---

## Notebooks

### 01 — Prediction Models

- **Model:** Random Forest with `sklearn.Pipeline` (imputer → scaler → RF)
- **Validation:** 10 states fully withheld from training (geographic generalization test)
- **Bootstrap CIs:** 200 resamples on holdout set
- **Baseline comparison:** RF vs. national-mean baseline (addresses *"what do models add?"*)

**Feature Importance Disclaimer:** Feature importances identify which predictors contribute to the model's predictions of PLACES estimates — they do not identify causal drivers of disease. Many predictors and outcomes share the same BRFSS survey pipeline; apparent importance may reflect shared estimation structure.

### 02 — CHRI Construction

- **Method:** PCA(n_components=1) on 10 standardized disease rates
- **Factorability:** Bartlett's test + KMO
- **Cancer:** Loads primarily on PC2 (separate geographic axis from cardiometabolic PC1)
- **SVI divergence:** Tracts with low social vulnerability (SVI ≤ 20th pct) but high disease burden (CHRI ≥ 80th pct)
- **Sensitivity analysis:** Divergent-tract count across threshold combinations

### 03 — Validation Analysis

- **Life expectancy (USALEEP):** External validation — r(CHRI, LE) should be negative
- **Age confounding (ACS):** R²(CHRI, median age) measures how much CHRI reflects age structure
- **Divergent subgroup LE:** r(CHRI, LE) within divergent tracts — disclosed as non-significant (≈0.027)
- **Moran's I:** Spatial autocorrelation of CHRI (≈0.484) — strong geographic clustering
- **Reviewer responses:** Direct responses to 6 peer-review critiques

---

## Predictors (25)

| Group | Variables |
|---|---|
| Preventive care (6) | access2, checkup, cholscreen, colon_screen, dental, mammouse |
| Behavioral risk (4) | binge, csmoking, lpa, sleep |
| Mental/physical (5) | depression, mhlth, phlth, isolation, emotionspt |
| Social determinants (5) | foodinsecu, foodstamp, housinsecu, shututility, lacktrpt |
| Disability (3) | disability, selfcare, indeplive |
| Population (2) | totalpopulation, totalpop18plus |

All column names are `*_crudeprev` from CDC PLACES (except population columns).

---

## Disease Targets (10)

diabetes, obesity, bphigh, bpmed, chd, stroke, copd, cancer, arthritis, highchol  
(all `*_crudeprev` from CDC PLACES 2024)

---

## Methodology Notes

**Why Random Forest?** Selected over Gradient Boosting for interpretable feature importances; comparable predictive performance.

**Why PCA for CHRI?** Extracts shared variance across 10 correlated diseases; fully reproducible; no labeled training data required. A Neural Network autoencoder was explored but not selected (harder to interpret, no validity improvement).

**Why state-holdout?** Tests geographic generalization — strictly harder than random 80/20 split. The model must predict disease burden in states it has never seen.

**Cancer note:** `cancer_crudeprev` aggregates 100+ cancer types. Loads on PC2 (not PC1). High screening rates predict high *detected* prevalence through ascertainment effects — not geographic screening accessibility.

---

## Running the Notebooks

1. Download required data files (see `data/README.md`)
2. Update `DATA_PATH`, `SVI_PATH`, `USALEEP_PATH`, `ACS_AGE_PATH` in each notebook's config cell
3. Run notebooks in order: 01 → 02 → 03
4. Outputs saved to `outputs/`

```bash
pip install -r requirements.txt
jupyter notebook
```

---

## Peer Review Critiques Addressed

| Critique | Notebook | Resolution |
|---|---|---|
| BRFSS co-estimation | 01, 02, 03, README | Disclosed as fundamental limitation throughout |
| Feature importance ≠ causation | 01 Step 7 | Disclaimer in every importance cell |
| What do models add? | 01 Step 2, Step 9 | 3-part answer + baseline comparison |
| Cancer heterogeneity | 01 Step 8, 02 Step 5 | Separate PC2 axis; screening-ascertainment note |
| Divergent tract LE overclaim | 03 Step 3 | Within-subgroup r≈0.027 disclosed explicitly |
| Reproducibility | Entire repo | Clean rebuild: all methodology in 3 notebooks |

---

## Data Sources

| Dataset | Source |
|---|---|
| CDC PLACES 2024 (Census Tract) | data.cdc.gov |
| CDC/ATSDR SVI 2022 (Tract) | atsdr.cdc.gov |
| USALEEP Tract Life Expectancy | cdc.gov/nchs/nvss/usaleep |
| ACS 5-yr 2022 Median Age (B01002) | Census Bureau |
