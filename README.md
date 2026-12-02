# CDC PLACES Chronic Health Risk Analysis

**977 US census tracts carry CHD 56% above average while appearing low socioeconomic risk — communities standard SVI-based targeting misses**

**Author:** Venu Bandi · MPS Data Science, UMBC  
**Data:** CDC PLACES 2024 (Census Tract, GIS Friendly Format) · USALEEP Life Expectancy

---

## Core Finding

> Standard socioeconomic vulnerability measures (SVI) would deprioritize 977 US census tracts — yet these communities carry **CHD rates 56% above average**, diabetes 15% above average, and COPD 25% above average. The Chronic Health Risk Index (CHRI) identifies them. SVI-based targeting alone misses them.

CHRI correlates with actual life expectancy at **r = −0.471** (n = 53,003 tracts, USALEEP data from death certificates — independent of BRFSS). This confirms CHRI captures real health patterns, not just survey structure.

---

## Results

### CHRI vs. Life Expectancy (independent validation)
![CHRI vs Life Expectancy](images/talk_chri_le_validation.png)

### Disease Rates: Divergent Tracts vs. All Tracts
![Disease Profile](images/talk_disease_profile.png)

### Divergent Tracts by State
![Divergent States](images/talk_divergent_states.png)

### CHRI Distribution by State
![CHRI by State](images/talk_chri_by_state.png)

### Model R² Across 10 Diseases (10-state geographic holdout)
![R² Comparison](images/eval_r2_comparison.png)

---

## Overview

This project uses CDC PLACES 2024 data covering all 78,445 US census tracts to:

1. **Predict** 10 chronic disease prevalence rates from 25 behavioral, preventive-care, and social-determinant predictors using state-holdout validated Random Forest models.
2. **Construct** a Composite Health Risk Index (CHRI) via PCA on the 10 disease rates (PC1 explains 69.5% of shared disease variance).
3. **Validate** CHRI against external life expectancy (USALEEP) and identify the policy gap: tracts where disease burden and socioeconomic vulnerability diverge.

---

## Fundamental Limitation — BRFSS Co-Estimation

> **All 25 predictors and all 10 disease targets are CDC PLACES/BRFSS model-based estimates generated through the same multilevel regression and poststratification (MrP) pipeline.** The models are predicting BRFSS-derived estimates from other BRFSS-derived estimates. R² values partly reflect shared estimation structure — not purely epidemiological signal. This is a systematic limitation disclosed throughout.

---

## Repository Structure

```
├── 01_prediction_models.ipynb    # RF pipeline, state-holdout, bootstrap CIs, feature importance
├── 02_chri_construction.ipynb    # PCA CHRI, Bartlett/KMO, loadings, cancer PC2 analysis
├── 03_validation_analysis.ipynb  # LE validation, age confounding, Moran's I, reviewer responses
├── 04_policy_gap_analysis.ipynb  # The finding: divergent tracts, state maps, disease profiles
├── requirements.txt
├── data/README.md                # Data sources and download instructions
└── outputs/                      # Generated CSVs and figures (run notebooks to populate)
```

---

## Notebooks

### 01 — Prediction Models

- **Model:** Random Forest with `sklearn.Pipeline` (imputer → scaler → RF) — no leakage
- **Validation:** 10 states fully withheld from training (geographic generalization)
- **Bootstrap CIs:** 200 resamples on holdout set
- **Baseline comparison:** RF vs. national-mean baseline

**Feature Importance Note:** Importances are geographic co-predictors — not causal drivers. All 25 predictors share the BRFSS survey pipeline with the 10 disease targets.

### 02 — CHRI Construction

- **Method:** PCA(n_components=1) on 10 standardized disease rates — PC1 = 69.5% variance
- **Factorability:** Bartlett's test + KMO
- **Cancer:** Loads on PC2 (0.189), not PC1 — distinct geographic axis from cardiometabolic burden
- **Sensitivity:** Divergent-tract count across threshold combinations

### 03 — Validation Analysis

- **Life expectancy (USALEEP):** r(CHRI, LE) = −0.471, n = 53,003 — from death certificates, independent of BRFSS
- **Age confounding (ACS):** R²(CHRI, median age) measures how much CHRI reflects population age
- **Subgroup LE:** Within divergent tracts, r = 0.027 (p = 0.609) — disclosed explicitly
- **Moran's I = 0.484:** Strong spatial autocorrelation in CHRI
- **Reviewer responses:** Direct responses to 6 peer-review critiques

### 04 — Policy Gap Analysis *(start here for the finding)*

- **977 divergent tracts:** Bottom 20% SDOH burden × top 20% CHRI
- **Disease excess:** CHD +56%, COPD +25%, Diabetes +15% vs. national average
- **State distribution:** AZ (122), CA (90), NC (80), SC (61), MI (60)
- **CHRI by state:** Which states carry the highest chronic disease burden
- **Policy implication:** These communities would be deprioritized by SVI-only screening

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

## Key Numbers

| Metric | Value |
|---|---|
| Census tracts analyzed | 78,445 |
| PC1 variance (CHRI) | 69.5% |
| r(CHRI, Life Expectancy) | −0.471 (n=53,003, USALEEP) |
| Divergent tracts | 977 |
| CHD excess in divergent tracts | +56% |
| Diabetes excess | +15% |
| COPD excess | +25% |
| Moran's I (spatial autocorrelation) | 0.484 |

---

## Running the Notebooks

1. Download required data files (see `data/README.md`)
2. Update `DATA_PATH` in each notebook's config cell to your PLACES CSV path
3. Run notebooks in order: 01 → 02 → 03 → 04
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
| Reproducibility | Entire repo | Clean rebuild: all methodology in 4 notebooks |

---

## Data Sources

| Dataset | Source |
|---|---|
| CDC PLACES 2024 (Census Tract) | data.cdc.gov |
| CDC/ATSDR SVI 2022 (Tract) | atsdr.cdc.gov |
| USALEEP Tract Life Expectancy | cdc.gov/nchs/nvss/usaleep |
| ACS 5-yr 2022 Median Age (B01002) | Census Bureau |
