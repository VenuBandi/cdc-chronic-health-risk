# CDC PLACES Chronic Health Risk Analysis

**760 US census tracts carry CHD 56% above average while appearing low socioeconomic risk — communities standard SVI-based targeting misses**

**Author:** Venu Bandi · MPS Data Science, UMBC  
**Data:** CDC PLACES 2024 · USALEEP Life Expectancy · ACS 2022

---

## Core Finding

> Standard socioeconomic vulnerability measures (SVI) would deprioritize **760 US census tracts** — yet these communities carry **CHD rates 56% above average**, diabetes 15% above average, and COPD 25% above average. The Chronic Health Risk Index (CHRI) identifies them. SVI-based targeting alone misses them.

CHRI correlates with actual life expectancy at **r = −0.471** (n = 53,003 tracts, USALEEP — death certificates, independent of BRFSS). High-burden tracts live **4.3 fewer years** on average (75.8 vs 80.1 years).

### 🗺 Interactive Map

<a href="https://venubandi.github.io/cdc-chronic-health-risk/interactive_map/" target="_blank"><strong>→ Open Interactive CHRI vs SVI Map (opens in new tab)</strong></a>

> **Four views in one map** — open the file directly in your browser:
> - 🟢 **Tract CHRI Tiers** — 58,810 census tract dots, green / yellow / red by risk tier
> - ⬛ **Bivariate CHRI × SVI** — county choropleth encoding both variables simultaneously; bright red = missed communities
> - ⇄ **Compare CHRI vs SVI** — drag a slider to split the map left (CHRI) vs right (SVI) on the same geography
> - 🔴 **Missed Communities** — dims everything; lights up the 424 counties SVI-based targeting would deprioritize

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

### SHAP Feature Importance — 15 Predictors × 10 Diseases
![SHAP Heatmap](images/shap_importance_heatmap.png)

> SHAP values in StandardScaler space — geographic co-predictors, not causal drivers. Smoking dominates Obesity; hearing loss and physical health days dominate cardiometabolic diseases.

### PC1 Loadings (CHRI Components) + CHRI Score Distribution
![PCA Loadings and CHRI Distribution](images/pca_loadings_and_chri_dist.png)

> CHD loads highest on PC1 (0.351); Cancer loads lowest (0.189), confirming its structural independence from cardiometabolic burden.

### PCA Scree Plot — 69.5% Variance Explained by PC1
![PCA Scree Plot](images/pca_scree_plot.png)

### PC1 vs PC2: Disease Burden Structure
![PC1 vs PC2 Scatter](images/pca_pc1_pc2_scatter.png)

> PC1 = cardiometabolic burden (69.5% variance). PC2 = cancer-related geographic axis (18.2%). Cancer's separation onto PC2 drives its structural independence from CHRI.

---

## Key Numbers

| Metric | Value | Source |
|---|---|---|
| Census tracts analyzed | 78,445 | CDC PLACES 2024 |
| PC1 variance (CHRI) | 69.5% | PCA on 10 diseases |
| r(CHRI, Life Expectancy) | −0.471 (n=53,003) | USALEEP (death certificates) |
| LE gap: High vs Low CHRI tier | 4.3 years (75.8 vs 80.1) | USALEEP |
| Divergent tracts (SVI-based) | **760** | Full report (SVI + CHRI) |
| Divergent tracts (PLACES proxy) | 977 | This repo (PLACES SDOH proxy) |
| CHD excess in divergent tracts | +56% | CDC PLACES |
| Diabetes excess | +15% | CDC PLACES |
| COPD excess | +25% | CDC PLACES |
| Moran's I (spatial autocorrelation) | 0.484 | libpysal |
| Age confounding R² | 0.179 | ACS 2022 median age |

---

## Model Performance (XGBoost, 10-state geographic holdout)

| Disease | R² | 95% CI |
|---|---|---|
| COPD | 0.9738 | [0.9727, 0.9750] |
| Stroke | 0.9575 | [0.9555, 0.9593] |
| Diabetes | 0.9573 | [0.9555, 0.9592] |
| CHD | 0.9169 | [0.9134, 0.9199] |
| Arthritis | 0.9032 | [0.8989, 0.9066] |
| BPMED | 0.9010 | [0.8901, 0.9084] |
| Cancer | 0.8615 | [0.8555, 0.8688] |
| BPHIGH | 0.8364 | [0.8297, 0.8424] |
| HighChol | 0.7670 | [0.7546, 0.7777] |
| Obesity | 0.7528 | [0.7420, 0.7615] |

> **Note on Cancer R²:** The full research report achieves R²=0.945 for cancer using XGBoost + ACS predictors (poverty, income, race, median age). This repo uses PLACES-only predictors (R²=0.854). Adding ACS Census variables is the planned next step.

---

## Overview

This project uses CDC PLACES 2024 data covering all 78,445 US census tracts to:

1. **Predict** 10 chronic disease prevalence rates from 29 PLACES predictors using XGBoost with state-holdout validation and early stopping
2. **Construct** a Composite Health Risk Index (CHRI) via PCA — PC1 captures 69.5% of shared disease variance
3. **Validate** CHRI externally against USALEEP life expectancy (r=−0.471, independent of BRFSS)
4. **Identify** the policy gap: communities where disease burden and socioeconomic vulnerability diverge

---

## Fundamental Limitation — BRFSS Co-Estimation

> **All 29 predictors and all 10 disease targets are CDC PLACES/BRFSS model-based estimates generated through the same multilevel regression and poststratification (MrP) pipeline.** R² values partly reflect shared estimation structure — not purely epidemiological signal. This is disclosed throughout.

The USALEEP external validation (r=−0.471) is the one result not subject to this limitation — it uses death-certificate data independent of BRFSS.

---

## Repository Structure

```
├── 01_prediction_models.ipynb    # XGBoost, state-holdout, bootstrap CIs, SHAP heatmap
├── 02_chri_construction.ipynb    # PCA CHRI, Bartlett/KMO, loadings, cancer PC2 analysis
├── 03_validation_analysis.ipynb  # LE validation, LE tier gap, Moran's I, reviewer responses
├── 04_policy_gap_analysis.ipynb  # The finding: divergent tracts, state maps, disease profiles
├── requirements.txt
├── data/README.md                # Data sources and download instructions
└── outputs/                      # Generated CSVs and figures (run notebooks to populate)
```

---

## Notebooks

### 01 — Prediction Models *(XGBoost)*

- **Model:** XGBoost with early stopping (n_estimators=500, max_depth=6, early_stopping_rounds=50)
- **Validation:** 10 high-burden states fully withheld — WV, KY, MS, AL, AR, LA, TN, OK, NM, SD
- **Bootstrap CIs:** 200 resamples on holdout set
- **SHAP:** TreeExplainer heatmap across all 15 top predictors × 10 diseases
- **Baseline comparison:** XGBoost vs national-mean baseline (addresses *"what do models add?"*)

**Feature Importance Note:** SHAP values are in StandardScaler space — geographic co-predictors, not causal drivers. BRFSS circularity applies.

### 02 — CHRI Construction

- **Method:** PCA(n_components=1) on 10 standardized disease rates — PC1 = 69.5% variance
- **Factorability:** Bartlett's test (χ²=1,300,955, p<0.001) + KMO = 0.835 (Meritorious)
- **Cancer:** Loads on PC2 (0.610 vs 0.189 on PC1) — structurally distinct geographic axis
- **Orientation:** CHRI aligned so higher = higher disease burden (diabetes direction check)

### 03 — Validation Analysis

- **Life expectancy (USALEEP):** r(CHRI, LE) = −0.471, n=53,003 — death certificates, independent of BRFSS
- **LE tier gap:** 4.2 years between high and low CHRI tiers (76.0 vs 80.2 years)
- **Age confounding:** R²(CHRI, median age) = 0.179 — CHRI is not primarily an age index
- **Subgroup LE:** Within divergent tracts, r = 0.027 (p = 0.609, non-significant — disclosed)
- **Moran's I = 0.484:** Strong spatial autocorrelation — spatial regression needed for downstream use
- **Reviewer responses:** Direct responses to 6 peer-review critiques

### 04 — Policy Gap Analysis *(start here for the finding)*

- **760 divergent tracts** (SVI-based, full report) / **977** (PLACES proxy, this notebook)
- **Disease excess:** CHD +56%, COPD +25%, Diabetes +15% vs national average
- **State distribution:** AZ (122), CA (90), NC (80), SC (61), MI (60)
- **Policy implication:** These communities are deprioritized by SVI-only screening

---

## Relationship to Full Research Report

The accompanying research report (*CHRI_Research_Report_Nov2026_Updated.pdf*) contains the complete analysis:
- XGBoost + ACS socioeconomic predictors (27 total, including poverty, income, race, median age)
- 760 divergent tracts using Census-based SVI (not PLACES SDOH proxy)
- Cancer R²=0.945 (ACS predictors improve cancer prediction significantly)
- 7-model independent peer review with all issues resolved

This repository is the **reproducible PLACES-only pipeline** — same model architecture, same validation design, publicly runnable without ACS API access. The two versions will be unified in the next iteration (adding ACS predictors and real SVI data).

---

## Peer Review Critiques Addressed

| Critique | Notebook | Resolution |
|---|---|---|
| BRFSS co-estimation | 01, 02, 03, README | Disclosed as fundamental limitation throughout |
| Feature importance ≠ causation | 01 Step 6 | SHAP values labeled as scaled correlates |
| What do models add? | 01 Step 5 | Baseline comparison: +1.3–1.9 R² gain over national mean |
| Cancer heterogeneity | 02 | Separate PC2 axis (loading 0.610); screening-ascertainment note |
| Divergent tract LE overclaim | 03 Step 3 | Within-subgroup r=0.027 disclosed explicitly |
| Age confounding | 03 Step 4 | R²=0.179 — not primarily an age index |
| Reproducibility | Entire repo | Clean 4-notebook pipeline, all methodology visible |

---

## Data Sources

| Dataset | Source | Used For |
|---|---|---|
| CDC PLACES 2024 (Census Tract) | data.cdc.gov | Predictors + disease targets |
| USALEEP Tract Life Expectancy | cdc.gov/nchs/nvss/usaleep | External LE validation |
| CDC/ATSDR SVI 2022 (Tract) | atsdr.cdc.gov | Full report only (760 divergent tracts) |
| ACS 5-yr 2022 | Census Bureau | Full report only (ACS predictors) |

---

## Running the Notebooks

1. Download CDC PLACES 2024 from [data.cdc.gov](https://data.cdc.gov)
2. Download USALEEP from [cdc.gov/nchs/nvss/usaleep](https://www.cdc.gov/nchs/nvss/usaleep/usaleep.html) → place in `data/`
3. Update `DATA_PATH` in each notebook's config cell
4. Run in order: `01 → 02 → 03 → 04`

```bash
pip install -r requirements.txt
jupyter notebook
```
