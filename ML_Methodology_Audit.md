# ML Methodology Audit — CDC PLACES CHRI Project
**Date:** 2026-12-01  
**Scope:** Trail notebook `DATA602_TEAM2_Project.ipynb` (68 cells), repo-only audit findings, reviewer correspondence  
**Auditor:** Independent review — findings not filtered to defend existing choices  

---

## 1. Overall Verdict

The trail notebook establishes a sound research question and correct variable definitions, but contains **three P0 defects** that invalidate the reported R² values and the CHRI construction method. The state-holdout R² figures referenced in the prior README cannot be reproduced from any available notebook. CHRI was built via Neural Network in the trail code, not PCA as claimed. Data leakage (imputer and scaler fitted on the full 78,445-tract dataset before train/test split) inflates all reported train and test scores. These must be corrected before any results are reported.

Additionally, two **structural validity concerns** (P1) cannot be resolved by code changes alone: the BRFSS co-estimation circularity (predictors and targets share the same estimation pipeline) and the cancer aggregation problem (100+ heterogeneous types treated as one outcome). Both require explicit disclosure and constrain what the project can legitimately claim.

**What can be claimed today:** The CDC PLACES dataset exhibits strong geographic clustering in chronic disease burden. A Random Forest trained on 25 BRFSS-derived predictors can reproduce CDC PLACES disease estimates within those estimates' own estimation framework. PCA PC1 captures approximately 69–70% of shared variance across 10 diseases and provides a reproducible composite ranking.

**What remains unsupported:** Any claim that the models identify causal drivers of disease. Any claim that CHRI predicts future or independent disease burden. Any claim about geographic generalization not supported by a geographic holdout. The "pre-mortality-peak" framing for divergent tracts without disclosing r=0.027 within the subgroup.

**Three changes to make first:** (1) Fix data leakage with sklearn Pipeline; (2) Replace random split with 10-state geographic holdout; (3) Replace Neural Network CHRI with PCA CHRI and add psychometric diagnostics.

---

## 2. Reconstructed Pipeline

Based on trail notebook cells (confirmed, not inferred from documentation):

```
Raw CSV (78,445 tracts, 36 columns used)
  ↓
df_model = df_original[predictor_cols + target_cols]  [Cell 9]
  ↓
imputer.fit_transform(df_model) ← FULL DATA  [Cell 9]
  ↓
X_base = df_model_imputed[predictor_cols]  [Cell 11]
  ↓
scaler.fit_transform(X_base) ← FULL DATA  [Cell 13]
  ↓
GridSearchCV(RF, param_grid, cv=3) on X_scaled [Cells 15]
  ↓
train_test_split(X_scaled, random_state=42) [Cell 16]  — 80/20 random
  ↓
RF refit on X_train, evaluate on X_test  [Cell 16]
  ↓
Feature importances [Cell 19]
  ↓
GradientBoostingRegressor comparison [Cells 29–33]
  ↓
PHASE 2: PyTorch NN 10→32→16→1 [Cells 40–46]
  ↓
CHRI = NN output, scaled 0–100  [Cell 46]
  ↓
CHRI tiers (qcut 3 equal groups)  [Cell 46]
  ↓
Folium map [Cell 61]
```

**Components distinguished:**
- Phase 1 (Cells 4–34): Predictive regression — 10 separate RF models, one per disease
- Phase 2 (Cells 35–66): Index construction — Neural Network, not PCA; NN target = mean of 10 diseases
- Geographic analysis: Folium map only (no Moran's I, no SVI divergence in trail notebook)
- External validation: Not present in trail notebook (no USALEEP LE correlation, no age test)

---

## 3. Justified Methodological Decisions

| Decision | Assessment |
|---|---|
| Random Forest as primary model | Justified — interpretable feature importances, robust to collinearity, appropriate for tabular data at this scale |
| 25 PLACES predictors from same BRFSS pipeline | Defensible for predictive task; must be disclosed as circularity for any causal or generalization claim |
| Mean imputation for missing values | Reasonable — PLACES data has low missingness; more complex imputation not warranted |
| GridSearchCV 3-fold CV | Acceptable; CV folds must be on training data only (see P0-1) |
| Standardizing predictors before RF | Unnecessary for tree models but harmless; required for NN phase |
| Gradient Boosting as comparison | Good practice — shows RF competitive |
| Equal-count tercile tiers for CHRI | Appropriate for relative ranking; must not be presented as substantive thresholds |

---

## 4. Unsupported Assumptions and Claims

**A. "RF identifies medically meaningful relationships" (Cell 22–26 markdown)**  
The notebook presents RF feature importances as clinical validation: "confirming that the model is capturing medically meaningful relationships rather than statistical noise." This is unsupported. Feature importances identify geographic correlates of BRFSS-estimated disease rates, not causal mechanisms. The same BRFSS survey pipeline underlies both predictors and targets — high importance may reflect shared survey characteristics, not epidemiological signal.

**B. Screening utilization = geographic access to care**  
Mammography and colonoscopy screening rates are BRFSS self-report (did you receive this service in the past X years?). These measure utilization behavior, not geographic proximity to screening facilities. Presenting high screening in high-cancer tracts as a "detection effect" is a hypothesis, not an established finding.

**C. NN CHRI = latent disease burden**  
The NN is trained to predict the arithmetic mean of the 10 disease columns from those same columns' hidden representation. The CHRI it produces approximates a weighted mean of its own inputs, with the weights learned to minimize a reconstruction loss to the mean. This is not equivalent to PCA's principal-component extraction of maximum-variance direction. The NN CHRI is undefined outside the training distribution and provides no loadings for interpretation.

**D. CHRI tier labels as substantive risk thresholds**  
Tercile boundaries (Low/Medium/High) are relative ranks, not clinically validated thresholds. A "High" CHRI tract is in the top third of this dataset — it does not establish elevated risk relative to any external standard.

**E. Pre-mortality-peak framing (prior README, not in trail notebook)**  
The claim that divergent tracts (SVI-low, CHRI-high) represent "elevated burden not yet translated into excess mortality" is not supported by within-subgroup evidence. The analysis script's own output showed r=0.027 (p=0.609) between CHRI and LE within the 760 divergent tracts. The near-average LE (79.5 years) is a group-level finding; CHRI does not predict LE variation within that subgroup.

---

## 5. Confirmed Defects and Unresolved Concerns

### P0 — Invalidates Results or Central Conclusions

**P0-1: Data Leakage — Imputer and Scaler Fitted on Full Dataset**

| Field | Detail |
|---|---|
| **File / Cell** | `DATA602_TEAM2_Project.ipynb`, Cells 9, 13, 16 |
| **Evidence** | Cell 9: `imputer.fit_transform(df_model)` on all 78,445 rows; Cell 13: `scaler.fit_transform(X_base)` on all rows; Cell 16: `train_test_split` on already-transformed `X_scaled` |
| **Status** | CONFIRMED |
| **Consequence** | Test-set rows participated in computing imputation means and scaling parameters. Test R² is optimistically biased — the magnitude depends on how much missingness exists and how different test tracts are from training tracts. Under a random 80/20 split the bias is typically small but non-zero. Under geographic holdout (withheld states) the bias can be material. |
| **Fix** | Use `sklearn.pipeline.Pipeline([('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler()), ('model', RandomForestRegressor())])`. Fit the pipeline on training data only. |

**P0-2: No Geographic Holdout — Random 80/20 Split**

| Field | Detail |
|---|---|
| **File / Cell** | Cell 16: `train_test_split(X_scaled, test_size=0.2, random_state=42)` |
| **Evidence** | No `stateabbr` stratification. No withheld states. All 50 states + DC contribute to both train and test. |
| **Status** | CONFIRMED |
| **Consequence** | Random 80/20 splits census tracts that are geographically adjacent or in the same metro. The model sees tracts from every state during training and is tested on a random 20% from those same states. Spatial autocorrelation (Moran's I ≈ 0.484 from prior analysis) means test tracts are not independent of training tracts. The reported test R² measures interpolation, not geographic generalization. The claim that "models generalize to unseen geographies" cannot be supported by this design. |
| **Fix** | Withhold 10 states fully (by `stateabbr`). Train on the remaining 40 states. Evaluate on 10 withheld states. |

**P0-3: CHRI Built via Neural Network, Not PCA**

| Field | Detail |
|---|---|
| **File / Cells** | Cells 40–46: PyTorch `nn.Sequential(fc1=Linear(10,32), fc2=Linear(32,16), fc3=Linear(16,1))` |
| **Evidence** | Cell 40: `y = df_model_imputed[target_cols].values` (target = raw disease values); NN predicts mean of diseases via hidden layers; output scaled 0–100 as CHRI |
| **Status** | CONFIRMED |
| **Consequence** | NN CHRI (a) has no interpretable loadings, (b) cannot be reproduced without the trained weights, (c) is not equivalent to PCA's maximum-variance decomposition, (d) is trained to minimize reconstruction loss to the arithmetic mean — a linear weighted-mean approximation with nonlinear transformation, not a principled composite index |
| **Fix** | Replace with `sklearn.decomposition.PCA(n_components=1)` on 10 standardized disease columns. Add KMO test and Bartlett's sphericity test. Report PC1 loadings table. |

---

### P1 — Materially Affects Validity, Generalization, or Usefulness

**P1-1: BRFSS Co-Estimation Circularity**

| Field | Detail |
|---|---|
| **File / Cell** | Cell 8 (predictor definition), project documentation |
| **Evidence** | All 25 predictors (access2, checkup, cholscreen, binge, csmoking, lpa, depression, isolation, foodinsecu, etc.) are CDC PLACES BRFSS model-based prevalence estimates generated by the same MrP (Multilevel Regression and Poststratification) pipeline as the 10 disease targets. The 2024 PLACES release uses BRFSS 2021 survey data for all measures. |
| **Status** | CONFIRMED |
| **Consequence** | Model performance partly reflects shared estimation structure — survey weights, geographic smoothing, MrP model coefficients — rather than purely epidemiological relationships. R² cannot be interpreted as "behavioral factors explain X% of disease variation" without this qualification. High R² for cancer (RF ≈ 0.94–0.95 from prior work) is consistent with both strong epidemiological signal AND shared estimation artifacts. |
| **Resolution** | Disclose explicitly in every results section. Add Limitation cell. Cannot be fixed by pipeline changes. |

**P1-2: Cancer Outcome Aggregation**

| Field | Detail |
|---|---|
| **File / Cell** | Cell 8: `'cancer_crudeprev'` as single target |
| **Evidence** | CDC PLACES CANCER_CrudePrev = model-based estimate of "ever diagnosed with any cancer excluding skin cancer," covering 100+ ICD-10 categories. Reviewer statement: "Cancer prevalence is also quite different from incidence or stage at diagnosis, and screening utilization is not the same as geographic accessibility to care." |
| **Status** | CONFIRMED — structural limitation of the data source |
| **Consequence** | (a) Breast cancer screening (mammography) rates predict CANCER_CrudePrev partly through detection effects, not via higher underlying incidence — this is a known epidemiological artifact. (b) RF feature importances for cancer cannot be interpreted disease-mechanistically. (c) High screening in a tract → more detected cases → higher prevalence. (d) Cancer's separate geographic axis (PC2 in PCA) reflects this structural difference. |
| **Resolution** | Add dedicated disclosure cell for cancer. Present RF cancer results with explicit detection-effect caveat. Show cancer's PC2 separation in CHRI diagnostics. |

**P1-3: Feature Importance Presented as Medical Validation**

| Field | Detail |
|---|---|
| **File / Cells** | Cells 22–26 markdown ("Medical Interpretation of Top Predictors," "Medical Validation of Random Forest Feature Importance") |
| **Evidence** | Trail notebook states importances show "strong agreement with established epidemiological and clinical research, confirming that the model is capturing medically meaningful relationships rather than statistical noise." |
| **Status** | CONFIRMED overstatement |
| **Consequence** | SHAP/feature importances identify which BRFSS-estimated predictors co-vary with BRFSS-estimated disease rates across census tracts. This is not equivalent to epidemiological causal validation. The agreement with known associations may partly reflect shared BRFSS estimation — a sleep-disorder predictor correlating with COPD outcomes could reflect shared survey methodology rather than independent epidemiological signal. |
| **Resolution** | Replace "Medical Validation" framing with "Geographic Correlates." Add disclaimer: "Feature importances identify predictors that co-vary with disease rates in this dataset. They do not establish causal mechanisms." |

**P1-4: No Baseline Comparison**

| Field | Detail |
|---|---|
| **File / Cell** | Cell 16, 30 — no baseline computed |
| **Evidence** | No null model (mean of training distribution), no simple linear regression, no disease-mean baseline reported |
| **Status** | CONFIRMED gap |
| **Consequence** | R² = 0.94 for cancer sounds impressive; without a baseline it is unknown whether a simple demographic variable achieves R² = 0.90. Reviewer: "it's not clear what additional information the models provide." |
| **Resolution** | Add `DummyRegressor(strategy='mean')` as baseline for each disease. Report baseline R² alongside RF R². |

**P1-5: Bootstrap CIs Not Computed**

| Field | Detail |
|---|---|
| **File / Cell** | Cell 16 — single-seed point estimates only |
| **Evidence** | `random_state=42` throughout. No resampling. |
| **Status** | CONFIRMED gap |
| **Consequence** | A single-seed 80/20 split gives one draw from the distribution of test R². Without CIs, cannot assess whether differences between diseases are meaningful or seed-dependent. |
| **Resolution** | Add 200-resample bootstrap on the test set (or on holdout states). Report 95% CI for each disease R². |

---

### P2 — Efficiency, Clarity, Maintainability

**P2-1: Hardcoded Relative Data Path (Cell 6)**  
`pd.read_csv("PLACES__Census_Tract_Data_...")` — relative path fails for any user not running the notebook from the directory containing the CSV. Fix: configurable `DATA_PATH` variable at top of notebook.

**P2-2: No Pinned Library Versions**  
`requirements.txt` has no version pins (trail notebook uses `>=` only). PyTorch and scikit-learn API changes between versions. Fix: pin to specific tested versions.

**P2-3: GridSearchCV Parameter Grid Is Narrow**  
Cell 15: `n_estimators: [150, 250, 350]`, `max_depth: [None, 10, 20]`. Only 9 combinations. `min_samples_leaf` and `max_features` not tuned — often the most important RF hyperparameters. Fix: add `min_samples_leaf: [1, 5, 10]` and `max_features: ['sqrt', 0.5]`.

**P2-4: CHRI Tiers Not Justified as Substantive**  
`pd.qcut(df_clean['CHRI'], 3, labels=['low','medium','high'])` creates equal-count bins with no epidemiological basis. Cells 57, 65, 66 treat these as meaningful risk categories. Fix: label as "relative ranking only."

**P2-5: No Outputs Saved**  
No results are saved to CSV. Notebook must be re-run from scratch to reproduce any number. Fix: save model results, feature importances, and CHRI scores to `outputs/` on each run.

---

## 6. Prioritized Proposed Changes

### P0 Fixes (Required Before Any Results Are Reported)

**Fix 1: Data Leakage → sklearn Pipeline**
```python
# Replace Cells 9, 13, 16 with:
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Geographic holdout
all_states = df['stateabbr'].unique()
np.random.seed(42)
holdout_states = np.random.choice(all_states, size=10, replace=False)
train_mask = ~df['stateabbr'].isin(holdout_states)

X_train = df.loc[train_mask, predictor_cols]
X_test  = df.loc[~train_mask, predictor_cols]
y_train = df.loc[train_mask, target_cols]
y_test  = df.loc[~train_mask, target_cols]

pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(random_state=42, n_jobs=-1))
])
# GridSearchCV inside this pipeline — imputer+scaler fit only on CV training folds
```
**Reason:** Imputer mean and scaler parameters must not be derived from test data.  
**Tradeoff:** State-holdout reduces training size by ~20%; R² will be lower than random-split estimates — this is the correct number.  
**Success criterion:** Test R² computed from withheld states only, with bootstrap CI.

**Fix 2: CHRI → PCA**
```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Y = df[target_cols].values
scaler_pca = StandardScaler()
Y_std = scaler_pca.fit_transform(Y)

pca = PCA(n_components=2)
pca.fit(Y_std)

# Orient PC1: positive = higher burden
if pca.components_[0].mean() < 0:
    pca.components_[0] *= -1

chri_raw = Y_std @ pca.components_[0]
df['CHRI_scaled'] = (chri_raw - chri_raw.min()) / (chri_raw.max() - chri_raw.min()) * 100
```
**Add diagnostics:**
- KMO test (target ≥ 0.70 for adequate factorability)
- Bartlett's sphericity test (p < 0.001 expected)
- PC1 loadings bar chart
- PC2 to show cancer's separation
- Leave-one-disease-out stability check

**Reason:** PCA provides interpretable loadings, standard psychometric validation, and reproducible results without trained weights.

### P1 Fixes (Required for Honest Reporting)

**Fix 3: Disclosure cells — add to notebook, not just README**

Add a Limitations cell after every results section:

> **Limitation — BRFSS Co-Estimation:** All 25 predictors and all 10 disease targets are CDC PLACES BRFSS model-based estimates generated by the same MrP pipeline. Models predict BRFSS estimates from other BRFSS estimates. Apparent predictive strength partly reflects shared estimation structure. R² cannot be interpreted as the proportion of true disease variation explained by behavioral factors.

> **Limitation — Cancer:** CANCER_CrudePrev aggregates over 100+ cancer types. Prevalence (ever diagnosed, alive) differs from incidence or stage. High screening rates predict high prevalence partly through detection, not higher underlying incidence.

> **Limitation — Feature Importance:** RF importances identify geographic correlates of PLACES estimates within this dataset. They do not identify causal drivers of disease.

> **Limitation — Divergent Subgroup:** Within the 760 divergent tracts, CHRI does not significantly predict LE variation (r = 0.027, p = 0.61, n ≈ 375). The near-average LE (79.5 years) is a group-level observation, not a gradient within the subgroup.

---

## 7. Controlled Experiment Plan

**Experiment A — Leakage Impact Quantification**  
Before: test R² from random split on leaked scaled data.  
After: test R² from Pipeline fit on training data, evaluated on withheld states.  
Metric: R² per disease, with 95% bootstrap CI.  
Success: documented difference; "After" values used in all reporting.

**Experiment B — PCA vs NN CHRI Stability**  
Compare PCA CHRI rank order vs NN CHRI rank order: Spearman ρ.  
Assess whether 760-tract divergence count changes across CHRI methods.  
Success: ρ reported; divergence count reported for both methods.

**Experiment C — Baseline Comparison**  
Add `DummyRegressor(strategy='mean')` baseline per disease.  
Report: RF R² minus Dummy R² = "lift over baseline."  
Success criterion: lift quantified and reported; reviewer question "what do models add?" answered numerically.

**Experiment D — Subgroup LE Disclosure**  
Compute Pearson r(CHRI, LE) within divergent tracts (n = 375).  
Report alongside overall r = −0.464.  
Success: disclosed in all relevant sections; pre-mortality-peak claim qualified.

---

## 8. Checks Performed and Limitations

**Checks performed:**
- Full 68-cell trail notebook read (cell type, source, structure, variable names)
- Repo-only audit: 15 README claims traced to notebook code
- Reviewer correspondence reviewed (6 critiques + supplementary methodological concerns)
- Numbers cross-referenced: r(CHRI, LE), 760-tract count, R²(CHRI, age), Moran's I, KMO
- Subgroup r=0.027 confirmed from prior analysis script output

**What was not run:**
- Trail notebook was not executed — R² values from trail code cells 15–16 are from prior run outputs
- PCA diagnostics not recomputed (KMO = 0.835 from prior chri_validation.ipynb, not re-verified)
- Moran's I not recomputed (I = 0.484 from prior analysis)
- State-holdout results not recomputed (source notebook missing from current repo state)

**Limitations of this audit:**
- Trail notebook was read but not executed; actual run outputs may differ from code as written
- Raw CSV not read during this audit (data integrity checks not performed)
- chri_validation.ipynb and corrected_pipeline.ipynb are deleted — PCA and state-holdout results cannot be re-verified from existing files

---

## 9. Revised Methodology Appropriate to This Project

The CDC PLACES project is a **descriptive epidemiological analysis** with a **predictive component**. It is not a randomized trial, a causal study, or a prospective cohort. The appropriate methodology is:

| Component | Recommended approach |
|---|---|
| Predictive models | RF in sklearn Pipeline; 10-state geographic holdout; bootstrap CIs; baseline comparison |
| CHRI | PCA on 10 standardized disease columns; KMO + Bartlett's diagnostics; PC1 loadings disclosed; PC2 shown for cancer |
| External validation | USALEEP LE correlation (independent dataset, not BRFSS); age confounding test with pre-specified R² threshold |
| Spatial analysis | Moran's I on CHRI; acknowledge residual spatial dependence as limitation |
| Feature importance | Disclosed as geographic correlates of PLACES estimates; causal language removed |
| Cancer | Presented with detection-effect caveat; PC2 shown; not compared mechanistically to other diseases |
| Divergent tracts | Sensitivity grid for threshold choices; subgroup r=0.027 disclosed; "pre-mortality-peak" framed as hypothesis |
| Epidemiological motivation | "What models add" section: prediction of unobserved/future tracts; geographic predictor ranking; composite index not in PLACES data |

**What this project can legitimately contribute:**  
1. A reproducible, PCA-based composite health risk index for all US census tracts, with psychometric validation.  
2. Geographic predictor patterns for 10 chronic diseases, explicitly framed as BRFSS co-estimates with disclosed circularity.  
3. Identification of a subgroup of tracts where socioeconomic indicators underestimate chronic disease burden — a geographic targeting signal for public health programs, with honest uncertainty about the mechanism.

---

*Audit based on direct evidence from notebook cells and analysis output files. No rationales have been invented to defend existing choices.*
