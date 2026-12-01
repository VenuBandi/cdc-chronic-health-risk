# Data

Raw data files are **not committed** to this repository (too large for git).

## Required files

| File | Source | Place at path |
|---|---|---|
| CDC PLACES 2024 (Census Tract, GIS Friendly Format) | [data.cdc.gov](https://data.cdc.gov/500-Cities-Places/PLACES-Local-Data-for-Better-Health-Census-Tract-D/cwsq-ngmh) | Update `DATA_PATH` in each notebook config cell |
| SVI 2022 (tract level) | [atsdr.cdc.gov](https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html) | Update `SVI_PATH` in notebook 02 and 03 |
| USALEEP tract life expectancy | [cdc.gov/nchs/nvss/usaleep](https://www.cdc.gov/nchs/nvss/usaleep/usaleep.html) | Update `USALEEP_PATH` in notebook 03 |
| ACS 5-yr 2022 median age by tract | Census API (B01002_001E) | Update `ACS_AGE_PATH` in notebook 03 |

All paths are set in the **config cell at the top of each notebook** — change them to match your local file locations.
