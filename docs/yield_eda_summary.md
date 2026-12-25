# Haryana Wheat Yield — Verified EDA Summary (1978–2017)

> **Source:** ICRISAT District-Level Agricultural Dataset (`datasets/processed/haryana_wheat_yield_processed.csv`).  
> **Limitation:** Historical observations end in **2017**; do not treat as live/current data.

## 1. Data Integrity
- Shape: `280` rows x `4` columns (balanced panel: `7` districts x `40` years, `1978–2017`)
- Missing values: `0`
- Duplicate `(district, year)` pairs: `0`
- Invalid rows (`area <= 0` or `yield <= 0`): `0`

## 2. Target (`yield_kg_per_ha`) & Area (`area_1000_ha`) Summary
- Yield mean: `3605.21` kg/ha | median: `3727.22` | std: `830.30` | min: `1697.25` | max: `5541.52` | skew: `-0.29`
- Area mean: `302.19` (1000 ha) | median: `247.76` | std: `186.48` | min: `71.10` | max: `879.49` | skew: `1.21`

## 3. Decade-wise Mean Yield (7-District Average)
- 1978–1987: `2470.64` kg/ha
- 1988–1997: `3496.39` kg/ha
- 1998–2007: `3955.57` kg/ha
- 2008–2017: `4498.23` kg/ha

## 4. District Mean Yield Ranking (1978–2017)
- Karnal: `3909.23` kg/ha
- Hissar: `3833.63` kg/ha
- Jind: `3709.91` kg/ha
- Mahendragarh / Narnaul: `3598.85` kg/ha
- Rohtak: `3572.63` kg/ha
- Gurgaon: `3385.55` kg/ha
- Ambala: `3226.65` kg/ha

## 5. Correlation & Confounding Check
- Pooled `r(year, yield)`: `0.885` (Spearman `0.886`)
- Pooled `r(area, yield)`: `0.406` (Spearman `0.396`)
- Year-detrended partial `r(area, yield)`: `0.392`

## 6. Notable Historical Shocks & Data Artifacts
- Largest 7-district mean YoY drop: `2014` (`-821.12` kg/ha)
- Largest 7-district mean YoY jump: `1988` (`+612.41` kg/ha)
- Synchronized **1989** cultivated area spike observed in Karnal, Ambala, Mahendragarh / Narnaul, and Jind (reverts in 1990). Flagged for sensitivity testing in Phase 3; retained for now.

## 7. Saved Figures (`artifacts/eda/`)
- `01_yield_distribution.png`
- `02_area_distribution_by_district.png`
- `03_district_yield_comparison.png`
- `04_yearly_yield_and_area_trends.png`
- `05_area_vs_yield_and_correlation.png`
