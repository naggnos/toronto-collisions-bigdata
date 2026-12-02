# Experiment Record: Deliverable 2 (Implementation and Evaluation)

**Project:** Weather, Operating Speed and Exposure: Toronto Motor-Vehicle Collisions, 2014–2025
**Team:** Gan Song, Mingye Lang · **Course:** CSCI 6886 Big Data Analytics
**Repository:** https://github.com/naggnos/toronto-collisions-bigdata
**Record generated:** 2026-12-02 09:32

Sections follow the Deliverable 2 requirements. Numbers are filled in automatically from `results/tables/` and the run log `results/log/experiment_log.jsonl`. Text in [brackets] is for us to complete.

## 0. Run information

|  | value |
|---|---|
| machine | arm64 · 18 physical / 18 logical cores · 51.5 GB RAM |
| operating system | macOS-27.0.1-arm64-arm-64bit-Mach-O |
| Python | 3.13.14 |
| Java | openjdk version "17.0.20.1" 2026-08-18 |
| pyspark | 4.3.0 |
| pandas | 2.3.3 |
| pyarrow | 26.0.1 |
| duckdb | 2.0.1 |
| statsmodels | 0.15.0 |
| sklearn | 1.9.1 |
| torch | 2.15.0 |
| shap | 0.54.1 |
| numpy | 2.5.5 |


**Run history**

| time | step | status | git_commit | duration (min) |
|---|---|---|---|---|
| 2026-12-01T12:29:44 | run notebook 00_manifest_and_parquet | ok | 54c4759 | 1.0 |
| 2026-12-01T12:29:52 | run notebook 01_data_quality_eda | ok | 54c4759 | 0.2 |
| 2026-12-01T12:42:35 | run notebook 00_manifest_and_parquet | ok | 8bbe220 | 1.7 |
| 2026-12-01T12:42:43 | run notebook 01_data_quality_eda | ok | 8bbe220 | 0.1 |
| 2026-12-01T12:47:10 | run notebook 03_pipeline | ok | 8bbe220 | 2.3 |
| 2026-12-01T12:48:16 | run notebook 04_e1_weather_collisions | ok | 8bbe220 | 1.1 |
| 2026-12-01T12:48:24 | run notebook 05_e2_speed | failed | 8bbe220 | 0.1 |
| 2026-12-01T15:08:27 | run notebook 00_manifest_and_parquet | ok | 93e4425 | 1.3 |
| 2026-12-01T15:08:36 | run notebook 01_data_quality_eda | ok | 93e4425 | 0.1 |
| 2026-12-01T15:10:32 | run notebook 03_pipeline | ok | 93e4425 | 1.9 |
| 2026-12-01T15:11:33 | run notebook 04_e1_weather_collisions | ok | 93e4425 | 1.0 |
| 2026-12-01T15:12:41 | run notebook 05_e2_speed | ok | 93e4425 | 1.1 |
| 2026-12-01T15:25:03 | run notebook 06_e3_exposure | ok | 93e4425 | 12.4 |
| 2026-12-02T08:52:58 | E4 pilot | ok | a150a65 | 1.2 |
| 2026-12-02T09:27:24 | E4 full design | ok | a150a65 | 34.4 |
| 2026-12-02T09:27:28 | run notebook 02_e4_tool_comparison | ok | a150a65 | 0.0 |
| 2026-12-02T09:32:14 | run notebook 07_robustness | ok | a150a65 | 4.8 |


## 1. Objective

Implement the Deliverable 1 proposal: integrate five open datasets (about 416 million records, 17.3 GB), process them with a Big Data framework, fit the planned models, and run experiments E1–E4 to answer:

- **Primary question:** How is weather associated with the frequency and severity of collisions in Toronto (2014–2025), and to what extent do measured vehicle speeds and travel exposure explain this association?
- **RQ1 (main, E1):** weather vs collisions per hour and probability of injury/fatality
- **RQ2 (supporting, E2):** do WYS-measured speeds fall in adverse weather; are faster sites associated with more collisions nearby?
- **RQ3 (supporting, E3):** cyclist collisions per Bike Share trip by weather
- **RQ4 (E4):** pandas vs DuckDB vs PySpark for this workload

## 2. Data preparation and exploratory analysis

### 2.1 Data loaded

|  | value |
|---|---|
| raw files in manifest / present / size verified | 516 / 516 / 516 |
| collision records (all years) | 825,265 |
| collision records 2014–2025 | 790,769 |
| composite weather city-hours | 105,192 |
| WYS speed-bin rows 2017–2025 | 2017: 1,463,127, 2018: 6,489,803, 2019: 20,178,985, 2020: 29,604,155, 2021: 31,949,329, 2022: 40,956,086, 2023: 43,470,527, 2024: 50,514,985, 2025: 50,211,219 |
| WYS signs with locations | 1,212 |


### 2.2 Missing values, duplicates, cleaning and preprocessing

| Issue | Treatment |
|---|---|
| 16.3% of collisions have no coordinates (NSA, 0/0) | kept for city-wide models; excluded only from spatial joins |
| Located records identical except for ID | flagged (`is_duplicate`); models re-estimated without them (robustness) |
| 680 of 683 fatal collisions lack the injury flag; 4 missing injury flags | severe = injury flag or ≥ 1 fatality |
| No weather station records all variables | composite city-hour table: precipitation from Toronto City (fallback City Centre), visibility and weather text from Pearson (fallback City Centre); every filled value flagged |
| Weather in standard time, collisions/WYS in local clock time | weather converted to local time; DST transition hours flagged |
| Two WYS timestamp formats | parsed from the first 13 characters |
| COVID-19 break (2020–2021) | indicator in every model; robustness check excluding 2020–2021 |
| Raw WYS CSV (10 GB/year) | converted once to Parquet partitioned by year/month |


**Recomputed data-quality figures**

| issue | value |
|---|---|
| 1 missing coordinates | 129,174 (16.3%) |
| 2 severe share | 13.7% |
| 2 located duplicates | 5,896 |
| 3 distinct located points | 18,526 points for 661,595 records |
| 5 DST transition hours flagged | 24 |
| 4 hours with precipitation from fallback station | 942 |


### 2.3 Exploratory analysis

**Collisions per city-hour by weather (unadjusted)**

| weather_cat | collisions_per_hour | hours | vs_dry |
|---|---|---|---|
| dry_clear | 7.229 | 88,336 | 1.000 |
| low_visibility | 4.675 | 289 | 0.647 |
| rain | 8.543 | 10,083 | 1.182 |
| snow | 9.978 | 6,484 | 1.380 |


![Figure A. Annual collisions, 2014–2025, with the COVID-19 period shaded](figures/fig_annual_collisions.png)

*Figure A. Annual collisions, 2014–2025, with the COVID-19 period shaded*


![Figure B. Mean collisions per city-hour by weather and by hour of day](figures/fig_collisions_by_weather.png)

*Figure B. Mean collisions per city-hour by weather and by hour of day*


![Figure C. Distribution of speeds recorded by WYS signs, 2017–2025](figures/fig_wys_speed_distribution.png)

*Figure C. Distribution of speeds recorded by WYS signs, 2017–2025*


**Main EDA findings:** [2–3 sentences: unadjusted weather differences, COVID-19 drop, severity by road user]

## 3. Big Data processing implementation

Framework: **Apache Spark 4.3.0** (PySpark, local mode `local[*]`, driver memory 24g). Input data is stored as Parquet partitioned by year/month.


| # | Spark operations | Output | Why it matters |
|---|---|---|---|
| 1 | `groupBy` + window functions (cumulative sum over speed bins) + broadcast join of posted limits | sign-hour speed metrics (volume, mean, 85th percentile, share speeding) | reduces the raw speed-bin rows to one row per sign-hour for RQ2 |
| 1b | inner join with the weather table, filter by sign active period | sign-hour panel | input of the speed fixed-effects model |
| 2 | `groupBy` (date, hour) + left join to the full 105,192-hour grid | city-hour panel | input of the frequency model (RQ1); hours with no collisions kept as zeros |
| 3 | grid-based spatial join: cell keys, cross join with 9 neighbour offsets, distance filter, `row_number` window | nearest active sign within 100/150/250/500 m for each collision | links collisions to measured speeds (RQ2) |
| 4 | filter, `countDistinct`, weighted aggregation, joins | sign-level table | speed–collision model (RQ2) |
| 5 | `unionByName` of files with different headers, timestamp parsing with several formats, broadcast join to stations, `groupBy` | neighbourhood-hour trips and cyclist collisions | exposure model (RQ3) |


**Output sizes**

|  | rows |
|---|---|
| WYS speed-bin rows (2017-2025) | 274,838,216 |
| sign-hours | 34,155,508 |
| sign-hour panel | 28,737,366 |
| city-hours | 105,192 |
| collision-level rows | 790,769 |
| neighbourhood-hours | 2,423,110 |


**Execution time per step**

|  | seconds |
|---|---|
| 1 sign-hour aggregation | 51.9 |
| 1b sign-hour x weather join | 10.9 |
| 2 city-hour panel | 1.1 |
| 3 spatial join (4 radii) | 4.0 |
| 4 sign-level tables | 9.8 |
| 5 Bike Share trips -> neighbourhood-hour | 15.4 |


**Bike Share trips matched to a station location**

| year | trips | share_matched |
|---|---|---|
| 2,019 | 2,439,517 | 0.873 |
| 2,020 | 2,911,059 | 0.876 |
| 2,021 | 3,575,182 | 0.880 |
| 2,022 | 4,300,240 | 0.894 |
| 2,023 | 5,713,141 | 0.925 |
| 2,024 | 6,953,094 | 0.951 |
| 2,025 | 7,812,520 | 0.961 |


The same aggregation and joins were also implemented in pandas and DuckDB for E4 (Section 6), and all three produced identical outputs.

## 4. Machine learning model

**Main model: collision severity classifier** (target: injury or fatal = 1).

- Features: rain, snow, visibility < 1 km and 1–5 km, temperature band, snow on ground, hours since precipitation, hour, day of week, month, holiday, school day, daylight, COVID-19 period, road-user flags
- Split by time: train 2014–2022, validation 2023 (tuning, threshold), test 2024–2025
- Class imbalance (≈ 13.7% positive): class weights / `pos_weight`; accuracy is not used because predicting "not severe" for everything is ≈ 86% accurate
- Models: logistic regression (scikit-learn), **logistic regression in PyTorch** (one linear layer, `BCEWithLogitsLoss(pos_weight)`, Adam, early stopping on validation PR-AUC), gradient-boosted trees (tuned on 2023)
- Baselines: majority class; logistic regression with time variables and road users only
- Metrics: PR-AUC (primary), recall, F1 (threshold chosen on 2023), ROC-AUC, calibration

Sample sizes: train 585,499, val 67,543, test 137,727


Selected GBT: learning rate 0.05, max leaf nodes 15 (validation PR-AUC 0.510). PyTorch best epoch: 20.


**Test-set results (2024–2025)**

|  | PR-AUC | ROC-AUC | precision | recall | F1 | threshold | positive_rate | accuracy |
|---|---|---|---|---|---|---|---|---|
| majority class | 0.151 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.151 | 0.849 |
| logistic, time only | 0.443 | 0.725 | 0.466 | 0.513 | 0.488 | 0.647 | 0.151 | 0.838 |
| logistic | 0.448 | 0.725 | 0.466 | 0.513 | 0.488 | 0.646 | 0.151 | 0.838 |
| gradient-boosted trees | 0.445 | 0.723 | 0.467 | 0.500 | 0.483 | 0.757 | 0.151 | 0.839 |
| logistic (PyTorch) | 0.447 | 0.724 | 0.466 | 0.513 | 0.488 | 0.661 | 0.151 | 0.838 |


![Figure D. Precision–recall curves and calibration on the 2024–2025 test set](figures/fig_e1_severity_pr_calibration.png)

*Figure D. Precision–recall curves and calibration on the 2024–2025 test set*


![Figure E. PyTorch logistic regression: training loss and validation PR-AUC](figures/fig_e1_torch_training.png)

*Figure E. PyTorch logistic regression: training loss and validation PR-AUC*


![Figure F. Feature importance of the gradient-boosted trees (mean |SHAP|)](figures/fig_e1_shap.png)

*Figure F. Feature importance of the gradient-boosted trees (mean |SHAP|)*


**Interpretation:** [what PR-AUC above the baseline means; which features drive severity]

## 5. Experiments and research questions

### RQ1 (main): weather, collision frequency and severity (E1)

**Question.** After controlling for hour, day of week, season, year and COVID-19, how are rain, snow, low visibility and low temperature associated with collisions per hour and with the probability of injury or fatality?


**Experiment.** Negative binomial regression on 105,192 city-hours (checked against Poisson; compared with a time-only model and the same-hour-of-week average out of sample), and logistic regression for severity.


**Model checks**

|  | value |
|---|---|
| Poisson Pearson dispersion | 2.0350 |
| NB alpha | 0.1070 |
| AIC Poisson | 552,593.5201 |
| AIC NB | 528,096.5163 |
| AIC NB time-only | 532,726.3937 |
| LR NB vs Poisson | 24,499.0038 |
| p | 0.0000 |
| LR weather terms (NB vs NB time-only) | 4,649.8774 |
| df | 10.0000 |
| p  | 0.0000 |


**Incidence rate ratios (frequency)**

|  | estimate | ci_low | ci_high | p_value |
|---|---|---|---|---|
| C(temp_bin, Treatment('10_20'))[T.-10_0] | 1.045 | 1.028 | 1.062 | 0.000 |
| C(temp_bin, Treatment('10_20'))[T.-50_-10] | 1.278 | 1.248 | 1.308 | 0.000 |
| C(temp_bin, Treatment('10_20'))[T.0_10] | 0.960 | 0.949 | 0.972 | 0.000 |
| C(temp_bin, Treatment('10_20'))[T.20_50] | 1.059 | 1.048 | 1.071 | 0.000 |
| rain | 1.164 | 1.147 | 1.181 | 0.000 |
| snow | 1.234 | 1.213 | 1.255 | 0.000 |
| vis_lt1 | 1.507 | 1.447 | 1.570 | 0.000 |
| vis_1to5 | 1.218 | 1.196 | 1.241 | 0.000 |
| snow_on_ground | 1.086 | 1.074 | 1.098 | 0.000 |
| np.log1p(hours_since_precip) | 1.005 | 1.002 | 1.008 | 0.003 |
| holiday | 0.586 | 0.571 | 0.602 | 0.000 |
| school_day | 1.096 | 1.082 | 1.111 | 0.000 |
| daylight | 0.855 | 0.843 | 0.867 | 0.000 |
| covid | 0.501 | 0.486 | 0.516 | 0.000 |


**Out-of-sample error, 2024–2025**

|  | MAE | RMSE |
|---|---|---|
| same-hour-of-week average (2023) | 2.685 | 4.531 |
| NB, time variables only | 2.780 | 4.578 |
| NB, time + weather | 2.773 | 4.447 |


**Odds ratios (severity)**

|  | estimate | ci_low | ci_high | p_value |
|---|---|---|---|---|
| C(temp_bin, Treatment('10_20'))[T.-10_0] | 0.949 | 0.911 | 0.987 | 0.010 |
| C(temp_bin, Treatment('10_20'))[T.-50_-10] | 0.961 | 0.907 | 1.019 | 0.183 |
| C(temp_bin, Treatment('10_20'))[T.0_10] | 0.963 | 0.935 | 0.991 | 0.011 |
| C(temp_bin, Treatment('10_20'))[T.20_50] | 0.971 | 0.946 | 0.997 | 0.029 |
| rain | 1.067 | 1.031 | 1.104 | 0.000 |
| snow | 0.970 | 0.931 | 1.011 | 0.151 |
| vis_lt1 | 0.912 | 0.826 | 1.007 | 0.069 |
| vis_1to5 | 0.974 | 0.932 | 1.017 | 0.230 |
| snow_on_ground | 0.932 | 0.906 | 0.959 | 0.000 |
| np.log1p(hours_since_precip) | 1.002 | 0.994 | 1.010 | 0.635 |
| holiday | 0.920 | 0.857 | 0.988 | 0.022 |
| school_day | 1.021 | 0.988 | 1.054 | 0.213 |
| daylight | 0.941 | 0.910 | 0.973 | 0.000 |
| covid | 1.028 | 0.949 | 1.114 | 0.497 |
| automobile | 4.387 | 4.087 | 4.709 | 0.000 |
| motorcycle | 8.401 | 7.838 | 9.005 | 0.000 |
| passenger | 17.371 | 17.039 | 17.710 | 0.000 |
| bicycle | 43.209 | 41.309 | 45.196 | 0.000 |
| pedestrian | 66.216 | 63.597 | 68.943 | 0.000 |


![Figure G. Collision frequency: incidence rate ratios with 95% CI](figures/fig_e1_irr.png)

*Figure G. Collision frequency: incidence rate ratios with 95% CI*


**H1 result**

- IRR rain (frequency): 1.164 (95% CI 1.147 to 1.181) → **supported**
- IRR snow (frequency): 1.234 (95% CI 1.213 to 1.255) → **supported**
- OR rain (severity): 1.067 (95% CI 1.031 to 1.104) → **supported**
- OR snow (severity): 0.970 (95% CI 0.931 to 1.011) → **not supported**


**What the results show:** [1–2 sentences]


### RQ2 (supporting): speed adaptation and speed–collision association (E2)

**Question.** Do WYS-measured speeds fall in adverse weather, and are higher-speed sites associated with more collisions nearby?


**Experiment.** Sign-hour linear model with sign and hour-of-week fixed effects (SEs clustered by sign); negative binomial model of collisions near each sign on its 85th-percentile speed and posted limit, with active days as exposure (150 m and 250 m).


**Speed change vs a dry, clear hour**

| level_0 | level_1 | estimate | se | ci_low | ci_high | p_value |
|---|---|---|---|---|---|---|
| 85th-percentile speed (km/h) | rain | -0.736 | 0.033 | -0.801 | -0.671 | 0.000 |
| 85th-percentile speed (km/h) | snow | -2.024 | 0.031 | -2.084 | -1.964 | 0.000 |
| 85th-percentile speed (km/h) | vis_lt1 | -1.788 | 0.040 | -1.866 | -1.710 | 0.000 |
| 85th-percentile speed (km/h) | vis_1to5 | -1.530 | 0.028 | -1.585 | -1.474 | 0.000 |
| 85th-percentile speed (km/h) | snow_on_ground | -0.527 | 0.025 | -0.576 | -0.478 | 0.000 |
| 85th-percentile speed (km/h) | temp_-10_0 | 0.266 | 0.042 | 0.184 | 0.347 | 0.000 |
| 85th-percentile speed (km/h) | temp_-50_-10 | -0.293 | 0.064 | -0.418 | -0.168 | 0.000 |
| 85th-percentile speed (km/h) | temp_0_10 | 0.421 | 0.028 | 0.365 | 0.477 | 0.000 |
| 85th-percentile speed (km/h) | temp_20_50 | -0.124 | 0.018 | -0.159 | -0.088 | 0.000 |
| share speeding (percentage points) | rain | -1.285 | 0.072 | -1.426 | -1.144 | 0.000 |
| share speeding (percentage points) | snow | -4.852 | 0.101 | -5.050 | -4.654 | 0.000 |
| share speeding (percentage points) | vis_lt1 | -3.517 | 0.108 | -3.729 | -3.306 | 0.000 |
| share speeding (percentage points) | vis_1to5 | -3.388 | 0.086 | -3.557 | -3.219 | 0.000 |
| share speeding (percentage points) | snow_on_ground | -1.357 | 0.073 | -1.500 | -1.213 | 0.000 |
| share speeding (percentage points) | temp_-10_0 | 0.991 | 0.130 | 0.735 | 1.246 | 0.000 |
| share speeding (percentage points) | temp_-50_-10 | -0.446 | 0.179 | -0.797 | -0.095 | 0.013 |
| share speeding (percentage points) | temp_0_10 | 1.319 | 0.090 | 1.143 | 1.496 | 0.000 |
| share speeding (percentage points) | temp_20_50 | -0.185 | 0.057 | -0.297 | -0.073 | 0.001 |


**Speed and nearby collisions**

| buffer_m | signs | collisions | IRR per km/h | ci_low | ci_high | LR vs limit-only | p | AIC limit-only | AIC with speed |
|---|---|---|---|---|---|---|---|---|---|
| 150 | 1,165 | 19,546 | 0.9825 | 0.9705 | 0.9946 | 8.0128 | 0.0046 | 7,910.6679 | 7,904.6551 |
| 250 | 1,165 | 43,280 | 0.9686 | 0.9583 | 0.9791 | 32.9483 | 0.0000 | 10,031.2439 | 10,000.2957 |


![Figure H. Change in 85th-percentile speed and share speeding by weather](figures/fig_e2_speed_change.png)

*Figure H. Change in 85th-percentile speed and share speeding by weather*


**H2 result**

- rain: change in 85th-pct speed (km/h): -0.736 (95% CI -0.801 to -0.671) → **supported**
- snow: change in 85th-pct speed (km/h): -2.024 (95% CI -2.084 to -1.964) → **supported**
- rain: change in share speeding (pp): -1.285 (95% CI -1.426 to -1.144) → **supported**
- snow: change in share speeding (pp): -4.852 (95% CI -5.050 to -4.654) → **supported**


**What the results show:** [1–2 sentences]


### RQ3 (supporting): cyclist risk per Bike Share trip (E3)

**Question.** With Bike Share trips as exposure, how does the cyclist collision rate per trip vary with weather?


**Experiment.** Negative binomial on neighbourhood-hours (2019–2025) with log(trips) as offset, compared with the same model without exposure; exact Poisson confidence intervals for rates.


**Rates per 100,000 trips**

| weather_cat | trips | collisions | hours | rate | ci_low | ci_high | trips_per_hour |
|---|---|---|---|---|---|---|---|
| dry_clear | 28,537,893 | 4,018 | 2,125,872 | 14.080 | 13.648 | 14.522 | 13.424 |
| low_visibility | 31,549 | 6 | 4,681 | 19.018 | 6.979 | 41.394 | 6.740 |
| rain | 2,062,319 | 369 | 210,021 | 17.892 | 16.113 | 19.815 | 9.820 |
| snow | 450,181 | 70 | 82,536 | 15.549 | 12.121 | 19.646 | 5.454 |


**IRRs with and without exposure**

| ('index', '') | ('per trip (offset log trips)', 'estimate') | ('per trip (offset log trips)', 'ci_low') | ('per trip (offset log trips)', 'ci_high') | ('per trip (offset log trips)', 'p_value') | ('total (no exposure)', 'estimate') | ('total (no exposure)', 'ci_low') | ('total (no exposure)', 'ci_high') | ('total (no exposure)', 'p_value') |
|---|---|---|---|---|---|---|---|---|
| C(temp_bin, Treatment('10_20'))[T.-10_0] | 1.059 | 0.859 | 1.305 | 0.594 | 0.775 | 0.632 | 0.951 | 0.015 |
| C(temp_bin, Treatment('10_20'))[T.-50_-10] | 0.787 | 0.408 | 1.519 | 0.476 | 0.451 | 0.235 | 0.865 | 0.017 |
| C(temp_bin, Treatment('10_20'))[T.0_10] | 1.122 | 0.993 | 1.267 | 0.065 | 0.942 | 0.837 | 1.060 | 0.323 |
| C(temp_bin, Treatment('10_20'))[T.20_50] | 0.972 | 0.888 | 1.064 | 0.538 | 1.077 | 0.986 | 1.176 | 0.100 |
| rain | 1.192 | 1.031 | 1.378 | 0.018 | 0.992 | 0.862 | 1.142 | 0.915 |
| snow | 1.119 | 0.846 | 1.479 | 0.432 | 1.005 | 0.763 | 1.324 | 0.969 |
| vis_lt1 | 1.091 | 0.511 | 2.328 | 0.822 | 0.981 | 0.465 | 2.070 | 0.959 |
| vis_1to5 | 1.216 | 0.933 | 1.586 | 0.149 | 0.984 | 0.758 | 1.277 | 0.902 |
| snow_on_ground | 0.984 | 0.838 | 1.156 | 0.848 | 0.873 | 0.745 | 1.023 | 0.094 |
| np.log1p(hours_since_precip) | 1.009 | 0.980 | 1.038 | 0.552 | 1.033 | 1.005 | 1.062 | 0.022 |
| holiday | 0.774 | 0.591 | 1.015 | 0.064 | 0.769 | 0.591 | 1.000 | 0.050 |
| school_day | 1.110 | 0.976 | 1.262 | 0.111 | 1.191 | 1.051 | 1.348 | 0.006 |
| daylight | 0.709 | 0.618 | 0.813 | 0.000 | 0.771 | 0.674 | 0.881 | 0.000 |
| covid | 0.938 | 0.651 | 1.353 | 0.733 | 0.650 | 0.453 | 0.931 | 0.019 |


![Figure I. Exposure and cyclist collisions per 100,000 trips by weather](figures/fig_e3_rates.png)

*Figure I. Exposure and cyclist collisions per 100,000 trips by weather*


**H3 result**

- rain: total cyclist collisions (no exposure): 0.992 (95% CI 0.862 to 1.142) → **not supported**
- rain: cyclist collisions per trip: 1.192 (95% CI 1.031 to 1.378) → **supported**


**What the results show:** [1–2 sentences]


### Robustness checks

**E1 key estimates under alternative specifications**

| level_0 | level_1 | main | without duplicates | excluding 2020-2021 |
|---|---|---|---|---|
| frequency IRR | rain | 1.164 [1.147, 1.181] | 1.163 [1.146, 1.179] | 1.178 [1.160, 1.197] |
| frequency IRR | snow | 1.234 [1.213, 1.255] | 1.230 [1.210, 1.251] | 1.232 [1.210, 1.254] |
| frequency IRR | vis_lt1 | 1.507 [1.447, 1.570] | 1.503 [1.443, 1.565] | 1.474 [1.412, 1.539] |
| frequency IRR | vis_1to5 | 1.218 [1.196, 1.241] | 1.216 [1.194, 1.239] | 1.205 [1.181, 1.229] |
| severity OR | rain | 1.067 [1.031, 1.104] | 1.069 [1.033, 1.106] | 1.052 [1.014, 1.091] |
| severity OR | snow | 0.970 [0.931, 1.011] | 0.971 [0.931, 1.012] | 0.958 [0.917, 1.001] |
| severity OR | vis_lt1 | 0.912 [0.826, 1.007] | 0.919 [0.833, 1.015] | 0.921 [0.830, 1.022] |
| severity OR | vis_1to5 | 0.974 [0.932, 1.017] | 0.973 [0.932, 1.017] | 0.991 [0.947, 1.038] |


**E2 speed–collision IRR by buffer radius**

| buffer_m | collisions | IRR per km/h | ci_low | ci_high |
|---|---|---|---|---|
| 100 | 7,820 | 0.9962 | 0.9822 | 1.0103 |
| 150 | 19,546 | 0.9825 | 0.9705 | 0.9946 |
| 250 | 43,280 | 0.9686 | 0.9583 | 0.9791 |
| 500 | 123,362 | 0.9721 | 0.9622 | 0.9820 |


**E3 excluding 2020–2021**

|  | per-trip IRR excluding 2020-2021 |
|---|---|
| rain | 1.326 [1.120, 1.571] |
| snow | 1.175 [0.862, 1.602] |
| vis_lt1 | 0.880 [0.360, 2.152] |
| vis_1to5 | 1.032 [0.757, 1.405] |


## 6. Big Data performance evaluation (E4 / RQ4)

**Setup.** The same workload (raw WYS speed bins → sign-hour metrics → join with weather and matched collisions → Parquet) in pandas, DuckDB and Spark; 25/50/75/100% of the 2017–2025 data (complete months); DuckDB and Spark on all cores, pandas single-threaded; all reading Parquet; 3 runs per configuration, median reported. Each run is a fresh process; peak memory includes the Spark JVM.


**Required comparison: same operation on 50% vs 100% of the data (Spark, all cores)**

| fraction | rows_in | total_s | workload_s | spark_startup_s | peak_mem_gb | rows_per_s |
|---|---|---|---|---|---|---|
| 0.50 | 139,194,647 | 31.38 | 29.62 | 1.82 | 27.26 | 4,435,423 |
| 1.00 | 274,838,216 | 53.62 | 50.84 | 1.80 | 27.41 | 5,125,680 |


![Figure J. Spark execution time on 50% and 100% of the data](figures/fig_spark_50_vs_100.png)

*Figure J. Spark execution time on 50% and 100% of the data*


**Median run time (s) by tool and data size (best core count)**

| tool | 25% (s) | 50% (s) | 75% (s) | 100% (s) |
|---|---|---|---|---|
| duckdb | 2.9 | 6.1 | 9.2 | 13.6 |
| pandas | 43.4 | 94.4 | 143.5 | 205.1 |
| spark | 21.9 | 31.4 | 44.1 | 53.6 |


**Best configuration per tool at 100%**

| tool | cores | total_s | spark_startup_s | peak_mem_gb | rows_per_s |
|---|---|---|---|---|---|
| duckdb | 18 | 13.56 | 0.00 | 28.27 | 20,274,890 |
| spark | 18 | 53.62 | 1.80 | 27.41 | 5,125,680 |
| pandas | 1 | 205.11 | 0.00 | 28.70 | 1,339,958 |


![Figure K. Run time and throughput vs data size, and peak memory](figures/fig_e4_performance.png)

*Figure K. Run time and throughput vs data size, and peak memory*


**Selected tool (rules from Section VI-B of the proposal):** duckdb


Runs completed: 36 (failed or timed out: 0).


**Analysis:** [how run time grows with data size, Spark start-up overhead, memory]


*Deviation from Deliverable 1:* the CSV-versus-Parquet and the 1/2/4/8/16-core factors of E4 were dropped. The raw CSV is read only once during conversion, so all runs read Parquet, and all runs use every core, as the tools are normally used.


## 7. Results and discussion

Figures produced (15; D2 requires at least 3): `fig_annual_collisions.png`, `fig_collisions_by_weather.png`, `fig_e1_irr.png`, `fig_e1_odds_ratios.png`, `fig_e1_severity_pr_calibration.png`, `fig_e1_shap.png`, `fig_e1_torch_training.png`, `fig_e2_speed_change.png`, `fig_e2_speed_vs_collisions.png`, `fig_e3_irr.png`, `fig_e3_rates.png`, `fig_e4_performance.png`, `fig_robustness_buffers.png`, `fig_spark_50_vs_100.png`, `fig_wys_speed_distribution.png`


**What worked:** [ ]

**What we observed:** [ ]

**Limitations** (from the proposal, still applicable):
- only three weather stations represent the whole city;
- collision locations are snapped to road-network points, so matches to signs are approximate;
- WYS signs are not placed at random (school zones, resident requests);
- Bike Share is a partial measure of cycling exposure, and 2017–2018 files were not used;
- all runs were on one machine (Spark local mode); no multi-node cluster.


## 8. Conclusion

**Hypotheses**

| hypothesis | quantity | estimate | 95% CI | verdict |
|---|---|---|---|---|
| H1 | IRR rain (frequency) | 1.164 | [1.147, 1.181] | supported |
| H1 | IRR snow (frequency) | 1.234 | [1.213, 1.255] | supported |
| H1 | OR rain (severity) | 1.067 | [1.031, 1.104] | supported |
| H1 | OR snow (severity) | 0.970 | [0.931, 1.011] | not supported |
| H2 | rain: change in 85th-pct speed (km/h) | -0.736 | [-0.801, -0.671] | supported |
| H2 | snow: change in 85th-pct speed (km/h) | -2.024 | [-2.084, -1.964] | supported |
| H2 | rain: change in share speeding (pp) | -1.285 | [-1.426, -1.144] | supported |
| H2 | snow: change in share speeding (pp) | -4.852 | [-5.050, -4.654] | supported |
| H3 | rain: total cyclist collisions (no exposure) | 0.992 | [0.862, 1.142] | not supported |
| H3 | rain: cyclist collisions per trip | 1.192 | [1.031, 1.378] | supported |


- What was implemented: [ ]
- Main model results: [ ]
- Experimental findings: [ ]
- Were the research questions answered: [ ]
- Limitations and future improvements: [ ]


## 9. Code, GitHub and AI usage

- Code, notebooks with saved outputs, configuration and README: https://github.com/naggnos/toronto-collisions-bigdata
- Reproduce: `pip install -r requirements.txt`, link `data/raw`, then `python scripts/run_pipeline.py --stage all`
- Data: download links and SHA-256 checksums in `data/README.md` and `data/raw/manifest.csv`
- AI usage: see `docs/AI_USAGE.md` [complete before submission]

## 10. Task distribution

See `docs/CONTRIBUTIONS.md` [complete before submission].
