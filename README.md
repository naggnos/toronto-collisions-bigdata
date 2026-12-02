# Weather, Operating Speed and Exposure: Toronto Motor-Vehicle Collisions, 2014–2025

CSCI 6886 Big Data Analytics (Dr. Salma Noor), Fairleigh Dickinson University Vancouver
Team: **Gan Song** (2095706) and **Mingye Lang** (2099150)

This repository implements the project proposed in Deliverable 1. We integrate Toronto Police collision records, City of Toronto Watch Your Speed (WYS) sign counts, Bike Share Toronto trips and Environment and Climate Change Canada (ECCC) hourly weather. We ask how weather is associated with collision frequency and severity, and to what extent measured vehicle speeds and cycling exposure explain this association. We also compare pandas, DuckDB and Apache Spark on the project's main processing workload.

## Research questions and experiments

**Primary question:** In Toronto from 2014 to 2025, how is weather associated with the frequency and severity of police-reported collisions, and to what extent do measured vehicle speeds and travel exposure explain this association?

| RQ | Question | Experiment | Model / configurations | Evaluation |
|---|---|---|---|---|
| RQ1 | How are rain, snow, low visibility and low temperature associated with collisions per hour and with the probability that a collision is severe (injury or fatal)? | E1 | Negative binomial (city-hour, checked against Poisson); logistic regression and gradient-boosted trees (collision) | IRR and odds ratios with 95% CI; MAE/RMSE against baselines; PR-AUC (primary), recall, F1, ROC-AUC, calibration |
| RQ2 | Do WYS-measured speeds (85th percentile, share speeding) decrease in adverse weather, and are higher-speed sites associated with more nearby collisions? | E2 | Linear regression with sign fixed effects, SEs clustered by sign; negative binomial per sign with active-days exposure; 150 m and 250 m buffers | Change in km/h with 95% CI; IRR per km/h; sensitivity to buffer size |
| RQ3 | Using Bike Share trips as exposure, how does the cyclist collision rate per trip vary with weather? | E3 | Negative binomial (neighbourhood-hour) with log(trips) offset, compared with a model without exposure | Cyclist collisions per 100,000 trips with 95% CI |
| RQ4 | Which of pandas, DuckDB and PySpark is most suitable for this workload? | E4 | 3 tools × 25/50/75/100% of data, all cores, all reading Parquet, 3 runs each (median) | Run time, Spark start-up, peak memory, rows/s |

Robustness checks for E1–E3: without the 6,117 duplicate records, alternative buffer radii (100/250/500 m), and excluding the COVID-19 years (2020–2021).

## Repository layout

```
├── config/config.yaml        # all paths and parameters (periods, split, buffers, E4 design, seeds)
├── src/
│   ├── collisions.py         # D1/D2 loading and cleaning
│   ├── weather.py            # composite city-hour weather table, calendar features
│   ├── wys.py                # WYS conversion and sign-hour speed metrics (Spark)
│   ├── spatial.py            # grid-based spatial join of collisions to WYS signs (Spark)
│   ├── bikeshare.py          # Bike Share trips and neighbourhood-hour counts (Spark)
│   ├── panels.py             # city-hour, sign-hour, sign-level and neighbourhood-hour tables (Spark)
│   ├── e4.py                 # E4 workload implemented in pandas, DuckDB and Spark
│   ├── models.py             # count, severity (incl. PyTorch), fixed-effects models
│   └── spark_session.py      # config loader and local Spark session
├── scripts/
│   ├── download_data.py      # downloads every raw file and writes the manifest
│   ├── verify_profile.py     # independent check of the dataset figures in the proposal
│   └── run_e4.py             # runs the E4 design and measures time and peak memory
├── notebooks/                # 00-07, run in order
├── data/                     # raw, interim and processed data (not committed)
├── results/                  # figures/, tables/, e4/
└── docs/                     # CONTRIBUTIONS.md, AI_USAGE.md
```

## Datasets

All datasets are open data. Raw files (17.3 GB) are not stored in the repository. `scripts/download_data.py` downloads them into `data/raw/` and records URL, size and SHA-256 of every file in `data/raw/manifest.csv`. See [`data/README.md`](data/README.md).

| ID | Dataset | Publisher | Used for |
|---|---|---|---|
| D1 | Traffic Collisions | Toronto Police Service | RQ1–RQ3 |
| D2 | Killed or Seriously Injured (KSI) collisions | Toronto Police Service | descriptive checks |
| D3 | Watch Your Speed stationary (school-zone) sign speed counts and locations | City of Toronto | RQ2, RQ4 |
| D4 | Bike Share Toronto ridership and station information | Toronto Parking Authority | RQ3 |
| D5 | Hourly and daily weather, three Toronto stations | ECCC | RQ1–RQ3 |

## How to run

### 1. Requirements

- Python 3.11–3.13, Java 17 or 21 (for Spark), `unzip` (some archives use Deflate64)
- About 60 GB free disk space
- The results in the report were produced on an Apple M5 Pro (18 cores, 48 GB RAM)

### 2. Set up

```bash
git clone https://github.com/naggnos/toronto-collisions-bigdata.git
cd toronto-collisions-bigdata
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Data

Either download everything:

```bash
python scripts/download_data.py
```

or point the project at an existing copy of the raw data:

```bash
ln -s "/path/to/existing/data/raw" data/raw      # or: export BD_RAW=/path/to/existing/data/raw
```

### 4. Run

```bash
python scripts/run_pipeline.py --stage check      # Java, packages and data present?
python scripts/run_pipeline.py --stage prep       # notebooks 00-01   (about 20 min)
python scripts/run_pipeline.py --stage analysis   # notebooks 03-06   (about 1 h)
python scripts/run_pipeline.py --stage e4         # E4 pilot + 36 timed runs (resumable)
python scripts/run_pipeline.py --stage report     # notebooks 02, 07 and the experiment record
```

`--stage all` runs everything in this order. Each notebook is executed in place, so its outputs are saved in the `.ipynb` file. Close other heavy programs while E4 runs.

| Notebook | Content | D2 section |
|---|---|---|
| `00_manifest_and_parquet` | manifest check; clean collisions; composite weather; WYS → Parquet; E4 shared inputs | §2 |
| `01_data_quality_eda` | data-quality issues and EDA figures | §2 |
| `02_e4_tool_comparison` | **E4**: tables, figures, tool selection, 50% vs 100% comparison | §6 |
| `03_pipeline` | Spark pipeline: sign-hour metrics, panels, spatial joins, Bike Share | §3 |
| `04_e1_weather_collisions` | **E1**: frequency (Poisson/NB) and severity (logistic, GBT, PyTorch) | §4, §5 |
| `05_e2_speed` | **E2**: speed fixed-effects models; speed–collision NB | §5 |
| `06_e3_exposure` | **E3**: cyclist collisions per trip | §5 |
| `07_robustness` | robustness checks; hypotheses H1–H4 | §5, §7 |

### 5. Live demonstration

```bash
python scripts/demo.py          # step-by-step live demo: press Enter to go on, s + Enter to skip a live run
```

Runs parts of the implementation live on the full data (manifest check, Spark aggregation with the Spark UI, spatial join, E4 on 25% of the data, negative binomial fit, PyTorch training) and opens the matching figures. Run the pipeline once before.

### 6. Experiment record

- `results/log/experiment_log.jsonl`: one line per run (time, git commit, step, duration, key metrics, outputs)
- `results/EXPERIMENT_RECORD.md`: the record organised by the Deliverable 2 sections, rebuilt with `python scripts/make_experiment_record.py`
- `results/tables/`, `results/figures/`, `results/e4/runs.csv`: all numbers and figures used in the report

### Notes on scope

- Detailed speed analysis and E4 use all WYS stationary-sign records from 2017 to 2025 (yearly CSV files for 2023–2025, ZIP archives of monthly files for 2017–2022). 2026 is outside the study period. The raw files are converted to Parquet once, and every E4 run reads the Parquet copy. 
- RQ3 uses Bike Share files from 2019–2025. Part of the 2017 data has no station IDs, and the 2017–2018 files mix day/month orders.

## Reproducibility

- All parameters (paths, date ranges, buffer radii, random seed) live in `config/config.yaml`.
- Random seeds are fixed.
- Minimum versions are listed in `requirements.txt`. Hardware details are written to `results/e4/hardware.json` with the performance runs.

## AI usage

See [`docs/AI_USAGE.md`](docs/AI_USAGE.md).

## Licence and data terms

Code: MIT. Data: Open Government Licence – Toronto and Open Government Licence – Canada.
