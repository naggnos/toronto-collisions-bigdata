# Task Distribution

Work followed the split planned in Deliverable 1. Gan Song led data engineering, the Spark pipeline and the
performance study; Mingye Lang led experimental design, statistical modelling and interpretation. Each member
reviewed the other's work, and both can explain every part of the implementation.

| Task | Gan Song | Mingye Lang |
|---|---|---|
| Data acquisition: 516 files, manifest, checksums | Lead | Review |
| Data cleaning, composite weather table, time-zone handling | Lead | Review |
| WYS conversion to Parquet (CSV + ZIP archives, 2017–2025) | Lead | – |
| Spark pipeline: speed metrics, panels, spatial join, Bike Share | Lead | Review |
| EDA and data-quality section | Lead | Support |
| Experimental design: hypotheses, time split, metrics, decision rule | Support | Lead |
| E1 models: negative binomial, logistic, GBT, PyTorch | Review | Lead |
| E2 and E3 models: fixed effects, speed–collision, exposure | Review | Lead |
| Robustness checks and hypothesis verdicts | Support | Lead |
| E4 design, runs and tool selection | Lead | Review |
| GitHub repository, README, reproducibility | Lead | Review |
| Report: Sections 1–3, 6, 9 | Lead | Review |
| Report: Sections 4, 5, 7–8 | Review | Lead |
| Presentation and live demonstration | Shared | Shared |

## Gan Song

- Data download and verification scripts (`scripts/download_data.py`, `scripts/verify_profile.py`)
- Cleaning steps and composite weather table (`src/collisions.py`, `src/weather.py`)
- Conversion of 274.8 million WYS records to Parquet and the Spark pipeline
  (`src/wys.py`, `src/spatial.py`, `src/panels.py`, `src/bikeshare.py`; notebooks 00, 01, 03)
- E4 design and runs (`src/e4.py`, `scripts/run_e4.py`, notebook 02); ran all experiments
- Repository maintenance, README and run scripts
- Demonstration: data, pipeline and E4

## Mingye Lang

- Hypotheses, time-based split and evaluation metrics
- Model specification and interpretation (`src/models.py`; notebooks 04–07): negative binomial, logistic,
  gradient-boosted trees, PyTorch logistic model, fixed effects, exposure model
- Robustness checks, findings and limitations
- Demonstration: RQ1–RQ3 and conclusions
