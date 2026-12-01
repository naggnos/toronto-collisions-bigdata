"""Build results/EXPERIMENT_RECORD.md: the experiment record organised by the Deliverable 2 sections,
filled from the experiment log and the result tables. Re-run it whenever results change:

    python scripts/make_experiment_record.py

Sections that have not been run yet are marked "not run yet". Text in [brackets] is for the team
to complete when writing the report.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explog import read_log  # noqa: E402
from src.spark_session import load_config, path  # noqa: E402

cfg = load_config()
TAB, FIG = path(cfg, "tables"), path(cfg, "figures")
OUT = TAB.parent / "EXPERIMENT_RECORD.md"
LOG = read_log(cfg)


# ----------------------------------------------------------------------------- helpers
def md_table(df: pd.DataFrame, index=True, digits=3) -> str:
    if df is None or len(df) == 0:
        return "_not run yet_\n"
    d = df.copy()
    if index:
        d = d.reset_index()
        if d.columns[0] in ("index", None, ""):
            d = d.rename(columns={d.columns[0]: ""})
    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.{digits}f}" if abs(v) < 1e6 else f"{v:,.0f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def table(name, index_col=0, **kw):
    p = TAB / name
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=index_col, **kw)


def t(name, index_col=0, digits=3, **kw):
    return md_table(table(name, index_col, **kw), index=index_col is not None, digits=digits)


def fig(name, caption):
    p = FIG / name
    return f"![{caption}](figures/{name})\n\n*{caption}*\n" if p.exists() else f"_figure {name} not produced yet_\n"


def last_metrics(step_prefix):
    if LOG.empty:
        return {}
    m = LOG[LOG["step"].str.startswith(step_prefix) & (LOG["status"] == "ok")]
    return m.iloc[-1]["metrics"] if len(m) else {}


def last_env():
    if LOG.empty:
        return {}
    e = LOG[LOG["step"].isin(["environment", "environment check"])]
    return e.iloc[-1]["metrics"] if len(e) else {}


def verdict_lines(hfile):
    h = table(hfile)
    if h is None:
        return "_not run yet_\n"
    vcol = [c for c in h.columns if c.startswith("verdict")][0]
    return "\n".join(f"- {i}: {r['estimate']:.3f} (95% CI {r['ci_low']:.3f} to {r['ci_high']:.3f}) → **{r[vcol]}**"
                     for i, r in h.iterrows()) + "\n"


# ----------------------------------------------------------------------------- sections
S = []
S.append(f"""# Experiment Record: Deliverable 2 (Implementation and Evaluation)

**Project:** Weather, Operating Speed and Exposure: Toronto Motor-Vehicle Collisions, 2014–2025
**Team:** Gan Song, Mingye Lang · **Course:** CSCI 6886 Big Data Analytics
**Repository:** https://github.com/naggnos/toronto-collisions-bigdata
**Record generated:** {datetime.now():%Y-%m-%d %H:%M}

Sections follow the Deliverable 2 requirements. Numbers are filled in automatically from `results/tables/` and the run log `results/log/experiment_log.jsonl`. Text in [brackets] is for us to complete.
""")

# ---- run information
env = last_env()
S.append("## 0. Run information\n")
if env:
    pk = env.get("packages", {})
    S.append(md_table(pd.DataFrame({"value": {
        "machine": f"{env.get('machine', '')} · {env.get('physical_cores', '')} physical / {env.get('logical_cores', '')} logical cores · {env.get('memory_gb', '')} GB RAM",
        "operating system": env.get("platform", ""), "Python": env.get("python", ""), "Java": env.get("java", ""),
        **{k: v for k, v in pk.items()}}}), digits=0))
else:
    S.append("_not run yet_\n")
if not LOG.empty:
    runs = LOG[LOG["step"].str.startswith(("run notebook", "E4"))][["time", "step", "status", "duration_s", "git_commit"]].copy()
    runs["duration (min)"] = (runs["duration_s"].astype(float) / 60).round(1)
    S.append("\n**Run history**\n\n" + md_table(runs.drop(columns="duration_s"), index=False, digits=1))

# ---- 1 objective
S.append("""
## 1. Objective

Implement the Deliverable 1 proposal: integrate five open datasets (about 416 million records, 17.3 GB), process them with a Big Data framework, fit the planned models, and run experiments E1–E4 to answer:

- **Primary question:** How is weather associated with the frequency and severity of collisions in Toronto (2014–2025), and to what extent do measured vehicle speeds and travel exposure explain this association?
- **RQ1 (main, E1):** weather vs collisions per hour and probability of injury/fatality
- **RQ2 (supporting, E2):** do WYS-measured speeds fall in adverse weather; are faster sites associated with more collisions nearby?
- **RQ3 (supporting, E3):** cyclist collisions per Bike Share trip by weather
- **RQ4 (E4):** pandas vs DuckDB vs PySpark for this workload
""")

# ---- 2 data preparation
m0 = last_metrics("00")
S.append("## 2. Data preparation and exploratory analysis\n")
S.append("### 2.1 Data loaded\n")
if m0:
    wys_rows = m0.get("wys_rows_by_year", {})
    S.append(md_table(pd.DataFrame({"value": {
        "raw files in manifest / present / size verified": f"{m0['manifest_files']} / {m0['files_present']} / {m0['size_matches']}",
        "collision records (all years)": f"{m0['collisions_all_years']:,}",
        "collision records 2014–2025": f"{m0['collisions_2014_2025']:,}",
        "composite weather city-hours": f"{m0['weather_city_hours']:,}",
        f"WYS speed-bin rows {cfg['speed_years'][0]}–{cfg['speed_years'][-1]}": ", ".join(f"{y}: {int(n):,}" for y, n in wys_rows.items() if y != ""),
        "WYS signs with locations": f"{m0['wys_signs']:,}"}}), digits=0))
else:
    S.append("_not run yet_\n")
S.append("\n### 2.2 Missing values, duplicates, cleaning and preprocessing\n")
S.append("""| Issue | Treatment |
|---|---|
| 16.3% of collisions have no coordinates (NSA, 0/0) | kept for city-wide models; excluded only from spatial joins |
| Located records identical except for ID | flagged (`is_duplicate`); models re-estimated without them (robustness) |
| 680 of 683 fatal collisions lack the injury flag; 4 missing injury flags | severe = injury flag or ≥ 1 fatality |
| No weather station records all variables | composite city-hour table: precipitation from Toronto City (fallback City Centre), visibility and weather text from Pearson (fallback City Centre); every filled value flagged |
| Weather in standard time, collisions/WYS in local clock time | weather converted to local time; DST transition hours flagged |
| Two WYS timestamp formats | parsed from the first 13 characters |
| COVID-19 break (2020–2021) | indicator in every model; robustness check excluding 2020–2021 |
| Raw WYS CSV (10 GB/year) | converted once to Parquet partitioned by year/month |
""")
S.append("\n**Recomputed data-quality figures**\n\n" + t("data_quality.csv", index_col=None))
S.append("\n### 2.3 Exploratory analysis\n")
S.append("**Collisions per city-hour by weather (unadjusted)**\n\n" + t("collisions_per_hour_by_weather.csv"))
S.append("\n" + fig("fig_annual_collisions.png", "Figure A. Annual collisions, 2014–2025, with the COVID-19 period shaded"))
S.append("\n" + fig("fig_collisions_by_weather.png", "Figure B. Mean collisions per city-hour by weather and by hour of day"))
S.append("\n" + fig("fig_wys_speed_distribution.png", f"Figure C. Distribution of speeds recorded by WYS signs, {cfg['speed_years'][0]}–{cfg['speed_years'][-1]}"))
S.append("\n**Main EDA findings:** [2–3 sentences: unadjusted weather differences, COVID-19 drop, severity by road user]\n")

# ---- 3 big data processing
m3 = last_metrics("03")
S.append("## 3. Big Data processing implementation\n")
if m3:
    S.append(f"Framework: **Apache Spark {m3.get('spark_version', '')}** (PySpark, local mode `{m3.get('master', '')}`, driver memory {m3.get('driver_memory', '')}). Input data is stored as Parquet partitioned by year/month.\n")
S.append("""
| # | Spark operations | Output | Why it matters |
|---|---|---|---|
| 1 | `groupBy` + window functions (cumulative sum over speed bins) + broadcast join of posted limits | sign-hour speed metrics (volume, mean, 85th percentile, share speeding) | reduces the raw speed-bin rows to one row per sign-hour for RQ2 |
| 1b | inner join with the weather table, filter by sign active period | sign-hour panel | input of the speed fixed-effects model |
| 2 | `groupBy` (date, hour) + left join to the full 105,192-hour grid | city-hour panel | input of the frequency model (RQ1); hours with no collisions kept as zeros |
| 3 | grid-based spatial join: cell keys, cross join with 9 neighbour offsets, distance filter, `row_number` window | nearest active sign within 100/150/250/500 m for each collision | links collisions to measured speeds (RQ2) |
| 4 | filter, `countDistinct`, weighted aggregation, joins | sign-level table | speed–collision model (RQ2) |
| 5 | `unionByName` of files with different headers, timestamp parsing with several formats, broadcast join to stations, `groupBy` | neighbourhood-hour trips and cyclist collisions | exposure model (RQ3) |
""")
S.append("\n**Output sizes**\n\n" + t("pipeline_table_sizes.csv", digits=0))
S.append("\n**Execution time per step**\n\n" + t("pipeline_step_times.csv", digits=1))
S.append("\n**Bike Share trips matched to a station location**\n\n" + t("bikeshare_station_match.csv", index_col=None))
S.append("\nThe same aggregation and joins were also implemented in pandas and DuckDB for E4 (Section 6), and all three produced identical outputs.\n")

# ---- 4 ML model
m4 = last_metrics("04")
S.append("## 4. Machine learning model\n")
S.append("""**Main model: collision severity classifier** (target: injury or fatal = 1).

- Features: rain, snow, visibility < 1 km and 1–5 km, temperature band, snow on ground, hours since precipitation, hour, day of week, month, holiday, school day, daylight, COVID-19 period, road-user flags
- Split by time: train 2014–2022, validation 2023 (tuning, threshold), test 2024–2025
- Class imbalance (≈ 13.7% positive): class weights / `pos_weight`; accuracy is not used because predicting "not severe" for everything is ≈ 86% accurate
- Models: logistic regression (scikit-learn), **logistic regression in PyTorch** (one linear layer, `BCEWithLogitsLoss(pos_weight)`, Adam, early stopping on validation PR-AUC), gradient-boosted trees (tuned on 2023)
- Baselines: majority class; logistic regression with time variables and road users only
- Metrics: PR-AUC (primary), recall, F1 (threshold chosen on 2023), ROC-AUC, calibration
""")
if m4:
    S.append("Sample sizes: " + ", ".join(f"{k} {v:,}" for k, v in m4.get("severity_n", {}).items()) + "\n")
    gb = m4.get("gbt_best", {})
    if gb:
        S.append(f"\nSelected GBT: learning rate {gb.get('learning_rate')}, max leaf nodes {int(gb.get('max_leaf_nodes', 0))} (validation PR-AUC {gb.get('val_PR_AUC', 0):.3f}). PyTorch best epoch: {m4.get('torch_epochs_best')}.\n")
S.append("\n**Test-set results (2024–2025)**\n\n" + t("e1_severity_test_metrics.csv"))
S.append("\n" + fig("fig_e1_severity_pr_calibration.png", "Figure D. Precision–recall curves and calibration on the 2024–2025 test set"))
S.append("\n" + fig("fig_e1_torch_training.png", "Figure E. PyTorch logistic regression: training loss and validation PR-AUC"))
S.append("\n" + fig("fig_e1_shap.png", "Figure F. Feature importance of the gradient-boosted trees (mean |SHAP|)"))
S.append("\n**Interpretation:** [what PR-AUC above the baseline means; which features drive severity]\n")

# ---- 5 experiments
S.append("## 5. Experiments and research questions\n")
S.append("### RQ1 (main): weather, collision frequency and severity (E1)\n")
S.append("**Question.** After controlling for hour, day of week, season, year and COVID-19, how are rain, snow, low visibility and low temperature associated with collisions per hour and with the probability of injury or fatality?\n\n")
S.append("**Experiment.** Negative binomial regression on 105,192 city-hours (checked against Poisson; compared with a time-only model and the same-hour-of-week average out of sample), and logistic regression for severity.\n\n")
S.append("**Model checks**\n\n" + t("e1_frequency_diagnostics.csv", digits=4))
S.append("\n**Incidence rate ratios (frequency)**\n\n" + t("e1_frequency_irr.csv"))
S.append("\n**Out-of-sample error, 2024–2025**\n\n" + t("e1_frequency_out_of_sample.csv"))
S.append("\n**Odds ratios (severity)**\n\n" + t("e1_severity_odds_ratios.csv"))
S.append("\n" + fig("fig_e1_irr.png", "Figure G. Collision frequency: incidence rate ratios with 95% CI"))
S.append("\n**H1 result**\n\n" + verdict_lines("h1.csv"))
S.append("\n**What the results show:** [1–2 sentences]\n")

S.append("\n### RQ2 (supporting): speed adaptation and speed–collision association (E2)\n")
S.append("**Question.** Do WYS-measured speeds fall in adverse weather, and are higher-speed sites associated with more collisions nearby?\n\n")
S.append("**Experiment.** Sign-hour linear model with sign and hour-of-week fixed effects (SEs clustered by sign); negative binomial model of collisions near each sign on its 85th-percentile speed and posted limit, with active days as exposure (150 m and 250 m).\n\n")
S.append("**Speed change vs a dry, clear hour**\n\n" + t("e2_speed_fe.csv", index_col=[0, 1]))
S.append("\n**Speed and nearby collisions**\n\n" + t("e2_speed_collisions.csv", index_col=None, digits=4))
S.append("\n" + fig("fig_e2_speed_change.png", "Figure H. Change in 85th-percentile speed and share speeding by weather"))
S.append("\n**H2 result**\n\n" + verdict_lines("h2.csv"))
S.append("\n**What the results show:** [1–2 sentences]\n")

S.append("\n### RQ3 (supporting): cyclist risk per Bike Share trip (E3)\n")
S.append("**Question.** With Bike Share trips as exposure, how does the cyclist collision rate per trip vary with weather?\n\n")
S.append("**Experiment.** Negative binomial on neighbourhood-hours (2019–2025) with log(trips) as offset, compared with the same model without exposure; exact Poisson confidence intervals for rates.\n\n")
S.append("**Rates per 100,000 trips**\n\n" + t("e3_rates_by_weather.csv"))
S.append("\n**IRRs with and without exposure**\n\n" + t("e3_irr_with_without_exposure.csv", index_col=0, header=[0, 1]) if (TAB / "e3_irr_with_without_exposure.csv").exists() else "_not run yet_\n")
S.append("\n" + fig("fig_e3_rates.png", "Figure I. Exposure and cyclist collisions per 100,000 trips by weather"))
S.append("\n**H3 result**\n\n" + verdict_lines("h3.csv"))
S.append("\n**What the results show:** [1–2 sentences]\n")

S.append("\n### Robustness checks\n")
S.append("**E1 key estimates under alternative specifications**\n\n" + t("robustness_e1.csv", index_col=[0, 1]))
S.append("\n**E2 speed–collision IRR by buffer radius**\n\n" + t("robustness_e2_buffers.csv", index_col=None, digits=4))
S.append("\n**E3 excluding 2020–2021**\n\n" + t("robustness_e3.csv"))

# ---- 6 performance
m2 = last_metrics("02")
S.append("\n## 6. Big Data performance evaluation (E4 / RQ4)\n")
y0, y1 = cfg["speed_years"][0], cfg["speed_years"][-1]
S.append(f"""**Setup.** The same workload (raw WYS speed bins → sign-hour metrics → join with weather and matched collisions → Parquet) in pandas, DuckDB and Spark; 25/50/75/100% of the {y0}–{y1} data (complete months); DuckDB and Spark on all cores, pandas single-threaded; all reading Parquet; 3 runs per configuration, median reported. Each run is a fresh process; peak memory includes the Spark JVM.\n""")
S.append("\n**Required comparison: same operation on 50% vs 100% of the data (Spark, all cores)**\n\n" + t("e4_spark_50_vs_100.csv", index_col=None, digits=2))
S.append("\n" + fig("fig_spark_50_vs_100.png", "Figure J. Spark execution time on 50% and 100% of the data"))
S.append("\n**Median run time (s) by tool and data size (best core count)**\n\n" + t("e4_runtime_by_size.csv", digits=1))
S.append("\n**Best configuration per tool at 100%**\n\n" + t("e4_summary_full_data.csv", index_col=None, digits=2))
S.append("\n" + fig("fig_e4_performance.png", "Figure K. Run time and throughput vs data size, and peak memory"))
sel = table("e4_selection.csv")
if sel is not None:
    S.append(f"\n**Selected tool (rules from Section VI-B of the proposal):** {sel.iloc[:, 0].get('selected', '')}\n")
if m2:
    S.append(f"\nRuns completed: {m2.get('runs_ok')} (failed or timed out: {m2.get('runs_failed')}).\n")
S.append("\n**Analysis:** [how run time grows with data size, Spark start-up overhead, memory]\n")
S.append("\n*Deviation from Deliverable 1:* the CSV-versus-Parquet and the 1/2/4/8/16-core factors of E4 were dropped. The raw CSV is read only once during conversion, so all runs read Parquet, and all runs use every core, as the tools are normally used.\n")

# ---- 7 results & discussion
S.append("\n## 7. Results and discussion\n")
figs = sorted(p.name for p in FIG.glob("*.png"))
S.append(f"Figures produced ({len(figs)}; D2 requires at least 3): " + (", ".join(f"`{f}`" for f in figs) if figs else "_none yet_") + "\n")
S.append("""
**What worked:** [ ]

**What we observed:** [ ]

**Limitations** (from the proposal, still applicable):
- only three weather stations represent the whole city;
- collision locations are snapped to road-network points, so matches to signs are approximate;
- WYS signs are not placed at random (school zones, resident requests);
- Bike Share is a partial measure of cycling exposure, and 2017–2018 files were not used;
- all runs were on one machine (Spark local mode); no multi-node cluster.
""")

# ---- 8 conclusion
S.append("\n## 8. Conclusion\n")
S.append("**Hypotheses**\n\n" + t("hypotheses_summary.csv", index_col=None))
S.append("""
- What was implemented: [ ]
- Main model results: [ ]
- Experimental findings: [ ]
- Were the research questions answered: [ ]
- Limitations and future improvements: [ ]
""")

# ---- 9-10
S.append("""
## 9. Code, GitHub and AI usage

- Code, notebooks with saved outputs, configuration and README: https://github.com/naggnos/toronto-collisions-bigdata
- Reproduce: `pip install -r requirements.txt`, link `data/raw`, then `python scripts/run_pipeline.py --stage all`
- Data: download links and SHA-256 checksums in `data/README.md` and `data/raw/manifest.csv`
- AI usage: see `docs/AI_USAGE.md` [complete before submission]

## 10. Task distribution

See `docs/CONTRIBUTIONS.md` [complete before submission].
""")

OUT.write_text("\n".join(S), encoding="utf-8")
print(f"wrote {OUT}")
