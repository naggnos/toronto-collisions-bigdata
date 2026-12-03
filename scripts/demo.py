"""One-command live demonstration of the project, for the recorded viva.

    python scripts/demo.py              # step by step: press Enter to go on
    python scripts/demo.py --auto       # no pauses (rehearsal / test)

At each pause press Enter to continue, or type s + Enter to skip the next live run (if something goes
wrong while recording). Every step prints the speaker and talking points, runs part of the real
implementation live on the full data, and opens the matching figure or web page.
Run notebooks 00-07 (scripts/run_pipeline.py) once before the demo: it reads their outputs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from src.spark_session import load_config, path  # noqa: E402

CFG = load_config()
PROC, TAB, FIG = path(CFG, "processed"), path(CFG, "tables"), path(CFG, "figures")
REPO_URL = "https://github.com/naggnos/toronto-collisions-bigdata"
AUTO = False

B, DIM, CYAN, GREEN, YEL, RST = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[33m", "\033[0m"
pd.set_option("display.width", 160, "display.max_columns", 20)


# ----------------------------------------------------------------------------- helpers
def header(n, title, speaker):
    print("\n" + "=" * 78)
    print(f"{B}{CYAN}STEP {n} · {title}{RST}   {DIM}({speaker}){RST}")
    print("=" * 78)


def say(*points):
    """Talking points for the speaker (not read aloud word for word)."""
    for p in points:
        print(f"  {YEL}▸ {p}{RST}")


def pause(msg="Enter = continue"):
    if AUTO:
        return True
    ans = input(f"\n{DIM}[{msg} · s + Enter = skip]{RST} ").strip().lower()
    return ans != "s"


def show(df, title=None, floatfmt="{:,.3f}"):
    if title:
        print(f"\n{B}{title}{RST}")
    with pd.option_context("display.float_format", floatfmt.format):
        print(df.to_string())


def open_(target):
    """Open a figure or URL on the Mac (Preview / default browser)."""
    if AUTO:
        print(f"{DIM}  (would open {target}){RST}")
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    subprocess.run([opener, str(target)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class timed:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        print(f"{GREEN}  ⏵ {self.label} …{RST}", flush=True)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
        if exc[0] is None:
            print(f"{GREEN}  ✓ done in {self.s:,.1f} s{RST}")
        return False


def table(name, **kw):
    p = TAB / name
    return pd.read_csv(p, **kw) if p.exists() else None


# ----------------------------------------------------------------------------- steps
def step1_intro():
    header(1, "Introduction", "Gan")
    say("Project: weather, operating speed, exposure and collisions in Toronto, 2014–2025",
        "Primary question: how is weather linked to collision frequency and severity,",
        "  and do measured speeds and travel exposure explain it?",
        "Full Deliverable 1 plan: RQ1–RQ4, experiments E1–E4, ~310 million records",
        "Gan: data, Spark pipeline, E4 · Mingye: models and results")
    rq = pd.DataFrame({
        "question": ["weather vs collisions per hour and severity", "do drivers slow down; speed vs nearby collisions",
                     "cyclist risk per Bike Share trip", "pandas vs DuckDB vs Spark"],
        "experiment": ["E1 (main)", "E2", "E3", "E4"]}, index=["RQ1", "RQ2", "RQ3", "RQ4"])
    show(rq, "Research questions")
    pause()


def step2_data():
    header(2, "Repository and data preparation", "Gan")
    say("Public GitHub repo: src/ modules, 8 notebooks with outputs, one-command pipeline",
        "Every raw file checked against the download manifest (size + SHA-256)",
        "Cleaning reproduces every figure from Deliverable 1")
    open_(REPO_URL)
    if pause("Enter = live manifest check"):
        raw = path(CFG, "raw")
        with timed("checking 516 raw files against data/raw/manifest.csv"):
            man = pd.read_csv(raw / "manifest.csv")
            ok = sum((raw / f).exists() and (raw / f).stat().st_size == b for f, b in zip(man["file"], man["bytes"]))
        print(f"  {B}{ok} / {len(man)} files present with the recorded size · "
              f"{man['bytes'].sum() / 1e9:.1f} GB{RST}")
    dq = table("data_quality.csv")
    if dq is not None:
        show(dq.set_index("issue"), "Data-quality issues (treated in notebook 00/01)")
    if pause("Enter = WYS speed records after conversion to Parquet"):
        import pyarrow.dataset as ds
        with timed("reading the Parquet metadata of all WYS files"):
            d = ds.dataset(PROC / "wys_raw", format="parquet", partitioning="hive")
            by_year = d.to_table(columns=["year"]).column("year").to_pandas().value_counts().sort_index()
        show(by_year.rename("rows").to_frame().T, floatfmt="{:,.0f}")
        print(f"  {B}total {by_year.sum():,} speed-bin rows, {by_year.index.min()}–{by_year.index.max()}{RST}")
    pause()


def step3_spark():
    header(3, "LIVE: Big Data processing with Spark", "Gan")
    say("Spark 4 in local mode on all cores; input = 275 M speed-bin rows in Parquet",
        "groupBy (sign, date, hour, speed bin) → window function: cumulative sum → 85th percentile",
        "broadcast join of posted limits → share of vehicles speeding",
        "Spark UI (opens in the browser) shows jobs, stages and the query plan")
    if not pause("Enter = start Spark"):
        return
    from pyspark.sql import functions as F

    from src import panels as P
    from src import spatial, wys
    from src.spark_session import get_spark
    with timed("starting a local Spark session"):
        spark = get_spark(CFG, app_name="live-demo")
        spark.sparkContext.setLogLevel("ERROR")
    print(f"  Spark {spark.version} · {spark.sparkContext.master} · UI: {spark.sparkContext.uiWebUrl}")
    open_(spark.sparkContext.uiWebUrl or "http://localhost:4040")
    locations = pd.read_parquet(PROC / "wys_locations.parquet")
    loc_sdf = P.to_spark(spark, locations[["sign_id", "speed_limit", "start_date", "end_date"]])
    raw = spark.read.parquet(str(PROC / "wys_raw"))
    raw.select("sign_id", "datetime_bin", "speed_bin", "volume").show(5, truncate=False)

    if pause("Enter = run the aggregation live (switch to the Spark UI)"):
        out = str(path(CFG, "interim", "demo_sign_hour"))
        with timed("Spark: 275 M speed-bin rows → sign-hour speed metrics"):
            wys.sign_hour_metrics(raw.drop("year", "month"), loc_sdf).write.mode("overwrite").parquet(out)
        sh = spark.read.parquet(out)
        print(f"  {B}{sh.count():,} sign-hours{RST}")
        # Example output: one ordinary sign on a school-day morning (Wed 23 Oct 2024, 7-11 am)
        day = sh.filter((F.col("date") == F.lit("2024-10-23").cast("date")) & F.col("hour").between(7, 11)
                        & F.col("volume").between(20, 1500) & F.col("speed_limit").isNotNull())
        pick = day.groupBy("sign_id").count().filter("count = 5").orderBy("sign_id").first()
        example = day.filter(F.col("sign_id") == pick["sign_id"]) if pick else sh.limit(5)
        print(f"  Example: sign {pick['sign_id'] if pick else ''}, Wednesday 23 October 2024, 7-11 am")
        example.orderBy("hour").select("sign_id", "date", "hour", "volume", F.round("mean_speed", 1).alias("mean_kmh"),
                                       F.round("p85_speed", 1).alias("p85_kmh"),
                                       F.round("share_speeding", 3).alias("share_speeding"), "speed_limit").show(5)

    if pause("Enter = live spatial join: collisions → nearest active sign within 150 m"):
        say("Points projected to metres, binned into 150 m grid cells",
            "each collision compared only with signs in its own + 8 neighbouring cells")
        coll = pd.read_parquet(PROC / "collisions.parquet")
        with timed("Spark grid join of 690,860 located collisions with 1,212 signs"):
            m = spatial.match_collisions_to_signs(spark, coll, locations, CFG["spatial"]["buffer_m"])
            n = m.count()
            d = m.agg(F.expr("percentile_approx(dist_m, 0.5)")).first()[0]
        print(f"  {B}{n:,} collisions matched · median distance {d:.0f} m{RST}")

    steps = table("pipeline_step_times.csv", index_col=0)
    sizes = table("pipeline_table_sizes.csv", index_col=0)
    if sizes is not None:
        show(sizes, "Whole pipeline (notebook 03): output rows", floatfmt="{:,.0f}")
    if steps is not None:
        show(steps, "… and time per step (s)", floatfmt="{:,.1f}")
    pause("Enter = stop Spark and continue")
    spark.stop()


def step4_e4():
    header(4, "LIVE: E4 tool comparison (RQ4)", "Gan")
    say("Same workload in pandas, DuckDB and Spark: aggregate → join weather + collisions → Parquet",
        "Live on 25% of the data (68 M rows); the outputs must be identical")
    results = {}
    for tool in ("duckdb", "spark"):
        if not pause(f"Enter = run {tool} live on 25% of the data"):
            continue
        with timed(f"{tool}: E4 workload, 25% of the data"):
            r = subprocess.run([sys.executable, "-m", "src.e4", "--tool", tool, "--cores",
                                str(__import__("os").cpu_count()), "--fraction", "0.25"],
                               cwd=ROOT, capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines() if l.startswith("E4RESULT ")), None)
        if line:
            res = json.loads(line[9:])
            results[tool] = res
            print(f"  {B}{tool}: {res['total_s']:.1f} s · {res['rows_in']:,} rows in → {res['rows_out']:,} rows out "
                  f"· sum volume {res['sum_volume']:,}{RST}")
        else:
            print(f"  run failed: {(r.stderr or '').strip().splitlines()[-1:]}")
    if len(results) == 2:
        same = all(results["duckdb"][k] == results["spark"][k] for k in ("rows_out", "sum_volume", "sum_collisions"))
        print(f"  {B}{GREEN if same else YEL}identical output: {same}{RST}")
    med = table("e4_median_results.csv")
    if med is not None:
        pv = med.pivot_table(index="fraction", columns="tool", values="total_s")
        pv.index = [f"{int(f * 100)}%" for f in pv.index]
        show(pv, "All 36 runs, median run time (s), all cores", floatfmt="{:,.1f}")
        sp = table("e4_spark_50_vs_100.csv")
        if sp is not None:
            show(sp.set_index("fraction"), "Required comparison: Spark on 50% vs 100%", floatfmt="{:,.2f}")
        sel = table("e4_selection.csv", index_col=0)
        if sel is not None:
            print(f"\n  {B}Selected tool (D1 rules): {sel.iloc[:, 0].get('selected')}{RST}")
    say("DuckDB 4× faster on one machine; Spark's throughput rises with data size and it scales to a cluster")
    open_(FIG / "fig_e4_performance.png")
    pause()


def step5_models():
    header(5, "Models and results: RQ1 (E1)", "Mingye")
    say("Counts are over-dispersed → negative binomial, not Poisson",
        "Controls: hour, day, month, year, holidays, school days, daylight, COVID-19")
    from src import models as M
    if pause("Enter = fit the negative binomial model live on 105,192 city-hours"):
        ch = pd.read_parquet(PROC / "city_hour.parquet")
        ch = ch[ch["temp_bin"] != "nan"]
        print(f"  mean {ch['collisions'].mean():.2f} collisions/hour, variance {ch['collisions'].var():.2f}")
        with timed("negative binomial regression"):
            nb = M.fit_nb(M.formula("collisions", M.WEATHER_TERMS + M.CALENDAR_TERMS), ch)
        irr = M.ratio_table(nb).loc[["rain", "snow", "vis_lt1", "vis_1to5", "snow_on_ground"], ["estimate", "ci_low", "ci_high"]]
        show(irr, "Incidence rate ratios vs a dry, clear hour (95% CI)")
        open_(FIG / "fig_e1_irr.png")

    say("Main ML model: is a collision severe (injury or fatal)? 13.7% positive",
        "Time split: train 2014–2022, tune 2023, test 2024–2025 · class weights · PR-AUC")
    if pause("Enter = train the PyTorch logistic regression live"):
        cl = pd.read_parquet(PROC / "collision_level.parquet")
        cl = cl[cl["temp_bin"] != "nan"].copy()
        cl["severe"] = cl["severe"].astype(int)
        for c in ["automobile", "motorcycle", "passenger", "bicycle", "pedestrian"]:
            cl[c] = cl[c].astype(int)
        sp = M.split_by_year(cl, CFG)
        X = {k: M.severity_design(v) for k, v in sp.items()}
        X = {k: v.reindex(columns=X["train"].columns, fill_value=0.0) for k, v in X.items()}
        y = {k: v["severe"].to_numpy() for k, v in sp.items()}
        print(f"  train {len(y['train']):,} · validation {len(y['val']):,} · test {len(y['test']):,} collisions, "
              f"{X['train'].shape[1]} features")
        log = lambda h: print(f"    epoch {h['epoch']:>2}  loss {h['train_loss']:.4f}  val PR-AUC {h['val_pr_auc']:.4f}")
        with timed("PyTorch: nn.Linear + BCEWithLogitsLoss(pos_weight) + Adam"):
            _, predict, _ = M.train_torch_logistic(X["train"], y["train"], X["val"], y["val"], CFG,
                                                    seed=CFG["seed"], on_epoch=log)
        th = M.best_f1_threshold(y["val"], predict(X["val"]))
        r = M.classification_metrics(y["test"], predict(X["test"]), th)
        print(f"  {B}test 2024–2025: PR-AUC {r['PR-AUC']:.3f} (baseline {r['positive_rate']:.3f}) · "
              f"recall {r['recall']:.3f} · F1 {r['F1']:.3f}{RST}")
    met = table("e1_severity_test_metrics.csv", index_col=0)
    if met is not None:
        show(met[["PR-AUC", "ROC-AUC", "precision", "recall", "F1"]], "All models on the test years (notebook 04)")
    open_(FIG / "fig_e1_severity_pr_calibration.png")
    pause()


def step6_rq23():
    header(6, "Results: RQ2 (speed) and RQ3 (exposure)", "Mingye")
    say("RQ2: 28.7 M sign-hours, 1,160 signs; sign and hour-of-week fixed effects, SEs clustered by sign")
    fe = table("e2_speed_fe.csv", index_col=[0, 1])
    if fe is not None:
        show(fe.loc[(slice(None), ["rain", "snow", "vis_lt1", "vis_1to5"]), ["estimate", "ci_low", "ci_high"]],
             "Change vs a dry, clear hour at the same sign and hour of week")
    open_(FIG / "fig_e2_speed_change.png")
    pause()
    say("RQ3: Bike Share trips as exposure (offset log trips), 2019–2025")
    rates = table("e3_rates_by_weather.csv", index_col=0)
    if rates is not None:
        show(rates[["trips_per_hour", "rate", "ci_low", "ci_high"]], "Cyclist collisions per 100,000 trips")
    h3 = table("h3.csv", index_col=0)
    if h3 is not None:
        show(h3[["estimate", "ci_low", "ci_high", "verdict"]], "Rain: total vs per trip")
    open_(FIG / "fig_e3_rates.png")
    pause()


def step7_close():
    header(7, "Hypotheses, limitations and task distribution", "Mingye, then both")
    hs = table("hypotheses_summary.csv")
    if hs is not None:
        show(hs.set_index(["hypothesis", "quantity"]), "Hypotheses H1–H3 (95% CI rule from Deliverable 1)")
    print(f"  H4: partly supported: Spark gains with data size but DuckDB is faster on one machine")
    say("Surprise: faster sites had slightly fewer nearby collisions → exposure counted in days, not vehicles",
        "Limitations: 3 weather stations, snapped locations, one machine",
        "Next: traffic counts as exposure, historical speed limits, a Spark cluster")
    pause()
    print(f"\n{B}Task distribution{RST}")
    print("  Gan Song    : data acquisition & cleaning, Parquet conversion, Spark pipeline, E4, repository")
    print("  Mingye Lang : experimental design, E1–E3 models incl. PyTorch, robustness, interpretation")
    print(f"  {DIM}full breakdown: report Section 10 and docs/CONTRIBUTIONS.md{RST}")
    print(f"\n{B}{CYAN}Thank you.{RST}\n")


def main():
    global AUTO
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="no pauses and no windows (rehearsal / test)")
    ap.add_argument("--start", type=int, default=1, help="start at this step (1-7)")
    AUTO = ap.parse_args().auto
    start = ap.parse_args().start
    steps = [step1_intro, step2_data, step3_spark, step4_e4, step5_models, step6_rq23, step7_close]
    t0 = time.perf_counter()
    for i, f in enumerate(steps, 1):
        if i >= start:
            f()
    print(f"{DIM}demo finished in {(time.perf_counter() - t0) / 60:.1f} min{RST}")


if __name__ == "__main__":
    main()
