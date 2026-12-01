"""Run the whole project in order, save every notebook with its outputs, and log each step.

    python scripts/run_pipeline.py --stage check      # environment check only (Java, packages, data)
    python scripts/run_pipeline.py --stage prep       # 00, 01
    python scripts/run_pipeline.py --stage analysis   # 03, 04, 05, 06
    python scripts/run_pipeline.py --stage e4         # E4 pilot + full design (several hours)
    python scripts/run_pipeline.py --stage report     # 02, 07 and results/EXPERIMENT_RECORD.md
    python scripts/run_pipeline.py --stage all        # everything above, in this order
    python scripts/run_pipeline.py --stage analysis --start-at 05_e2_speed   # resume inside a stage

Notebooks are executed in place, so their outputs (tables, figures, printed checks) are saved in the
.ipynb files. Each step is appended to results/log/experiment_log.jsonl.
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.explog import log_step  # noqa: E402
from src.spark_session import hardware_info, load_config, path  # noqa: E402

STAGES = {
    "prep": ["00_manifest_and_parquet", "01_data_quality_eda"],
    "analysis": ["03_pipeline", "04_e1_weather_collisions", "05_e2_speed", "06_e3_exposure"],
    "report": ["02_e4_tool_comparison", "07_robustness"],
}
D2 = {"00": "D2 §2", "01": "D2 §2", "02": "D2 §6", "03": "D2 §3", "04": "D2 §4/§5", "05": "D2 §5",
      "06": "D2 §5", "07": "D2 §5/§7"}


def check_environment(cfg) -> dict:
    info = hardware_info()
    java = subprocess.run(["java", "-version"], capture_output=True, text=True)
    jl = [l for l in (java.stderr + java.stdout).splitlines() if "version" in l]
    info["java"] = jl[0].strip() if java.returncode == 0 and jl else "NOT FOUND"
    info["unzip"] = shutil.which("unzip") or "NOT FOUND"
    pkgs = {}
    for name in ["pyspark", "pandas", "pyarrow", "duckdb", "statsmodels", "sklearn", "torch", "shap", "numpy"]:
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception as e:  # noqa: BLE001
            pkgs[name] = f"MISSING ({e.__class__.__name__})"
    info["packages"] = pkgs
    raw = path(cfg, "raw")
    info["raw_data"] = str(raw.resolve()) if raw.exists() else "NOT FOUND"
    info["manifest"] = (raw / "manifest.csv").exists()
    print(json.dumps(info, indent=2))
    problems = [k for k, v in {**info, **pkgs}.items() if isinstance(v, str) and ("NOT FOUND" in v or "MISSING" in v)]
    if not info["manifest"]:
        problems.append("manifest")
    if problems:
        print("\nPROBLEMS:", ", ".join(problems))
    else:
        print("\nEnvironment OK")
    return info, problems


def run_notebook(name: str) -> bool:
    import nbformat
    from nbclient import NotebookClient
    nb_path = ROOT / "notebooks" / f"{name}.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    print(f"\n=== {name} ===", flush=True)
    t0 = time.perf_counter()
    ok, err = True, ""
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)[-1500:]
    nbformat.write(nb, nb_path)
    dur = time.perf_counter() - t0
    log_step(f"run notebook {name}", D2.get(name[:2], ""), duration_s=round(dur, 1),
             status="ok" if ok else "failed", notes=err)
    print(f"{'OK' if ok else 'FAILED'} in {dur/60:.1f} min" + ("" if ok else f"\n{err}"), flush=True)
    return ok


def run_e4() -> bool:
    for args in (["--pilot"], []):
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "scripts/run_e4.py", *args], cwd=ROOT)
        log_step("E4 " + ("pilot" if args else "full design"), "D2 §6", duration_s=round(time.perf_counter() - t0, 1),
                 status="ok" if r.returncode == 0 else "failed")
        if r.returncode != 0:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "prep", "analysis", "e4", "report", "all"], required=True)
    ap.add_argument("--start-at", default=None, help="skip notebooks of the stage before this one, e.g. 05_e2_speed")
    a = ap.parse_args()
    cfg = load_config()
    info, problems = check_environment(cfg)
    if a.stage == "check":
        log_step("environment check", "D2 §9 Reproducibility", metrics=info, status="ok" if not problems else "problems")
        return
    if problems:
        sys.exit("Fix the problems above first.")
    log_step("environment", "D2 §9 Reproducibility", metrics=info)
    order = ["prep", "analysis", "e4", "report"] if a.stage == "all" else [a.stage]
    for stage in order:
        if stage == "e4":
            if not run_e4():
                sys.exit("E4 stopped; fix the error and re-run --stage e4 (finished runs are kept).")
            continue
        names = STAGES[stage]
        if a.start_at and a.start_at in names:
            names = names[names.index(a.start_at):]
        for name in names:
            if not run_notebook(name):
                sys.exit(f"Stopped at {name}. The notebook was saved with the error output.")
        if stage == "report":
            subprocess.run([sys.executable, "scripts/make_experiment_record.py"], cwd=ROOT, check=False)
    print("\nDone. Log: results/log/experiment_log.jsonl")


if __name__ == "__main__":
    main()
