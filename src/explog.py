"""Experiment log: every run of a notebook or script appends one JSON line to
results/log/experiment_log.jsonl (time, git commit, step, D2 section, duration, key metrics, outputs).
scripts/make_experiment_record.py turns the log and the result tables into EXPERIMENT_RECORD.md."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .spark_session import ROOT, load_config, path


def log_path(cfg=None) -> Path:
    cfg = cfg or load_config()
    p = path(cfg, "figures").parent / "log" / "experiment_log.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _clean(v):
    """Make numpy / pandas values JSON-serialisable."""
    try:
        import numpy as np
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
    except ImportError:
        pass
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "to_dict"):
        return _clean(v.to_dict())
    return v


def log_step(step: str, d2_section: str, metrics: dict | None = None, outputs: list | None = None,
             notes: str = "", duration_s: float | None = None, status: str = "ok", cfg=None) -> dict:
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(), "step": step,
           "d2_section": d2_section, "status": status, "duration_s": duration_s,
           "metrics": _clean(metrics or {}), "outputs": [str(o) for o in (outputs or [])], "notes": notes}
    with open(log_path(cfg), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


class Timer:
    """with Timer() as t: ... ; t.s holds the elapsed seconds."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
        return False


def read_log(cfg=None):
    import pandas as pd
    p = log_path(cfg)
    if not p.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
