"""Metrics, weekly normalization and the results log.

Fixed evaluation rules: RMSE in percentage points over all team-week rows
(primary), RMSE on the three most-picked teams each week by actual share,
and MAE. Predictions are normalized so every week sums to 100.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
PREDICTIONS = RESULTS / "predictions"
LOG_CSV = RESULTS / "results_log.csv"
LOG_MD = RESULTS / "results_log.md"

WEEK = ["season", "week"]
TARGET = "normalized_pick_pct"


def normalize_week(df: pd.DataFrame, col: str) -> pd.Series:
    """Clip negative predictions to 0, then rescale each week to sum to 100.
    A week whose predictions are all <= 0 gets equal shares (never seen so far;
    counted by weekly_sum_check)."""
    clipped = df[col].clip(lower=0)
    total = clipped.groupby([df[c] for c in WEEK]).transform("sum")
    n = clipped.groupby([df[c] for c in WEEK]).transform("size")
    return pd.Series(np.where(total > 0, 100 * clipped / total.where(total > 0, 1), 100 / n),
                     index=df.index)


def top3_mask(df: pd.DataFrame, target: str = TARGET) -> pd.Series:
    """True for the three highest actual shares in each week (ties broken by team code)."""
    order = df.sort_values(WEEK + [target, "team"], ascending=[True, True, False, True])
    rank = order.groupby(WEEK).cumcount()
    return (rank < 3).reindex(df.index)


def metrics(df: pd.DataFrame, pred: str, target: str = TARGET) -> dict:
    err = df[pred] - df[target]
    m = top3_mask(df, target)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "top3_rmse": float(np.sqrt(np.mean(err[m] ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "rows": int(len(df)),
        "weeks": int(df.groupby(WEEK).ngroups),
    }


def weekly_sum_check(df: pd.DataFrame, col: str, tol: float = 1e-6) -> int:
    """Number of weeks whose `col` does not sum to 100 within tol."""
    s = df.groupby(WEEK)[col].sum()
    return int((s.sub(100).abs() > tol).sum())


def compare(base: dict, new: dict) -> dict:
    return {
        "baseline_rmse": base["rmse"], "new_rmse": new["rmse"], "diff_rmse": new["rmse"] - base["rmse"],
        "baseline_top3_rmse": base["top3_rmse"], "new_top3_rmse": new["top3_rmse"],
        "diff_top3_rmse": new["top3_rmse"] - base["top3_rmse"],
        "baseline_mae": base["mae"], "new_mae": new["mae"], "diff_mae": new["mae"] - base["mae"],
        "eval_rows": new["rows"], "eval_weeks": new["weeks"],
    }


# ---------------------------------------------------------------- logging

LOG_COLS = ["step_id", "stage", "change", "eval_set", "eval_rows",
            "baseline_rmse", "new_rmse", "diff_rmse",
            "baseline_top3_rmse", "new_top3_rmse", "diff_top3_rmse",
            "baseline_mae", "new_mae", "diff_mae", "kept", "notes"]


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}" if c.startswith("diff") else f"{v:.4f}")
    return out


def to_markdown(df: pd.DataFrame) -> str:
    df = _fmt(df).astype(object)
    df = df.where(df.notna(), "")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str) -> None:
    """Every results table goes to results/tables/<name>.csv and .md."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(to_markdown(df))


def log_result(step_id: str, stage: str, change: str, eval_set: str, cmp: dict,
               kept: str, notes: str = "") -> pd.DataFrame:
    """Upsert one row (by step_id) into results_log.csv and re-render results_log.md,
    so re-running the notebook never duplicates rows."""
    row = {"step_id": step_id, "stage": stage, "change": change, "eval_set": eval_set,
           "kept": kept, "notes": notes, **{k: cmp[k] for k in cmp if k in LOG_COLS}}
    records = pd.read_csv(LOG_CSV).to_dict("records") if LOG_CSV.exists() else []
    records = [r for r in records if r["step_id"] != step_id] + [row]
    log = pd.DataFrame(records).reindex(columns=LOG_COLS)
    log = log.sort_values("step_id", kind="stable").reset_index(drop=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG_CSV, index=False)
    header = ("# Results log\n\nOne row per data-preparation step or model change. RMSE, top-3 RMSE "
              "and MAE are in percentage points on the named evaluation rows; "
              "diff = new - baseline (negative is an improvement). "
              "Source of truth: results_log.csv (written by src/evaluate.py).\n\n")
    LOG_MD.write_text(header + to_markdown(log))
    return log
