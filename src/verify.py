"""Stage 5: independent verification of the final results.

Deliberately independent of the pipeline code: this module imports nothing from
src/ (no evaluate, models or pipeline). It re-implements the three metrics from
their definitions and reads only saved files:

  1. split hashes   - SHA-256 of every split file vs the hashes fixed in Stage 2a
                      (constants below) and vs data/processed/split_manifest.csv;
                      raw-file hashes too
  2. split contents - row/week counts, unique keys, both sides of every game,
                      target sums to 100 per week, cleaning rules hold
  3. weekly sums    - every prediction column in every prediction file sums to
                      100 per week
  4. metrics        - RMSE, top-3 RMSE and MAE recomputed from the saved
                      prediction files for every results-log row, compared with
                      the logged baseline / new / diff
  5. final model    - results/final_model.json matches the recomputed Stage 3 final
  6. fresh rebuild  - (run_fresh) copy the repo to a temporary folder, delete
                      every generated output (splits, tables, predictions, logs,
                      final model), run the notebook top to bottom, and compare
                      the rebuilt files with the current ones

python verify.py           checks 1-5
python verify.py --fresh   checks 1-5, then 6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results" / "predictions"
TABLES = ROOT / "results" / "tables"
KEY = ["season", "week", "team"]
WEEK = ["season", "week"]
TARGET = "normalized_pick_pct"
TOL = 1e-9          # metric agreement (the log stores full-precision floats)
SUM_TOL = 1e-6      # weekly sums of predictions
CSV_TOL = 1e-12     # a value written back to CSV by pandas can lose its last digit (one 2023 row: 3.6e-15)

# Hashes recorded at the end of Stage 2a (decisions log D2a, data/processed/README.md).
EXPECTED_SPLITS = {
    "train_2010_2022": ("a840a1a0975e65b17a2ff357e01a2cbe253d2f69ccc0b7a457daaddcb66dc4c1", 6654, 221),
    "tune_2023": ("ad03bef8139a25ba79b06cb6576c530da65513ba00a3b7e6e01070cda4d3fce4", 544, 18),
    "test_2024": ("d042cf041eab9c9a90fd17ac3c59f6d2ef7a97503c9515fdb6c9b86fc6619bd4", 544, 18),
    "test_2025_w01_11": ("ec57ba84b142816859ee1e278b535d3245fe9d8978c6a79e25c393251ee5926b", 328, 11),
}
EXPECTED_RAW = {
    "nflverse_regular_season_2010_2025.csv": "2183baf57f2170e341517043ebbfd4a823cbad2d980757888dba328db0ccb89a",
    "nflverse_2026_weeks_01_09.csv": "ae5dd755f25e153a3ed07cb3c5796e9b39b111a9727476ff6fde1b6c34428a0d",
    "yahoo_2026_weeks_01_09.csv": "d4c0fbc0b9d10b25675d94b7f5bd80dc7b666b014f89082945766bed49c785e8",
    "yahoo_reported_pick_shares_2010_2025.csv": "70819f14b0eecaa637bc67d25361243e7bdf5c2780dc5f3b14a839448711b379",
}
SPLIT_COLS = ["season", "week", "game_id", "team", "opponent", "side", "team_closing_moneyline",
              "opponent_closing_moneyline", "yahoo_pick_pct", "normalized_pick_pct"]

# Which saved prediction columns each results-log row compares: (file, baseline column, new column).
S1, S2A, S2B, S2C, S3 = ("stage1_tuning2023.csv", "stage2a_tuning2023.csv", "stage2b_tuning2023.csv",
                         "stage2c_tuning2023.csv", "stage3_tuning2023.csv")
T26 = "stage4_test_2026_w01_09.csv"
TEST_2026_SHA256 = "cc3d21145a997dd6"   # first 16 hex digits; full value checked against the results-log note
LOG_MAP = {
    "S1-01": (S1, "pred_raw_codes", "pred_franchise_map"),
    "S2a-01": (S2A, "pred_no cleaning", "pred_R1 only"),
    "S2a-02": (S2A, "pred_no cleaning", "pred_R2 only"),
    "S2a-03": (S2A, "pred_no cleaning", "pred_R3 only"),
    "S2a-04": (S2A, "pred_no cleaning", "pred_R1+R2+R3 (all given rules)"),
    "S2a-05": (S2A, "pred_R1+R2+R3 (all given rules)", "pred_all given + C4 (rejected)"),
    "S2b-01": (S2B, "pred_raw__none", "pred_implied__none"),
    "S2b-02": (S2B, "pred_raw__none", "pred_devig__none"),
    "S2b-03": (S2B, "pred_raw__none", "pred_devig_logit__none"),
    "S2b-04": (S2B, "pred_raw__none", "pred_raw_plus_ml_within_week__none"),
    "S2b-05": (S2B, "pred_raw__none", "pred_raw_winsorized__none"),
    "S2b-06": (S2B, "pred_raw__none", "pred_raw__log1p"),
    "S2b-07": (S2B, "pred_raw__none", "pred_raw__log_eps0.1"),
    "S2b-08": (S2B, "pred_raw__none", "pred_within_week__log_eps0.1"),
    **{f"S2c-0{i}": (S2C, "pred_2b_final", f"pred_S2c-0{i}") for i in range(1, 10)},
    "S2c-10": (S2C, "pred_2b_final", "pred_2c_final"),
    "S2c-11": (S2C, "pred_2c_final", "pred_S2c-11"),
    **{f"S3-0{i}": (S3, "pred_baseline_2c_final", f"pred_S3-0{i}") for i in range(1, 10)},
    "S4-01": ("stage4_test_2024.csv", "pred_baseline", "pred_final"),
    "S4-02": ("stage4_test_2025_w01_11.csv", "pred_baseline", "pred_final"),
    "S5-01": ("stage4_test_2024.csv", "pred_baseline", "pred_final"),
    "S5-02": ("stage4_test_2025_w01_11.csv", "pred_baseline", "pred_final"),
    "S4-03": (T26, "pred_frozen_baseline", "pred_frozen_final"),
    "S4-04": (T26, "pred_stage2c", "pred_stage3"),
    "S4-05": (T26, "pred_stage1", "pred_stage2a"),
    "S4-06": (T26, "pred_stage1", "pred_stage2b"),
    "S4-07": (T26, "pred_stage1", "pred_stage2c"),
    "S4-08": (T26, "pred_stage1", "pred_stage3"),
}
EVAL_SPLIT = {S1: "tune_2023", S2A: "tune_2023", S2B: "tune_2023", S2C: "tune_2023", S3: "tune_2023",
              "stage4_test_2024.csv": "test_2024", "stage4_test_2025_w01_11.csv": "test_2025_w01_11",
              T26: "test_2026_w01_09"}


# ------------------------------------------------------------------ metrics (re-implemented)

def _top3(df: pd.DataFrame) -> np.ndarray:
    """The three teams with the largest ACTUAL share in each week; ties by team code."""
    flag = np.zeros(len(df), dtype=bool)
    pos = {ix: i for i, ix in enumerate(df.index)}
    for _, w in df.groupby(WEEK):
        top = sorted(zip(-w[TARGET].to_numpy(), w["team"].to_numpy(), w.index))[:3]
        for _, _, ix in top:
            flag[pos[ix]] = True
    return flag


def score(df: pd.DataFrame, col: str) -> dict:
    e = (df[col] - df[TARGET]).to_numpy(float)
    t = _top3(df)
    return {"rmse": float(np.sqrt((e ** 2).mean())), "top3_rmse": float(np.sqrt((e[t] ** 2).mean())),
            "mae": float(np.abs(e).mean())}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ checks

def _check(rows: list, group: str, name: str, expected, observed, ok: bool) -> None:
    rows.append({"group": group, "check": name, "expected": str(expected), "observed": str(observed),
                 "pass": bool(ok)})


def check_hashes(root: Path = ROOT) -> list[dict]:
    out = []
    man = pd.read_csv(root / "data" / "processed" / "split_manifest.csv").set_index("split")
    for split, (h, n, w) in EXPECTED_SPLITS.items():
        obs = sha256(root / "data" / "processed" / f"{split}.csv")
        _check(out, "1 hashes", f"{split}.csv SHA-256 = Stage 2a hash", h[:16] + "…", obs[:16] + "…", obs == h)
        _check(out, "1 hashes", f"{split} manifest hash = Stage 2a hash", h[:16] + "…",
               man.loc[split, "sha256"][:16] + "…", man.loc[split, "sha256"] == h)
    for f, h in EXPECTED_RAW.items():
        obs = sha256(root / "data" / "raw" / f)
        _check(out, "1 hashes", f"raw {f} SHA-256", h[:16] + "…", obs[:16] + "…", obs == h)
    return out


def check_splits(root: Path = ROOT) -> list[dict]:
    out = []
    for split, (_, n, w) in EXPECTED_SPLITS.items():
        d = pd.read_csv(root / "data" / "processed" / f"{split}.csv")
        g = "2 split contents"
        _check(out, g, f"{split} columns", f"the {len(SPLIT_COLS)} agreed columns in order",
               "same" if list(d.columns) == SPLIT_COLS else list(d.columns), list(d.columns) == SPLIT_COLS)
        _check(out, g, f"{split} rows / weeks", f"{n} / {w}", f"{len(d)} / {d.groupby(WEEK).ngroups}",
               len(d) == n and d.groupby(WEEK).ngroups == w)
        _check(out, g, f"{split} nulls", 0, int(d.isna().sum().sum()), d.isna().sum().sum() == 0)
        _check(out, g, f"{split} duplicate (season, week, team)", 0, int(d.duplicated(KEY).sum()),
               not d.duplicated(KEY).any())
        both = d.groupby("game_id").team.nunique()
        _check(out, g, f"{split} both teams of every game present", "2 per game", f"min {both.min()}, max {both.max()}",
               (both == 2).all())
        mirror = d.merge(d, left_on=["game_id", "team"], right_on=["game_id", "opponent"], suffixes=("", "_o"))
        ok = (len(mirror) == len(d) and (mirror.team_closing_moneyline == mirror.opponent_closing_moneyline_o).all())
        _check(out, g, f"{split} opponent rows mirror moneylines", True, ok, ok)
        dev = (d.groupby(WEEK)[TARGET].sum() - 100).abs().max()
        _check(out, g, f"{split} target sums to 100 per week", f"|sum-100| <= {SUM_TOL}", f"{dev:.2e}", dev <= SUM_TOL)
    allsp = pd.concat([pd.read_csv(root / "data" / "processed" / f"{s}.csv") for s in EXPECTED_SPLITS])
    g = "2 split contents"
    _check(out, g, "total rows", 8070, len(allsp), len(allsp) == 8070)
    _check(out, g, "R3: no 2025 week 12-18", 0, int(((allsp.season == 2025) & (allsp.week >= 12)).sum()),
           not ((allsp.season == 2025) & (allsp.week >= 12)).any())
    gone = [(2011, 15), (2017, 4)]
    present = [w for w in gone if ((allsp.season == w[0]) & (allsp.week == w[1])).any()]
    _check(out, g, "R1: 2011 W15 and 2017 W4 dropped", "absent", present or "absent", not present)
    seasons = {s: sorted(pd.read_csv(root / "data" / "processed" / f"{s}.csv").season.unique()) for s in EXPECTED_SPLITS}
    ok = (seasons["train_2010_2022"] == list(range(2010, 2023)) and seasons["tune_2023"] == [2023]
          and seasons["test_2024"] == [2024] and seasons["test_2025_w01_11"] == [2025])
    _check(out, g, "split seasons", "2010-22 / 2023 / 2024 / 2025", ok, ok)
    old = {"OAK", "SD", "STL", "LAR", "WSH"}
    _check(out, g, "only current franchise codes", "none of " + ",".join(sorted(old)),
           sorted(old & set(allsp.team)) or "none", not (old & set(allsp.team)))
    return out


def _load_eval(file: str, root: Path) -> pd.DataFrame:
    p = pd.read_csv(root / "results" / "predictions" / file)
    split = pd.read_csv(root / "data" / "processed" / f"{EVAL_SPLIT[file]}.csv")
    return p, split


def check_predictions(root: Path = ROOT) -> list[dict]:
    """Every prediction file: same rows and target as its split; every column sums to 100 per week."""
    out = []
    for file in sorted(set(EVAL_SPLIT)):
        p, split = _load_eval(file, root)
        m = p.merge(split[KEY + [TARGET]], on=KEY, how="outer", suffixes=("", "_split"), indicator=True)
        same_rows = (m._merge == "both").all() and len(p) == len(split)
        _check(out, "3 predictions", f"{file}: rows = {EVAL_SPLIT[file]} rows", len(split),
               f"{len(p)} ({int((m._merge != 'both').sum())} unmatched)", same_rows)
        tdev = float((m[TARGET] - m[f"{TARGET}_split"]).abs().max())
        _check(out, "3 predictions", f"{file}: target = split target", f"<= {CSV_TOL:g} (CSV round trip)",
               f"{tdev:.1e}", tdev <= CSV_TOL)
        cols = [c for c in p.columns if c.startswith("pred_")]
        dev = max(float((p.groupby(WEEK)[c].sum() - 100).abs().max()) for c in cols)
        neg = int(sum((p[c] < 0).sum() for c in cols))
        _check(out, "3 predictions", f"{file}: all {len(cols)} prediction columns sum to 100 per week",
               f"|sum-100| <= {SUM_TOL}", f"max {dev:.1e}", dev <= SUM_TOL)
        _check(out, "3 predictions", f"{file}: no negative predicted shares", 0, neg, neg == 0)
    return out


def recompute_log(root: Path = ROOT) -> pd.DataFrame:
    """Recompute every results-log row from the saved predictions and compare."""
    log = pd.read_csv(root / "results" / "results_log.csv").set_index("step_id")
    rows, cache = [], {}
    not_logged_yet = [sid for sid in LOG_MAP if sid not in log.index]   # e.g. S5 rows before Stage 5 writes them
    for sid, (file, bcol, ncol) in LOG_MAP.items():
        if sid in not_logged_yet:
            continue
        if file not in cache:
            cache[file] = _load_eval(file, root)[0]
        p = cache[file]
        b, n = score(p, bcol), score(p, ncol)
        r = {"step_id": sid, "file": file, "baseline_col": bcol, "new_col": ncol, "rows": len(p)}
        worst = 0.0
        for k in ["rmse", "top3_rmse", "mae"]:
            rec = {"baseline": b[k], "new": n[k], "diff": n[k] - b[k]}
            for part, v in rec.items():
                logged = float(log.loc[sid, f"{part}_{k}" if part != "diff" else f"diff_{k}"]
                               if part == "diff" else log.loc[sid, f"{part}_{k}"])
                r[f"{part}_{k}_logged"], r[f"{part}_{k}_recomputed"] = logged, v
                worst = max(worst, abs(logged - v))
        r["rows_logged"] = int(log.loc[sid, "eval_rows"])
        r["max_abs_difference"] = worst
        r["pass"] = worst <= TOL and r["rows_logged"] == len(p)
        rows.append(r)
    t = pd.DataFrame(rows)
    missing = sorted(set(log.index) - set(LOG_MAP))
    t.attrs["log_rows_not_checked"] = missing
    t.attrs["mapped_rows_not_in_log"] = not_logged_yet
    return t


def check_final_model(root: Path = ROOT) -> list[dict]:
    out = []
    fm = json.loads((root / "results" / "final_model.json").read_text())
    p = pd.read_csv(root / "results" / "predictions" / S3)
    s = score(p, "pred_final")
    for k in ["rmse", "top3_rmse", "mae"]:
        _check(out, "5 final model", f"final_model.json tuning {k} = recomputed", f"{fm['tuning_2023'][k]:.6f}",
               f"{s[k]:.6f}", abs(fm["tuning_2023"][k] - s[k]) <= TOL)
    d = float((p.pred_final - p["pred_S3-08"]).abs().max())
    _check(out, "5 final model", "Stage 3 final = logged final row S3-08", 0, f"{d:.1e}", d == 0)
    for f, sid in [("stage4_test_2024.csv", "S4-01"), ("stage4_test_2025_w01_11.csv", "S4-02")]:
        t = pd.read_csv(root / "results" / "predictions" / f)
        r = pd.read_csv(root / "results" / "tables" / "stage4_test_results.csv").set_index("split")
        name = f.replace("stage4_", "").replace(".csv", "")
        ok = abs(score(t, "pred_final")["rmse"] - r.loc[name, "new_rmse"]) <= TOL
        _check(out, "5 final model", f"{sid}: stage4_test_results table = recomputed", True, ok, ok)
    return out


def check_2026(root: Path = ROOT) -> list[dict]:
    """2026 W1-9 (no Yahoo shares, predict only): rows match the raw games, predictions
    sum to 100 per week, and the frozen hashes in predict_2026_freeze.json match the files."""
    out, g = [], "6 2026 predictions"
    fz_path = root / "results" / "predictions" / "predict_2026_freeze.json"
    if not fz_path.exists():
        _check(out, g, "2026 predictions present", "predict_2026_freeze.json", "missing", False)
        return out
    fz = json.loads(fz_path.read_text())
    for k in ("rows_file", "predictions_file"):   # stored paths are POSIX; accept a Windows-written file too
        fz[k] = fz[k].replace("\\", "/")
    games = pd.read_csv(root / "data" / "raw" / "nflverse_2026_weeks_01_09.csv")
    rows = pd.read_csv(root / fz["rows_file"])
    pred = pd.read_csv(root / fz["predictions_file"])
    for f, key in [(fz["rows_file"], "rows_sha256"), (fz["predictions_file"], "predictions_sha256")]:
        h = sha256(root / f)
        _check(out, g, f"{f} SHA-256 = frozen value", fz[key][:16] + "…", h[:16] + "…", h == fz[key])
    _check(out, g, "rows = 2 per raw 2026 game", 2 * len(games), len(rows), len(rows) == 2 * len(games))
    _check(out, g, "every raw game has both teams", True,
           set(games.game_id) == set(rows.game_id) and (rows.groupby("game_id").team.nunique() == 2).all(),
           set(games.game_id) == set(rows.game_id) and (rows.groupby("game_id").team.nunique() == 2).all())
    _check(out, g, "unique (season, week, team)", 0, int(rows.duplicated(KEY).sum()), not rows.duplicated(KEY).any())
    _check(out, g, "no target in 2026 files (no shares exist)", "absent",
           [c for c in list(rows.columns) + list(pred.columns) if "pick_pct" in c] or "absent",
           not any("pick_pct" in c for c in list(rows.columns) + list(pred.columns)))
    same = pred[KEY].merge(rows[KEY], how="outer", indicator=True)._merge.eq("both").all()
    _check(out, g, "prediction rows = 2026 rows", len(rows), len(pred), same and len(pred) == len(rows))
    for c in ["pred_final", "pred_baseline"]:
        dev = float((pred.groupby(WEEK)[c].sum() - 100).abs().max())
        _check(out, g, f"{c} sums to 100 per week", f"<= {SUM_TOL}", f"{dev:.1e}", dev <= SUM_TOL)
        _check(out, g, f"{c} non-negative", 0, int((pred[c] < 0).sum()), (pred[c] >= 0).all())
    tpath = root / "data" / "processed" / "test_2026_w01_09.csv"
    if tpath.exists():
        t = pd.read_csv(tpath)
        h = sha256(tpath)
        _check(out, g, "test_2026_w01_09.csv SHA-256", TEST_2026_SHA256 + "…", h[:16] + "…", h.startswith(TEST_2026_SHA256))
        _check(out, g, "2026 test rows = frozen prediction rows", len(rows), len(t),
               len(t) == len(rows) and t[KEY].merge(rows[KEY], how="outer", indicator=True)._merge.eq("both").all())
        _check(out, g, "2026 test columns = the agreed split columns", SPLIT_COLS, list(t.columns), list(t.columns) == SPLIT_COLS)
        dev = float((t.groupby(WEEK)[TARGET].sum() - 100).abs().max())
        _check(out, g, "2026 target sums to 100 per week", f"<= {SUM_TOL}", f"{dev:.1e}", dev <= SUM_TOL)
    return out


def run_checks(root: Path = ROOT, show: bool = True, save: bool = True) -> dict:
    t0 = time.perf_counter()
    checks = (check_hashes(root) + check_splits(root) + check_predictions(root) + check_final_model(root)
              + check_2026(root))
    rec = recompute_log(root)
    for r in rec.itertuples():
        _check(checks, "4 metrics", f"{r.step_id}: logged baseline/new/diff (RMSE, top-3, MAE) = recomputed",
               f"<= {TOL:g}", f"{r.max_abs_difference:.1e}", bool(rec.loc[r.Index, "pass"]))
    ch = pd.DataFrame(checks)
    secs = time.perf_counter() - t0
    if save:
        TABLES.mkdir(parents=True, exist_ok=True)
        ch.to_csv(TABLES / "stage5_verification_checks.csv", index=False, lineterminator="\n")
        rec.to_csv(TABLES / "stage5_recomputed_metrics.csv", index=False, lineterminator="\n")
    if show:
        pd.set_option("display.width", 220, "display.max_colwidth", 80)
        print(f"== Stage 5 verification: {int(ch['pass'].sum())} of {len(ch)} checks pass ({secs:.1f} s) ==")
        print(ch.groupby("group")["pass"].agg(["sum", "size"]).rename(columns={"sum": "pass", "size": "checks"}))
        bad = ch[~ch["pass"]]
        if len(bad):
            print("\nFAILED:\n", bad.to_string(index=False))
        cols = ["step_id", "rows", "baseline_rmse_recomputed", "new_rmse_recomputed", "diff_rmse_recomputed",
                "new_top3_rmse_recomputed", "new_mae_recomputed", "max_abs_difference", "pass"]
        print("\n== Recomputed from saved predictions (selected rows) ==\n",
              rec[rec.step_id.isin(["S1-01", "S2a-04", "S2b-08", "S2c-10", "S3-08", "S4-01", "S4-02"])][cols]
              .round(4).to_string(index=False))
        if rec.attrs["log_rows_not_checked"]:
            print("\nResults-log rows without a prediction mapping:", rec.attrs["log_rows_not_checked"])
    return {"checks": ch, "recomputed": rec, "all_pass": bool(ch["pass"].all()),
            "unchecked_log_rows": rec.attrs["log_rows_not_checked"]}


# ------------------------------------------------------------------ fresh rebuild

GENERATED = ["data/processed/predict_2026_w01_09.csv", "data/processed/test_2026_w01_09.csv", "results/predictions/predict_2026_freeze.json",
             "data/processed/train_2010_2022.csv", "data/processed/tune_2023.csv", "data/processed/test_2024.csv",
             "data/processed/test_2025_w01_11.csv", "data/processed/split_manifest.csv", "results/final_model.json",
             "results/results_log.csv", "results/results_log.md"]
GENERATED_DIRS = ["results/tables", "results/predictions", "results/figures"]
TIMING_COLS = {"train_seconds", "grid_train_seconds", "fit_seconds"}


def _repo_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=root, capture_output=True, text=True,
                       check=True)
    return [f for f in r.stdout.splitlines() if (root / f).is_file()]


def _compare_csv(a: Path, b: Path) -> tuple[bool, str]:
    x, y = pd.read_csv(a), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False, f"shape {x.shape} vs {y.shape}"
    worst, bad = 0.0, []
    for c in x.columns:
        if c in TIMING_COLS:
            continue
        num = lambda v: pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)
        if num(x[c]) and num(y[c]):
            d = float((x[c] - y[c]).abs().max()) if len(x) else 0.0
            both_nan = (x[c].isna() & y[c].isna())
            if not ((x[c] - y[c]).abs().fillna(0)[~both_nan] <= 1e-9).all() or (x[c].isna() != y[c].isna()).any():
                bad.append(c)
            worst = max(worst, 0.0 if np.isnan(d) else d)
        else:
            # notes can quote training times ("trained in 3.9 s"); mask those like the timing columns
            mask = lambda v: v.astype(str).str.replace(r"trained in [\d.]+ s", "trained in <t> s", regex=True)
            if not (mask(x[c]) == mask(y[c])).all():
                bad.append(c)
    return (not bad), (f"max numeric diff {worst:.1e}" + (f"; differs in {bad}" if bad else ""))


def run_fresh(root: Path = ROOT, keep: bool = False, show: bool = True) -> dict:
    """Copy the repo, delete every generated output, run the notebook top to bottom,
    then compare what it rebuilt with the current files (ignoring timing columns)."""
    import nbformat
    from nbclient import NotebookClient

    tmp = Path(tempfile.mkdtemp(prefix="survivoredge_fresh_"))
    work = tmp / "repo"
    for f in _repo_files(root):
        dst = work / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / f, dst)
    for f in GENERATED:
        (work / f).unlink(missing_ok=True)
    for d in GENERATED_DIRS:
        shutil.rmtree(work / d, ignore_errors=True)
    removed_ok = not any((work / f).exists() for f in GENERATED)

    nb = nbformat.read(work / "notebooks" / "survivoredge_full_pipeline.ipynb", as_version=4)
    # The fresh run must not call the fresh run again.
    nb.cells = [c for c in nb.cells if "run_fresh(" not in c.source]
    t0 = time.perf_counter()
    NotebookClient(nb, timeout=1800, kernel_name="python3",
                   resources={"metadata": {"path": str(work / "notebooks")}}).execute()
    secs = time.perf_counter() - t0
    errors = sum(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs)

    comp = []
    files = sorted(set(GENERATED) | {str(p.relative_to(root)).replace("\\", "/")
                                     for d in GENERATED_DIRS for p in (root / d).rglob("*.csv")})
    # Stage 5's own outputs are the verifier's reports, not pipeline results: not compared.
    files = [f for f in files if not f.startswith("results/tables/stage5_")]
    for f in files:
        a, b = root / f, work / f
        if not b.exists():
            comp.append({"file": f, "match": False, "detail": "not rebuilt"})
        elif f.endswith(".csv"):
            if "data/processed" in f:
                ok = sha256(a) == sha256(b)
                comp.append({"file": f, "match": ok, "detail": "identical bytes (SHA-256)" if ok else "hash differs"})
            else:
                ok, det = _compare_csv(a, b)
                comp.append({"file": f, "match": ok, "detail": det})
        elif f.endswith(".json"):
            ok = json.loads(a.read_text()) == json.loads(b.read_text())
            comp.append({"file": f, "match": ok, "detail": "same JSON" if ok else "differs"})
    comp = pd.DataFrame(comp)
    fresh_checks = run_checks(work, show=False, save=False)
    out = {"seconds": secs, "notebook_errors": errors, "outputs_removed_first": removed_ok,
           "comparison": comp, "fresh_checks_pass": fresh_checks["all_pass"], "folder": str(work)}
    TABLES.mkdir(parents=True, exist_ok=True)
    comp.to_csv(TABLES / "stage5_fresh_rebuild_comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame([{k: v for k, v in out.items() if k not in ("comparison",)} |
                  {"files_compared": len(comp), "files_matching": int(comp.match.sum())}]) \
        .to_csv(TABLES / "stage5_fresh_rebuild_summary.csv", index=False, lineterminator="\n")
    if show:
        print(f"\n== Fresh rebuild: notebook ran top to bottom in {secs:.1f} s, {errors} cell errors; "
              f"generated outputs deleted first: {removed_ok} ==")
        print(f"{int(comp.match.sum())} of {len(comp)} rebuilt files match the current ones "
              f"(CSV numbers to 1e-9; training times ignored; split files byte-identical)")
        if (~comp.match).any():
            print(comp[~comp.match].to_string(index=False))
        print("Checks 1-5 on the rebuilt folder:", "all pass" if fresh_checks["all_pass"] else "FAIL")
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="also rebuild everything from raw in a temp folder")
    a = ap.parse_args()
    res = run_checks()
    ok = res["all_pass"]
    if a.fresh:
        f = run_fresh()
        ok = ok and f["notebook_errors"] == 0 and bool(f["comparison"].match.all()) and f["fresh_checks_pass"]
    sys.exit(0 if ok else 1)
