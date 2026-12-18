"""2026 Weeks 1-9 scoring and the stage-by-stage showcase used by the notebook.

The 2026 Yahoo shares arrived after the model was frozen and after the 2026
predictions were frozen (results/predictions/predict_2026_freeze.json, committed
before the shares existed). This module:

1. builds the 2026 test split from the two 2026 raw files with the same cleaning
   rules, and hashes it;
2. scores the frozen predictions once (the pre-registered 2026 test);
3. refits each stage's final model on 2010-2022 exactly as logged (each one is
   checked against its logged 2023 RMSE first) and scores every stage on the same
   272 rows of 2026, so the notebook can show what each stage contributed.

Nothing here is tuned on 2026.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import build_splits as bs
import evaluate as ev
import features as F
import pipeline as P
from models import BaselineOLS, LinearModel

YAHOO_2026 = bs.RAW / "yahoo_2026_weeks_01_09.csv"
YAHOO_2026_SHA256 = "d4c0fbc0b9d10b25675d94b7f5bd80dc7b666b014f89082945766bed49c785e8"
TEST_2026_FILE = bs.PROCESSED / "test_2026_w01_09.csv"
PRED_FILE = ev.PREDICTIONS / "stage4_test_2026_w01_09.csv"
FREEZE_FILE = ev.PREDICTIONS / "predict_2026_freeze.json"
EVAL_2026 = "test 2026 W1-9"

# Each stage's final model, as logged. `check` is its logged 2023 RMSE (row in results_log).
STAGES = [
    {"key": "stage1", "label": "1 Integration (raw baseline)", "log_row": "S2a-04 baseline",
     "train": "uncleaned", "check": 6.321646500162957,
     "model": lambda: BaselineOLS(), "target": "train_target", "features": "transformed",
     "what": "OLS on raw moneylines + home flag; codes reconciled; no cleaning rules"},
    {"key": "stage2a", "label": "2a Cleaning", "log_row": "S2a-04 new",
     "train": "cleaned", "check": 6.321817754172526,
     "model": lambda: BaselineOLS(), "target": "train_target", "features": "transformed",
     "what": "same model, trained on the cleaned split (R1+R2+R3)"},
    {"key": "stage2b", "label": "2b Transformation", "log_row": "S2b-08 new",
     "train": "cleaned", "check": 5.718156378519152,
     "model": lambda: LinearModel(F.FEATURE_SETS["within_week"], "log_eps0.1"),
     "target": ev.TARGET, "features": "transformed",
     "what": "de-vigged win probability, within-week rank/gap/z, log(y + 0.1) target"},
    {"key": "stage2c", "label": "2c Feature selection", "log_row": "S2c-10 new",
     "train": "cleaned", "check": 4.91398527421705,
     "model": lambda: P.make_model({"kind": "ridge_log", "columns": P.final_2c_columns(), "params": {"alpha": 0.0}}),
     "target": None, "features": "all",
     "what": "adds prior pick share (earlier weeks, same season) and drops weak features"},
    {"key": "stage3", "label": "3 Modeling (final model)", "log_row": "S3-08 new",
     "train": "cleaned", "check": 3.812307896592511,
     "model": lambda: P.make_model(json.loads(P.FINAL_MODEL_FILE.read_text())["spec"]),
     "target": None, "features": "all",
     "what": "linear softmax share model (each week sums to 100 by construction)"},
]


def _sha(path) -> str:
    return bs.sha256_file(path)


def build_test_2026(write: bool = True) -> pd.DataFrame:
    """2026 W1-9 test rows from the raw 2026 files, same rules as every other split."""
    games26 = pd.read_csv(P.RAW_2026)
    picks26 = pd.read_csv(YAHOO_2026)
    rows, rule_log = bs.build_variant(games26, picks26, bs.GIVEN_RULES)
    rows = rows[bs.SPLIT_COLS].sort_values(["season", "week", "game_id", "side"]).reset_index(drop=True)
    frozen = pd.read_csv(P.ROWS_2026_FILE)
    same = rows[["season", "week", "team"]].merge(frozen[["season", "week", "team"]], how="outer", indicator=True)
    assert len(rows) == 272 and same._merge.eq("both").all(), "2026 test rows differ from the frozen prediction rows"
    if write:
        rows.to_csv(TEST_2026_FILE, index=False, lineterminator="\n")
    return rows


def _features_2026(rows: pd.DataFrame) -> pd.DataFrame:
    games26 = pd.read_csv(P.RAW_2026)
    picks26 = pd.read_csv(YAHOO_2026)
    return F.add_all_features(rows, games26, picks26, bs.FRANCHISE_MAP)


def _train(kind: str, features: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, 2023 tuning rows) for a stage."""
    if kind == "uncleaned":
        games, picks = bs.load_raw()
        d, _ = bs.build_variant(games, picks, ())
        tr = F.add_transformed(d[d.season.isin(P.TRAIN_SEASONS)].reset_index(drop=True))
        return tr, F.add_transformed(bs.load_split("tune_2023"))
    if features == "all":
        return P.load_train_tune_2c()
    return P.load_train_tune()


def _cleaned_train_target(tr: pd.DataFrame) -> pd.DataFrame:
    return tr.assign(train_target=tr[ev.TARGET]) if "train_target" not in tr else tr


def stage_predictions(test26: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every stage on 2010-2022; check its 2023 RMSE equals the logged value;
    predict the 2026 rows (prior usage from the actual earlier-week 2026 shares)."""
    f26 = _features_2026(test26)
    base26 = F.add_transformed(test26)
    preds = test26[["season", "week", "game_id", "team", ev.TARGET]].copy()
    checks = []
    for s in STAGES:
        tr, tu = _train(s["train"], s["features"])
        tr = _cleaned_train_target(tr)
        m = s["model"]()
        m = m.fit(tr, target=s["target"]) if s["target"] else m.fit(tr)
        p23 = m.predict(tu)
        r23 = ev.metrics(tu.assign(p=p23.to_numpy()), "p")["rmse"]
        checks.append({"stage": s["label"], "logged_2023_rmse": s["check"], "refit_2023_rmse": r23,
                       "abs_difference": abs(r23 - s["check"])})
        assert abs(r23 - s["check"]) < 1e-9, (s["label"], r23, s["check"])
        rows = f26 if s["features"] == "all" else base26
        preds[f"pred_{s['key']}"] = m.predict(rows).to_numpy()
    return preds, pd.DataFrame(checks)


def run_test_2026(show: bool = True, log: bool = True) -> dict:
    """Score 2026 W1-9: the frozen predictions once, then every stage on the same rows."""
    fz = json.loads(FREEZE_FILE.read_text())
    if _sha(P.PRED_2026_FILE) != fz["predictions_sha256"]:
        raise ValueError("frozen 2026 predictions changed since they were frozen")
    if _sha(YAHOO_2026) != YAHOO_2026_SHA256:
        raise ValueError(f"Yahoo 2026 file changed: {_sha(YAHOO_2026)}")
    test26 = build_test_2026()
    test_hash = _sha(TEST_2026_FILE)

    # 1. The pre-registered test: frozen predictions (prior usage from each model's own earlier predictions).
    frozen = pd.read_csv(P.PRED_2026_FILE)[["season", "week", "team", "pred_final", "pred_baseline"]]
    d = test26.merge(frozen, on=["season", "week", "team"], how="left", validate="one_to_one")
    assert d[["pred_final", "pred_baseline"]].notna().all().all()

    # 2. Every stage on the same rows (prior usage from the actual earlier-week shares).
    sp, checks = stage_predictions(test26)
    d = d.merge(sp.drop(columns=ev.TARGET), on=["season", "week", "game_id", "team"], validate="one_to_one")
    for c in [c for c in d.columns if c.startswith("pred_")]:
        assert ev.weekly_sum_check(d, c) == 0, c
    d = d.rename(columns={"pred_final": "pred_frozen_final", "pred_baseline": "pred_frozen_baseline"})
    d.to_csv(PRED_FILE, index=False, lineterminator="\n")

    def cmp(base: str, new: str) -> dict:
        c = ev.compare(ev.metrics(d, base), ev.metrics(d, new))
        ci = ev.bootstrap_diff_ci(d, base, new, n_boot=P.N_BOOT)
        return {**c, "diff_rmse_95ci": ev.fmt_ci(ci, "rmse"), "diff_top3_rmse_95ci": ev.fmt_ci(ci, "top3_rmse"),
                "diff_mae_95ci": ev.fmt_ci(ci, "mae")}

    official = cmp("pred_frozen_baseline", "pred_frozen_final")
    actual_prior = cmp("pred_stage2c", "pred_stage3")
    raw = ev.metrics(d, "pred_stage1")["rmse"]
    table = []
    for s in STAGES:
        m = ev.metrics(d, f"pred_{s['key']}")
        table.append({"stage": s["label"], "what": s["what"], "raw_baseline_rmse": raw, "stage_rmse": m["rmse"],
                      "change_vs_raw": m["rmse"] - raw, "top3_rmse": m["top3_rmse"], "mae": m["mae"],
                      "rows": m["rows"], "weeks": m["weeks"], "tune_2023_rmse": s["check"]})
    table = pd.DataFrame(table)
    ev.save_table(table, "stage4_test_2026_by_stage")
    ev.save_table(checks, "stage4_test_2026_stage_refit_checks")
    ev.save_table(pd.DataFrame([{"comparison": "frozen final vs frozen 2c baseline (pre-registered)", **official},
                                {"comparison": "final vs 2c baseline, actual earlier-week shares", **actual_prior}]),
                  "stage4_test_2026")

    if log:
        ev.log_result("S4-03", "4 testing", "Frozen final model vs frozen Stage 2c baseline (pre-registered 2026 test; "
                      "prior usage from each model's own earlier-week predictions)", EVAL_2026, official,
                      kept="reported", notes=f"predictions frozen before the 2026 shares existed (sha256 "
                      f"{fz['predictions_sha256'][:12]}...); test split sha256 {test_hash[:12]}...")
        ev.log_result("S4-04", "4 testing", "Final model vs Stage 2c baseline with prior usage from the actual "
                      "earlier-week 2026 shares (as the features are defined)", EVAL_2026, actual_prior,
                      kept="reported", notes="same rows as S4-03; both models fit on 2010-2022, unchanged")
        prev = "pred_stage1"
        for sid, s in zip(["S4-05", "S4-06", "S4-07", "S4-08"], STAGES[1:]):
            ev.log_result(sid, "4 testing", f"2026 by stage: {s['label']} vs 1 Integration (raw baseline)",
                          EVAL_2026, ev.compare(ev.metrics(d, prev), ev.metrics(d, f"pred_{s['key']}")),
                          kept="reported", notes="each stage's final model refit on 2010-2022 exactly as logged "
                          "(2023 RMSE reproduced to 1e-9); nothing tuned on 2026")

    out = {"official": official, "actual_prior": actual_prior, "by_stage": table, "refit_checks": checks,
           "predictions": d, "test_sha256": test_hash}
    if show:
        print(f"2026 W1-9 test split: {len(test26)} rows, {d.groupby(['season', 'week']).ngroups} weeks, "
              f"sha256 {test_hash[:16]}...")
    return out


def print_stage(result: dict, key: str) -> None:
    t = result["by_stage"]
    r = t[t.stage.str.startswith(key)].iloc[0]
    print(f"{r.stage}: {r.stage_rmse:.4f} pp RMSE on 2026 W1-9 ({r.rows} rows)   "
          f"[2023 tuning: {r.tune_2023_rmse:.4f}]")


def score_direct_llm(path) -> dict | None:
    """Score a direct-LLM prediction CSV (season, week, team, predicted_pick_pct) on the
    2026 rows after normalizing each week to 100. Returns None if the file is absent."""
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        return None
    test26 = pd.read_csv(TEST_2026_FILE)
    llm = pd.read_csv(path)
    llm["team"] = llm["team"].replace(bs.FRANCHISE_MAP)
    d = test26.merge(llm[["season", "week", "team", "predicted_pick_pct"]], on=["season", "week", "team"],
                     how="left", validate="one_to_one")
    assert d.predicted_pick_pct.notna().all(), "LLM file is missing test rows"
    d["pred_llm"] = ev.normalize_week(d, "predicted_pick_pct")
    return ev.metrics(d, "pred_llm")


# ---------------------------------------------------------------- notebook printing

def integration_summary() -> None:
    """Join counts for training (2010-2022) and the 2026 test weeks."""
    games, picks = bs.load_raw()
    d, _ = bs.build_variant(games, picks, ())
    tr = d[d.season.isin(P.TRAIN_SEASONS)]
    y26 = pd.read_csv(YAHOO_2026)
    t26 = pd.read_csv(TEST_2026_FILE)
    print(f"Training 2010-2022 joined: {len(tr):,} team-week rows in {tr.groupby(['season', 'week']).ngroups} weeks "
          f"(team codes mapped to current franchises: OAK->LV, SD->LAC, STL/LAR->LA, WSH->WAS)")
    print(f"2026 W1-9: {len(y26)} Yahoo rows, {len(t26)} matched to a game; "
          f"{len(y26) - len(t26)} are teams on a bye (all 0.0%) and drop out")


def print_by_stage(result: dict) -> None:
    t = result["by_stage"]
    print("2026 Weeks 1-9 | 9 weeks | 272 team-week rows | every model fit on 2010-2022")
    print(f"{'Stage':<30} {'Raw baseline':>13} {'Stage RMSE':>11} {'Change (pp)':>12} {'Top-3 RMSE':>11} {'MAE':>7}"
          f" {'2023 tuning':>12}")
    for r in t.itertuples():
        print(f"{r.stage:<30} {r.raw_baseline_rmse:>13.4f} {r.stage_rmse:>11.4f} {r.change_vs_raw:>+12.4f}"
              f" {r.top3_rmse:>11.4f} {r.mae:>7.4f} {r.tune_2023_rmse:>12.4f}")


def heldout_table(result: dict) -> pd.DataFrame:
    """Baseline (Stage 2c final) vs final model on every held-out set, from the results log."""
    log = pd.read_csv(ev.LOG_CSV).set_index("step_id")
    names = {"S3-08": "tune 2023 (choices made here)", "S4-01": "test 2024", "S4-02": "test 2025 W1-11",
             "S4-03": "test 2026 W1-9 (frozen, pre-registered)"}
    rows = []
    for sid, name in names.items():
        r = log.loc[sid]
        rows.append({"set": name, "rows": int(r.eval_rows), "baseline_rmse": r.baseline_rmse,
                     "final_rmse": r.new_rmse, "diff": r.diff_rmse, "diff_95ci": r.diff_rmse_95ci,
                     "baseline_top3": r.baseline_top3_rmse, "final_top3": r.new_top3_rmse,
                     "baseline_mae": r.baseline_mae, "final_mae": r.new_mae})
    return pd.DataFrame(rows)


def print_heldout(result: dict) -> None:
    t = heldout_table(result)
    print("Baseline = Stage 2c final (OLS on log share); Final = Stage 3 softmax model. Same rows within each set.")
    print(f"{'Set':<40} {'Rows':>5} {'Baseline':>9} {'Final':>8} {'Diff':>8} {'95% CI (weeks)':>20}"
          f" {'Top-3 B/F':>16} {'MAE B/F':>14}")
    for r in t.itertuples():
        print(f"{r.set:<40} {r.rows:>5} {r.baseline_rmse:>9.4f} {r.final_rmse:>8.4f} {r.diff:>+8.4f} {r.diff_95ci:>20}"
              f" {r.baseline_top3:>7.2f}/{r.final_top3:<7.2f} {r.baseline_mae:>6.3f}/{r.final_mae:<6.3f}")


def tool_season_2026(pool_size: int = 1000) -> pd.DataFrame:
    """The tool's pick each week of 2026 W1-9, never reusing a team. Uses only the frozen
    predictions (known before each week); actual shares and results are shown after. Every
    week is shown even after a loss; field_surviving_pct is the share of that week's
    entries whose pick won."""
    import recommend as R
    pred = pd.read_csv(P.PRED_2026_FILE)
    test = pd.read_csv(TEST_2026_FILE)[["season", "week", "team", ev.TARGET]]
    won = R.game_results(pd.read_csv(P.RAW_2026), bs.FRANCHISE_MAP)[["game_id", "team", "won"]]
    d = pred.merge(test, on=["season", "week", "team"]).merge(won, on=["game_id", "team"])
    used, rows = [], []
    for w, wk in d.groupby("week"):
        pick = R.recommend_pot(wk, "pred_final", tuple(used), pool_size=pool_size)
        r = wk.set_index("team").loc[pick["team"]]
        top = wk.loc[wk[ev.TARGET].idxmax()]
        rows.append({"week": w, "pick": pick["team"], "opponent": r.opponent, "win_prob": r.win_prob,
                     "predicted_share": r.pred_final, "actual_share": r[ev.TARGET], "won": bool(r.won),
                     "most_picked_actual": f"{top.team} {top[ev.TARGET]:.1f}% ({'won' if top.won else 'lost'})"})
        used.append(pick["team"])
    out = pd.DataFrame(rows)
    out["field_surviving_pct"] = [float(d[(d.week == w) & (d.won == 1)][ev.TARGET].sum()) for w in out.week]
    return out
