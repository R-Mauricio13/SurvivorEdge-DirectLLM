"""Stage runners called by the notebook. Each run_stageN() reads what it needs
from data/raw, data/processed or results/, writes its tables, logs its rows,
and returns its outputs so the notebook can display them."""
from __future__ import annotations

import pandas as pd

import build_splits as bs
import evaluate as ev
from models import BaselineOLS

TRAIN_SEASONS = range(2010, 2023)   # 2010-2022
TUNE_SEASON = 2023


def _fit_and_score(train: pd.DataFrame, eval_rows: pd.DataFrame) -> tuple[BaselineOLS, pd.Series, dict]:
    model = BaselineOLS().fit(train)
    pred = model.predict(eval_rows)
    scored = eval_rows.assign(pred=pred)
    return model, pred, ev.metrics(scored, "pred")


def run_stage1(show: bool = True) -> dict:
    games, picks = bs.load_raw()

    # Variant A (baseline): join on the raw codes, no reconciliation.
    naive, naive_rep = bs.integrate(games, picks, code_map=None)
    # Earlier proposal: Yahoo LAR/WSH mapped onto nflverse's season-specific codes.
    minimal, _ = bs.integrate(games, picks, code_map=bs.YAHOO_TO_NFLVERSE)
    # Variant B (new, kept): every code in both files -> current franchise code.
    joined, rep = bs.integrate(games, picks, code_map=bs.FRANCHISE_MAP)
    bs.save_integrated(joined, rep)

    schema = bs.schema_lineup(games, picks)
    audit, audit_checks = bs.code_audit(games, picks, bs.FRANCHISE_MAP)
    mapped_audit = audit[audit["mapped"]].drop(columns="mapped").reset_index(drop=True)
    ev.save_table(schema, "stage1_schema_lineup")
    ev.save_table(audit.drop(columns="mapped"), "stage1_code_audit_all")
    ev.save_table(mapped_audit, "stage1_code_audit_mapped_franchises")
    ev.save_table(audit_checks, "stage1_code_audit_checks")
    # One line per season for the four franchises that ever had another code:
    # "nflverse code:rows | Yahoo code:rows".
    moved = sorted(set(bs.FRANCHISE_MAP.values()))
    a = audit[audit.franchise.isin(moved)].copy()
    a["cell"] = (a.nflverse_raw_code + ":" + a.nflverse_rows.astype(int).astype(str) + " | " +
                 a.yahoo_raw_code + ":" + a.yahoo_rows.astype(int).astype(str))
    relocation_matrix = a.pivot(index="season", columns="franchise", values="cell").reset_index()
    relocation_matrix.columns.name = None
    ev.save_table(relocation_matrix, "stage1_code_audit_relocated_franchises")
    gk = ["season", "week", "game_id", "side"]
    same_rows = minimal[gk].sort_values(gk).reset_index(drop=True).equals(
        joined[gk].sort_values(gk).reset_index(drop=True))

    ev.save_table(rep["counts"], "stage1_row_counts")
    ev.save_table(rep["checks"], "stage1_key_checks")
    ev.save_table(rep["unmatched"], "stage1_unmatched_rows")
    reasons = (rep["unmatched"].groupby(["side_unmatched", "reason"]).size()
               .rename("rows").reset_index())
    ev.save_table(reasons, "stage1_unmatched_reasons")
    naive_counts = naive_rep["counts"].rename(columns={"rows": "rows_without_code_map"})
    counts_cmp = naive_counts.merge(rep["counts"].rename(columns={"rows": "rows_with_code_map"}), on="step")
    ev.save_table(counts_cmp, "stage1_row_counts_with_vs_without_code_map")

    # Rows the raw-code join loses relative to the reconciled join, by season.
    k = ["season", "week", "team"]
    lost_naive = joined.merge(naive[k].rename(columns={"team": "team_raw_code"}),
                              on=["season", "week", "team_raw_code"], how="left", indicator=True)
    lost_naive = lost_naive[lost_naive["_merge"] == "left_only"]
    lost_by_season = (lost_naive.groupby(["season", "team", "team_raw_code", "yahoo_raw_code"])
                      .agg(rows=("week", "size"), max_pick_pct=("yahoo_pick_pct", "max"))
                      .reset_index())
    ev.save_table(lost_by_season, "stage1_rows_lost_without_code_map")

    # Weekly totals of the joined table: weeks where the join removed share.
    wk = joined.groupby(["season", "week"]).agg(teams=("team", "size"),
                                                total_pct=("yahoo_pick_pct", "sum")).reset_index()
    raw_wk = picks.groupby(["season", "week"]).agg(raw_total_pct=("yahoo_pick_pct", "sum")).reset_index()
    wk = wk.merge(raw_wk, on=["season", "week"], how="left")
    wk["share_lost_in_join"] = (wk["raw_total_pct"] - wk["total_pct"]).round(2)
    lost = wk[wk["share_lost_in_join"].abs() > 1e-9].reset_index(drop=True)
    ev.save_table(lost, "stage1_weeks_with_share_lost_in_join")

    # Target and baseline model. Evaluation rows are the same for both variants:
    # the reconciled 2023 rows (tuning season).
    naive_t, minimal_t, joined_t = bs.add_target(naive), bs.add_target(minimal), bs.add_target(joined)
    eval_rows = joined_t[joined_t.season == TUNE_SEASON].reset_index(drop=True)
    mA, pA, sA = _fit_and_score(naive_t[naive_t.season.isin(TRAIN_SEASONS)], eval_rows)
    mM, pM, sM = _fit_and_score(minimal_t[minimal_t.season.isin(TRAIN_SEASONS)], eval_rows)
    mB, pB, sB = _fit_and_score(joined_t[joined_t.season.isin(TRAIN_SEASONS)], eval_rows)

    preds = eval_rows[["season", "week", "game_id", "team", "normalized_pick_pct"]].assign(
        pred_raw_codes=pA, pred_yahoo_only_map=pM, pred_franchise_map=pB)
    ev.PREDICTIONS.mkdir(parents=True, exist_ok=True)
    preds.to_csv(ev.PREDICTIONS / "stage1_tuning2023.csv", index=False)

    metrics = pd.DataFrame([
        {"variant": "baseline: join on raw codes", "train_rows_fit": mA.n_fit_rows_,
         "train_rows_null_ml": mA.n_dropped_null_, **sA},
        {"variant": "earlier proposal: Yahoo LAR->LA, WSH->WAS only", "train_rows_fit": mM.n_fit_rows_,
         "train_rows_null_ml": mM.n_dropped_null_, **sM},
        {"variant": "new: all codes -> current franchise code, both files", "train_rows_fit": mB.n_fit_rows_,
         "train_rows_null_ml": mB.n_dropped_null_, **sB},
    ])
    ev.save_table(metrics, "stage1_metrics")
    coefs = pd.DataFrame({"baseline": mA.coefficients(), "new": mB.coefficients()}).reset_index(
        names="term")
    ev.save_table(coefs, "stage1_model_coefficients")

    cmp = ev.compare(sA, sB)
    log = ev.log_result(
        "S1-01", "1 integration",
        "Map all team codes to current franchise codes in both files (OAK->LV, SD->LAC, STL/LAR->LA, WSH->WAS) before join",
        "tuning 2023", cmp, kept="Y",
        notes=f"baseline model {BaselineOLS.name}; trained 2010-2022")
    sums_ok = tuple(ev.weekly_sum_check(preds, c) for c in
                    ["pred_raw_codes", "pred_yahoo_only_map", "pred_franchise_map"])

    out = {"schema": schema, "code_audit": audit, "code_audit_mapped": mapped_audit,
           "code_audit_checks": audit_checks, "relocation_matrix": relocation_matrix, "same_rows_as_minimal_map": same_rows,
           "joined": joined, "report": rep, "naive_report": naive_rep, "reasons": reasons,
           "counts_cmp": counts_cmp, "lost_without_map": lost_by_season, "weeks_lost": lost, "metrics": metrics, "coefs": coefs,
           "compare": cmp, "log": log, "weeks_not_100": sums_ok}
    if show:
        pd.set_option("display.width", 220, "display.max_colwidth", 90)
        print("== Schema lineup ==\n", schema.to_string(index=False))
        print("\n== Code audit checks ==\n", audit_checks.to_string(index=False))
        print("\n== Relocated/renamed franchises, per season (nflverse code:rows | Yahoo code:rows) ==\n",
              relocation_matrix.to_string(index=False))
        print(f"\nFranchise-map join has the same (season, week, game_id, side) rows as the "
              f"Yahoo-only map: {same_rows}")
        print("\n== Row counts, with vs without code mapping ==\n", counts_cmp.to_string(index=False))
        print("\n== Rows lost by the raw-code join (by season, team) ==\n",
              lost_by_season.to_string(index=False))
        print("\n== Key checks ==\n", rep["checks"].to_string(index=False))
        print("\n== Unmatched rows by reason ==\n", reasons.to_string(index=False))
        print("\n== Weeks whose joined pick % differs from the raw Yahoo total ==\n",
              lost.to_string(index=False))
        print("\n== Baseline model on tuning 2023 ==\n", metrics.to_string(index=False))
        print(f"\nWeeks whose predictions do not sum to 100: {sums_ok}")
        print("\n== Results log row ==\n",
              ev._fmt(log[log.step_id == "S1-01"]).to_string(index=False))
    return out


if __name__ == "__main__":
    run_stage1()
