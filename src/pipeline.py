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


def _counts_with_r3(counts: pd.DataFrame, games_raw, picks_raw, r3: dict) -> pd.DataFrame:
    """Row counts with R3 (applied to both files before the join) shown first."""
    pre = pd.DataFrame([
        ("raw nflverse games", len(games_raw)),
        ("raw Yahoo rows", len(picks_raw)),
        ("R3 (before join): nflverse team rows removed, 2025 W12-18", r3["nflverse_team_rows_removed"]),
        ("R3 (before join): Yahoo rows removed, 2025 W12-18", r3["yahoo_rows_removed"]),
    ], columns=["step", "rows"])
    c = counts.replace({"step": {"raw nflverse games": "nflverse games after R3",
                                 "raw Yahoo rows": "Yahoo rows after R3"}})
    return pd.concat([pre, c], ignore_index=True)


def run_stage1(show: bool = True) -> dict:
    games_raw, picks_raw = bs.load_raw()
    # R3 (a cleaning rule) runs on both files before the join, so the 2025 W12-18
    # nflverse rows are reported under R3, not as join loss.
    games, picks, r3 = bs.apply_r3(games_raw, picks_raw)

    # Variant A (baseline): join on the raw codes, no reconciliation.
    naive, naive_rep = bs.integrate(games, picks, code_map=None)
    # Earlier proposal: Yahoo LAR/WSH mapped onto nflverse's season-specific codes.
    minimal, _ = bs.integrate(games, picks, code_map=bs.YAHOO_TO_NFLVERSE)
    # Variant B (new, kept): every code in both files -> current franchise code.
    joined, rep = bs.integrate(games, picks, code_map=bs.FRANCHISE_MAP)
    bs.save_integrated(joined, rep)

    rep["counts"] = _counts_with_r3(rep["counts"], games_raw, picks_raw, r3)
    naive_rep["counts"] = _counts_with_r3(naive_rep["counts"], games_raw, picks_raw, r3)
    schema = bs.schema_lineup(games_raw, picks_raw)
    audit, audit_checks = bs.code_audit(games_raw, picks_raw, bs.FRANCHISE_MAP)  # raw files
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


# ====================================================================== Stage 2a

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS_2A = ev.RESULTS / "figures" / "stage2a"

VARIANTS_2A = [  # name, rules
    ("no cleaning", ()),
    ("R1 only", ("R1",)),
    ("R2 only", ("R2",)),
    ("R3 only", ("R3",)),
    ("R1+R2+R3 (all given rules)", ("R1", "R2", "R3")),
    ("all given + C4 (rejected)", ("R1", "R2", "R3", "C4")),
]


def profile_rows(df: pd.DataFrame, label: str) -> dict:
    """Nulls, outliers, distribution and correlations of one variant's training rows."""
    t = df["train_target"]
    wk = df.groupby(["season", "week"])["train_target"].sum()
    ml = pd.concat([df["team_closing_moneyline"], df["opponent_closing_moneyline"]])
    return {
        "variant": label, "rows": len(df), "weeks": int(wk.size),
        "null_team_ml": int(df["team_closing_moneyline"].isna().sum()),
        "null_opp_ml": int(df["opponent_closing_moneyline"].isna().sum()),
        "null_target": int(t.isna().sum()),
        "rows_abs_ml_ge_1000": int((df["team_closing_moneyline"].abs() >= 1000).sum()),
        "ml_min": ml.min(), "ml_max": ml.max(),
        "weekly_total_min": round(wk.min(), 3), "weekly_total_max": round(wk.max(), 3),
        "weeks_total_outside_98_102": int((~wk.between(*bs.BAND)).sum()),
        "weeks_total_not_100": int((wk.sub(100).abs() > 1e-9).sum()),
        "target_mean": t.mean(), "target_median": t.median(), "target_p99": t.quantile(0.99),
        "target_max": t.max(), "target_zero_pct": 100 * (t == 0).mean(),
        "pearson_target_team_ml": t.corr(df["team_closing_moneyline"]),
        "pearson_target_opp_ml": t.corr(df["opponent_closing_moneyline"]),
        "spearman_target_team_ml": t.corr(df["team_closing_moneyline"], method="spearman"),
        "spearman_target_opp_ml": t.corr(df["opponent_closing_moneyline"], method="spearman"),
    }


def _plot_2a(before: pd.DataFrame, after: pd.DataFrame, drops: pd.DataFrame) -> list:
    FIGS_2A.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for d, lab, c in [(before, "no cleaning", "#C44E52"), (after, "all given rules", "#4C72B0")]:
        wk = d.groupby(["season", "week"])["train_target"].sum()
        ax[0].hist(wk.round(6).clip(98, 102), bins=np.linspace(97.975, 102.025, 82), alpha=0.6, label=lab, color=c)
        ax[1].hist(np.log1p(d["train_target"]), bins=60, alpha=0.5, label=lab, color=c)
    ax[0].set(title="Weekly total of the training target (2010-2022)", xlabel="weekly total %", ylabel="weeks")
    ax[0].legend()
    ax[1].set(title="Training target, log1p scale", xlabel="log1p(share %)", ylabel="team-weeks")
    ax[1].legend()
    removed = drops["joined_rows_dropped"] + drops["nflverse_team_rows_removed"]
    ax[2].bar(drops["rule"], removed, color="#8172B2")
    for i, v in enumerate(removed):
        ax[2].text(i, v, str(v), ha="center", va="bottom")
    ax[2].set(title="Rows removed, each rule alone\n(R3: nflverse team rows before join)", ylabel="rows")
    fig.tight_layout()
    p = FIGS_2A / "cleaning_before_after.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return [p]


def run_stage2a(show: bool = True, write_split_files: bool = True) -> dict:
    games, picks = bs.load_raw()

    # Every variant is rebuilt from the raw files, because R3 runs before the join.
    variants, logs = {}, {}
    for name, rules in VARIANTS_2A:
        variants[name], logs[name] = bs.build_variant(games, picks, rules)
    all_rules = variants["R1+R2+R3 (all given rules)"]
    all_log = logs["R1+R2+R3 (all given rules)"]
    c4_alone = bs.build_variant(games, picks, ("C4",))[1]
    drops_alone = pd.concat([logs["R1 only"], logs["R2 only"], logs["R3 only"], c4_alone],
                            ignore_index=True)
    drops_alone.insert(1, "description", drops_alone["rule"].map(bs.RULE_NAMES))
    ev.save_table(drops_alone, "stage2a_rows_dropped_each_rule_alone")
    ev.save_table(all_log, "stage2a_rows_dropped_sequential_all_rules")

    # Evaluation rows: the 2023 tuning rows after all given rules (fixed from here on).
    eval_rows = all_rules[all_rules.season == TUNE_SEASON].reset_index(drop=True)
    for name, d in variants.items():
        e = d[d.season == TUNE_SEASON]
        assert len(e) == len(eval_rows), f"{name}: 2023 rows differ ({len(e)} vs {len(eval_rows)})"

    prof, scores, preds = [], {}, eval_rows[["season", "week", "game_id", "team", "normalized_pick_pct"]].copy()
    for name, d in variants.items():
        train = d[d.season.isin(TRAIN_SEASONS)]
        prof.append(profile_rows(train, name))
        model = BaselineOLS().fit(train, target="train_target")
        p = model.predict(eval_rows)
        preds[f"pred_{name}"] = p
        scores[name] = {**ev.metrics(eval_rows.assign(pred=p), "pred"),
                        "train_rows_fit": model.n_fit_rows_, "train_rows_null": model.n_dropped_null_}
    profiles = pd.DataFrame(prof)
    ev.save_table(profiles, "stage2a_training_profiles")
    metrics = pd.DataFrame([{"variant": k, **v} for k, v in scores.items()])
    ev.save_table(metrics, "stage2a_metrics")
    preds.to_csv(ev.PREDICTIONS / "stage2a_tuning2023.csv", index=False)

    base = scores["no cleaning"]
    steps = [
        ("S2a-01", "R1 alone: " + bs.RULE_NAMES["R1"], "no cleaning", "R1 only", "Y (given rule)"),
        ("S2a-02", "R2 alone: " + bs.RULE_NAMES["R2"], "no cleaning", "R2 only", "Y (given rule)"),
        ("S2a-03", "R3 alone: " + bs.RULE_NAMES["R3"], "no cleaning", "R3 only", "Y (given rule)"),
        ("S2a-04", "All given rules together (R1+R2+R3)", "no cleaning", "R1+R2+R3 (all given rules)", "Y (given rules)"),
        ("S2a-05", "C4 on top of all given rules: " + bs.RULE_NAMES["C4"],
         "R1+R2+R3 (all given rules)", "all given + C4 (rejected)",
         "N (rejected by user: keep those weeks and rescale)"),
    ]
    deltas = []
    for sid, change, b, n, kept in steps:
        cmp = ev.compare(scores[b], scores[n])
        deltas.append({"step_id": sid, "baseline": b, "new": n, **cmp})
        log = ev.log_result(sid, "2a cleaning", change, "tuning 2023", cmp, kept=kept,
                            notes=f"baseline = '{b}'; model {BaselineOLS.name}; trained 2010-2022")
    deltas = pd.DataFrame(deltas)
    ev.save_table(deltas, "stage2a_deltas")

    figs = _plot_2a(variants["no cleaning"][variants["no cleaning"].season.isin(TRAIN_SEASONS)],
                    all_rules[all_rules.season.isin(TRAIN_SEASONS)], drops_alone)

    manifest = bs.write_splits(all_rules) if write_split_files else None
    if manifest is not None:
        ev.save_table(manifest, "stage2a_split_manifest")

    out = {"variants": variants, "drops_alone": drops_alone, "drops_all": all_log,
           "profiles": profiles, "metrics": metrics, "deltas": deltas, "log": log,
           "manifest": manifest, "figures": figs}
    if show:
        pd.set_option("display.width", 250, "display.max_colwidth", 70)
        print("== What each rule removes on its own (from the raw files) ==\n",
              drops_alone.to_string(index=False))
        print("\n== Rules applied together, in order ==\n", all_log.to_string(index=False))
        print("\n== Training rows (2010-2022) before/after: nulls, outliers, distribution, correlations ==\n",
              profiles.set_index("variant").T.to_string())
        print("\n== Baseline model on tuning 2023 ==\n", metrics.to_string(index=False))
        print("\n== Deltas (new - baseline) ==\n",
              ev._fmt(deltas[["step_id", "baseline", "new", "baseline_rmse", "new_rmse", "diff_rmse",
                              "new_top3_rmse", "diff_top3_rmse", "new_mae", "diff_mae"]]).to_string(index=False))
        if manifest is not None:
            print("\n== Split files (counts only; test rows not inspected) ==\n", manifest.to_string(index=False))
    return out



# ====================================================================== Stage 2b

import features as F
from models import LinearModel, TARGET_TRANSFORMS

FIGS_2B = ev.RESULTS / "figures" / "stage2b"
TARGET_TRANSFORMS_2B = ["none", "log1p", "log_eps0.1"]

# Each proposed transformation is ONE change to the baseline (raw moneylines +
# home flag, untransformed target) and is measured against that same baseline.
BASELINE_2B = ("raw", "none")
STEPS_2B = [  # id, change, new (feature set, target)
    ("S2b-01", "T1 moneylines -> implied win probabilities (with vig)", ("implied", "none")),
    ("S2b-02", "T2 moneylines -> one de-vigged win probability (sides sum to 1)", ("devig", "none")),
    ("S2b-03", "T3 moneylines -> logit of the de-vigged win probability", ("devig_logit", "none")),
    ("S2b-04", "T4 within-week normalization: add moneyline rank in week and within-week z-score",
     ("raw_plus_ml_within_week", "none")),
    ("S2b-05", "T5 winsorize moneylines at +/-1000", ("raw_winsorized", "none")),
    ("S2b-06", "T6 log1p target", ("raw", "log1p")),
    ("S2b-07", "T7 log(y + 0.1) target", ("raw", "log_eps0.1")),
]
def load_train_tune() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and tuning splits (hash-checked) with every 2b transformation added."""
    return (F.add_transformed(bs.load_split("train_2010_2022")),
            F.add_transformed(bs.load_split("tune_2023")))


def _plot_2b(tr: pd.DataFrame) -> list:
    FIGS_2B.mkdir(parents=True, exist_ok=True)
    y = tr["normalized_pick_pct"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].scatter(tr["team_ml"].clip(-1500, 1000), y, s=3, alpha=0.3)
    ax[0].set(title="Before: share vs raw moneyline\n(clipped to [-1500, 1000])", xlabel="team moneyline", ylabel="share %")
    ax[1].scatter(tr["win_prob"], y, s=3, alpha=0.3, color="#55A868")
    ax[1].set(title="After T2: share vs de-vigged win prob", xlabel="win probability")
    ax[2].scatter(tr["win_prob"], np.log(y + 0.1), s=3, alpha=0.3, color="#C44E52")
    ax[2].set(title="After T2 + T4b: log(share + 0.1)", xlabel="win probability", ylabel="log(share + 0.1)")
    ax[3].scatter(tr["week_rank"] + np.random.default_rng(0).uniform(-0.3, 0.3, len(tr)),
                  np.log(y + 0.1), s=3, alpha=0.3, color="#8172B2")
    ax[3].set(title="After T3: log(share + 0.1) vs week rank", xlabel="rank of win prob in week (1 = top)")
    fig.tight_layout()
    path = FIGS_2B / "transformations_before_after.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [path]


def run_stage2b(show: bool = True) -> dict:
    tr, tu = load_train_tune()

    profile_cols = ["team_ml", "opp_ml", "team_ml_w", "ml_week_rank", "ml_week_z", "team_ip", "opp_ip", "overround", "win_prob", "win_logit",
                    "week_rank", "gap_to_week_max", "win_logit_week_z"]
    prof = F.feature_profile(tr, profile_cols, "normalized_pick_pct")
    prof.insert(1, "stage", ["before (raw)"] * 2 + ["after T5"] + ["after T4"] * 2 + ["after T1"] * 3
                + ["after T2"] + ["after T3"] + ["within-week of T2 (combination)"] * 3)
    ev.save_table(prof, "stage2b_feature_profiles_train")
    tgt = pd.DataFrame([{"target": name, "skew": fwd(tr["normalized_pick_pct"]).skew(),
                         "min": fwd(tr["normalized_pick_pct"]).min(), "max": fwd(tr["normalized_pick_pct"]).max()}
                        for name, (fwd, _) in TARGET_TRANSFORMS.items()])
    ev.save_table(tgt, "stage2b_target_transform_profile_train")
    edge = tr.loc[(tr["side"] == "home") & (tr["overround"] < 1), ["game_id", "team_ml", "opp_ml", "overround"]]
    ev.save_table(edge.reset_index(drop=True), "stage2b_games_with_overround_below_1")

    # Grid: every feature set x target transform, same training and tuning rows.
    grid, preds, models_ = [], tu[["season", "week", "game_id", "team", "normalized_pick_pct"]].copy(), {}
    for fs, cols in F.FEATURE_SETS.items():
        for tt in TARGET_TRANSFORMS_2B:
            m = LinearModel(cols, tt).fit(tr)
            p = m.predict(tu)
            preds[f"pred_{fs}__{tt}"] = p
            models_[(fs, tt)] = m
            grid.append({"feature_set": fs, "columns": ", ".join(cols), "target_transform": tt,
                         **ev.metrics(tu.assign(pred=p), "pred"),
                         "weeks_not_100": ev.weekly_sum_check(preds, f"pred_{fs}__{tt}")})
    grid = pd.DataFrame(grid)
    ev.save_table(grid, "stage2b_grid_tuning2023")
    preds.to_csv(ev.PREDICTIONS / "stage2b_tuning2023.csv", index=False)
    score = {(r.feature_set, r.target_transform): {"rmse": r.rmse, "top3_rmse": r.top3_rmse, "mae": r.mae,
                                                   "rows": r.rows, "weeks": r.weeks}
             for r in grid.itertuples()}

    # Best combination on 2023 (the grid crosses every feature set with every target transform).
    best = grid.sort_values(["rmse", "top3_rmse"]).iloc[0]
    final = (best.feature_set, best.target_transform)
    in_final = {"implied": final[0] == "implied", "devig": final[0] in ("devig", "within_week"),
                "devig_logit": "logit" in final[0], "raw_plus_ml_within_week": "within_week" in final[0],
                "raw_winsorized": final[0] == "raw_winsorized"}
    deltas = []
    b = BASELINE_2B
    for sid, change, n in STEPS_2B + [("S2b-08", f"Best combination on 2023: {final[0]} features, "
                                                f"{final[1]} target", final)]:
        cmp = ev.compare(score[b], score[n])
        if sid == "S2b-08":
            kept = "Y (final 2b)"
        elif n[1] != "none":
            kept = "in final stack" if n[1] == final[1] else "N"
        else:
            kept = "in final stack" if in_final.get(n[0]) else "N"
        deltas.append({"step_id": sid, "change": change, "baseline": f"{b[0]} / {b[1]}",
                       "new": f"{n[0]} / {n[1]}", **cmp, "kept": kept})
        log = ev.log_result(sid, "2b transformation", change, "tuning 2023", cmp, kept=kept,
                            notes=f"baseline = raw moneylines + home, untransformed target; "
                                  f"new = {n[0]} features, {n[1]} target; OLS trained 2010-2022")
    deltas = pd.DataFrame(deltas)
    ev.save_table(deltas, "stage2b_deltas")
    coefs = models_[final].coefficients().rename_axis("term").rename("coef").reset_index()
    ev.save_table(coefs, "stage2b_final_coefficients")
    figs = _plot_2b(tr)

    out = {"train": tr, "tune": tu, "profiles": prof, "target_profile": tgt, "grid": grid,
           "deltas": deltas, "coefs": coefs, "final": final, "log": log, "figures": figs, "overround_below_1": edge}
    if show:
        pd.set_option("display.width", 250, "display.max_colwidth", 90)
        print("== Training features before/after (nulls, range, skew, outliers, correlations) ==\n",
              prof.round(3).to_string(index=False))
        print("\n== Training target under each transform ==\n", tgt.round(3).to_string(index=False))
        print("\n== Games where the two moneylines imply less than 100% (no margin) ==\n", edge.to_string(index=False))
        print("\n== Grid on tuning 2023 (544 rows) ==\n",
              grid.drop(columns=["columns", "rows", "weeks"]).round(4).to_string(index=False))
        print("\n== Logged steps (new - baseline) ==\n",
              ev._fmt(deltas[["step_id", "baseline", "new", "baseline_rmse", "new_rmse", "diff_rmse",
                              "new_top3_rmse", "diff_top3_rmse", "new_mae", "diff_mae", "kept"]]).to_string(index=False))
        print("\n== Final 2b model coefficients ==\n", coefs.round(4).to_string(index=False))
    return out

if __name__ == "__main__":
    import sys
    stages = sys.argv[1:] or ["1", "2a", "2b"]
    if "1" in stages:
        run_stage1()
    if "2a" in stages:
        run_stage2a()
    if "2b" in stages:
        run_stage2b()
