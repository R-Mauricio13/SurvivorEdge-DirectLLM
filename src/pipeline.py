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


# ====================================================================== Stage 2c

FIGS_2C = ev.RESULTS / "figures" / "stage2c"
BASE_2C_COLS = list(F.FEATURE_SETS["within_week"])   # Stage 2b final
BASE_2C_TARGET = "log_eps0.1"
GROUPS_2C = {
    "prior usage": ["prior_share", "prior_max_share"],
    "game context": ["is_divisional", "is_neutral", "is_thursday", "is_primetime"],
    "week competition": ["week_n_strong_favs", "week_top_prob"],
    "week number": ["week_num"],
}
# One change each against the 2b final feature set: (id, change, op, columns)
CANDIDATES_2C = [
    ("S2c-01", "drop win_logit_week_z", "drop", ["win_logit_week_z"]),
    ("S2c-02", "drop gap_to_week_max", "drop", ["gap_to_week_max"]),
    ("S2c-03", "drop week_rank", "drop", ["week_rank"]),
    ("S2c-04", "drop win_prob", "drop", ["win_prob"]),
    ("S2c-05", "drop is_home", "drop", ["is_home"]),
    ("S2c-06", "add prior usage (prior_share, prior_max_share)", "add", GROUPS_2C["prior usage"]),
    ("S2c-07", "add game context (divisional, neutral, Thursday, primetime)", "add", GROUPS_2C["game context"]),
    ("S2c-08", "add week competition (n strong favourites, week top prob)", "add", GROUPS_2C["week competition"]),
    ("S2c-09", "add week number", "add", GROUPS_2C["week number"]),
]


def _apply(cols: list[str], op: str, change: list[str]) -> list[str]:
    return [c for c in cols if c not in change] if op == "drop" else cols + [c for c in change if c not in cols]


def load_train_tune_2c() -> tuple[pd.DataFrame, pd.DataFrame]:
    games, picks = bs.load_raw()
    f = lambda d: F.add_all_features(d, games, picks, bs.FRANCHISE_MAP)
    return f(bs.load_split("train_2010_2022")), f(bs.load_split("tune_2023"))


def _score(tr, tu, cols, tt=BASE_2C_TARGET):
    m = LinearModel(cols, tt).fit(tr)
    p = m.predict(tu)
    return m, p, ev.metrics(tu.assign(pred=p), "pred")


def stability_by_season(tr: pd.DataFrame, tu: pd.DataFrame, path: pd.DataFrame,
                        first: int = 2014) -> pd.DataFrame:
    """Diagnostic only (decisions stay on 2023): for each change on the greedy path,
    train on all seasons before s and score season s, with the feature set before
    vs after that change. Uses training seasons and 2023 only; never the test splits."""
    rows, before = [], list(BASE_2C_COLS)
    for r in path.itertuples():
        after = r.features.split(", ")
        for s in range(first, TUNE_SEASON + 1):
            fit = tr[tr.season < s]
            ev_rows = (tu if s == TUNE_SEASON else tr)
            ev_rows = ev_rows[ev_rows.season == s]
            a = _score(fit, ev_rows, before)[2]["rmse"]
            b = _score(fit, ev_rows, after)[2]["rmse"]
            rows.append({"change": r.applied, "season": s, "rmse_before": a, "rmse_after": b, "diff": b - a})
        before = after
    t = pd.DataFrame(rows)
    summary = t.groupby("change", sort=False).agg(
        seasons=("season", "size"), seasons_improved=("diff", lambda d: int((d < 0).sum())),
        mean_diff=("diff", "mean"), diff_2023=("diff", "last")).reset_index()
    return t, summary


AUDIT_CUTOFFS = [(2023, w) for w in range(1, 18)] + [(2011, 14), (2015, 8), (2017, 3), (2020, 4), (2022, 16)]


def run_timing_audit(show: bool = True) -> pd.DataFrame:
    """Rule (user): no feature may use later-in-season information unless lagged to
    the previous week. Scramble-test every candidate feature plus two leaky controls."""
    games, picks = bs.load_raw()
    rows = pd.concat([bs.load_split("train_2010_2022"), bs.load_split("tune_2023")], ignore_index=True)
    audit = F.timing_audit(rows, games, picks, bs.FRANCHISE_MAP, AUDIT_CUTOFFS)
    ev.save_table(audit, "stage2c_timing_audit")
    # Worked example of the lag: KC 2017 weeks 1-7.
    ex = F.add_leaky_controls(F.add_all_features(
        rows[(rows.season == 2017)], games, picks, bs.FRANCHISE_MAP), picks, bs.FRANCHISE_MAP)
    ex = ex[ex.team == "KC"].sort_values("week").head(7)
    p = picks.copy()
    p["team"] = p["team"].replace(bs.FRANCHISE_MAP)
    p["share_this_week"] = 100 * p.yahoo_pick_pct / p.groupby(["season", "week"]).yahoo_pick_pct.transform("sum")
    ex = ex.merge(p[["season", "week", "team", "share_this_week"]], on=["season", "week", "team"])
    ex = ex[["season", "week", "team", "share_this_week", "prior_share", "prior_max_share", "control_unlagged_cumsum"]]
    ev.save_table(ex.reset_index(drop=True), "stage2c_lag_example_KC_2017")
    if show:
        pd.set_option("display.width", 250, "display.max_colwidth", 60)
        print(f"== Timing audit: {len(AUDIT_CUTOFFS)} cutoffs; later weeks scrambled / own-week share scrambled ==\n",
              audit[["feature", "role", "latest_information", "lag", "max_change_when_later_weeks_scrambled",
                     "max_change_when_own_week_share_scrambled", "verdict"]].to_string(index=False))
        print("\n== How prior usage is lagged (KC 2017; 2017 W4 is in the raw Yahoo file although R1 dropped it from the split) ==\n",
              ex.round(3).to_string(index=False))
    return audit


WITHIN_WEEK_2C = ["week_rank", "gap_to_week_max", "win_logit_week_z", "week_n_strong_favs", "week_top_prob"]
DAY_GROUP = {"Thursday": "Thu/Sat", "Saturday": "Thu/Sat", "Sunday": "Sun/Mon", "Monday": "Sun/Mon"}


def _group_metrics(d: pd.DataFrame, pred: str) -> pd.DataFrame:
    """RMSE/MAE per weekday group; top-3 RMSE over the week's top-3 rows that fall in the group."""
    d = d.assign(err=d[pred] - d["normalized_pick_pct"], top3=ev.top3_mask(d))
    rows = []
    for gname, g in d.groupby("day_group"):
        t = g[g.top3]
        rows.append({"day_group": gname, "rows": len(g), "rmse": float(np.sqrt((g.err ** 2).mean())),
                     "mae": float(g.err.abs().mean()), "top3_rows": len(t),
                     "top3_rmse": float(np.sqrt((t.err ** 2).mean())) if len(t) else np.nan})
    return pd.DataFrame(rows)


def weekday_timing_check(tr: pd.DataFrame, tu: pd.DataFrame, final_cols: list[str]) -> dict:
    """Closing lines are treated as known for the whole week. If that assumption
    mattered, the within-week features (which use other games' closing lines) should
    help early-week rows (Thursday/Saturday, whose picks lock before most lines close)
    differently from Sunday/Monday rows. Compare the 2c final model with and without
    them, by weekday group. Predictions are made for the whole week (so weeks still
    sum to 100), then scored by group."""
    games, _ = bs.load_raw()
    day = games[["game_id", "weekday"]]
    without = [c for c in final_cols if c not in WITHIN_WEEK_2C]
    removed = [c for c in final_cols if c in WITHIN_WEEK_2C]

    def by_group(fit, rows):
        rows = rows.merge(day, on="game_id", how="left", validate="many_to_one")
        rows["day_group"] = rows["weekday"].map(DAY_GROUP).fillna("other (" + rows["weekday"] + ")")
        out = []
        for name, cols in [("with within-week", final_cols), ("without within-week", without)]:
            p = LinearModel(cols, BASE_2C_TARGET).fit(fit).predict(rows)
            out.append(_group_metrics(rows.assign(pred=p), "pred").assign(model=name))
            out.append(pd.DataFrame([{"day_group": "all", **ev.metrics(rows.assign(pred=p), "pred"),
                                      "model": name}]).rename(columns={"weeks": "_w"}).drop(columns="_w"))
        t = pd.concat(out, ignore_index=True)
        w = t.pivot_table(index="day_group", columns="model", values=["rows", "rmse", "top3_rmse", "mae"])
        w.columns = [f"{v} {m}" for v, m in w.columns]
        w = w.reset_index()
        w["rows"] = w["rows with within-week"].astype(int)
        w["rmse_diff (with - without)"] = w["rmse with within-week"] - w["rmse without within-week"]
        w["rmse_pct_change"] = 100 * w["rmse_diff (with - without)"] / w["rmse without within-week"]
        w["mae_diff (with - without)"] = w["mae with within-week"] - w["mae without within-week"]
        return w[["day_group", "rows", "rmse without within-week", "rmse with within-week",
                  "rmse_diff (with - without)", "rmse_pct_change", "top3_rmse without within-week",
                  "top3_rmse with within-week", "mae without within-week", "mae with within-week",
                  "mae_diff (with - without)"]]

    t2023 = by_group(tr, tu)
    # Diagnostic with more rows: train on seasons < s, score s, s = 2014..2023, pooled.
    pooled = []
    for s in range(2014, TUNE_SEASON + 1):
        rows = (tu if s == TUNE_SEASON else tr)
        rows = rows[rows.season == s].merge(day, on="game_id", how="left")
        rows["day_group"] = rows["weekday"].map(DAY_GROUP).fillna("other")
        fit = tr[tr.season < s]
        for name, cols in [("with", final_cols), ("without", without)]:
            p = LinearModel(cols, BASE_2C_TARGET).fit(fit).predict(rows.drop(columns="weekday"))
            pooled.append(rows[["day_group"]].assign(model=name, sq=(p - rows["normalized_pick_pct"]) ** 2))
    pooled = pd.concat(pooled)
    pooled = (pooled.groupby(["day_group", "model"]).agg(rows=("sq", "size"), rmse=("sq", lambda x: np.sqrt(x.mean())))
              .reset_index().pivot(index="day_group", columns="model", values=["rows", "rmse"]))
    pooled.columns = [f"{v}_{m}" for v, m in pooled.columns]
    pooled = pooled.reset_index()
    pooled["rows"] = pooled["rows_with"].astype(int)
    pooled["rmse_diff (with - without)"] = pooled["rmse_with"] - pooled["rmse_without"]
    pooled["rmse_pct_change"] = 100 * pooled["rmse_diff (with - without)"] / pooled["rmse_without"]
    pooled = pooled[["day_group", "rows", "rmse_without", "rmse_with", "rmse_diff (with - without)", "rmse_pct_change"]]
    return {"tune2023": t2023, "pooled_2014_2023": pooled, "removed": removed, "without": without}


def run_stage2c(show: bool = True) -> dict:
    audit = run_timing_audit(show=show)
    failed = audit[(audit.role == "model candidate") & (audit.verdict != "pass: no later-in-season information")]
    if len(failed):
        raise ValueError(f"features using later-in-season information: {list(failed.feature)}")
    tr, tu = load_train_tune_2c()
    new_cols = [c for g in GROUPS_2C.values() for c in g]

    prof = F.feature_profile(tr, BASE_2C_COLS + new_cols, "normalized_pick_pct")
    prof.insert(1, "set", ["2b final"] * len(BASE_2C_COLS) + ["2c candidate"] * len(new_cols))
    ev.save_table(prof, "stage2c_feature_profiles_train")
    corr_all = tr[BASE_2C_COLS + new_cols].corr().round(3)
    ev.save_table(corr_all.reset_index(names="feature") if hasattr(corr_all, "reset_index") else corr_all,
                  "stage2c_feature_correlations_train")

    base_m, base_p, base = _score(tr, tu, BASE_2C_COLS)
    preds = tu[["season", "week", "game_id", "team", "normalized_pick_pct"]].assign(pred_2b_final=base_p)
    rows, single = [], {}
    for sid, change, op, cols in CANDIDATES_2C:
        new = _apply(BASE_2C_COLS, op, cols)
        m, p, sc = _score(tr, tu, new)
        preds[f"pred_{sid}"] = p
        single[sid] = sc
        rows.append({"step_id": sid, "change": change, "features": ", ".join(new), **ev.compare(base, sc)})
    single_tbl = pd.DataFrame(rows)

    # Greedy selection on 2023: apply the best remaining single change while it lowers RMSE.
    cur, cur_sc, used, path = list(BASE_2C_COLS), base, set(), []
    while True:
        trial = []
        for sid, change, op, cols in CANDIDATES_2C:
            if sid in used:
                continue
            cand = _apply(cur, op, cols)
            if cand == cur:
                continue
            trial.append((_score(tr, tu, cand)[2], sid, change, cand))
        better = [t for t in trial if t[0]["rmse"] < cur_sc["rmse"]]
        if not better:
            break
        sc, sid, change, cand = min(better, key=lambda t: t[0]["rmse"])
        path.append({"step": len(path) + 1, "applied": sid, "change": change, "rmse_before": cur_sc["rmse"],
                     "rmse_after": sc["rmse"], "diff": sc["rmse"] - cur_sc["rmse"], "features": ", ".join(cand)})
        cur, cur_sc = cand, sc
        used.add(sid)
    path = pd.DataFrame(path)
    final_cols = cur
    final_m, final_p, final_sc = _score(tr, tu, final_cols)
    preds["pred_2c_final"] = final_p
    preds.to_csv(ev.PREDICTIONS / "stage2c_tuning2023.csv", index=False)

    for r in single_tbl.itertuples():
        kept = "Y (in final)" if r.step_id in used else "N"
        log = ev.log_result(r.step_id, "2c feature selection", r.change, "tuning 2023",
                            ev.compare(base, single[r.step_id]), kept=kept,
                            notes="baseline = 2b final (p, week rank, gap to max, week z of logit, home; "
                                  "log(y+0.1) target); OLS trained 2010-2022")
    single_tbl["kept"] = single_tbl["step_id"].map(lambda s: "Y (in final)" if s in used else "N")
    final_change = "Greedy combination on 2023: " + (", ".join(path["applied"]) if len(path) else "no change")
    cmp_final = ev.compare(base, final_sc)
    log = ev.log_result("S2c-10", "2c feature selection", final_change, "tuning 2023", cmp_final,
                        kept="Y (final 2c)", notes="final features: " + ", ".join(final_cols))
    ev.save_table(single_tbl, "stage2c_single_changes")
    ev.save_table(path, "stage2c_greedy_path")
    vifs = F.vif(tr, BASE_2C_COLS).rename(columns={"vif": "vif_2b_final"}).merge(
        F.vif(tr, final_cols).rename(columns={"vif": "vif_2c_final"}), on="feature", how="outer")
    ev.save_table(vifs, "stage2c_vif_train")
    coefs = final_m.coefficients().rename_axis("term").rename("coef").reset_index()
    ev.save_table(coefs, "stage2c_final_coefficients")
    final_tbl = pd.DataFrame([{"model": "2b final", "features": ", ".join(BASE_2C_COLS), **base},
                              {"model": "2c final", "features": ", ".join(final_cols), **final_sc}])
    ev.save_table(final_tbl, "stage2c_final_vs_2b")
    wk = weekday_timing_check(tr, tu, final_cols)
    ev.save_table(wk["tune2023"], "stage2c_weekday_timing_check_2023")
    ev.save_table(wk["pooled_2014_2023"], "stage2c_weekday_timing_check_pooled_2014_2023")
    wo_sc = _score(tr, tu, wk["without"])[2]
    log = ev.log_result("S2c-11", "2c feature selection",
                        "Timing check: remove the within-week features (" + ", ".join(wk["removed"]) +
                        ") from the 2c final; by-weekday breakdown in stage2c_weekday_timing_check_2023",
                        "tuning 2023", ev.compare(final_sc, wo_sc), kept="N (within-week features kept)",
                        notes="baseline = 2c final; see D2c-08")
    stab, stab_sum = stability_by_season(tr, tu, path)
    ev.save_table(stab, "stage2c_stability_by_season")
    ev.save_table(stab_sum, "stage2c_stability_summary")

    FIGS_2C.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})
    im = ax[0].imshow(corr_all.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_xticks(range(len(corr_all)), corr_all.columns, rotation=75, fontsize=8)
    ax[0].set_yticks(range(len(corr_all)), corr_all.index, fontsize=8)
    ax[0].set_title("Feature correlations (training 2010-2022)")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    d = single_tbl.set_index("step_id")["diff_rmse"]
    ax[1].barh(d.index[::-1], d.values[::-1], color=["#4C72B0" if v < 0 else "#C44E52" for v in d.values[::-1]])
    ax[1].axvline(0, color="black", lw=0.8)
    ax[1].set(title="RMSE change vs 2b final, one change each (2023)", xlabel="new - baseline RMSE")
    fig.tight_layout()
    fig.savefig(FIGS_2C / "feature_selection.png", dpi=110)
    plt.close(fig)

    out = {"train": tr, "tune": tu, "profiles": prof, "corr": corr_all, "single": single_tbl,
           "path": path, "final_cols": final_cols, "final": final_tbl, "vif": vifs, "coefs": coefs, "log": log,
           "stability": stab, "stability_summary": stab_sum, "timing_audit": audit, "weekday_check": wk}
    if show:
        pd.set_option("display.width", 250, "display.max_colwidth", 120)
        print("== Candidate features on training rows ==\n", prof.round(3).to_string(index=False))
        print("\n== VIF (training) ==\n", vifs.round(2).to_string(index=False))
        print("\n== One change each vs 2b final (tuning 2023) ==\n",
              ev._fmt(single_tbl[["step_id", "change", "baseline_rmse", "new_rmse", "diff_rmse", "new_top3_rmse",
                                  "diff_top3_rmse", "new_mae", "diff_mae", "kept"]]).to_string(index=False))
        print("\n== Greedy path ==\n", path.drop(columns="features").round(4).to_string(index=False) if len(path) else "none")
        print("\n== Final ==\n", final_tbl.round(4).to_string(index=False))
        print("\n== Weekday timing check, tuning 2023: 2c final with vs without within-week features ==\n",
              wk["tune2023"].round(4).to_string(index=False))
        print("\n== Same check pooled 2014-2023 (train on seasons < s; diagnostic) ==\n",
              wk["pooled_2014_2023"].round(4).to_string(index=False))
        print("\n== Stability check (diagnostic): train on seasons < s, score s, before vs after each change ==\n",
              stab_sum.round(4).to_string(index=False))
        print("\n== Final coefficients ==\n", coefs.round(4).to_string(index=False))
    return out


# ====================================================================== Stage 3

import json
import time as _time
from models import RidgeLogModel, SoftmaxShareModel, TreeLogModel

FIGS_3 = ev.RESULTS / "figures" / "stage3"
FINAL_MODEL_FILE = ev.RESULTS / "final_model.json"


def final_2c_columns() -> list[str]:
    """The Stage 2c final feature set, read from its saved table (so Stage 3 runs
    without re-running 2c)."""
    t = pd.read_csv(ev.TABLES / "stage2c_final_vs_2b.csv")
    return t.loc[t.model == "2c final", "features"].iloc[0].split(", ")


def make_model(spec: dict):
    kind, cols = spec["kind"], spec["columns"]
    p = dict(spec.get("params", {}))
    if kind == "ridge_log":
        return RidgeLogModel(cols, **p)
    if kind == "softmax":
        return SoftmaxShareModel(cols, **p)
    if kind in ("hgb", "rf"):
        return TreeLogModel(cols, kind=kind, **p)
    raise ValueError(kind)


def fit_predict(spec: dict, train: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    return make_model(spec).fit(train).predict(rows)


N_BOOT = 2000
CMP_COLS = ["baseline_rmse", "new_rmse", "diff_rmse", "baseline_top3_rmse", "new_top3_rmse", "diff_top3_rmse",
            "baseline_mae", "new_mae", "diff_mae"]
CI_COLS = ["diff_rmse_95ci", "diff_top3_rmse_95ci", "diff_mae_95ci"]

# Model 1 grid (user-approved): loss x L2 x recency half-life x temperature.
SOFTMAX_GRID = {"loss": ["se", "ce"], "alpha": [0.0, 0.001, 0.01, 0.1, 1.0],
                "half_life": [2, 3, 4, 6, 8, None], "temperature": [None, "week_top_prob"]}


def _evaluate(spec: dict, tr: pd.DataFrame, rows: pd.DataFrame, base_pred: pd.Series, base: dict) -> dict:
    """Fit, time, score, compare with the baseline on the same rows, and bootstrap the diff by week."""
    t0 = _time.perf_counter()
    m = make_model(spec).fit(tr)
    secs = _time.perf_counter() - t0
    p = m.predict(rows)
    sc = ev.metrics(rows.assign(pred=p), "pred")
    ci = ev.bootstrap_diff_ci(rows.assign(base=base_pred, new=p), "base", "new", n_boot=N_BOOT)
    week_sums = p.groupby([rows.season, rows.week]).sum()
    return {**ev.compare(base, sc), **{c: ev.fmt_ci(ci, c[5:-5]) for c in CI_COLS},
            **{k: v for k, v in ci.items() if k.endswith(("_low", "_high"))},
            "weeks_not_100": int((week_sums.sub(100).abs() > 1e-6).sum()), "train_seconds": secs,
            "_pred": p, "_model": m, "_spec": spec}


def _best(results: list[dict]) -> dict:
    return min(results, key=lambda r: (r["new_rmse"], r["new_top3_rmse"]))


def _row(step_id: str, label: str, reason: str, best: dict, results: list[dict], kept: str) -> dict:
    return {"step_id": step_id, "change": label, "reason": reason,
            **{k: best[k] for k in CMP_COLS + CI_COLS}, "eval_rows": best["eval_rows"],
            "configs_tried": len(results), "train_seconds": best["train_seconds"],
            "grid_train_seconds": sum(r["train_seconds"] for r in results), "kept": kept,
            "spec": json.dumps({k: v for k, v in best["_spec"].items() if k != "columns"})}


def run_stage3(show: bool = True) -> dict:
    tr, tu = load_train_tune_2c()
    base_cols = final_2c_columns()
    wk_cols = base_cols + F.STAGE3_ADDED
    sm_cols = [c for c in base_cols if c != "week_num"]   # week_num is constant within a week: cancels in a softmax
    games, picks = bs.load_raw()

    # Timing audit of the features Stage 3 adds (same test as 2c).
    rows = pd.concat([bs.load_split("train_2010_2022"), bs.load_split("tune_2023")], ignore_index=True)
    audit = F.timing_audit(rows, games, picks, bs.FRANCHISE_MAP, AUDIT_CUTOFFS[:6],
                           features=F.STAGE3_ADDED + ["week_top_prob"])
    ev.save_table(audit, "stage3_timing_audit_added_features")
    assert (audit[audit.role == "model candidate"].verdict.str.startswith("pass")).all()

    # Baseline = Stage 2c final, refit here; must reproduce 4.9140 / 13.4206 / 2.2890.
    B0 = {"kind": "ridge_log", "columns": base_cols, "params": {"alpha": 0.0}}
    t0 = _time.perf_counter()
    base_pred = make_model(B0).fit(tr).predict(tu)
    base_secs = _time.perf_counter() - t0
    base = ev.metrics(tu.assign(pred=base_pred), "pred")
    assert round(base["rmse"], 4) == 4.9140 and round(base["top3_rmse"], 4) == 13.4206 \
        and round(base["mae"], 4) == 2.2890, base

    singles = {  # id: (label, reason, specs)
        "S3-01": ("ridge penalty on the 2c OLS", "features are collinear (VIF up to 45)",
                  [{"kind": "ridge_log", "columns": base_cols, "params": {"alpha": a}} for a in [1, 10, 100, 1000]]),
        "S3-02": ("recency weights on the 2c OLS", "pick behaviour drifts across seasons (D2c-03)",
                  [{"kind": "ridge_log", "columns": base_cols, "params": {"alpha": 0.0, "half_life": h}}
                   for h in [2, 4, 8, 16]]),
        "S3-03": ("weekday interaction on the 2c OLS", "within-week features hurt Thu/Sat rows (D2c-08)",
                  [{"kind": "ridge_log", "columns": wk_cols, "params": {"alpha": 0.0}}]),
        "S3-04": ("gradient boosting, rescaled to 100 afterwards", "nonlinear effects",
                  [{"kind": "hgb", "columns": base_cols,
                    "params": {"learning_rate": lr, "max_iter": it, "max_leaf_nodes": ln, "min_samples_leaf": 40}}
                   for lr in [0.03, 0.1] for it in [200, 600] for ln in [7, 15]]),
        "S3-05": ("random forest, rescaled to 100 afterwards", "nonlinear, less tuning-sensitive",
                  [{"kind": "rf", "columns": base_cols,
                    "params": {"n_estimators": 300, "max_depth": d, "min_samples_leaf": l, "n_jobs": -1}}
                   for d in [6, 12] for l in [5, 25]]),
        "S3-06": ("softmax share model, cross-entropy, no tuning", "weekly sum-to-100 inside the fit",
                  [{"kind": "softmax", "columns": sm_cols, "params": {"loss": "ce"}}]),
        "S3-07": ("softmax share model, squared error, no tuning", "same, minimizing what RMSE scores",
                  [{"kind": "softmax", "columns": sm_cols, "params": {"loss": "se"}}]),
    }
    all_results, rows_out, preds = [], [], tu[["season", "week", "game_id", "team", "normalized_pick_pct"]].copy()
    preds["pred_baseline_2c_final"] = base_pred
    for sid, (label, reason, specs) in singles.items():
        res = [_evaluate(sp, tr, tu, base_pred, base) for sp in specs]
        all_results += [dict(r, step_id=sid) for r in res]
        rows_out.append(_row(sid, label, reason, _best(res), res, "N"))

    # Model 1: linear softmax share model, full grid.
    grid_specs = [{"kind": "softmax", "columns": sm_cols,
                   "params": {"loss": lo, "alpha": al, "half_life": hl, "temperature": te}}
                  for te in SOFTMAX_GRID["temperature"] for lo in SOFTMAX_GRID["loss"]
                  for al in SOFTMAX_GRID["alpha"] for hl in SOFTMAX_GRID["half_life"]]
    grid = [_evaluate(sp, tr, tu, base_pred, base) for sp in grid_specs]
    no_t = [r for r in grid if r["_spec"]["params"]["temperature"] is None]
    with_t = [r for r in grid if r["_spec"]["params"]["temperature"]]
    final = _best(grid)
    final_is_temp = bool(final["_spec"]["params"]["temperature"])
    all_results += [dict(r, step_id="S3-08") for r in no_t] + [dict(r, step_id="S3-09") for r in with_t]
    rows_out.append(_row("S3-08", "Model 1: linear softmax, grid without temperature",
                         "loss x L2 x recency half-life", _best(no_t), no_t,
                         "N" if final_is_temp else "Y (final)"))
    rows_out.append(_row("S3-09", "Model 1: linear softmax, grid with temperature (week_top_prob)",
                         "lets picks concentrate more in weeks with a standout favourite", _best(with_t), with_t,
                         "Y (final)" if final_is_temp else "N"))
    # Temperature effect alone: the final config with the temperature switched the other way.
    twin_spec = {**final["_spec"], "params": {**final["_spec"]["params"],
                 "temperature": None if final_is_temp else "week_top_prob"}}
    twin = next(r for r in grid if r["_spec"] == twin_spec)
    temp_effect = ev.bootstrap_diff_ci(tu.assign(a=(twin if final_is_temp else final)["_pred"],
                                                 b=(final if final_is_temp else twin)["_pred"]), "a", "b", n_boot=N_BOOT)
    temp_effect_rmse = (final if final_is_temp else twin)["new_rmse"] - (twin if final_is_temp else final)["new_rmse"]

    # Logging: every comparison against the Stage 2c final, with CI, configs tried, training time.
    deltas = pd.DataFrame(rows_out)
    for r in rows_out:
        notes = (f"baseline = Stage 2c final (OLS on log(y+0.1)); {r['reason']}; best of {r['configs_tried']} "
                 f"config(s) on 2023: {r['spec']}; CI = week-level bootstrap ({N_BOOT} resamples of the 18 weeks); "
                 f"whole grid trained in {r['grid_train_seconds']:.1f} s")
        cmp = {k: r[k] for k in CMP_COLS + CI_COLS + ["eval_rows", "configs_tried"]}
        cmp["train_seconds"] = round(r["train_seconds"], 3)
        cmp["eval_weeks"] = 18
        log = ev.log_result(r["step_id"], "3 modeling", r["change"], "tuning 2023", cmp, kept=r["kept"], notes=notes)

    grid_tbl = pd.DataFrame([{"step_id": r["step_id"], "kind": r["_spec"]["kind"],
                              **{f"param_{k}": v for k, v in r["_spec"]["params"].items()},
                              **{k: r[k] for k in CMP_COLS + CI_COLS}, "weeks_not_100": r["weeks_not_100"],
                              "train_seconds": r["train_seconds"]} for r in all_results])
    ev.save_table(grid_tbl, "stage3_grid_tuning2023")
    ev.save_table(deltas.drop(columns=["reason"]), "stage3_deltas")
    # How much the choice among the 120 model-1 configs matters (overfitting check).
    m1 = grid_tbl[grid_tbl.step_id.isin(["S3-08", "S3-09"])].sort_values("new_rmse").reset_index(drop=True)
    m1.insert(0, "rank", range(1, len(m1) + 1))
    ev.save_table(m1, "stage3_model1_grid_ranked")
    spread = {"configs": len(m1), "best": m1.new_rmse.min(), "10th": m1.new_rmse.iloc[9],
              "median": m1.new_rmse.median(), "worst": m1.new_rmse.max(),
              "within_best_ci": int((m1.diff_rmse <= final["diff_rmse_ci_high"]).sum())}

    preds["pred_final"] = final["_pred"]
    preds.to_csv(ev.PREDICTIONS / "stage3_tuning2023.csv", index=False)
    final_spec = final["_spec"]

    # Season-by-season check of the final setting: both models fit on seasons < s, scored on s.
    stab = []
    for s in range(2014, TUNE_SEASON + 1):
        rows_s = (tu if s == TUNE_SEASON else tr)
        rows_s = rows_s[rows_s.season == s]
        fit = tr[tr.season < s]
        bp = fit_predict(B0, fit, rows_s)
        r = _evaluate(final_spec, fit, rows_s, bp, ev.metrics(rows_s.assign(pred=bp), "pred"))
        stab.append({"season": s, **{k: r[k] for k in CMP_COLS + CI_COLS}, "eval_rows": r["eval_rows"],
                     "eval_weeks": r["eval_weeks"]})
    stab = pd.DataFrame(stab)
    ev.save_table(stab, "stage3_stability_by_season")

    coefs = final["_model"].coefficients().rename_axis("term").rename("coef").reset_index()
    ev.save_table(coefs, "stage3_final_coefficients")
    FINAL_MODEL_FILE.write_text(json.dumps({
        "spec": final_spec, "train_seasons": [2010, 2022], "target": "normalized_pick_pct",
        "tuning_2023": {"rmse": final["new_rmse"], "top3_rmse": final["new_top3_rmse"], "mae": final["new_mae"],
                        "rows": final["eval_rows"], "weeks": 18},
        "chosen_in": "Stage 3 (run_stage3): best of the 120-config linear-softmax grid on 2023",
        "note": "Stage 4 refits this spec on train_2010_2022 and predicts the test splits."}, indent=2) + "\n")

    FIGS_3.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
    d = deltas.iloc[::-1]
    lows = [float(x.strip("[]").split(",")[0]) for x in d.diff_rmse_95ci]
    highs = [float(x.strip("[]").split(",")[1]) for x in d.diff_rmse_95ci]
    ax[0].barh(d.step_id, d.diff_rmse, color=["#4C72B0" if v < 0 else "#C44E52" for v in d.diff_rmse])
    ax[0].errorbar(d.diff_rmse, d.step_id, xerr=[d.diff_rmse - lows, np.array(highs) - d.diff_rmse],
                   fmt="none", ecolor="black", capsize=3, lw=0.8)
    ax[0].axvline(0, color="black", lw=0.8)
    ax[0].set(title="RMSE diff vs Stage 2c final, 2023 (95% week bootstrap CI)", xlabel="new - baseline")
    ax[1].plot(m1["rank"], m1.new_rmse, marker=".", lw=0.8)
    ax[1].axhline(base["rmse"], color="#C44E52", lw=0.8, label="Stage 2c final")
    ax[1].set(title="Model 1: 2023 RMSE of all 120 configs, sorted", xlabel="rank", ylabel="RMSE")
    ax[1].legend()
    ax[2].scatter(tu.normalized_pick_pct, final["_pred"], s=8, alpha=0.5, label="final")
    ax[2].scatter(tu.normalized_pick_pct, base_pred, s=8, alpha=0.35, label="Stage 2c final", color="#C44E52")
    ax[2].plot([0, 60], [0, 60], color="black", lw=0.8)
    ax[2].set(title="Predicted vs actual share, 2023", xlabel="actual %", ylabel="predicted %")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(FIGS_3 / "modeling.png", dpi=110)
    plt.close(fig)

    out = {"deltas": deltas, "grid": grid_tbl, "model1_ranked": m1, "spread": spread, "final_spec": final_spec,
           "stability": stab, "coefs": coefs, "audit": audit, "baseline_train_seconds": base_secs,
           "temperature_effect": {"diff_rmse": temp_effect_rmse, **temp_effect}, "log": log}
    if show:
        pd.set_option("display.width", 260, "display.max_colwidth", 70)
        print("== Timing audit of Stage 3 features ==\n", audit[["feature", "role", "verdict"]].to_string(index=False))
        print(f"\nBaseline (Stage 2c final) reproduced: RMSE {base['rmse']:.4f}, top-3 {base['top3_rmse']:.4f}, "
              f"MAE {base['mae']:.4f}; trained in {base_secs:.3f} s")
        print("\n== Every comparison vs the Stage 2c final (tuning 2023, 544 rows, 18 weeks) ==\n",
              ev._fmt(deltas[["step_id", "change", "baseline_rmse", "new_rmse", "diff_rmse", "diff_rmse_95ci",
                              "baseline_top3_rmse", "new_top3_rmse", "diff_top3_rmse", "diff_top3_rmse_95ci",
                              "baseline_mae", "new_mae", "diff_mae", "diff_mae_95ci", "configs_tried",
                              "train_seconds", "grid_train_seconds", "kept"]]).to_string(index=False))
        print("\n== Model 1, ten best of 120 configs ==\n",
              ev._fmt(m1.head(10)[["rank", "param_loss", "param_alpha", "param_half_life", "param_temperature",
                                   "new_rmse", "diff_rmse", "diff_rmse_95ci", "new_top3_rmse", "new_mae",
                                   "train_seconds"]]).to_string(index=False))
        print("\nModel 1 spread:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in spread.items()})
        print(f"Temperature effect at the final setting: RMSE {temp_effect_rmse:+.4f}, 95% CI "
              f"{ev.fmt_ci(temp_effect, 'rmse')}; top-3 CI {ev.fmt_ci(temp_effect, 'top3_rmse')}")
        print("\n== Season-by-season check of the final setting (fit on seasons < s) ==\n",
              ev._fmt(stab[["season", "baseline_rmse", "new_rmse", "diff_rmse", "diff_rmse_95ci",
                            "baseline_top3_rmse", "new_top3_rmse", "diff_top3_rmse", "diff_top3_rmse_95ci",
                            "diff_mae", "diff_mae_95ci"]]).to_string(index=False))
        print("\nFinal spec:", json.dumps(final_spec), "\n", coefs.round(4).to_string(index=False))
    return out

if __name__ == "__main__":
    import sys
    stages = sys.argv[1:] or ["1", "2a", "2b", "2c", "3"]
    if "1" in stages:
        run_stage1()
    if "2a" in stages:
        run_stage2a()
    if "2b" in stages:
        run_stage2b()
    if "2c" in stages:
        run_stage2c()
    if "3" in stages:
        run_stage3()
