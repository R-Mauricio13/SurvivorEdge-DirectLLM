"""Stage 2b transformations of the team-week columns.

Everything here uses only the row's own closing moneylines, its side, and the
closing moneylines of the other games in the same week (within-week features).
No scores or results are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEK = ["season", "week"]
ML_CAP = 1000.0


def implied_prob(ml: pd.Series) -> pd.Series:
    """American odds -> implied win probability including the bookmaker margin.
    -150 -> 150/250 = 0.600; +130 -> 100/230 = 0.435; +/-100 -> 0.5."""
    ml = ml.astype(float)
    return pd.Series(np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100)), index=ml.index)


def add_transformed(df: pd.DataFrame) -> pd.DataFrame:
    """Add every candidate transformation as a column (the variants then pick
    columns from this table)."""
    out = df.copy()
    out["team_ml"] = out["team_closing_moneyline"]
    out["opp_ml"] = out["opponent_closing_moneyline"]
    out["is_home"] = (out["side"] == "home").astype(float)

    # T5 winsorized moneylines: cap at +/-1000, about the 1st/99th percentile of
    # training moneylines (Stage 0); caps 65 training rows
    out["team_ml_w"] = out["team_ml"].clip(-ML_CAP, ML_CAP)
    out["opp_ml_w"] = out["opp_ml"].clip(-ML_CAP, ML_CAP)

    # T4 within-week normalization of the raw moneyline (no probability needed):
    # rank in the week (1 = most negative = biggest favourite) and z-score in the week
    gm = out.groupby(WEEK)["team_ml"]
    out["ml_week_rank"] = gm.rank(ascending=True, method="min")
    out["ml_week_z"] = (out["team_ml"] - gm.transform("mean")) / gm.transform("std")

    # T1 implied probability (with vig) of each side
    out["team_ip"] = implied_prob(out["team_ml"])
    out["opp_ip"] = implied_prob(out["opp_ml"])
    out["overround"] = out["team_ip"] + out["opp_ip"]          # > 1: the bookmaker margin

    # T2 de-vigged (proportional) win probability: the two sides now sum to 1
    out["win_prob"] = out["team_ip"] / out["overround"]
    p = out["win_prob"].clip(1e-6, 1 - 1e-6)
    out["win_logit"] = np.log(p / (1 - p))

    # T3 within-week normalization: where the team stands among that week's options
    g = out.groupby(WEEK)["win_prob"]
    out["week_rank"] = g.rank(ascending=False, method="min")    # 1 = biggest favourite
    out["gap_to_week_max"] = g.transform("max") - out["win_prob"]  # 0 for the top team
    lg = out.groupby(WEEK)["win_logit"]
    out["win_logit_week_z"] = (out["win_logit"] - lg.transform("mean")) / lg.transform("std")
    out["week_teams"] = out.groupby(WEEK)["team"].transform("size").astype(float)
    return out


# Feature sets per variant (columns of add_transformed)
FEATURE_SETS = {
    "raw": ["team_ml", "opp_ml", "is_home"],
    "raw_winsorized": ["team_ml_w", "opp_ml_w", "is_home"],
    "raw_plus_ml_within_week": ["team_ml", "opp_ml", "is_home", "ml_week_rank", "ml_week_z"],
    "implied": ["team_ip", "opp_ip", "is_home"],
    "devig": ["win_prob", "is_home"],
    "devig_logit": ["win_logit", "is_home"],
    "within_week": ["win_prob", "week_rank", "gap_to_week_max", "win_logit_week_z", "is_home"],
    "devig_logit_within_week": ["win_logit", "week_rank", "gap_to_week_max", "win_logit_week_z", "is_home"],
}


def feature_profile(df: pd.DataFrame, cols: list[str], target: str) -> pd.DataFrame:
    """Nulls, range, skew, |z| > 3 outliers and correlation with the target, per column."""
    rows = []
    for c in cols:
        s = df[c].astype(float)
        z = (s - s.mean()) / s.std()
        rows.append({
            "feature": c, "nulls": int(s.isna().sum()), "min": s.min(), "median": s.median(),
            "max": s.max(), "skew": s.skew(), "outliers_abs_z_gt_3": int((z.abs() > 3).sum()),
            "pearson_with_target": s.corr(df[target]),
            "spearman_with_target": s.corr(df[target], method="spearman"),
            "pearson_with_log1p_target": s.corr(np.log1p(df[target])),
        })
    return pd.DataFrame(rows)


# ====================================================================== Stage 2c
# Candidate derived features. All are known before the week's games:
#  - game context from the raw nflverse schedule (joined on game_id): divisional
#    game, neutral site, Thursday game, primetime kickoff (19:00 or later)
#  - prior usage: the team's summed Yahoo share in EARLIER weeks of the same
#    season (published before this week; entrants who used the team cannot pick it again)
#  - week-level competition: how many strong favourites the week offers and the
#    best win probability on the slate; week number in the season

STRONG_FAV = 0.70


def add_game_context(df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    g = games[["game_id", "div_game", "location", "weekday", "gametime"]].copy()
    g["is_divisional"] = g["div_game"].astype(float)
    g["is_neutral"] = (g["location"] == "Neutral").astype(float)
    g["is_thursday"] = (g["weekday"] == "Thursday").astype(float)
    g["is_primetime"] = (g["gametime"].str[:2].astype(int) >= 19).astype(float)
    cols = ["game_id", "is_divisional", "is_neutral", "is_thursday", "is_primetime"]
    out = df.merge(g[cols], on="game_id", how="left", validate="many_to_one")
    assert len(out) == len(df) and out[cols[1:]].notna().all().all()
    return out


def add_prior_usage(df: pd.DataFrame, picks: pd.DataFrame, code_map: dict) -> pd.DataFrame:
    """prior_share: sum of the team's reported share (rescaled to 100 per week over
    all Yahoo rows) in weeks before this one, same season; 0 in week 1.
    prior_max_share: the largest of those weekly shares."""
    p = picks.copy()
    p["team"] = p["team"].replace(code_map)
    p["share"] = 100 * p["yahoo_pick_pct"] / p.groupby(WEEK)["yahoo_pick_pct"].transform("sum")
    p = p.sort_values(["season", "team", "week"])
    # Explicit one-week lag: shift(1) moves each week's share to the team's NEXT
    # listed week, so week w only ever sees weeks < w of the same season.
    p["share_lag1"] = p.groupby(["season", "team"])["share"].shift(1)
    g = p.groupby(["season", "team"])["share_lag1"]
    p["prior_share"] = g.transform(lambda s: s.fillna(0.0).cumsum())
    p["prior_max_share"] = g.transform(lambda s: s.cummax()).fillna(0.0)
    out = df.merge(p[["season", "week", "team", "prior_share", "prior_max_share"]],
                   on=["season", "week", "team"], how="left", validate="one_to_one")
    assert out["prior_share"].notna().all()
    return out


def add_week_level(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(WEEK)["win_prob"]
    out["week_n_strong_favs"] = g.transform(lambda s: float((s >= STRONG_FAV).sum()))
    out["week_top_prob"] = g.transform("max")
    out["week_num"] = out["week"].astype(float)
    return out


def add_all_features(df: pd.DataFrame, games: pd.DataFrame, picks: pd.DataFrame,
                     code_map: dict) -> pd.DataFrame:
    """Every 2b transformation plus every 2c candidate."""
    out = add_transformed(df)
    out = add_game_context(out, games)
    out = add_prior_usage(out, picks, code_map)
    out = add_week_level(out)
    return add_weekday_interactions(out, games) if "add_weekday_interactions" in globals() else out


def vif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Variance inflation factor of each column against the others (OLS R^2)."""
    X = df[cols].astype(float).to_numpy()
    rows = []
    for j, c in enumerate(cols):
        y, others = X[:, j], np.delete(X, j, axis=1)
        A = np.column_stack([np.ones(len(X)), others])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append({"feature": c, "vif": 1 / max(1 - r2, 1e-12)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- timing audit

MODEL_CANDIDATES = ["win_prob", "week_rank", "gap_to_week_max", "win_logit_week_z", "is_home",
                    "prior_share", "prior_max_share", "is_divisional", "is_neutral", "is_thursday",
                    "is_primetime", "week_n_strong_favs", "week_top_prob", "week_num"]

INFO_TIMING = {  # feature: (information used, latest information time, lag)
    "win_prob": ("own game's two closing moneylines", "same week (own kickoff)", "none needed: given column"),
    "week_rank": ("closing win prob of every game that week", "same week (last kickoff of the week)", "none: same week, not later-in-season"),
    "gap_to_week_max": ("closing win prob of every game that week", "same week (last kickoff of the week)", "none: same week, not later-in-season"),
    "win_logit_week_z": ("closing win prob of every game that week", "same week (last kickoff of the week)", "none: same week, not later-in-season"),
    "is_home": ("schedule", "before the season", "none needed"),
    "prior_share": ("Yahoo shares of the team in weeks 1..w-1 of the season", "end of week w-1", "lagged 1 week (shift(1), then cumulative sum)"),
    "prior_max_share": ("Yahoo shares of the team in weeks 1..w-1 of the season", "end of week w-1", "lagged 1 week (shift(1), then cumulative max)"),
    "is_divisional": ("schedule", "before the season", "none needed"),
    "is_neutral": ("schedule", "before the season", "none needed"),
    "is_thursday": ("schedule", "before the season", "none needed"),
    "is_primetime": ("schedule", "before the season", "none needed"),
    "week_n_strong_favs": ("closing win prob of every game that week", "same week (last kickoff of the week)", "none: same week, not later-in-season"),
    "week_top_prob": ("closing win prob of every game that week", "same week (last kickoff of the week)", "none: same week, not later-in-season"),
    "week_num": ("calendar", "before the season", "none needed"),
}


def _later(d: pd.DataFrame, s: int, w: int) -> pd.Series:
    return (d["season"] > s) | ((d["season"] == s) & (d["week"] > w))


def _scramble(d: pd.DataFrame, mask: pd.Series, rng, kind: str) -> pd.DataFrame:
    d = d.copy()
    n = int(mask.sum())
    if n == 0:
        return d
    ml = lambda: rng.choice([-1, 1], n) * rng.uniform(100, 2000, n)
    if kind == "split":
        d.loc[mask, "team_closing_moneyline"] = ml()
        d.loc[mask, "opponent_closing_moneyline"] = ml()
        d.loc[mask, "yahoo_pick_pct"] = rng.uniform(0, 60, n)
        d.loc[mask, "normalized_pick_pct"] = rng.uniform(0, 60, n)
    elif kind == "picks":
        d.loc[mask, "yahoo_pick_pct"] = rng.uniform(0, 60, n)
    elif kind == "games":
        d.loc[mask, "home_moneyline"] = ml()
        d.loc[mask, "away_moneyline"] = ml()
        d.loc[mask, "div_game"] = rng.integers(0, 2, n)
        d.loc[mask, "location"] = rng.choice(["Home", "Neutral"], n)
        d.loc[mask, "weekday"] = rng.choice(["Sunday", "Thursday", "Monday"], n)
        d.loc[mask, "gametime"] = rng.choice(["13:00", "20:20"], n)
    return d


def add_leaky_controls(df: pd.DataFrame, picks: pd.DataFrame, code_map: dict) -> pd.DataFrame:
    """Deliberately leaky features, used ONLY as positive controls for timing_audit
    (never as model features): the test must flag both.
    control_unlagged_cumsum: cumulative share INCLUDING this week (no lag)
    control_season_total:   the team's share summed over the whole season (future weeks)"""
    p = picks.copy()
    p["team"] = p["team"].replace(code_map)
    p["share"] = 100 * p["yahoo_pick_pct"] / p.groupby(WEEK)["yahoo_pick_pct"].transform("sum")
    p = p.sort_values(["season", "team", "week"])
    g = p.groupby(["season", "team"])["share"]
    p["control_unlagged_cumsum"] = g.cumsum()
    p["control_season_total"] = g.transform("sum")
    return df.merge(p[["season", "week", "team", "control_unlagged_cumsum", "control_season_total"]],
                    on=["season", "week", "team"], how="left", validate="one_to_one")


CONTROLS = ["control_unlagged_cumsum", "control_season_total"]
INFO_TIMING["control_unlagged_cumsum"] = ("Yahoo shares weeks 1..w (includes the week predicted)", "week w itself", "NOT lagged (positive control)")
INFO_TIMING["control_season_total"] = ("Yahoo shares of the whole season", "end of season", "NOT lagged (positive control)")


def timing_audit(rows: pd.DataFrame, games: pd.DataFrame, picks: pd.DataFrame, code_map: dict,
                 cutoffs: list[tuple[int, int]], features: list[str] = MODEL_CANDIDATES,
                 seed: int = 0) -> pd.DataFrame:
    """Two tests per cutoff (season s, week w), recomputing every feature from scratch:
    future test   - scramble ALL data after week w (moneylines, shares, schedule, later
                    seasons); feature values in weeks <= w must not change.
    own-share test - scramble the Yahoo shares of week w itself; week w's features must
                    not change (no feature may see the share it predicts).
    Returns the largest absolute change per feature in each test."""
    rng = np.random.default_rng(seed)
    key = ["season", "week", "team"]
    features = list(features) + CONTROLS
    build = lambda r, g, p: add_leaky_controls(add_all_features(r, g, p, code_map), p, code_map)
    base = build(rows, games, picks).sort_values(key).reset_index(drop=True)
    fut = {f: 0.0 for f in features}
    own = {f: 0.0 for f in features}
    for s, w in cutoffs:
        r2 = _scramble(rows, _later(rows, s, w), rng, "split")
        p2 = _scramble(picks, _later(picks, s, w), rng, "picks")
        g2 = _scramble(games, _later(games, s, w), rng, "games")
        a = build(r2, g2, p2).sort_values(key).reset_index(drop=True)
        keep = ~_later(base, s, w)
        for f in features:
            fut[f] = max(fut[f], float((a.loc[keep, f] - base.loc[keep, f]).abs().max()))
        this = lambda d: (d["season"] == s) & (d["week"] == w)
        r3 = rows.copy()
        r3.loc[this(r3), ["yahoo_pick_pct", "normalized_pick_pct"]] = rng.uniform(0, 60, (int(this(r3).sum()), 2))
        p3 = _scramble(picks, this(picks), rng, "picks")
        b = build(r3, games, p3).sort_values(key).reset_index(drop=True)
        cur = this(base)
        for f in features:
            own[f] = max(own[f], float((b.loc[cur, f] - base.loc[cur, f]).abs().max()))
    out = pd.DataFrame([{"feature": f, "information_used": INFO_TIMING[f][0],
                         "latest_information": INFO_TIMING[f][1], "lag": INFO_TIMING[f][2],
                         "max_change_when_later_weeks_scrambled": fut[f],
                         "max_change_when_own_week_share_scrambled": own[f]} for f in features])
    out["verdict"] = np.where((out["max_change_when_later_weeks_scrambled"] == 0)
                              & (out["max_change_when_own_week_share_scrambled"] == 0),
                              "pass: no later-in-season information", "FAIL: lag or drop")
    out["role"] = np.where(out["feature"].isin(CONTROLS), "positive control (must FAIL)", "model candidate")
    return out


# ====================================================================== Stage 3
EARLY_DAYS = ("Thursday", "Friday", "Saturday")   # picks lock before the Sunday slate


def add_weekday_interactions(df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """is_early_week (Thu/Fri/Sat game) and its interactions with the within-week
    features, so the within-week effect can differ for early games (Stage 2c, D2c-08)."""
    g = games[["game_id", "weekday"]].copy()
    g["is_early_week"] = g["weekday"].isin(EARLY_DAYS).astype(float)
    out = df.merge(g[["game_id", "is_early_week"]], on="game_id", how="left", validate="many_to_one")
    out["early_x_week_rank"] = out["is_early_week"] * out["week_rank"]
    out["early_x_win_logit_week_z"] = out["is_early_week"] * out["win_logit_week_z"]
    return out


STAGE3_ADDED = ["is_early_week", "early_x_week_rank", "early_x_win_logit_week_z"]
INFO_TIMING["is_early_week"] = ("schedule (weekday)", "before the season", "none needed")
INFO_TIMING["early_x_week_rank"] = ("schedule x closing lines of the same week", "same week", "none: same week, not later-in-season")
INFO_TIMING["early_x_win_logit_week_z"] = ("schedule x closing lines of the same week", "same week", "none: same week, not later-in-season")
