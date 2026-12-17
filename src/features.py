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
