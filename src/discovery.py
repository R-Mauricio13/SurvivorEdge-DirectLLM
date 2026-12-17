"""Stage 0 - data discovery: profile the two raw files.

Everything here reads only data/raw and writes to results/tables and
results/figures/stage0. The notebook calls run_profile(); nothing is joined
or cleaned here.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures" / "stage0"

GAMES_FILE = "nflverse_regular_season_2010_2025.csv"
PICKS_FILE = "yahoo_reported_pick_shares_2010_2025.csv"


def load_raw(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.read_csv(raw_dir / GAMES_FILE)
    picks = pd.read_csv(raw_dir / PICKS_FILE)
    return games, picks


def info_text(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.info(buf=buf)
    return buf.getvalue()


def column_profile(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """dtype, nulls, unique count, and min/max for every column."""
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "file": name,
            "column": c,
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "nulls": int(s.isna().sum()),
            "null_pct": round(100 * s.isna().mean(), 2),
            "n_unique": int(s.nunique()),
            "min": s.min() if num else None,
            "max": s.max() if num else None,
        })
    return pd.DataFrame(rows)


def key_ranges(games: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Min/max/median/nulls of the moneylines and the pick %."""
    cols = {
        "away_moneyline": games["away_moneyline"],
        "home_moneyline": games["home_moneyline"],
        "both_moneylines (stacked)": pd.concat([games["away_moneyline"], games["home_moneyline"]]),
        "yahoo_pick_pct": picks["yahoo_pick_pct"],
    }
    rows = []
    for k, s in cols.items():
        rows.append({
            "variable": k, "n": int(s.notna().sum()), "nulls": int(s.isna().sum()),
            "min": s.min(), "p01": s.quantile(0.01), "median": s.median(),
            "mean": round(s.mean(), 3), "p99": s.quantile(0.99), "max": s.max(),
        })
    return pd.DataFrame(rows)


def weeks_per_season(games: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    g = games.groupby("season").agg(
        nfl_games=("game_id", "size"),
        nfl_weeks=("week", "nunique"),
        nfl_week_min=("week", "min"),
        nfl_week_max=("week", "max"),
        nfl_teams=("home_team", lambda s: len(set(s) | set(games.loc[s.index, "away_team"]))),
        nfl_neutral=("location", lambda s: int((s == "Neutral").sum())),
        nfl_ml_null_games=("home_moneyline", lambda s: int(
            (s.isna() | games.loc[s.index, "away_moneyline"].isna()).sum())),
    )
    g["nfl_team_games"] = 2 * g["nfl_games"]
    y = picks.groupby("season").agg(
        yahoo_rows=("team", "size"),
        yahoo_weeks=("week", "nunique"),
        yahoo_week_min=("week", "min"),
        yahoo_week_max=("week", "max"),
        yahoo_teams=("team", "nunique"),
    )
    out = g.join(y, how="outer")
    out["rows_minus_team_games"] = out["yahoo_rows"] - out["nfl_team_games"]
    return out.reset_index()


def weekly_totals(picks: pd.DataFrame) -> pd.DataFrame:
    w = picks.groupby(["season", "week"]).agg(
        n_teams=("team", "size"),
        total_pct=("yahoo_pick_pct", "sum"),
        top_pct=("yahoo_pick_pct", "max"),
    ).reset_index()
    w["total_pct"] = w["total_pct"].round(2)
    w["in_98_102"] = w["total_pct"].between(98, 102)
    return w


def weekly_totals_by_season(w: pd.DataFrame) -> pd.DataFrame:
    return w.groupby("season").agg(
        weeks=("week", "size"),
        total_min=("total_pct", "min"),
        total_median=("total_pct", "median"),
        total_max=("total_pct", "max"),
        weeks_outside_98_102=("in_98_102", lambda s: int((~s).sum())),
        top_pick_median=("top_pct", "median"),
        top_pick_max=("top_pct", "max"),
    ).reset_index()


def team_week_alignment(games: pd.DataFrame, picks: pd.DataFrame,
                        code_map: dict | None = None) -> pd.DataFrame:
    """Outer-compare (season, week, team) between the files WITHOUT joining any
    columns. Returns the unmatched keys with which side they come from.
    code_map is applied to the Yahoo codes (None = raw codes)."""
    k = ["season", "week", "team"]
    tg = pd.concat([
        games[["season", "week", "home_team"]].rename(columns={"home_team": "team"}),
        games[["season", "week", "away_team"]].rename(columns={"away_team": "team"}),
    ])
    p = picks.copy()
    if code_map:
        p["team"] = p["team"].replace(code_map)
    m = p.merge(tg, on=k, how="outer", indicator=True)
    m["side"] = m["_merge"].map({"left_only": "yahoo_only", "right_only": "nflverse_only",
                                 "both": "both"}).astype(str)
    return m.loc[m["side"] != "both", k + ["yahoo_pick_pct", "side"]].reset_index(drop=True)


def plot_distributions(games: pd.DataFrame, picks: pd.DataFrame, w: pd.DataFrame,
                       out_dir: Path = FIGS) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1. pick % distribution: linear and log1p scale
    p = picks["yahoo_pick_pct"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].hist(p, bins=80, color="#4C72B0")
    ax[0].set(title="yahoo_pick_pct (all team-weeks)", xlabel="pick %", ylabel="team-weeks")
    ax[1].hist(np.log1p(p), bins=60, color="#4C72B0")
    ax[1].set(title="log(1 + yahoo_pick_pct)", xlabel="log1p(pick %)")
    fig.tight_layout()
    paths.append(out_dir / "pick_pct_distribution.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 2. moneyline distribution (home and away stacked)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for col, c in [("home_moneyline", "#55A868"), ("away_moneyline", "#C44E52")]:
        ax[0].hist(games[col].dropna(), bins=120, alpha=0.6, label=col, color=c)
    ax[0].set(title="Closing moneylines (American odds)", xlabel="moneyline", ylabel="games")
    ax[0].legend()
    both = pd.concat([games["home_moneyline"], games["away_moneyline"]]).dropna()
    ax[1].hist(both.clip(-1000, 1000), bins=100, color="#8172B2")
    ax[1].set(title="Both sides, clipped to [-1000, 1000]", xlabel="moneyline")
    fig.tight_layout()
    paths.append(out_dir / "moneyline_distribution.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 3. weekly pick % total by season
    seasons = sorted(w["season"].unique())
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhspan(98, 102, color="#dddddd", label="98-102 band")
    for i, s in enumerate(seasons):
        v = w.loc[w["season"] == s, "total_pct"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.2, 0.2, len(v)),
                   v, s=12, color="#4C72B0")
    ax.set_xticks(range(len(seasons)), seasons, rotation=45)
    ax.set(title="Weekly sum of yahoo_pick_pct, one dot per week", ylabel="weekly total %")
    ax.legend(loc="lower left")
    fig.tight_layout()
    paths.append(out_dir / "weekly_total_by_season.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)
    return paths


def run_profile(raw_dir: Path = RAW, write: bool = True, show: bool = True) -> dict:
    games, picks = load_raw(raw_dir)
    w = weekly_totals(picks)
    out = {
        "games_info": info_text(games),
        "picks_info": info_text(picks),
        "column_profile": pd.concat([column_profile(games, GAMES_FILE),
                                     column_profile(picks, PICKS_FILE)], ignore_index=True),
        "key_ranges": key_ranges(games, picks),
        "weeks_per_season": weeks_per_season(games, picks),
        "weekly_totals": w,
        "weekly_totals_by_season": weekly_totals_by_season(w),
        "unmatched_raw_codes": team_week_alignment(games, picks),
        "unmatched_after_code_map": team_week_alignment(
            games, picks, {"LAR": "LA", "WSH": "WAS"}),
    }
    if write:
        TABLES.mkdir(parents=True, exist_ok=True)
        (TABLES / "stage0_info.txt").write_text(newline="\n", data=
            f"== {GAMES_FILE} ==\n{out['games_info']}\n== {PICKS_FILE} ==\n{out['picks_info']}")
        for k in ["column_profile", "key_ranges", "weeks_per_season",
                  "weekly_totals", "weekly_totals_by_season",
                  "unmatched_raw_codes", "unmatched_after_code_map"]:
            out[k].to_csv(TABLES / f"stage0_{k}.csv", index=False, lineterminator="\n")
        out["figures"] = plot_distributions(games, picks, w)
    if show:
        pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 100)
        print(f"== {GAMES_FILE} ==\n{out['games_info']}")
        print(f"== {PICKS_FILE} ==\n{out['picks_info']}")
        print("== Key ranges ==\n", out["key_ranges"].to_string(index=False))
        print("\n== Weeks per season ==\n", out["weeks_per_season"].to_string(index=False))
        print("\n== Weekly pick % total, by season ==\n",
              out["weekly_totals_by_season"].to_string(index=False))
    return out


if __name__ == "__main__":
    run_profile()
