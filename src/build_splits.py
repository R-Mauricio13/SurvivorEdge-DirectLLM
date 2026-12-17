"""Build the team-week dataset from the two raw files.

Stage 1 (integration) lives here: reshape games to one row per team,
reconcile Yahoo team codes to nflverse codes, inner-join on
(season, week, team) and account for every row that does not match.
Stage 2a (cleaning, split files, hashes) will be added to this module.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from discovery import GAMES_FILE, PICKS_FILE, RAW

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

KEY = ["season", "week", "team"]

# Every code -> the franchise's current code, applied to BOTH files (team and
# opponent), so each franchise keeps one code across seasons (decision D1-01,
# set by the user). Current codes follow nflverse 2025: LA, LAC, LV, WAS.
#   nflverse: OAK -> LV (to 2019), SD -> LAC (to 2016), STL -> LA (to 2015)
#   Yahoo:    the same three, plus LAR -> LA (2016+) and WSH -> WAS (2024+)
# Proof per season: code_audit() / results/tables/stage1_code_audit*.csv.
FRANCHISE_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "WSH": "WAS"}

# The earlier, minimal proposal (Yahoo onto nflverse's season-specific codes),
# kept only so Stage 1 can show it joins exactly the same rows.
YAHOO_TO_NFLVERSE = {"LAR": "LA", "WSH": "WAS"}

TEAM_COLS = ["season", "week", "game_id", "team", "opponent", "side", "location",
             "team_closing_moneyline", "opponent_closing_moneyline"]


def load_raw(raw_dir: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(raw_dir / GAMES_FILE), pd.read_csv(raw_dir / PICKS_FILE)


def games_to_team_rows(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game. Neutral-site games keep nflverse's nominal
    home/away label in `side`; `location` is carried so they stay identifiable."""
    base = ["season", "week", "game_id", "location"]
    home = games[base + ["home_team", "away_team", "home_moneyline", "away_moneyline"]].rename(
        columns={"home_team": "team", "away_team": "opponent",
                 "home_moneyline": "team_closing_moneyline",
                 "away_moneyline": "opponent_closing_moneyline"})
    home["side"] = "home"
    away = games[base + ["away_team", "home_team", "away_moneyline", "home_moneyline"]].rename(
        columns={"away_team": "team", "home_team": "opponent",
                 "away_moneyline": "team_closing_moneyline",
                 "home_moneyline": "opponent_closing_moneyline"})
    away["side"] = "away"
    out = pd.concat([home, away], ignore_index=True)[TEAM_COLS]
    return out.sort_values(["season", "week", "game_id", "side"]).reset_index(drop=True)


def reconcile_codes(df: pd.DataFrame, code_map: dict | None = FRANCHISE_MAP,
                    cols: tuple = ("team",)) -> pd.DataFrame:
    """Apply code_map to the named code columns; the raw code is kept in
    <col>_raw_code so every mapped row stays traceable."""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[f"{c}_raw_code"] = out[c]
            if code_map:
                out[c] = out[c].replace(code_map)
    return out


def schema_lineup(games: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """How the columns of the two raw files map onto the team-week table."""
    rows = [
        ("season", "season", f"season ({picks.season.dtype})", "join key; no change"),
        ("week", "week", f"week ({picks.week.dtype})", "join key; no change"),
        ("game_id", "-", "game_id (object)", "kept as nflverse wrote it (historical codes, e.g. 2015_01_..._STL)"),
        ("home_team / away_team", "team", "team (object)", "reshaped: 1 game -> 2 rows; then franchise map; join key"),
        ("away_team / home_team", "-", "opponent (object)", "the other side of the same game; franchise map"),
        ("(which column the team came from)", "-", "side (home/away)", "nominal label; Neutral games keep it"),
        ("location", "-", "location (Home/Neutral)", "carried for the 60 Neutral games"),
        ("home_moneyline / away_moneyline", "-", "team_closing_moneyline (float64)", "the team's own side"),
        ("away_moneyline / home_moneyline", "-", "opponent_closing_moneyline (float64)", "the opponent's side"),
        ("-", "yahoo_pick_pct", f"yahoo_pick_pct ({picks.yahoo_pick_pct.dtype})", "no change"),
        ("-", "-", "normalized_pick_pct", "target: yahoo_pick_pct rescaled to 100 per week"),
        ("(other 38 nflverse columns)", "-", "-", "not carried (scores etc. are post-game)"),
    ]
    return pd.DataFrame(rows, columns=["nflverse column", "Yahoo column", "team-week column", "how"])


def code_audit(games: pd.DataFrame, picks: pd.DataFrame,
               code_map: dict = FRANCHISE_MAP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per season and franchise: which raw code each file uses and how many rows.
    nflverse rows = team-games; Yahoo rows = reported shares (from 2021 they include
    the bye week, so Yahoo = games + 1 there). Returns (audit table, checks)."""
    tg = pd.concat([games[["season", "home_team"]].rename(columns={"home_team": "raw_code"}),
                    games[["season", "away_team"]].rename(columns={"away_team": "raw_code"})])
    tg["file"] = "nflverse"
    yp = picks[["season", "team"]].rename(columns={"team": "raw_code"}).assign(file="yahoo")
    both = pd.concat([tg, yp], ignore_index=True)
    both["franchise"] = both["raw_code"].replace(code_map)
    long = both.groupby(["season", "franchise", "file", "raw_code"]).size().rename("rows").reset_index()
    wide = long.pivot_table(index=["season", "franchise"], columns="file",
                            values=["raw_code", "rows"], aggfunc="first")
    wide.columns = [f"{f}_{v}" for v, f in wide.columns]
    wide = wide.reset_index()[["season", "franchise", "nflverse_raw_code", "nflverse_rows",
                               "yahoo_raw_code", "yahoo_rows"]]
    wide["mapped"] = (wide["nflverse_raw_code"] != wide["franchise"]) | (wide["yahoo_raw_code"] != wide["franchise"])

    codes_per = long.groupby(["season", "franchise", "file"])["raw_code"].nunique()
    fr_per = long.groupby(["season", "file"])["franchise"].nunique()
    raw_to_fr = long.groupby("raw_code")["franchise"].nunique()
    checks = pd.DataFrame([
        ("raw codes in nflverse / Yahoo", f"{tg.raw_code.nunique()} / {yp.raw_code.nunique()}"),
        ("franchise codes after map (nflverse / Yahoo)",
         f"{both[both.file=='nflverse'].franchise.nunique()} / {both[both.file=='yahoo'].franchise.nunique()}"),
        ("seasons where a file does not have exactly 32 franchises", int((fr_per != 32).sum())),
        ("(season, franchise, file) with more than one raw code", int((codes_per > 1).sum())),
        ("raw codes mapping to more than one franchise", int((raw_to_fr > 1).sum())),
        ("(season, franchise) present in only one file", int(wide[["nflverse_rows", "yahoo_rows"]].isna().any(axis=1).sum())),
        ("(season, franchise) rows mapped from an old code", int(wide["mapped"].sum())),
    ], columns=["check", "value"])
    return wide, checks


def _explain_unmatched(yahoo_only: pd.DataFrame, nfl_only: pd.DataFrame,
                       team_rows: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """Give every unmatched row a reason, derived from the data (not hard-coded)."""
    rows = []
    yahoo_weeks = picks.groupby("season")["week"].max()
    for r in yahoo_only.itertuples(index=False):
        same_season = team_rows[(team_rows.season == r.season) & (team_rows.team == r.team)]
        if r.yahoo_pick_pct == 0:
            reason = "Yahoo lists team at 0.0% in a week it has no game (bye or moved game)"
        else:
            # a nonzero share for a team with no game that week: find where the game went
            reason = (f"Yahoo lists {r.yahoo_pick_pct}% but team has no game this week; "
                      f"team's games this season: {len(same_season)}")
        d = r._asdict()
        d["raw_code"] = d.pop("yahoo_raw_code")
        rows.append({**d, "side_unmatched": "yahoo_only", "reason": reason})
    for r in nfl_only.itertuples(index=False):
        if r.week > yahoo_weeks.get(r.season, 0):
            reason = f"Yahoo file ends at {r.season} week {yahoo_weeks.get(r.season)}"
        else:
            reason = "Yahoo file has no row for this team in this week (other teams present)"
        rows.append({"season": r.season, "week": r.week, "team": r.team,
                     "raw_code": r.team_raw_code, "yahoo_pick_pct": None, "game_id": r.game_id,
                     "side_unmatched": "nflverse_only", "reason": reason})
    return pd.DataFrame(rows)


def integrate(games: pd.DataFrame, picks: pd.DataFrame,
              code_map: dict | None = FRANCHISE_MAP) -> tuple[pd.DataFrame, dict]:
    """Reshape, reconcile, inner-join. Returns (team-week table, report).

    The report holds row counts after each operation, key-uniqueness checks,
    and every unmatched row with a reason."""
    counts = []
    counts.append(("raw nflverse games", len(games)))
    team_rows = games_to_team_rows(games)
    counts.append(("nflverse team rows (2 per game)", len(team_rows)))
    team_rows = reconcile_codes(team_rows, code_map, cols=("team", "opponent"))
    counts.append(("nflverse team rows after code mapping", len(team_rows)))
    counts.append(("raw Yahoo rows", len(picks)))
    p = reconcile_codes(picks, code_map).rename(columns={"team_raw_code": "yahoo_raw_code"})
    counts.append(("Yahoo rows after code mapping", len(p)))

    dup_games = int(team_rows.duplicated(KEY).sum())
    dup_picks = int(p.duplicated(KEY).sum())

    m = p.merge(team_rows, on=KEY, how="outer", indicator=True)
    both = m[m["_merge"] == "both"].drop(columns="_merge")
    yahoo_only = m.loc[m["_merge"] == "left_only", KEY + ["yahoo_raw_code", "yahoo_pick_pct"]]
    nfl_only = m.loc[m["_merge"] == "right_only", KEY + ["team_raw_code", "game_id"]]
    counts.append(("matched team-week rows (inner join)", len(both)))
    counts.append(("Yahoo rows with no nflverse game", len(yahoo_only)))
    counts.append(("nflverse team rows with no Yahoo share", len(nfl_only)))

    cols = ["season", "week", "game_id", "team", "opponent", "side", "location",
            "team_closing_moneyline", "opponent_closing_moneyline", "yahoo_pick_pct",
            "team_raw_code", "opponent_raw_code", "yahoo_raw_code"]
    out = both[cols].sort_values(["season", "week", "game_id", "side"]).reset_index(drop=True)
    out[["season", "week"]] = out[["season", "week"]].astype(int)

    games_sides = out.groupby("game_id").size()
    report = {
        "counts": pd.DataFrame(counts, columns=["step", "rows"]),
        "checks": pd.DataFrame([
            ("duplicate (season, week, team) in nflverse team rows", dup_games),
            ("duplicate (season, week, team) in Yahoo rows after mapping", dup_picks),
            ("duplicate (season, week, team) in joined table", int(out.duplicated(KEY).sum())),
            ("duplicate game_id in raw games", int(games["game_id"].duplicated().sum())),
            ("games with both sides matched", int((games_sides == 2).sum())),
            ("games with only one side matched", int((games_sides == 1).sum())),
            ("joined rows with a null moneyline", int(out[["team_closing_moneyline",
                                                        "opponent_closing_moneyline"]].isna().any(axis=1).sum())),
            ("rows identity: matched + yahoo_only == raw Yahoo rows",
             int(len(out) + len(yahoo_only) == len(picks))),
            ("rows identity: matched + nflverse_only == nflverse team rows",
             int(len(out) + len(nfl_only) == len(team_rows))),
        ], columns=["check", "value"]),
        "unmatched": _explain_unmatched(yahoo_only, nfl_only, team_rows, p),
    }
    return out, report


def add_target(df: pd.DataFrame, src: str = "yahoo_pick_pct",
               dst: str = "normalized_pick_pct") -> pd.DataFrame:
    """Rescale the reported share so each (season, week) sums to 100."""
    out = df.copy()
    out[dst] = 100 * out[src] / out.groupby(["season", "week"])[src].transform("sum")
    return out


def save_integrated(df: pd.DataFrame, report: dict, out_dir: Path = PROCESSED) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "integrated_team_weeks.csv", index=False)
