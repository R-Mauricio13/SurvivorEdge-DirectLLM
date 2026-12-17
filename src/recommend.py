"""One-week survivor pick recommendation built on the predicted pick shares.

The tool ranks picks by EXPECTED SHARE OF THE POT (`pot_share_table`,
`recommend_pot`; user decision after the Stage 4 test, see D4-07): win
probability adjusted for how many entries would survive with you, computed
exactly over every outcome of the week's games.

Protocol v1 rule (fixed before the test splits were read, docs/stage4_protocol.md),
kept so the frozen test evaluation stays reproducible:
for each team i playing this week, with de-vigged win probability p_i and
predicted pool share s_i (fractions; shares sum to 1 over the week):

    field survival if i wins:  E_i = s_i + sum over j not in {i, opp(i)} of s_j * p_j
                                      (i's pickers all survive, opp(i)'s pickers all lose,
                                       every other game independent)
    leverage value:            V_i = p_i / E_i

V_i is the expected multiple of the field's survival rate that a pick of i
achieves: P(you survive) divided by the share of the pool expected to survive
with you. The tool recommends the unused team with the highest V_i. A pick
with high win probability that much of the pool also takes scores lower than
an almost-as-safe pick the pool is ignoring.

Inputs used are known before picks lock: the closing moneylines (same timing
assumption as D2b-03) and the model's predicted shares. Game results are used
only to evaluate recommendations afterwards, never to make them.

Alternative not used: pick the highest win probability ("chalk"). It is
reported as the comparison strategy.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

WEEK = ["season", "week"]


def leverage_table(week: pd.DataFrame, share_col: str, prob_col: str = "win_prob") -> pd.DataFrame:
    """V_i for every team in ONE week. `week` needs team, opponent, prob_col, share_col
    (shares in percent, summing to 100)."""
    if week[WEEK].drop_duplicates().shape[0] != 1:
        raise ValueError("leverage_table takes exactly one week")
    s = week[share_col].to_numpy(float) / week[share_col].sum()
    p = week[prob_col].to_numpy(float)
    sp = pd.Series(s * p, index=week["team"].to_numpy())
    total = sp.sum()
    opp_sp = sp.reindex(week["opponent"].to_numpy()).fillna(0.0).to_numpy()
    E = s + (total - s * p - opp_sp)
    out = week[["season", "week", "team", "opponent", prob_col, share_col]].copy()
    out["field_survival_if_win"] = E
    out["leverage"] = p / E
    return out.sort_values("leverage", ascending=False).reset_index(drop=True)


DEFAULT_POOL_SIZE = 1000


def _outcomes(week: pd.DataFrame, share_col: str, prob_col: str):
    """Every win/loss combination of the week's games (2^games; at most 65,536),
    with its probability and the share of the pool that survives it.
    Games are independent; each game's two win probabilities sum to 1."""
    shares = week.set_index("team")[share_col] / week[share_col].sum()
    probs = week.set_index("team")[prob_col]
    gm = week.drop_duplicates("game_id")[["game_id", "team", "opponent"]].reset_index(drop=True)
    k = len(gm)
    bits = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(bool)   # True = listed team wins
    p_a, p_b = probs[gm.team].to_numpy(), probs[gm.opponent].to_numpy()
    s_a, s_b = shares[gm.team].to_numpy(), shares[gm.opponent].to_numpy()
    prob = np.where(bits, p_a / (p_a + p_b), p_b / (p_a + p_b)).prod(axis=1)
    field = np.where(bits, s_a, s_b).sum(axis=1)
    return gm, bits, prob, field


def pot_share_table(week: pd.DataFrame, share_col: str, prob_col: str = "win_prob",
                    pool_size: int = DEFAULT_POOL_SIZE) -> pd.DataFrame:
    """Rank every team in ONE week by expected share of the pot.

    If you pick team i in a pool of N other entries whose picks are spread as
    `share_col`, and fraction F of them survive the week, you split the pot with
    N*F others, so your share is 1/(N*F + 1) if i wins and 0 if it loses:

        expected pot share_i = sum over outcomes where i wins of P(outcome) / (N*F + 1)

    computed exactly over every outcome of the week's games. It is reported as
    pot_multiple = (N + 1) * expected pot share: 1.0 is the share every entry
    would get if all were equal; above 1 is better than an average entry.
    A loss by a popular favourite drops F and raises the share of everyone else
    who survives, which is why this can rank a slightly less safe, less popular
    team above the safest one. (One-week view: the pot is treated as split among
    this week's survivors.)"""
    if week[WEEK].drop_duplicates().shape[0] != 1:
        raise ValueError("pot_share_table takes exactly one week")
    gm, bits, prob, field = _outcomes(week, share_col, prob_col)
    pay = prob / (pool_size * field + 1.0)
    rows = []
    for k, g in gm.iterrows():
        for team, wins in ((g.team, bits[:, k]), (g.opponent, ~bits[:, k])):
            p_win = prob[wins].sum()
            rows.append({"team": team, "p_win": p_win,
                         "field_survival_if_win": float((prob[wins] * field[wins]).sum() / p_win),
                         "field_survival_if_lose": float((prob[~wins] * field[~wins]).sum() / (1 - p_win)),
                         "expected_pot_share": float(pay[wins].sum()),
                         "pot_multiple": float((pool_size + 1) * pay[wins].sum())})
    t = week[["season", "week", "team", "opponent", prob_col, share_col]].merge(pd.DataFrame(rows), on="team")
    t["safest_rank"] = t[prob_col].rank(ascending=False, method="min").astype(int)
    t = t.sort_values("pot_multiple", ascending=False).reset_index(drop=True)
    t.insert(0, "pot_rank", range(1, len(t) + 1))
    return t


def recommend_pot(week: pd.DataFrame, share_col: str, used: tuple[str, ...] = (), prob_col: str = "win_prob",
                  pool_size: int = DEFAULT_POOL_SIZE) -> pd.Series:
    """The tool's pick: highest expected share of the pot among teams not yet used."""
    t = pot_share_table(week, share_col, prob_col, pool_size)
    t = t[~t["team"].isin(used)]
    if t.empty:
        raise ValueError("every team this week has been used")
    return t.iloc[0]


def recommend(week: pd.DataFrame, share_col: str, used: tuple[str, ...] = (), prob_col: str = "win_prob") -> pd.Series:
    """Protocol v1 rule (frozen for the Stage 4 test): highest leverage p / E among unused teams."""
    t = leverage_table(week, share_col, prob_col)
    t = t[~t["team"].isin(used)]
    if t.empty:
        raise ValueError("every team this week has been used")
    return t.iloc[0]


def chalk(week: pd.DataFrame, used: tuple[str, ...] = (), prob_col: str = "win_prob") -> pd.Series:
    """Comparison strategy: the unused team with the highest win probability."""
    t = week[~week["team"].isin(used)]
    return t.loc[t[prob_col].idxmax()]


def game_results(games: pd.DataFrame, code_map: dict) -> pd.DataFrame:
    """Team-level win indicator from the raw schedule. A tie counts as a loss
    (the usual survivor rule; assumption). Used only for evaluation."""
    g = games[["game_id", "home_team", "away_team", "home_score", "away_score"]].copy()
    home = pd.DataFrame({"game_id": g.game_id, "team": g.home_team.replace(code_map),
                         "won": (g.home_score > g.away_score).astype(int)})
    away = pd.DataFrame({"game_id": g.game_id, "team": g.away_team.replace(code_map),
                         "won": (g.away_score > g.home_score).astype(int)})
    return pd.concat([home, away], ignore_index=True)


def evaluate_week(week: pd.DataFrame, pred_col: str, actual_col: str = "normalized_pick_pct",
                  prob_col: str = "win_prob") -> list[dict]:
    """Score three pickers on one week (needs a `won` column):
      tool   - leverage with the model's predicted shares (what the tool would do)
      chalk  - highest win probability
      oracle - leverage with the actual shares (unknowable before lock; upper reference)
    For each pick, report:
      exante_value  - p_i / E_i computed with the ACTUAL shares: the pick's true
                      expected leverage, given the closing lines (low variance)
      won, field_survival (actual share of the pool whose team won),
      realized_multiplier = won / field_survival (what the pick actually earned)."""
    true = leverage_table(week, actual_col, prob_col).set_index("team")
    true_pot = pot_share_table(week, actual_col, prob_col).set_index("team")
    field = (week[actual_col] * week["won"]).sum() / week[actual_col].sum()
    picks = {"tool": recommend(week, pred_col, prob_col=prob_col)["team"],
             "chalk": chalk(week, prob_col=prob_col)["team"],
             "oracle": recommend(week, actual_col, prob_col=prob_col)["team"],
             "pot_tool": recommend_pot(week, pred_col, prob_col=prob_col)["team"],
             "pot_oracle": recommend_pot(week, actual_col, prob_col=prob_col)["team"]}
    out = []
    w = week.set_index("team")
    for name, team in picks.items():
        won = int(w.loc[team, "won"])
        out.append({"season": int(week.season.iloc[0]), "week": int(week.week.iloc[0]), "picker": name,
                    "team": team, "win_prob": float(w.loc[team, prob_col]),
                    "pred_share": float(w.loc[team, pred_col]), "actual_share": float(w.loc[team, actual_col]),
                    "exante_value": float(true.loc[team, "leverage"]),
                    "exante_pot_multiple": float(true_pot.loc[team, "pot_multiple"]), "won": won,
                    "field_survival": float(field),
                    "realized_multiplier": won / field if field > 0 else np.nan,
                    "realized_pot_multiple": (DEFAULT_POOL_SIZE + 1) * won / (DEFAULT_POOL_SIZE * field + 1)})
    return out


def main() -> None:  # pragma: no cover - thin CLI
    """python recommend.py SEASON WEEK [--used KC,BUF] [--pool-size 1000]
    Fits the Stage 3 final model on 2010-2022 and prints the leverage table for a
    week that is in one of the hash-checked splits."""
    import build_splits as bs
    import features as F
    import pipeline as P

    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("week", type=int)
    ap.add_argument("--used", default="", help="teams already used, comma-separated")
    ap.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE, help="number of other entries in the pool")
    a = ap.parse_args()
    used = tuple(t for t in a.used.split(",") if t)
    if a.season == 2026:
        # 2026 has no Yahoo shares: use the frozen predictions (pipeline.run_predict_2026).
        feats = pd.read_csv(P.PRED_2026_FILE).rename(columns={"pred_final": "pred_share"})
        feats = feats[feats.week == a.week]
        if feats.empty:
            raise SystemExit(f"no 2026 week {a.week} in {P.PRED_2026_FILE.name}")
    else:
        spec = json.loads(P.FINAL_MODEL_FILE.read_text())["spec"]
        games, picks = bs.load_raw()
        split = {s: n for n, rng in [("train_2010_2022", range(2010, 2023)), ("tune_2023", [2023]),
                                     ("test_2024", [2024]), ("test_2025_w01_11", [2025])] for s in rng}[a.season]
        rows = bs.load_split(split)
        rows = rows[(rows.season == a.season) & (rows.week == a.week)]
        feats = F.add_all_features(rows, games, picks, bs.FRANCHISE_MAP)
        tr = P.load_train_tune_2c()[0]
        feats["pred_share"] = P.make_model(spec).fit(tr).predict(feats)
    t = pot_share_table(feats, "pred_share", pool_size=a.pool_size)
    t["used"] = t.team.isin(used)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    print(f"\nPool of {a.pool_size} other entries; used: {', '.join(used) or 'none'}")
    print("Recommended:", recommend_pot(feats, "pred_share", used, pool_size=a.pool_size)["team"])


if __name__ == "__main__":
    main()
