# Stage 1 review: data integration

Code: `src/build_splits.py` (`integrate`), `src/models.py` (`BaselineOLS`), `src/evaluate.py`, `src/pipeline.py` (`run_stage1`).
Outputs: `data/processed/integrated_team_weeks.csv`, `results/tables/stage1_*`, `results/predictions/stage1_tuning2023.csv`, results-log row `S1-01`.

## Team codes (decision D1-01, changed by user)
Every team code in both files maps to the franchise's current code: `OAK→LV`, `SD→LAC`, `STL→LA` (both files), plus `LAR→LA` and `WSH→WAS` (Yahoo only). The map applies to `team` and `opponent`. The raw codes are kept in `team_raw_code`, `opponent_raw_code` and `yahoo_raw_code`. `game_id` stays as nflverse wrote it.

Proof (`stage1_code_audit_*`):
- Raw codes: 35 in nflverse and 36 in Yahoo. After mapping, both have 32, and every season has exactly 32 franchises in both files.
- No (season, franchise) has two raw codes in a file. No raw code maps to two franchises.
- Per-season rows match between the files except where Stage 1 explains why: 2011 CLE −1; 2020 +1 for 6 teams (COVID moves); 2021+ +1 per team (bye listed at 0%); 2022 BUF/CIN +2; 2025 −6 per team (Yahoo ends at Week 11).
- The join gives the identical 8,133 (season, week, game_id, side) rows as the earlier Yahoo-only map. The 2023 metrics are identical too, since the baseline doesn't use team codes.
- Rows touched by the map in the joined table: 368 nflverse rows (STL 96 + SD 112 + OAK 160) and 554 Yahoo rows (those 368 + 186 LAR/WSH).

## Operations and row counts
Since Stage 2a, rule R3 runs on both raw files before the join. It removes the 216 nflverse team rows of 2025 W12–18 (108 games) and 0 Yahoo rows. The join therefore starts from 4,067 games / 8,134 team rows, and its nflverse-side loss is 1 row. The table below is the original Stage 1 run, before R3 moved; `stage1_row_counts*.csv` hold the current counts.

| Step | Rows without code map | Rows with code map |
|---|---|---|
| raw nflverse games | 4,175 | 4,175 |
| nflverse team rows (2 per game) | 8,350 | 8,350 |
| raw Yahoo rows | 8,293 | 8,293 |
| matched team-week rows (inner join) | 7,947 | **8,133** |
| Yahoo rows with no nflverse game | 346 | 160 |
| nflverse team rows with no Yahoo share | 403 | 217 |

Key checks: 0 duplicate (season, week, team) keys in either input or in the joined table. Both row identities hold (8,133 + 160 = 8,293 and 8,133 + 217 = 8,350). 4,066 games have both sides matched and 1 has one side (2011 W15 CLE–ARI). 2 joined rows have null moneylines (2017 W4 CHI–GB).

## Every dropped row
| Side | Reason | Rows |
|---|---|---|
| nflverse only | Yahoo file ends at 2025 Week 11 (Weeks 12–18); now removed by R3 before the join | 216 |
| nflverse only | Yahoo has no CLE row in 2011 W15 | 1 |
| Yahoo only | team listed at 0.0% in a week with no game (2021+ byes; 2020 moved games) | 157 |
| Yahoo only | NE 1.6% in 2020 W5 (DEN–NE moved to W6, `2020_06_DEN_NE`) | 1 |
| Yahoo only | BUF and CIN 0.1% each in 2022 W17 (game never played; not in nflverse) | 2 |

Row-level list: `stage1_unmatched_rows.csv`.

## Metrics (tuning 2023, 544 rows, 18 weeks)
Baseline model: OLS `normalized_pick_pct ~ team_ml + opp_ml + is_home`, trained 2010–2022, clipped at 0 and rescaled to 100 per week.

| Variant | RMSE | Top-3 RMSE | MAE |
|---|---|---|---|
| baseline: join on raw codes | 6.3263 | 18.1446 | 3.2422 |
| earlier proposal: Yahoo LAR→LA, WSH→WAS only | 6.3215 | 18.1242 | 3.2384 |
| new: all codes → current franchise code | 6.3215 | 18.1242 | 3.2384 |
| diff (new − baseline) | **−0.0048** | −0.0204 | −0.0038 |

**Why it helped so little:** the raw-code join drops 114 Rams training rows (1.7% of 6,715). A 4-parameter linear model barely moves with that change. The real cost of not reconciling is coverage. Without the map, the splits would lose 17 Rams rows from 2023, 34 rows from 2024 (LA + WAS) and 21 from 2025. That includes top picks such as LA 2020 W4 at 50.8% and LA 2025 at 51.5%. The metric can't show this, because both variants are scored on the same reconciled rows.

## Open questions for Stage 2a
- **2020 W5** sums to 98.4% after the join, and **2022 W17** to 99.7%. Both are inside 98–102, so the stated rule would rescale them rather than drop them.
- **2011 W15** (CLE missing) and **2017 W4** (null moneylines) fail "every team has a share and both moneylines". The rule drops both weeks.
- The 98–102 filter and the 2025 W12–18 removal will remove 0 rows on this data.

## What could improve this stage's score
- The baseline's top-3 RMSE (18.1) is about 3× its overall RMSE. A linear model on raw American odds can't produce the steep rise in share for big favourites, and `opp_ml` gets the "wrong" sign. Stage 2b transformations (implied probability, de-vigging, within-week ranks) target this directly.
- Integration itself has nothing left to gain: every unmatched row is explained, and none is recoverable without inventing data.
