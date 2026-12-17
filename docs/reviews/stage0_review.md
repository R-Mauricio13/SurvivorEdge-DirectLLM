# Stage 0 review: data discovery

Code: `src/discovery.py` (`run_profile()`). Outputs: `results/tables/stage0_*`, `results/figures/stage0/*.png`.
No RMSE in this stage (the first baseline is Stage 1).

## Claims and verdicts
| Claim | Verdict | Evidence |
|---|---|---|
| G1 256 games/season 2010–20, 272 in 2021–25, 271 in 2022, total 4,175 | held | `stage0_weeks_per_season.csv` |
| G2 weeks 1–17 then 1–18 | held | same |
| G3 `game_type` always REG | held (checked in Stage 1) | unique values: `['REG']` |
| G4 `game_id` format / uniqueness | uniqueness held (0 duplicates); format not checked | `stage1_key_checks.csv` |
| G5 60 Neutral games | held | `location`: Home 4,115, Neutral 60 |
| G6 moneylines mostly non-null, extremes about −2000/+1100 | partly | 1 null game (`2017_04_CHI_GB`); extremes −5000 / +2173 |
| G7 nflverse keeps historical codes | held | SD, STL, OAK in early seasons |
| Y1 Yahoo is 57 rows short because of byes | **wrong** | mismatch goes both ways: 160 Yahoo-only, 217 nflverse-only after code mapping |
| Y2 skewed, median < 1% | held | median 0.2, max 77.4, 2,390 rows exactly 0.0 |
| Y3 some weeks outside 98–102 | **wrong** | all 270 weeks within 99.6–101.6 |
| Y4 team codes differ | partly | only `LAR` and `WSH` |
| Y5 2025 W12–18 present | **wrong** | Yahoo ends at 2025 W11 |
| Y6 no duplicate keys | held | 0 |
| X1, X2 (market signal, timing) | not yet checked | Stage 2 |

## What could improve this stage
- Write the claim checks as a single `check_claims()` table, so the verdicts above come from code rather than this doc.
- Check `game_id` format and the market-signal claim (X1) directly.
