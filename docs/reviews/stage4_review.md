# Stage 4 review: testing

Code: `src/pipeline.py` (`run_stage4`, `score_split`), `src/recommend.py` (`leverage_table`, `recommend`, `chalk`, `evaluate_week`, `game_results`, CLI).
Protocol: `docs/stage4_protocol.md`, SHA-256 `eec6f1b211fb19e3186f5b0dc974b3f54aabd05f369aa4a2a54b0c47192af2d6`, fixed before the test splits were read (D4-01).
Outputs: `results/tables/stage4_*`, `results/figures/stage4/test_results.png`, `results/predictions/stage4_test_2024.csv`, `results/predictions/stage4_test_2025_w01_11.csv`, results-log rows `S4-01`, `S4-02`, decisions `D4-01`..`D4-04`.

## Order of work
1. Wrote `recommend.py` and checked it on 2023 only. The field-survival formula matches a Monte Carlo simulation (0.8328 vs 0.8326 for 2023 W5).
2. Wrote the protocol and recorded its hash in the code.
3. Dry-ran `run_stage4` on `tune_2023`. It reproduced the Stage 3 numbers (3.8123 vs 4.9140, same CI).
4. Scored `test_2024` and `test_2025_w01_11` once. Both models were fit on 2010–2022 and checked to reproduce their 2023 scores first. Nothing was changed afterwards.

## Held-out results: Stage 3 final vs Stage 2c final
Diff = new − baseline; 95% CI from a week-level bootstrap (2,000 resamples).

| Split | Rows / weeks | Baseline RMSE | New RMSE | Diff [95% CI] | Baseline top-3 | New top-3 | Diff [95% CI] | Baseline MAE | New MAE | Diff [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| test_2024 | 544 / 18 | 4.0295 | **3.6307** | −0.3988 [−0.8073, −0.0116] | 11.1451 | 9.0760 | −2.0691 [−3.2385, −1.0950] | 1.9952 | 1.6493 | −0.3459 [−0.5276, −0.1689] |
| test_2025_w01_11 | 328 / 11 | 4.0071 | **3.2976** | −0.7095 [−1.2021, −0.2075] | 11.3381 | 9.2136 | −2.1245 [−3.6971, −0.4710] | 1.9990 | 1.4890 | −0.5100 [−0.7094, −0.3138] |
| *tune_2023 (for reference)* | 544 / 18 | 4.9140 | 3.8123 | −1.1017 [−1.4788, −0.7679] | 13.4206 | 10.0411 | −3.3795 [−4.5508, −2.3903] | 2.2890 | 1.6931 | −0.5959 [−0.7583, −0.4457] |

- The final model beats the baseline on all three metrics in both test splits, and every CI excludes 0.
- Every test week sums to 100 for both models.
- **Smaller gain in 2024:** −0.40 against −1.10 on 2023, and the CI's upper end (−0.0116) is close to 0. Both models score better on 2024 than on 2023, so the baseline had less room to improve.
- **Weeks where the final is worse** (`stage4_weekly_rmse.csv`): 6 of 18 weeks in 2024, with the largest at 2024 W9 (+1.44); 1 of 11 weeks in 2025 (W2, +0.85).
- **Top-3 RMSE** is about 9.1–9.2 on test, roughly 2.5–2.8 times the overall RMSE. The biggest pick concentrations are still the hardest to predict.

## Test vs 2023
Rule (user): if test is much worse than 2023, report it as is and explain it; don't retune. Gap = test − 2023 for the same model and metric. The CI resamples weeks within each split independently, 2,000 times (`stage4_test_vs_2023_metrics.csv`).

| Model | Metric | 2023 | 2024 | Gap [95% CI] | 2025 W1–11 | Gap [95% CI] |
|---|---|---|---|---|---|---|
| final | RMSE | 3.8123 | 3.6307 | −0.1816 [−0.9646, +0.6301] | 3.2976 | −0.5147 [−1.2301, +0.2160] |
| final | top-3 RMSE | 10.0411 | 9.0760 | −0.9651 [−3.1756, +1.4838] | 9.2136 | −0.8276 [−3.0426, +1.4985] |
| final | MAE | 1.6931 | 1.6493 | −0.0438 [−0.4094, +0.3101] | 1.4890 | −0.2041 [−0.5279, +0.1129] |
| baseline | RMSE | 4.9140 | 4.0295 | −0.8845 [−1.5828, −0.1282] | 4.0071 | −0.9069 [−1.6725, −0.1037] |
| baseline | top-3 RMSE | 13.4206 | 11.1451 | −2.2755 [−4.2943, −0.1699] | 11.3381 | −2.0826 [−4.1643, +0.1598] |
| baseline | MAE | 2.2890 | 1.9952 | −0.2938 [−0.6412, +0.0334] | 1.9990 | −0.2900 [−0.6539, +0.0897] |

**Test is not worse than 2023.** The final model scores lower (better) on every metric in both test splits, though every gap's CI includes 0. Both test RMSEs (3.63, 3.30) are below the final model's whole 2014–2023 season-by-season range (3.8123–5.6027).

**What did shrink is the gain over the baseline:**

| Split | Gain in RMSE (final − baseline) [95% CI] | Relative |
|---|---|---|
| 2023 | −1.1017 [−1.4788, −0.7679] | −22.4% |
| 2024 | −0.3988 [−0.8073, −0.0116] | −9.9% |
| 2025 W1–11 | −0.7095 [−1.2021, −0.2075] | −17.7% |

**Why 2024's gain is smaller** (`stage4_test_vs_2023_difficulty.csv`):
- **The baseline did unusually well in 2024:** 4.0295, below its own 2014–2023 range (4.5562–6.4055). The final model had less room to beat it.
- **2024 picks were less concentrated:** the SD of actual shares was 7.16 (7.94 in 2023), and the top three teams took 65.3% of picks a week on average (70.7% in 2023). With less spread there is less error for any model to remove.
- **Relative to that spread,** the final model is slightly worse in 2024 than in 2023 (RMSE ÷ SD of shares 0.507 vs 0.480) and better in 2025 (0.414).
- **2023 flatters itself:** it was used to choose among 120 configs, so its scores are optimistic. That makes a test score at or below 2023 more reassuring, not less.

## Ten worst team-week errors on the test sets
Error = predicted − actual share, in percentage points, for the final model (`stage4_worst_errors.csv`). These 10 rows out of 872 carry **30.3%** of the test squared error.

| Season / week | Team vs opp | Day | Win prob (rank in week) | Actual | Predicted | Error | Opp record: to date / prev season |
|---|---|---|---|---|---|---|---|
| 2024 W2 | LAC at CAR | Sun 13:00 | 0.664 (7) | 27.7 | 4.7 | −23.1 | 0-1 / 2-15 |
| 2024 W3 | TB vs DEN | Sun 13:00 | 0.681 (5) | 30.1 | 9.7 | −20.4 | 0-2 / 8-9 |
| 2024 W5 | SEA vs NYG | Sun 16:25 | 0.726 (2) | 40.5 | 21.9 | −18.6 | 1-3 / 6-11 |
| 2024 W9 | KC vs TB | **Mon 20:15** | 0.777 (2) | 6.2 | 24.6 | **+18.4** | 4-4 / 9-8 |
| 2025 W10 | CAR vs NO | Sun 13:00 | 0.681 (7) | 30.2 | 12.1 | −18.1 | 1-8 / 5-12 |
| 2024 W1 | CIN vs NE | Sun 13:00 | 0.757 (1) | 42.1 | 25.2 | −16.8 | 0-0 / 4-13 |
| 2025 W2 | DAL vs NYG | Sun 13:00 | 0.675 (6) | 21.4 | 5.0 | −16.4 | 0-1 / 3-14 |
| 2025 W8 | ATL vs MIA | Sun 13:00 | 0.748 (6) | 27.2 | 11.1 | −16.0 | 1-6 / 8-9 |
| 2025 W9 | LA vs NO | Sun 16:05 | 0.887 (1) | 51.0 | 35.3 | −15.7 | 1-7 / 5-12 |
| 2024 W13 | KC vs LV | **Fri 15:00** | 0.852 (1) | 14.4 | 30.0 | **+15.6** | 2-9 / 8-9 |

The errors fall into three groups.

**1. The pool's pick isn't one of the safest teams (5 rows: LAC, TB, CAR, DAL, ATL; errors −16 to −23).**
- These teams ranked only 5th to 7th in win probability that week (0.66–0.75), yet each drew 21–30% of the pool.
- The model has no reason to single them out, so it predicts 5–12%. The baseline makes the same miss (5.5–8.7%).
- **Weak opponents:** in every case the opponent was struggling, at 0-1, 0-2, 1-8, 0-1 and 1-6 to date. CAR and NYG were also among the league's worst the previous season (2-15, 3-14).
- **Possible saving of strong teams:** a second likely factor, which can't be measured here, is that entrants keep the strongest teams for later weeks and spend a middling team on a weak opponent now. For example, in 2024 W3 the pool's top choice was TB (5th in win probability), not NYJ, which the model ranked first.

**2. The right top pick, but not concentrated enough (3 rows: SEA, CIN, LA; errors −16 to −19).**
- The model identifies the pool's favourite correctly (predicted rank 1), but gives it 22–35% where the pool gave 40–51%.
- Each opponent was again weak: NE 4-13, NYG 1-3 to date, NO 1-7 to date.
- The softmax fit spreads probability too evenly when one option is overwhelming. The temperature term was meant to address this but showed no gain on 2023 (D3-04).

**3. KC over-predicted (2 rows; errors +16 to +18).**
- KC was the model's top pick both weeks, but the pool gave it 6% and 14%.
- Both were off-slot games: Monday night (2024 W9) and Black Friday afternoon (2024 W13).
- **Already used:** in W13, 61% of the pool had already used KC (prior_share 60.7), so fewer entrants could pick it.
- **Possible saving of KC:** entrants may also be keeping KC for later. That fits the future-value explanation, but it can't be checked from these columns.
- Game-context features (Thursday, primetime) were rejected in Stage 2c (D2c-06) because they didn't help on 2023.

**Pattern across all test favourites** (win prob ≥ 0.65, 207 rows; `stage4_error_by_opponent_strength.csv`):

| Opponent's previous-season win % | Rows | Mean error |
|---|---|---|
| 35% or less | 83 | −1.69 (under-predicted) |
| 35–55% | 86 | −0.24 |
| over 55% | 38 | +1.57 (over-predicted) |

The pool favours teams facing opponents with bad records more than the closing lines alone imply (corr +0.205). This is a **finding, not a fix.** It was found on the test set, so building a feature from it now would spoil the test (D4-06). It's a lag-legal candidate (opponent's previous-season win %, or record to date) to validate on the training seasons and 2023 in a later round.

## Recommendation tool
Rule: pick the team with the highest leverage V = p / E. Here p is the win probability and E is the expected share of the pool surviving if that team wins, computed from predicted shares.

| Split | Picker | Weeks | Mean win prob | Mean actual share of pick | Mean ex-ante value | Wins | Mean realized multiplier |
|---|---|---|---|---|---|---|---|
| 2024 | tool | 18 | 0.8188 | 22.6 | 1.0599 | 13 | 0.8834 |
| 2024 | chalk | 18 | 0.8204 | 23.4 | 1.0604 | 14 | 0.9801 |
| 2024 | oracle | 18 | 0.8117 | 16.5 | 1.0678 | 14 | 0.9860 |
| 2025 | tool | 11 | 0.8546 | 30.7 | 1.0494 | 10 | 1.2255 |
| 2025 | chalk | 11 | 0.8560 | 34.2 | 1.0467 | 11 | 1.3356 |
| 2025 | oracle | 11 | 0.8525 | 27.5 | 1.0554 | 10 | 1.2255 |

Tool − chalk in ex-ante value (computed with actual shares): 2024 −0.0005 [−0.0032, +0.0018], 2025 +0.0027 [+0.0000, +0.0081]. The tool picks the same team as chalk in 14 of 18 and 10 of 11 weeks.

**Reading:** the tool works as designed, but one-week leverage barely departs from picking the favourite. Among strong favourites the expected field survival E varies by only a few points, so win probability dominates V. Even with perfect knowledge of the shares (the oracle), the gain is about 0.006–0.008 in ex-ante value. Realized wins and multipliers over 11–18 weeks are dominated by a few upsets and shouldn't be read as skill.

## Tool v2: ranking by expected share of the pot (user decision, D4-07)
**Rule.** If you pick team i and a fraction F of the other N entries survive the week, you split the pot with N·F others, so your share is 1/(N·F + 1) if i wins and 0 if it loses. The tool ranks teams by the expected value of that share, summed exactly over every win/loss outcome of the week's games (2^14 = 16,384 outcomes for a 14-game week). F comes from the model's predicted shares. It's reported as a **pot multiple** = (N + 1) × expected share, where 1.0 is what an average entry gets. N = 1,000; the picks are identical for N = 100 to 100,000 on 2023.

**Difference from the v1 rule.** v1 used p ÷ E[F], the expected surviving field. v2 uses p × E[1/(N·F + 1)]. The difference matters because a popular favourite's loss makes F small, and 1/F rewards exactly those outcomes. v1 averaged them away.

### Worked example: 2023 Week 5 (a tuning week; `stage4_worked_example_2023_w5_*.csv`)
The week had 14 games and 16,384 outcomes. Predicted shares are what the tool sees before picks lock.

| Pot rank | Team | Opponent | Win prob (safest rank) | Predicted share | Field survival if this team wins | … if it loses | Pot multiple |
|---|---|---|---|---|---|---|---|
| 1 | **DET** | CAR | 0.7867 (2) | 23.6% | 0.8129 | 0.5770 | **1.0424** |
| 2 | MIA | NYG | 0.8465 (1) | 45.7% | 0.8328 | 0.3756 | 1.0361 |
| 3 | WAS | CHI | 0.6908 (3) | 5.9% | 0.7808 | 0.7219 | 0.9994 |
| 4 | BUF | JAX | 0.6854 (4) | 5.0% | 0.7781 | 0.7287 | 0.9978 |

MIA is the safest team (84.7%) and the model expects 45.7% of the pool on it. If MIA loses, only 37.6% of the pool is expected to survive.

**Picking DET, split by what MIA does:**

| Given DET wins and… | Probability | Expected field survival | Your pot multiple in that case | Contribution |
|---|---|---|---|---|
| MIA wins | 0.6660 | 0.8831 | 1.1352 | 0.7560 |
| MIA loses | 0.1208 | 0.4259 | **2.3717** | 0.2864 |
| total (DET wins) | 0.7867 | 0.8129 | 1.3250 | **1.0424** |

**Picking MIA, split by what DET does:**

| Given MIA wins and… | Probability | Expected field survival | Your pot multiple in that case | Contribution |
|---|---|---|---|---|
| DET wins | 0.6660 | 0.8831 | 1.1352 | 0.7560 |
| DET loses | 0.1805 | 0.6471 | 1.5518 | 0.2801 |
| total (MIA wins) | 0.8465 | 0.8328 | 1.2240 | **1.0361** |

**How to read it:**
- In the most likely case, both teams win (probability 0.666), and the two picks are worth exactly the same: 1.1352.
- The difference is in the upset cases. MIA survives more often (0.8465 vs 0.7867): a loss costs you everything.
- But when DET survives and MIA loses, almost half the pool is gone (field 0.43). Your share jumps to 2.37 times an average entry.
- When MIA survives and DET loses, only DET's 23.6% is gone (field 0.65), so your share rises only to 1.55.
- DET's bigger upside (0.2864 vs 0.2801) plus the shared common case (0.7560) beats MIA's extra safety: 1.0424 vs 1.0361.
- The v1 rule picked MIA (p ÷ E[F]: 1.0165 vs 0.9678), because averaging F hides the 2.37 case.

**What actually happened:**
- Both teams won, and 85.5% of the pool survived.
- The pool actually put 39.2% on DET, not the predicted 23.6%, while MIA got 42.4%. With the actual shares, DET's multiple is 0.9547 and MIA's is 1.0516, and the best pick would have been BUF.
- So the ranking is only as good as the share predictions. DET was a crowd pick the model under-predicted, the same pattern as the worst test errors above.

### Results
| Split | Pot tool − chalk, ex-ante pot multiple [95% CI] | Same pick as chalk | Wins: pot tool / chalk |
|---|---|---|---|
| 2023 (tuning) | +0.0490 [+0.0018, +0.1101] | 8 of 18 | 15 / 17 |
| 2024 (post-hoc) | +0.0071 [−0.0030, +0.0224] | 12 of 18 | 13 / 14 |
| 2025 W1–11 (post-hoc) | +0.0315 [+0.0062, +0.0580] | 7 of 11 | 10 / 11 |

"Ex-ante pot multiple" is the pick's expected pot multiple computed with the actual shares and the closing-line win probabilities.

**Post-hoc:** the v2 rule was chosen after the v1 test result had been seen. Its test numbers are reported for completeness but aren't a clean held-out test. The clean test of the tool is v1 (above).

**Caveat on wins:** the pot tool trades a little safety for a bigger share when favourites fall, so over 11–18 weeks it wins slightly less often. Realized results that short are dominated by a few upsets.

## Self-checks
- Test split hashes were verified on load (`load_split`), and the protocol hash was verified before loading.
- The refit models reproduced their 2023 scores (asserted).
- Game results come from the raw nflverse scores, are used only for evaluation, and are complete for every test row. A tie counts as a loss (assumption). The one test tie (2025 W4, GB at DAL) involves no pick: all three pickers took BUF that week. The tie only lowers that week's field survival by the GB and DAL pickers.
- Every test prediction is in `results/predictions/stage4_*.csv`.

## Risks and limits
- **Small test samples:** 18 and 11 weeks. The 2024 RMSE CI nearly touches 0.
- **No refit on 2023:** the model is two seasons past its newest training season for 2024 and three for 2025.
- **Timing assumption:** closing lines are treated as known when picks lock (D2b-03), so the tool assumes closing lines are available.
- **One-week scope:** the tool ignores future weeks. The real decision in a survivor pool is multi-week.

## What could improve this stage's score
- Refit on 2010–2023 for the final deployed model. It isn't allowed for this test under the agreed rules, but it would be the natural production setting.
- A multi-week recommendation, planning a path through the season and saving strong teams for later weeks.
- Model 2 (D3-08) if the top-3 error is judged too large: about 9 points on test.
