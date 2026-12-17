# Stage 2c review: feature selection

Code: `src/features.py` (`add_game_context`, `add_prior_usage`, `add_week_level`, `add_all_features`, `vif`), `src/pipeline.py` (`run_stage2c`, `stability_by_season`).
Outputs: `results/tables/stage2c_*`, `results/figures/stage2c/feature_selection.png`, `results/predictions/stage2c_tuning2023.csv`, results-log rows `S2c-01`..`S2c-10`.
Data: the hash-checked `train_2010_2022` and `tune_2023`, plus the raw files for schedule context and earlier-week Yahoo shares. The test splits weren't read.

**Baseline for every row:** the Stage 2b final model, OLS with log(y + 0.1) target on `win_prob, week_rank, gap_to_week_max, win_logit_week_z, is_home`. 2023 RMSE 5.7182, top-3 15.4842, MAE 2.5998.

## Candidate features (all known before the week's games)
| Group | Features | Reasoning |
|---|---|---|
| prior usage | `prior_share` (sum of the team's share in earlier weeks of the season), `prior_max_share` | survivors can't reuse a team; a team heavily picked earlier has fewer entrants able to pick it now |
| game context | `is_divisional`, `is_neutral`, `is_thursday`, `is_primetime` (raw nflverse schedule, joined on `game_id`) | entrants often avoid divisional games and early-locking Thursday games |
| week competition | `week_n_strong_favs` (win prob ≥ 0.70), `week_top_prob` | the more strong options a week offers, the more picks spread out |
| week number | `week_num` | pool behaviour changes through the season |

Profiles: 0 nulls for every feature. `prior_share` ranges 0–147 (median 10.8). Correlation with the log1p target is 0.145 for `prior_share` and below 0.05 for every context and week-level feature.

**Collinearity (VIF, training):**
- **2b set:** `win_prob` 54.8, `win_logit_week_z` 45.0, `week_rank` 20.8, `gap_to_week_max` 16.2.
- **2c final:** `win_prob` 41.3, `win_logit_week_z` 45.1, `week_rank` 20.9, `prior_share` 6.2, `prior_max_share` 5.2, `week_num` 1.5.

## Timing rule: no later-in-season information unless lagged to the previous week
Every candidate feature is classified by the latest information it uses, then tested (`features.timing_audit`, run first in `run_stage2c`, which refuses to continue if a candidate fails). There are 22 cutoffs (every week of 2023 W1–17, plus 2011 W14, 2015 W8, 2017 W3, 2020 W4, 2022 W16), with two tests per cutoff:
- **Future test:** scramble all data after the cutoff week (moneylines, Yahoo shares, schedule, later seasons) and recompute everything. Features in weeks ≤ cutoff must not change.
- **Own-share test:** scramble the Yahoo shares of the cutoff week itself. That week's features must not change.

| Feature | Latest information used | Lag | Future test max change | Own-share test max change | Verdict |
|---|---|---|---|---|---|
| prior_share | Yahoo shares weeks 1..w−1 | shift(1) per team-season, then cumulative sum | 0 | 0 | pass |
| prior_max_share | Yahoo shares weeks 1..w−1 | shift(1) per team-season, then cumulative max | 0 | 0 | pass |
| win_prob | own game's closing lines | given column | 0 | 0 | pass |
| week_rank, gap_to_week_max, win_logit_week_z, week_n_strong_favs, week_top_prob | closing lines of the same week's games | same week, not later in the season | 0 | 0 | pass |
| is_home, is_divisional, is_neutral, is_thursday, is_primetime, week_num | schedule / calendar | known before the season | 0 | 0 | pass |
| *control: cumulative share incl. this week* | week w's own share | not lagged | 0 | **55.7** | caught |
| *control: season total share* | whole season | not lagged | **73.1** | **55.7** | caught |

**Lag, row by row (KC 2017, `stage2c_lag_example_KC_2017.csv`):** the week-5 prior share of 5.305 = 0.100 + 0.998 + 1.702 + 2.505 (weeks 1–4). Week 4 comes from the raw Yahoo file even though R1 dropped 2017 W4 from the split. KC's own week-5 share (2.200) isn't included.

Nothing needed dropping. Prior usage was already lagged, but it was computed as cumsum − current share. It's now an explicit shift(1) then cumulative sum, so the lag is visible in the code. Scores are unchanged.

## Weekday check of the same-week timing assumption
We use information available before the week's picks lock, with closing lines treated as known for the whole week. That's exactly what the given closing-moneyline columns already assume (D2b-03). The assumption only bites for early-week games: Thursday and Saturday picks lock before most of the week's other lines close.

Check: `weekday` is joined from raw nflverse by `game_id`. The 2c final is scored with and without its within-week features (`week_rank`, `win_logit_week_z`). Predictions are made for whole weeks (still summing to 100), then scored by group.

| 2023 rows | Rows | RMSE without | RMSE with | Diff | Top-3 RMSE without → with | MAE without → with |
|---|---|---|---|---|---|---|
| Sunday/Monday | 488 | 5.1052 | 5.0276 | −0.0776 | 14.29 → 13.93 | 2.431 → 2.321 |
| Thursday/Saturday | 54 | 3.4933 | 3.7352 | **+0.2419** | 6.38 → 6.66 | 1.960 → 1.956 |
| Friday (1 game) | 2 | 4.5908 | 4.8784 | +0.2875 | – | 3.246 → 3.450 |
| all | 544 | 4.9668 | 4.9140 | −0.0528 | 13.75 → 13.42 | 2.387 → 2.289 |

A pooled diagnostic (train on seasons < s, score s, 2014–2023) points the same way: Sun/Mon −0.1098 (4,696 rows), Thu/Sat +0.1648 (472 rows).

**Does the timing assumption matter?** Not for the score. If the within-week features were exploiting lines that aren't yet available when early-week picks lock, they would help Thursday/Saturday rows most. They do the opposite: the whole gain comes from Sunday/Monday rows, and they add error on Thursday/Saturday rows. Removing them costs +0.0528 overall (results-log S2c-11), so they stay. The Thursday/Saturday penalty suggests early-week games behave differently, and a weekday interaction is a Stage 3 candidate.

## One change each vs the 2b final (tuning 2023, 544 rows)
| Step | Change | Baseline RMSE | New RMSE | Diff | New top-3 (diff) | New MAE (diff) | Kept |
|---|---|---|---|---|---|---|---|
| S2c-01 | drop win_logit_week_z | 5.7182 | 5.7791 | +0.0610 | 15.9320 (+0.4478) | 2.7256 (+0.1258) | N |
| S2c-02 | drop gap_to_week_max | 5.7182 | 5.7132 | −0.0049 | 15.4756 (−0.0087) | 2.6005 (+0.0007) | Y |
| S2c-03 | drop week_rank | 5.7182 | 5.7600 | +0.0419 | 15.5534 (+0.0692) | 2.5928 (−0.0069) | N |
| S2c-04 | drop win_prob | 5.7182 | 5.7288 | +0.0106 | 15.4861 (+0.0019) | 2.5734 (−0.0263) | N |
| S2c-05 | drop is_home | 5.7182 | 5.4021 | −0.3160 | 14.6155 (−0.8687) | 2.4703 (−0.1295) | Y |
| S2c-06 | add prior usage | 5.7182 | 5.4068 | −0.3113 | 14.6868 (−0.7974) | 2.4782 (−0.1215) | Y |
| S2c-07 | add game context | 5.7182 | 5.7722 | +0.0540 | 15.5690 (+0.0848) | 2.6047 (+0.0050) | N |
| S2c-08 | add week competition | 5.7182 | 5.7150 | −0.0032 | 15.4772 (−0.0070) | 2.5993 (−0.0004) | N |
| S2c-09 | add week number | 5.7182 | 5.7152 | −0.0030 | 15.4784 (−0.0058) | 2.5992 (−0.0006) | Y |
| **S2c-10** | **greedy combination** | 5.7182 | **4.9140** | **−0.8042** | **13.4206** (−2.0636) | **2.2890** (−0.3108) | Y (final 2c) |

**Greedy path on 2023:** drop is_home (5.4021) → add prior usage (5.1234) → add week number (4.9174) → drop gap_to_week_max (4.9140). Then stop: no remaining change lowers RMSE.

**Final features:** `win_prob, week_rank, win_logit_week_z, prior_share, prior_max_share, week_num`, log(y + 0.1) target.
Coefficients: win_prob +3.645, week_rank −0.017, win_logit_week_z +0.710, prior_share −0.0041, prior_max_share −0.0054, week_num +0.0217, intercept −2.129.

## Why each delta
- **Drop is_home (−0.32):** in training, home teams are picked less than their win probability implies (coefficient −0.39 in 2b). In 2023 that penalty is gone: the 2b model under-predicts home teams (mean log-residual +0.12) and over-predicts away teams (−0.10). The expanding-window check shows the effect fading. Dropping the flag hurt 2015–2017 but helped every season from 2018 to 2023.
- **Add prior usage (−0.31):** the most direct survivor-pool effect. Every point of earlier share costs about 0.4–0.5% of the predicted share (multiplicative). It improves all 10 seasons.
- **Add week number (−0.003 alone, −0.21 after prior usage):** alone it carries nothing. With prior usage in the model, it corrects for prior share mechanically growing through the season. It improves all 10 seasons in that context.
- **Drop gap_to_week_max (−0.005):** redundant with week rank and the z-score (VIF 16), so it's essentially neutral; kept out for parsimony.
- **Dropping p, rank or z (+0.01 to +0.06):** each carries some unique information despite high VIF.
- **Game context (+0.05):** no detectable signal once win probability is known. Adding 4 features only adds variance.
- **Week competition (−0.003):** too small to matter. The within-week z and rank already describe the slate.

## Stability check (diagnostic; the decision itself uses 2023 only)
Train on all seasons before s, score season s, s = 2014–2023. The training seasons and 2023 are used; the test splits are not.

| Change | Seasons improved | Mean diff | 2023 diff |
|---|---|---|---|
| drop is_home | 7 / 10 | −0.0926 | −0.3160 |
| add prior usage | 10 / 10 | −0.2307 | −0.2787 |
| add week number | 10 / 10 | −0.1101 | −0.2060 |
| drop gap_to_week_max | 7 / 10 | −0.0007 | −0.0034 |

## Caveats
- **Greedy search on 2023:** the 2023 gain (−0.80) is larger than the average gain across seasons. The selection is likely somewhat flattered on 2023, so expect less on the test years.
- **How prior usage is computed:** it uses the raw Yahoo shares, rescaled over all Yahoo rows of each week, including bye rows. Weeks dropped by R1 (2011 W15, 2017 W4) still count toward later weeks' prior usage because they're in the raw file.

## What could improve this stage's score
- **Better availability measures:** a survivor-adjusted version of prior usage, i.e. share of *surviving* entrants who used the team, would need elimination estimates from earlier results (available before the week).
- **Time-varying effects:** the home effect shows behaviour changes over seasons. Recency weighting, or season interactions, are Stage 3 candidates.
- **Nonlinear models (Stage 3):** they could capture interactions such as prior usage × win probability.
