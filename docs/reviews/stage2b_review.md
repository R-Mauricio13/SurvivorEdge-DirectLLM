# Stage 2b review: transformation

Code: `src/features.py` (`implied_prob`, `add_transformed`, `FEATURE_SETS`, `feature_profile`), `src/models.py` (`LinearModel`, `TARGET_TRANSFORMS`), `src/pipeline.py` (`run_stage2b`).
Outputs: `results/tables/stage2b_*`, `results/figures/stage2b/transformations_before_after.png`, `results/predictions/stage2b_tuning2023.csv`, results-log rows `S2b-01`..`S2b-08`.
Data: the hash-checked `train_2010_2022` (6,654 rows) and `tune_2023` (544 rows). The test splits weren't read.

**Baseline for every row:** OLS on `team_ml`, `opp_ml`, `is_home` with the untransformed target, trained 2010–2022. Predictions are clipped at 0 and rescaled to 100 per week. Tuning 2023 RMSE 6.3218, top-3 18.1262, MAE 3.2389.

## Proposed transformations and reasoning
| ID | Transformation | Why propose it | Alternative considered |
|---|---|---|---|
| T1 | moneyline → implied probability (with vig): −ML/(−ML+100) or 100/(ML+100) | American odds are discontinuous (nothing between −100 and +100) and unbounded (−5000); a probability is on one scale for every game | keep odds and rely on the model |
| T2 | de-vig: p = ip_team / (ip_team + ip_opp) | the two implied probabilities sum to about 1.025 (the margin) and are nearly collinear; one fair probability removes both problems | Shin or power de-vig (not measured) |
| T3 | logit(p) of the de-vigged probability | spreads the tails, so differences between 85% and 95% favourites count more | probit |
| T4 | within-week normalization: rank of the team's moneyline in its week and its within-week z-score | an entrant picks among *this week's* options, so standing relative to the week's other teams should matter beyond the absolute line | dividing by the week max |
| T5 | winsorize moneylines at ±1000 (65 training rows) | 80 raw moneylines have \|z\| > 3; OLS is sensitive to extreme inputs | drop those rows (rejected: they're real games) |
| T6 | log1p target | the target is right-skewed (skew 3.95, 28% zeros); a log makes errors multiplicative | square root |
| T7 | log(y + 0.1) target | as T6, but 0.1 is Yahoo's reporting resolution, so small shares aren't compressed into the +1 | other ε |

## Each transformation measured separately against the baseline (tuning 2023, 544 rows)
| Step | Transformation | Baseline RMSE | New RMSE | Diff | New top-3 RMSE (diff) | New MAE (diff) | Kept |
|---|---|---|---|---|---|---|---|
| S2b-01 | T1 implied probability | 6.3218 | 7.2850 | +0.9632 | 21.5336 (+3.4074) | 4.0789 (+0.8400) | N |
| S2b-02 | T2 de-vigged probability | 6.3218 | 6.5324 | +0.2106 | 18.9926 (+0.8665) | 3.3715 (+0.1325) | in final stack |
| S2b-03 | T3 logit of de-vigged probability | 6.3218 | 6.4614 | +0.1396 | 18.8164 (+0.6903) | 3.3521 (+0.1132) | N |
| S2b-04 | T4 within-week rank + z of moneyline | 6.3218 | **6.1980** | **−0.1238** | 17.5033 (−0.6229) | 3.1822 (−0.0567) | in final stack |
| S2b-05 | T5 winsorize at ±1000 | 6.3218 | 6.4981 | +0.1763 | 18.2341 (+0.1080) | 3.2584 (+0.0194) | N |
| S2b-06 | T6 log1p target | 6.3218 | 6.6772 | +0.3554 | 18.8534 (+0.7272) | 3.1177 (−0.1212) | N |
| S2b-07 | T7 log(y + 0.1) target | 6.3218 | 7.7105 | +1.3887 | 20.7620 (+2.6358) | 3.1656 (−0.0733) | in final stack |
| S2b-08 | best combination: T2 + T4 (on p: rank, gap to week max, z of logit) + T7 | 6.3218 | **5.7182** | **−0.6037** | 15.4842 (−2.6419) | 2.5998 (−0.6392) | Y (final 2b) |

The combination is chosen from the full grid (8 feature sets × 3 target transforms, all scored on the same rows): `stage2b_grid_tuning2023.csv`. Every week sums to 100 in all 24 models.

## Why each one helped or hurt
- **T1 (+0.96):** a linear model in a bounded probability can't reach the 30–70% shares of the top favourites, and the two probabilities are nearly collinear. Raw odds go further, probably because their very negative values for big favourites stretch the prediction upward. The baseline's max 2023 prediction is 31.3% against 57.6% actual; this explanation isn't tested directly.
- **T2 (+0.21):** better than T1 (one feature, no collinearity), but still linear in a bounded input, so still too flat at the top.
- **T3 (+0.14):** the logit stretches the tails, which helps a linear target a little more than p does. That reverses once the target is logged (6.0121 vs 5.7747 for p), so T3 isn't in the final combination.
- **T4 (−0.12):** the only transformation that helps on its own. The rank captures "the week's top option" whatever its absolute line, which matches how entrants choose. Top-3 RMSE improves most (−0.62).
- **T5 (+0.18):** capping flattens exactly the rows that matter most. The heaviest favourites are among the most-picked teams, so their extreme lines are signal, not noise. (The \|z\| > 3 count rises from 80 to 103 after capping only because the standard deviation shrinks.)
- **T6 / T7 (+0.36 / +1.39):** with raw odds as inputs, exponentiating a line through −5000 explodes for the heaviest favourite. The T7 model predicts up to 99.5% for one 2023 team and above 60% in 2 weeks. MAE still improves slightly, because the log fits the many near-zero shares better.
- **Combination (−0.60):** with a bounded input (T2), log(share) is close to linear in p (figure, panel 3). The exponential back-transform then produces the steep rise for top picks without blowing up. Within-week features (T4) add the "best option this week" effect. The pieces only work together.

## Before and after on the training rows
| Feature | Range | Skew | \|z\| > 3 | Pearson with target | Spearman | Pearson with log1p target |
|---|---|---|---|---|---|---|
| team_ml (raw) | −5000 to 2173 | −1.49 | 80 | −0.550 | −0.860 | −0.713 |
| team_ml_w (T5) | −1000 to 1000 | −0.25 | 103 | −0.554 | −0.860 | −0.738 |
| ml_week_z (T4) | −4.70 to 2.78 | −0.30 | 34 | −0.571 | −0.837 | −0.754 |
| team_ip (T1) | 0.044 to 0.980 | 0.01 | 0 | 0.530 | 0.860 | 0.750 |
| win_prob (T2) | 0.043 to 0.957 | 0.00 | 0 | 0.530 | 0.860 | 0.749 |
| win_logit (T3) | −3.10 to 3.10 | 0.00 | 6 | 0.542 | 0.860 | 0.749 |

- **Nulls:** 0 for every feature.
- **Target skew:** 3.95 untransformed, 1.60 under log1p, 0.86 under log(y + 0.1).
- **Overround:** median 1.025. One game is below 1 (`2020_01_LV_CAR`), kept.
- **Rank order is preserved:** Spearman stays at about 0.86 for every monotone transformation. The gains come from making the relationship linear for OLS.

## Caveats
- **Choosing on 2023:** the final combination was picked from 24 options scored on 2023 alone. log(y+0.1) and log1p are effectively tied on RMSE (5.7182 vs 5.7197); top-3 RMSE and MAE decide.
- **Collinear within-week features:** p, rank, gap and z overlap. Stage 2c tests which subset to keep.
- **Timing assumption:** within-week features treat every closing line of the week as known before the week starts, the same assumption as the given columns.

## What could improve this stage's score
- Shin or power de-vigging.
- Week-level features, e.g. how many strong favourites compete for picks (Stage 2c).
- A nonlinear model in Stage 3: top-3 RMSE (15.5) is still nearly 3× the overall RMSE (5.7).
