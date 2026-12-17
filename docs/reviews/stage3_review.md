# Stage 3 review: modeling

Code: `src/models.py` (`SoftmaxShareModel` with optional temperature, `RidgeLogModel`, `TreeLogModel`, `recency_weights`), `src/evaluate.py` (`bootstrap_diff_ci`), `src/features.py` (`add_weekday_interactions`), `src/pipeline.py` (`run_stage3`, `SOFTMAX_GRID`).
Outputs: `results/tables/stage3_*`, `results/figures/stage3/modeling.png`, `results/predictions/stage3_tuning2023.csv`, `results/final_model.json`, results-log rows `S3-01`..`S3-09`, decisions `D3-01`..`D3-09`.
Data: hash-checked `train_2010_2022` (fit) and `tune_2023` (every choice). The test splits weren't read.

## How every comparison is reported
- **Baseline:** the Stage 2c final, OLS on log(y + 0.1) with `win_prob, week_rank, win_logit_week_z, prior_share, prior_max_share, week_num`. It's refit in `run_stage3`, which asserts it reproduces **4.9140 / 13.4206 / 2.2890** (RMSE / top-3 RMSE / MAE).
- **Rows:** the same 544 rows and 18 weeks of 2023 for every comparison; diff = new − baseline.
- **95% CI:** a week-level bootstrap, resampling the 18 weeks with replacement 2,000 times (seed 0) and recomputing each diff. Whole weeks are resampled, so the sum-to-100 dependence within a week is kept.
- **Configs tried:** the number of settings scored on 2023 before picking the best.
- **Training time:** the chosen config's fit time on 2010–2022. Grid time is the sum over all configs tried. Times are from a local run and vary slightly between runs.

## Models (user decision: prioritize the sum-to-100 structure)
- **Model 1, implemented:** the linear softmax share model. Each team's share is 100 × exp(score) ÷ the week's sum of exp(score), with score = x·b, optionally multiplied by a week temperature exp(g · week_top_prob_std). Every week sums to 100 by construction. Analytic gradients agree with finite differences (relative error 6e-7 for squared error, 3e-8 for cross-entropy, with the temperature on).
- **Models 2 (softmax gradient-boosted trees) and 3 (neural softmax): rejected for now** (D3-08):
  - model 1 already gives most of the gain;
  - tuning many configs on 18 weeks of 2023 risks overfitting;
  - Run All must stay fast on Colab.
  - Revisit model 2 only if model 1 leaves a large top-3 error.

## Every comparison vs the Stage 2c final (2023)
| ID | Change | Configs | Train s | Baseline RMSE | New RMSE | Diff [95% CI] | Baseline top-3 | New top-3 | Diff [95% CI] | Baseline MAE | New MAE | Diff [95% CI] | Kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S3-01 | ridge penalty on the OLS | 4 | <0.01 | 4.9140 | 4.9140 | +0.0000 [−0.0009, +0.0011] | 13.4206 | 13.4212 | +0.0006 [−0.0022, +0.0038] | 2.2890 | 2.2893 | +0.0002 [−0.0001, +0.0007] | N |
| S3-02 | recency weights on the OLS | 4 | <0.01 | 4.9140 | 4.8227 | −0.0913 [−0.1224, −0.0549] | 13.4206 | 13.1765 | −0.2441 [−0.3284, −0.1524] | 2.2890 | 2.2623 | −0.0268 [−0.0424, −0.0097] | N (idea kept in model 1) |
| S3-03 | weekday interaction on the OLS | 1 | <0.01 | 4.9140 | 4.9203 | +0.0063 [−0.0081, +0.0204] | 13.4206 | 13.4498 | +0.0292 [−0.0094, +0.0627] | 2.2890 | 2.2902 | +0.0012 [−0.0109, +0.0127] | N |
| S3-04 | gradient boosting, rescaled | 8 | ~1.8 | 4.9140 | 4.6449 | −0.2691 [−0.9153, +0.1967] | 13.4206 | 11.9945 | −1.4261 [−3.4452, +0.1344] | 2.2890 | 1.9016 | −0.3874 [−0.6205, −0.1688] | N |
| S3-05 | random forest, rescaled | 4 | ~0.4 | 4.9140 | 4.7504 | −0.1636 [−0.8243, +0.3247] | 13.4206 | 12.3051 | −1.1155 [−3.1159, +0.4951] | 2.2890 | 1.9623 | −0.3268 [−0.5721, −0.1013] | N |
| S3-06 | softmax, cross-entropy, untuned | 1 | ~0.01 | 4.9140 | 4.1382 | −0.7758 [−1.2160, −0.4178] | 13.4206 | 10.7957 | −2.6249 [−4.0869, −1.4277] | 2.2890 | 1.7769 | −0.5121 [−0.6804, −0.3584] | N |
| S3-07 | softmax, squared error, untuned | 1 | ~0.01 | 4.9140 | 4.0024 | −0.9116 [−1.3597, −0.5426] | 13.4206 | 10.3494 | −3.0712 [−4.5038, −1.9105] | 2.2890 | 1.7184 | −0.5707 [−0.7412, −0.4088] | N |
| **S3-08** | **model 1 grid, no temperature** | 60 | ~0.01 (grid ~0.4) | 4.9140 | **3.8123** | **−1.1017 [−1.4788, −0.7679]** | 13.4206 | 10.0411 | −3.3795 [−4.5508, −2.3903] | 2.2890 | 1.6931 | −0.5959 [−0.7583, −0.4457] | **Y (final)** |
| S3-09 | model 1 grid, with temperature | 60 | ~0.01 (grid ~0.5) | 4.9140 | 3.8178 | −1.0962 [−1.5434, −0.7445] | 13.4206 | 10.0510 | −3.3696 [−4.8048, −2.2864] | 2.2890 | 1.7035 | −0.5856 [−0.7662, −0.4234] | N |

**Final setting:** squared-error loss, alpha 0.01, half-life 2, no temperature (`results/final_model.json`).

**Coefficients** (standardized features): win_prob 1.394, week_rank −0.831, win_logit_week_z 0.248, prior_share −0.757, prior_max_share 0.065.

## Model 1 grid (120 configs, `stage3_model1_grid_ranked.csv`)
- The ten best are all squared-error loss with half-life 2 or 3, spanning 3.8123–3.8509.
- Median config: 4.0042 RMSE; worst: 7.2133 (cross-entropy, alpha 1, half-life 2, with temperature).
- **Temperature, at the final setting:** RMSE +0.0055, 95% CI [−0.1037, +0.0871]; top-3 CI [−0.3357, +0.2626]. No measurable effect, so it's rejected (D3-04).
- **Overfitting check:** the choice among the top configs is within noise. Every config in the top ten is inside the final model's CI, so the exact alpha and half-life shouldn't be over-read.
- **Half-life 2 is at the edge of the grid** (D3-05). A shorter half-life wasn't tested.

## Season-by-season check of the final setting
Both the baseline and the final setting are fit on seasons < s and scored on season s. The CI is the week bootstrap within s.

| Season | Baseline RMSE | Final RMSE | Diff [95% CI] | Baseline top-3 | Final top-3 | Diff [95% CI] | MAE diff [95% CI] |
|---|---|---|---|---|---|---|---|
| 2014 | 5.7359 | 4.4760 | −1.2599 [−2.0900, −0.4510] | 16.6113 | 11.8131 | −4.7981 [−7.3296, −2.1096] | −0.6262 [−0.9333, −0.3390] |
| 2015 | 4.6580 | 5.3020 | +0.6440 [−0.1647, +1.4282] | 12.7760 | 11.9844 | −0.7916 [−2.5387, +0.9873] | −0.0658 [−0.3610, +0.2374] |
| 2016 | 6.4055 | 5.6027 | −0.8028 [−1.2102, −0.4597] | 18.4372 | 15.6000 | −2.8372 [−4.1202, −1.7831] | −0.5548 [−0.7323, −0.3946] |
| 2017 | 6.1047 | 5.4505 | −0.6542 [−1.3051, +0.0403] | 17.6290 | 14.6984 | −2.9305 [−4.9505, −0.7869] | −0.4451 [−0.7029, −0.1922] |
| 2018 | 4.7399 | 4.2586 | −0.4812 [−1.1562, +0.1451] | 13.2818 | 11.4595 | −1.8223 [−3.8717, +0.1295] | −0.3504 [−0.5596, −0.1538] |
| 2019 | 5.2415 | 3.9384 | −1.3031 [−2.0400, −0.5931] | 15.2448 | 10.8829 | −4.3619 [−6.6382, −1.9497] | −0.5973 [−0.8900, −0.3140] |
| 2020 | 5.3119 | 4.5014 | −0.8105 [−1.4550, −0.2083] | 15.3667 | 12.4555 | −2.9113 [−4.8502, −1.1280] | −0.4571 [−0.7310, −0.1832] |
| 2021 | 4.5562 | 3.8787 | −0.6775 [−0.9537, −0.3903] | 12.7695 | 10.4137 | −2.3558 [−3.1968, −1.5972] | −0.4981 [−0.6237, −0.3726] |
| 2022 | 5.1021 | 4.7238 | −0.3782 [−0.7789, −0.0080] | 13.9767 | 11.7798 | −2.1968 [−3.5054, −1.0692] | −0.3207 [−0.4638, −0.1788] |
| 2023 | 4.9140 | 3.8123 | −1.1017 [−1.4788, −0.7679] | 13.4206 | 10.0411 | −3.3795 [−4.5508, −2.3903] | −0.5959 [−0.7583, −0.4457] |

- RMSE is better in 9 of 10 seasons; the CI excludes 0 in 7 (all except 2015, 2017 and 2018).
- Top-3 RMSE is better in all 10 seasons.
- 2015 is worse on RMSE (+0.64), but its CI includes 0.

## Self-checks
- The baseline reproduces Stage 2c exactly (asserted). The no-temperature path reproduces the earlier softmax result (3.8695 at alpha 0.01, half-life 4).
- Every config of every model gives weeks summing to 100 (`weeks_not_100` = 0 in `stage3_grid_tuning2023.csv`).
- Timing audit: `week_top_prob` (temperature) and the weekday features pass, and both leaky controls are caught.
- Recency weights are measured from the newest season in each fit. For the 2023 tuning fit that's 2022, as before; in the season-by-season check it's s − 1. This fixes an earlier version that always measured from 2022 and so over-shrank the early-season fits.

## Risks
- **Top-3 error remains large:** 10.04 is 2.6 times the overall RMSE, and the model still under-predicts the biggest pick concentrations (right panel of `modeling.png`). This is the trigger the user set for revisiting model 2.
- **Recency extrapolation:** half-life 2 relies heavily on recent seasons. Stage 4 refits on 2010–2022 as the rules require, so 2024 is two seasons and 2025 three seasons past the newest training season.
- **One tuning season:** 120 configs were scored on one season of 18 weeks. The season-by-season check uses earlier seasons as extra evidence that the family and recency choice generalize.

## What could improve this stage's score
- Model 2 (softmax boosted trees) if the user judges the top-3 error large.
- Popularity features for public teams (a team's lagged historical share), which the linear score can use directly.
- A weekday level shift inside the softmax, instead of a slope: entrants may avoid early-locking games regardless of strength.
