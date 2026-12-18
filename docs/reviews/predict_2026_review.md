# 2026 Weeks 1–9 review: frozen predictions, then scored

Code: `src/pipeline.py` (`run_predict_2026`, `build_rows_2026`, `predict_recursive`). Protocol: `docs/predict_2026_protocol.md`, hashed before predicting.
Outputs:
- `data/processed/predict_2026_w01_09.csv` (272 rows);
- `results/predictions/predict_2026_w01_09.csv` (pred_final, pred_baseline);
- `results/predictions/predict_2026_freeze.json` (all hashes);
- `results/tables/predict_2026_weekly_summary.csv`, `results/tables/predict_2026_prior_approximation_check.csv`;
- decisions D4-08, D4-09.

## The file
- `nflverse_2026_weeks_01_09.csv`, SHA-256 `ae5dd755…428a0d`: 136 games in Weeks 1–9 (16, 16, 16, 16, 15, 14, 14, 14, 15 per week), with the same 46 columns as the raw nflverse file.
- All 32 current team codes; no missing moneylines or scores.
- 7 neutral-site games; 1 Wednesday game (the opener).
- **No Yahoo pick shares**, so nothing can be scored (user: predict only).

## What was frozen
- **Model:** `final_model.json`, unchanged since Stage 3 (commit 16397b0). It differs from the committed file only by Windows line endings, and its LF-normalized SHA-256 matches.
- **Baseline:** the Stage 2c final, kept so 2026 can be scored against it later.
- **Fit:** both models fit on 2010–2022, exactly as in Stage 4.
- **Prediction file hash:** `d2b4c8ff4c2354dd0867b469467ed652e23e6c23e7bb01a66b01564cc5214c76`, recorded before any 2026 shares are seen.

## Prior usage without 2026 shares (D4-09)
Each model predicts Week 1 (where prior usage is 0, so it's exact), then uses its own Week 1 predictions as the Week 1 shares when building Week 2, and so on. The week being predicted never feeds its own features.

**What it costs,** measured on the same rows of 2023–2025 with predicted vs actual earlier-week shares (`predict_2026_prior_approximation_check.csv`; diagnostic only):

| Split | Final RMSE, actual prior | Final RMSE, predicted prior | Diff | Top-3 diff | MAE diff |
|---|---|---|---|---|---|
| 2023 | 3.8123 | 3.7150 | −0.0973 | +0.1352 | −0.0315 |
| 2024 | 3.6307 | 3.4735 | −0.1572 | −0.2942 | −0.0447 |
| 2025 W1–11 | 3.2976 | 3.2994 | +0.0018 | −0.0642 | +0.0073 |

No measurable cost: RMSE is slightly better in two seasons and unchanged in the third. One likely reason is that predicted shares are smoother than reported ones, so the cumulative-usage feature is less noisy. For the baseline the change is −0.097, +0.014 and +0.071.

## Predictions by week
Tool = the team with the highest expected share of the pot (pool of 1,000 other entries, no used-team constraint). "Pot" is the pot multiple, where 1.0 is an average entry's share.

| Week | Games | Predicted most-picked | Tool pick | Safest team |
|---|---|---|---|---|
| 1 | 16 | JAX (25.6%, win 0.791) | **LAC** (win 0.787, share 22.3%, pot 1.060) | JAX (win 0.791, share 25.6%, pot 1.051) |
| 2 | 16 | SF (35.2%, win 0.863) | **SF** (win 0.863, share 35.2%, pot 1.073) | SF (win 0.863, share 35.2%, pot 1.073) |
| 3 | 16 | KC (31.6%, win 0.822) | **SF** (win 0.766, share 8.2%, pot 1.072) | KC (win 0.822, share 31.6%, pot 1.053) |
| 4 | 16 | BAL (32.3%, win 0.852) | **BAL** (win 0.852, share 32.3%, pot 1.078) | BAL (win 0.852, share 32.3%, pot 1.078) |
| 5 | 15 | DAL (32.9%, win 0.808) | **JAX** (win 0.760, share 11.9%, pot 1.070) | DAL (win 0.808, share 32.9%, pot 1.042) |
| 6 | 14 | LA (36.8%, win 0.840) | **KC** (win 0.787, share 12.6%, pot 1.074) | LA (win 0.840, share 36.8%, pot 1.051) |
| 7 | 14 | HOU (38.6%, win 0.804) | **MIN** (win 0.734, share 14.0%, pot 1.067) | HOU (win 0.804, share 38.6%, pot 1.044) |
| 8 | 14 | CIN (39.4%, win 0.863) | **CIN** (win 0.863, share 39.4%, pot 1.066) | CIN (win 0.863, share 39.4%, pot 1.066) |
| 9 | 15 | SEA (18.1%, win 0.787) | **KC** (win 0.804, share 16.4%, pot 1.082) | KC (win 0.804, share 16.4%, pot 1.082) |

- **Where the tool agrees with the safest team:** Weeks 2, 4, 8 and 9.
- **Where it doesn't:** in the other weeks it picks a team that's somewhat less safe (0.73–0.79) but carries a much smaller predicted share (8–22%) over a crowd favourite (26–39%).
- **One week at a time:** the tool recommends SF in Weeks 2 and 3 and KC in Weeks 6 and 9. A real entrant can't reuse a team, which `--used` handles. For example, `python src/recommend.py 2026 3 --used SF,KC --pool-size 500` ranks Week 3 from the frozen predictions and skips SF and KC.

## Checks (`verify.py` group 6, all pass)
- The rows and predictions files match the hashes frozen in `predict_2026_freeze.json`.
- The 272 rows are exactly 2 per raw game, with unique (season, week, team).
- The 2026 files have no target column.
- Both prediction columns sum to 100 per week and are non-negative.

## When 2026 shares become available
Score `pred_final` against `pred_baseline` once, with RMSE, top-3 RMSE, MAE and week-level CIs, as in Stage 4, without changing the model or the predictions. Week 1 is a clean test of the model. Weeks 2–9 also test the recursive prior usage.

## Scored (Yahoo 2026 shares received after the predictions were frozen)
- **File:** `data/raw/yahoo_2026_weeks_01_09.csv`, SHA-256 `d4c0fbc0b9d10b25675d94b7f5bd80dc7b666b014f89082945766bed49c785e8`. It's byte-identical to the teammate repo's copy, as are the other three raw files.
- **Rows:** 288 Yahoo rows. 272 match a game, exactly the frozen prediction rows; 16 are bye teams at 0.0%. Weekly totals are 99.8–100.2, rescaled by R2. LAR and WSH map to LA and WAS.
- **Test split:** `data/processed/test_2026_w01_09.csv`, built with R1–R3. SHA-256 `cc3d21145a997dd6…` (the full value is in `results/results_log.csv`, S4-03).

**Pre-registered test (S4-03):** the frozen predictions, unchanged since commit `e7649ee`.

| Metric | Baseline (Stage 2c final) | Final model | Diff | 95% CI (weeks) |
|---|---|---|---|---|
| RMSE | 4.2889 | 3.2141 | −1.0748 | [−1.4627, −0.6124] |
| Top-3 RMSE | 12.2696 | 8.8213 | −3.4483 | [−4.7052, −1.9036] |
| MAE | 2.0912 | 1.5096 | −0.5816 | |

**Same models, prior usage from the actual earlier-week shares (S4-04):** RMSE 4.2204 → 3.2940 (−0.9264, CI [−1.3822, −0.3628]). The recursive version scored slightly better on 2026, as it did on 2023 and 2024 (D4-09).

**Every stage on the same 272 rows (S4-05..S4-08):** each stage's final model is refit on 2010–2022, and its logged 2023 RMSE is reproduced to 1e-9 first.

| Stage | 2026 RMSE | Change vs raw | 2023 RMSE |
|---|---|---|---|
| 1 Integration (raw baseline) | 6.5169 | +0.0000 | 6.3216 |
| 2a Cleaning | 6.5176 | +0.0007 | 6.3218 |
| 2b Transformation | 4.5675 | −1.9493 | 5.7182 |
| 2c Feature selection | 4.2204 | −2.2965 | 4.9140 |
| 3 Modeling (final) | 3.2940 | −3.2229 | 3.8123 |

**2026 compared with the other test sets:** the final model's 2026 RMSE (3.2141) is in line with 2024 (3.6307) and 2025 (3.2976). The gain over the baseline (−1.07) is the largest of the three test sets. Nothing was tuned on 2026.

**Tool on 2026** (frozen predictions, no team reused, pool of 1,000): the Week 1 pick, LAC, lost. LAC was also the most-picked team, at 31.9% of entries. The tool's picks for Weeks 2–5 and 7–9 won, and its Week 6 pick lost. See `showcase.tool_season_2026()`.
