# 2026 Weeks 1–9: prediction protocol (fixed before predicting)

The 2026 file came after the model was frozen, as the spec requires. It holds nflverse games only. **There are no Yahoo pick shares, so nothing can be scored yet (user: "predict only").** This protocol is hashed (`pipeline.PROTOCOL_2026_SHA256`), and `run_predict_2026` refuses to run if it changes.

## Inputs
- `data/raw/nflverse_2026_weeks_01_09.csv`, SHA-256 `ae5dd755f25e153a3ed07cb3c5796e9b39b111a9727476ff6fde1b6c34428a0d`: 136 games, 46 columns (same as the raw nflverse file).
- **Frozen model:** `results/final_model.json`, unchanged since commit `16397b0` (Stage 3). Its SHA-256 with LF line endings is `dc69e5af03470b5b0c25c28eb2288ef9c01a3d9db34a218f2918c93217b680b5`. It's a linear softmax with squared-error loss, alpha 0.01, half-life 2, no temperature, on win_prob, week_rank, win_logit_week_z, prior_share and prior_max_share.
- **Baseline:** the Stage 2c final (OLS on log(y + 0.1)), kept so 2026 can be scored against it later.
- Both models are fit on `train_2010_2022` only, exactly as in Stage 4. Nothing is refit or retuned.

## Rows
- One row per team per game (272 rows), built with `build_splits.games_to_team_rows` and the same franchise-code map.
- The cleaning rules that need Yahoo shares (R1's share condition, R2's window) can't apply. R1's moneyline condition is checked: every row must have both closing moneylines. R3 doesn't apply.
- Written to `data/processed/predict_2026_w01_09.csv` with its hash.

## Prior usage without 2026 shares
`prior_share` and `prior_max_share` need each team's earlier-week shares. Without Yahoo data, **each model uses its own predicted shares for earlier 2026 weeks**: predict Week 1, then use those predictions as Week 1's shares when building Week 2, and so on. This information is known before each week. Week 1 is exact (prior usage = 0 for everyone). The week being predicted never feeds its own features (the shift(1) lag; timing audit D2c-07).

The cost of this approximation is measured on 2023, 2024 and 2025 W1–11 by comparing, on the same rows, predictions that use the actual earlier-week shares with predictions that use the model's own recursive shares. This is a diagnostic only: no choice depends on it.

## Outputs
- `results/predictions/predict_2026_w01_09.csv`: pred_final and pred_baseline per team-week, each summing to 100 per week.
- Per-week summary: the most-picked team predicted, the recommendation tool's pick (expected pot share, pool of 1,000 other entries, no used-team constraint) and the safest team.
- Prediction-file SHA-256, recorded so the predictions are fixed before any 2026 shares are seen. When the shares exist, score with the same metrics and week-level CIs against the baseline, without changing anything.
