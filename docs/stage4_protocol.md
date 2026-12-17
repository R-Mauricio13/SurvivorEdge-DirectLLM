# Stage 4 test protocol (fixed before the test splits are read)

`run_stage4` checks this file's SHA-256 against the value recorded in `src/pipeline.py` (`PROTOCOL_SHA256`) before it loads a test split. Any change to this protocol after that point shows up as a hash mismatch.

## Data
- Test splits: `test_2024` (544 rows, 18 weeks) and `test_2025_w01_11` (328 rows, 11 weeks), loaded with `load_split`, which refuses a file whose SHA-256 differs from the hash recorded in Stage 2a.
- Each split is scored once and reported on its own. Nothing is tuned on them.

## Models (both fit on `train_2010_2022` only)
- **Final:** the Stage 3 spec in `results/final_model.json`: linear softmax, squared-error loss, alpha 0.01, recency half-life 2, no temperature; features win_prob, week_rank, win_logit_week_z, prior_share, prior_max_share.
- **Baseline:** the Stage 2c final, OLS on log(y + 0.1) with win_prob, week_rank, win_logit_week_z, prior_share, prior_max_share, week_num.
- **Sanity check before testing:** the refit models must reproduce their 2023 scores (final 3.8123, baseline 4.9140).

## Metrics
- RMSE (primary), top-3 RMSE and MAE in percentage points: baseline / new / diff (new − baseline) on the same rows.
- Week-level bootstrap 95% CI of each diff: 2,000 resamples of the split's weeks, seed 0.
- Weekly sums of predictions are checked to be 100.
- Per-week RMSE for both models.

## Recommendation tool (`src/recommend.py`)
- **Rule:** pick the team with the highest leverage V = p / E. Here p is the de-vigged win probability and E is the expected share of the pool surviving if that team wins (that team's pickers survive, its opponent's pickers lose, other games are independent), computed from the model's predicted shares.
- **One-week tool:** no used-team constraint in the evaluation.
- **Comparison pickers:**
  - chalk: the highest win probability;
  - oracle: the same leverage rule with actual shares (unknowable before lock; an upper reference).
- **Measures per week:**
  - ex-ante value: V of the pick computed with actual shares;
  - won: game result from the raw nflverse scores; a tie counts as a loss;
  - realized multiplier: won ÷ the actual share of the pool whose team won.
- **Reported:** means per picker; tool − chalk difference in ex-ante value with a week-level bootstrap 95% CI; weeks where tool and chalk pick the same team.
- Results are used only for evaluation, never as inputs.
