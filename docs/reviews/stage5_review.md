# Stage 5 review: verification

Code: `src/verify.py` (independent: imports nothing from `src/`), `src/pipeline.py` (`run_stage5`, which runs the checks and logs S5-01, S5-02).
Outputs:
- `results/tables/stage5_verification_checks.csv` (127 checks);
- `results/tables/stage5_recomputed_metrics.csv` (38 results-log rows);
- `results/tables/stage5_fresh_rebuild_comparison.csv` and `results/tables/stage5_fresh_rebuild_summary.csv`;
- results-log rows S5-01, S5-02; decisions D5-01..D5-05.

Spec requirement: an independent check of the final results. Recompute the metrics from the saved prediction files in a separate script, check the split hashes, confirm weekly sums equal 100, re-run the notebook from scratch, and confirm the numbers match.

## How it's independent
- **Its own metric code:** `verify.py` doesn't import `evaluate.py`, `models.py` or `pipeline.py`. RMSE, top-3 RMSE (the three largest actual shares per week, ties broken by team code) and MAE are re-implemented from their definitions.
- **Saved files only:** it reads the split CSVs, the raw CSVs, the prediction CSVs, the results log and `final_model.json`.
- **Its own copy of the expected hashes:** the Stage 2a split hashes are written into `verify.py` as constants, and also compared with `split_manifest.csv`.

## Results: 127 of 127 checks pass
| Group | Checks | What is checked |
|---|---|---|
| 1 Hashes | 11/11 | SHA-256 of the 4 split files = Stage 2a hashes and = manifest; the 3 raw files' hashes (including 2026) |
| 2 Split contents | 33/33 | the 10 agreed columns in order; rows/weeks 6,654/221, 544/18, 544/18, 328/11 (total 8,070); no nulls; unique (season, week, team); both teams of every game with mirrored moneylines; target sums to 100 per week; no 2025 W12–18 (R3); 2011 W15 and 2017 W4 absent (R1); seasons per split; no old franchise codes |
| 3 Predictions | 28/28 | each of 7 prediction files has exactly its split's rows and target; every prediction column (60 in total) sums to 100 per week (max deviation ≤ 1e-6); no negative shares |
| 4 Metrics | 38/38 | every results-log row (S1-01 … S5-02) recomputed from saved predictions: baseline, new and diff for RMSE, top-3 RMSE and MAE all match the log; largest absolute difference 7.1e-15 |
| 5 Final model | 6/6 | `final_model.json` 2023 scores = recomputed; Stage 3 final = row S3-08; Stage 4 test table = recomputed |
| 6 2026 predictions | 11/11 | rows and predictions files = hashes frozen in `predict_2026_freeze.json`; 2 rows per raw game, unique keys, no target column; both prediction columns sum to 100 per week and are non-negative |

**Headline rows, recomputed independently:**

| Row | Rows | Baseline RMSE | New RMSE | Diff | New top-3 RMSE | New MAE |
|---|---|---|---|---|---|---|
| S1-01 | 544 | 6.3263 | 6.3215 | −0.0048 | 18.1242 | 3.2384 |
| S2a-04 | 544 | 6.3216 | 6.3218 | +0.0002 | 18.1262 | 3.2389 |
| S2b-08 | 544 | 6.3218 | 5.7182 | −0.6037 | 15.4842 | 2.5998 |
| S2c-10 | 544 | 5.7182 | 4.9140 | −0.8042 | 13.4206 | 2.2890 |
| S3-08 | 544 | 4.9140 | 3.8123 | −1.1017 | 10.0411 | 1.6931 |
| S4-01 / S5-01 (test 2024) | 544 | 4.0295 | 3.6307 | −0.3988 | 9.0760 | 1.6493 |
| S4-02 / S5-02 (test 2025 W1–11) | 328 | 4.0071 | 3.2976 | −0.7095 | 9.2136 | 1.4890 |

## Fresh rebuild from the raw files
`python src/verify.py --fresh` (also an opt-in cell in the notebook) works as follows:
1. Copies the repo to a temporary folder.
2. Deletes every generated output: the 4 split files and manifest, the results log, `final_model.json`, and all tables, predictions and figures.
3. Runs the notebook top to bottom and compares what it rebuilt with the current files.

**Result:** the notebook ran in 38 s with 0 cell errors. **85 of 85 rebuilt files match**, including the 2026 rows, predictions and freeze file.
- **Split files:** byte-identical, with the same SHA-256 as fixed in Stage 2a.
- **CSV tables and predictions:** numbers equal within 1e-9.
- **`final_model.json`:** identical.
- **Checks 1–5** all pass on the rebuilt folder.

Tolerances and exclusions, stated:
- **Training times** (columns `train_seconds`, `grid_train_seconds`, `fit_seconds`, and "trained in x s" inside notes) vary run to run and are ignored.
- **Stage 5's own report tables** aren't compared: they're the verifier's output, not pipeline results.
- **S5 notes:** the S5-01 and S5-02 notes no longer quote a check count. A fresh run checks two fewer rows (S5 isn't logged yet when the checks run), which made the count depend on state.
- **CSV round trip:** one 2023 target value loses its last digit when pandas writes a CSV (29.870129870129876 → 29.87012987012988, a difference of 3.6e-15), so target equality uses 1e-12. Metric agreement uses 1e-9; the observed maximum is 7.1e-15.

## Changes made in this stage
- **Every logged step now has saved predictions** (D5-02). Before, S2c-11, S3-01..07 and S3-09 had none, so they couldn't be recomputed from a file. Stages 2c and 3 now save them, and re-running changed no logged number.
- **Tool command line takes `--pool-size`** (D5-04), as the spec's "given a pool size and the teams an entrant has already used" requires.

## Not verified
- **A run on Google Colab itself** (D5-05). The fresh rebuild ran locally (Windows, Python 3.13, the pinned versions in `requirements.txt`). The notebook's setup cell clones `main`, which won't have this work until the stage branches are merged and pushed. After merging: open the badge, Run All, and run `verify.run_fresh()`.
- **The bootstrap CIs** were not recomputed independently. They come from the pipeline's own resampling code, and a re-implementation would draw different random samples.

## What could improve this stage
- A CI job (e.g. GitHub Actions) that runs `python src/verify.py --fresh` on every push.
- `.gitattributes` with `*.csv -text`, so a Windows checkout can't rewrite line endings in the split files and break their hashes. This was declined earlier (Stage 2a); `load_split` refuses a mismatched file instead.
