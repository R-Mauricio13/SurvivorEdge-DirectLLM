# Stage 2a review: cleaning

Code: `src/build_splits.py` (`clean`, `write_splits`, `load_split`), `src/pipeline.py` (`run_stage2a`).
Outputs: `results/tables/stage2a_*`, `results/figures/stage2a/cleaning_before_after.png`, `results/predictions/stage2a_tuning2023.csv`, split files and hashes in `data/processed/`, results-log rows `S2a-01`..`S2a-05`.

## How the rules are applied (set by the user after the first draft)
Order: **R3** on both raw files, then the join, then **R1**, then **R2**.

| Rule | Applied | Removes | Weeks |
|---|---|---|---|
| R3: 2025 W12–18 (projected shares) | before join, both files | 216 nflverse team rows (108 games), 0 Yahoo rows | 2025 W12–18 |
| R1: every playing team has a share and both moneylines, else drop the week | after join | 63 joined rows | 2011 W15, 2017 W4 |
| R2: [98, 102] window on the full Yahoo weekly total (byes included); rescale over the playing teams | window before removals, rescale after join | 0 weeks (Yahoo totals 99.6–101.6); 3 shares on teams with no game excluded from the rescale (1.8 points: NE 2020 W5 1.6, BUF and CIN 2022 W17 0.1 each), weeks kept | – |
| C4: drop weeks with a share on a team with no game | **rejected** (user keeps and rescales those weeks) | would drop 58 rows | 2020 W5, 2022 W17 |

Changes from the first draft:
- **R3** moved from the integrated table, where it removed 0 rows, to before the join. Stage 1's join loss on the nflverse side falls from 217 to 1 row (CLE 2011 W15).
- **R2's window** now uses the full Yahoo total instead of the joined total.

Neither change alters a single output byte: the integrated table, all four split files and their hashes are identical, and so are all scores.

## Training rows before and after (2010–2022)
| | no cleaning | all given rules |
|---|---|---|
| rows / weeks | 6,717 / 223 | 6,654 / 221 |
| null moneylines | 2 | 0 |
| weekly target total | 98.4–101.4, 170 weeks not 100 | exactly 100 |
| rows with \|moneyline\| ≥ 1000 | 74 | 74 |
| moneyline range | −5000 to +2173 | unchanged |
| target median / p99 / max | 0.2 / 45.8 / 77.4 | 0.2 / 46.2 / 77.6 |
| Spearman target vs team_ml | −0.859 | −0.860 |
| Pearson target vs team_ml | −0.551 | −0.550 |

No outliers were removed. The 74 rows with |moneyline| ≥ 1000 are real heavy favourites and underdogs, and the model needs them.

## Metrics (tuning 2023, 544 rows, 18 weeks)
| Step | Baseline variant | Baseline RMSE | New RMSE | Diff | New top-3 RMSE | New MAE |
|---|---|---|---|---|---|---|
| S2a-01 R1 alone | no cleaning | 6.3216 | 6.3220 | +0.0003 | 18.1268 | 3.2391 |
| S2a-02 R2 alone | no cleaning | 6.3216 | 6.3215 | −0.0001 | 18.1242 | 3.2384 |
| S2a-03 R3 alone | no cleaning | 6.3216 | 6.3216 | +0.0000 | 18.1248 | 3.2385 |
| S2a-04 all given rules | no cleaning | 6.3216 | 6.3218 | +0.0002 | 18.1262 | 3.2389 |
| S2a-05 C4 on top (rejected) | all given rules | 6.3218 | 6.3208 | −0.0011 | 18.1210 | 3.2378 |

"No cleaning" trains on the raw reported share. That's why it scores 6.3216, not Stage 1's 6.3215: Stage 1 trained on the rescaled share, which is the R2-only variant here.

## Why each delta is what it is
- **R1 (+0.0003):** it removes two weeks of otherwise valid training rows (61 of the 63 had complete data). Fewer rows, same model: a slightly different fit, slightly worse by chance. The rule matters for the target's definition, not for RMSE.
- **R2 (−0.0001):** no week leaves the window, and rescaling changes the training target by at most 1.6%. The model's predictions are rescaled to 100 anyway, so a near-constant scale change in the target barely moves them.
- **R3 (0):** it removes 216 nflverse rows before the join, but those weeks have no Yahoo shares, so they could never be joined or scored. Training and tuning rows are unchanged.
- **All given (+0.0002):** the sum of R1 and R2.
- **C4 (−0.0011, rejected):** in those two weeks, the rescale spreads the share Yahoo gave to non-games onto the teams that played. Dropping the weeks removes a slightly distorted target, but the gain is about 1/6000 of the RMSE, too small to tell from noise. You chose to keep and rescale those weeks.

## What could improve this stage's score
- Cleaning can't move the score much here, because evaluation rows are fixed and the cleaning only touches 4 training weeks. The remaining error is model error: top-3 RMSE of 18.1 against overall RMSE of 6.3.
- The levers are in 2b. The Spearman correlation (0.86) is far above the Pearson correlation (0.55), so the share is a strongly *monotone but nonlinear* function of the moneyline. Implied probability, de-vigging, a log target and within-week ranks/normalization all target that gap.

## Split files (written and hashed; test rows not inspected beyond counts)
| Split | Rows | Weeks | SHA-256 |
|---|---|---|---|
| train_2010_2022 | 6,654 | 221 | `a840a1a0975e65b17a2ff357e01a2cbe253d2f69ccc0b7a457daaddcb66dc4c1` |
| tune_2023 | 544 | 18 | `ad03bef8139a25ba79b06cb6576c530da65513ba00a3b7e6e01070cda4d3fce4` |
| test_2024 | 544 | 18 | `d042cf041eab9c9a90fd17ac3c59f6d2ef7a97503c9515fdb6c9b86fc6619bd4` |
| test_2025_w01_11 | 328 | 11 | `ec57ba84b142816859ee1e278b535d3245fe9d8978c6a79e25c393251ee5926b` |

Total: 8,070 rows. Hashes are unchanged from the first draft and are computed on LF line endings. A checkout on this Windows machine may convert the files to CRLF (D0-03), and `load_split` will then refuse them.
