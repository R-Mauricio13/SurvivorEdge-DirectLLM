# Decisions log

One row per LLM (Claude) recommendation: the recommendation, the evidence checked, and the outcome.
Status "pending" means the user has not yet reviewed it.

| id | stage | recommendation | evidence checked | outcome | why |
|---|---|---|---|---|---|
| D0-01 | 0 | Profile with a claim-by-claim script (`src/discovery.py`) instead of an auto-profiling library (ydata-profiling) | `results/tables/stage0_*`; notebook Section 1.0 runs in seconds | accepted | user asked to run profiling before accepting the description |
| D0-02 | 0 | Copy both raw CSVs into `data/raw/` so Colab loads them from the repo | SHA-256 nflverse `2183baf57f2170e341517043ebbfd4a823cbad2d980757888dba328db0ccb89a`, Yahoo `70819f14b0eecaa637bc67d25361243e7bdf5c2780dc5f3b14a839448711b379` | accepted | user approved the commit |
| D0-03 | 0 | Add `.gitattributes` (`*.csv -text`) so split-file hashes are identical on Windows and Colab | `git add` warned LF->CRLF for the CSVs on this machine | rejected | user: "Skip it". Mitigation: split hashes will note the line endings they were computed on |
| D1-01 | 1 | Claude proposed mapping only Yahoo `LAR->LA`, `WSH->WAS` onto nflverse's season-specific codes | `stage1_code_audit_checks.csv`: after the franchise map both files have exactly 32 codes every season, no (season, franchise) has two raw codes, no raw code maps to two franchises; `stage1_code_audit_relocated_franchises.csv` shows each code per season in both files; the franchise-map join has the identical 8,133 (season, week, game_id, side) rows and identical 2023 RMSE | changed by user | user chose to map every code in both files to the current franchise code (`OAK->LV`, `SD->LAC`, `STL->LA`, `LAR->LA`, `WSH->WAS`) so each franchise keeps one code across seasons; same join, and enables franchise-level features later |
| D1-02 | 1 | Inner join on (season, week, team); every unmatched row written with a reason | `stage1_unmatched_rows.csv`: 160 Yahoo-only, 217 nflverse-only, both row identities hold | pending | rows without a game cannot have moneylines; rows without a share cannot be scored |
| D1-03 | 1 | Baseline model for all data-prep comparisons: OLS of `normalized_pick_pct` on raw `team_ml`, `opp_ml`, `is_home`; clip at 0 and rescale each week to 100 | runs in <1 s; weekly sums 100 in all 18 eval weeks; opp_ml coefficient has the "wrong" sign (-0.0118), a sign of misspecification for Stage 2b | pending | simplest regression on the given columns, so Stage 2b transformations are measured against untransformed inputs |
| D1-04 | 1 | Score Stage 1 variants on the same rows: the reconciled 2023 rows (544 rows, 18 weeks) | `stage1_metrics.csv`, rows = 544 for both | pending | rules require same evaluation rows; tuning season only |
| D1-05 | 1 | Target `normalized_pick_pct` computed over the joined rows of each week | weeks 2020 W5 (98.4%) and 2022 W17 (99.7%) lose share in the join | pending | open question for 2a: keep, rescale or drop these weeks |
