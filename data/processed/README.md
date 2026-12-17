# Processed data

Built by `src/build_splits.py` from `data/raw/` (run `python src/pipeline.py`).

| File | What |
|---|---|
| `integrated_team_weeks.csv` | Stage 1: one row per team per game, joined to Yahoo shares (8,133 rows), franchise codes plus raw codes |
| `train_2010_2022.csv` | training split (6,654 rows, 221 weeks) |
| `tune_2023.csv` | tuning split (544 rows, 18 weeks) |
| `test_2024.csv` | test split (544 rows, 18 weeks) |
| `test_2025_w01_11.csv` | test split (328 rows, 11 weeks) |
| `split_hashes.json`, `split_manifest.csv` | SHA-256 of each split file (LF line endings) |

Split columns: `season, week, game_id, team, opponent, side, team_closing_moneyline, opponent_closing_moneyline, yahoo_pick_pct, normalized_pick_pct`.
`team`/`opponent` are current franchise codes (`OAK->LV`, `SD->LAC`, `STL/LAR->LA`, `WSH->WAS`); `game_id` keeps nflverse's original codes.
Neutral-site games keep nominal home/away in `side`; join `game_id` to the raw nflverse `location` column to identify them.

## Cleaning rules and how they are applied
Order: R3 on both raw files, then the Stage 1 join, then R1, then R2.
- **R3 (before the join, both files):** drop 2025 weeks 12–18 (projected shares). Removes 216 nflverse team rows (108 games) and 0 Yahoo rows; the Yahoo file stops at 2025 week 11.
- **R1:** keep only weeks where every team that played (per nflverse) has a reported share and both closing moneylines; otherwise drop the whole week. Drops 2011 W15 (no CLE share) and 2017 W4 (no CHI–GB moneylines), 63 rows.
- **R2:** check the [98, 102] window on the full reported Yahoo total of each week, bye-team rows included, before any row is removed. Drop weeks outside the window (none: totals are 99.6–101.6). After the join, rescale each kept week to 100 over the teams that played (`normalized_pick_pct`). A share Yahoo reported for a team with no game is dropped and the week kept: NE 2020 W5 (1.6%), BUF and CIN 2022 W17 (0.1% each).
- **C4 (rejected):** dropping the weeks with such shares. The user chose to keep and rescale them.

Result: 8,070 rows = 6,654 + 544 + 544 + 328.
