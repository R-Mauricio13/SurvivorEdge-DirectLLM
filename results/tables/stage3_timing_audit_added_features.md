| feature | information_used | latest_information | lag | max_change_when_later_weeks_scrambled | max_change_when_own_week_share_scrambled | verdict | role |
|---|---|---|---|---|---|---|---|
| is_early_week | schedule (weekday) | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| early_x_week_rank | schedule x closing lines of the same week | same week | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| early_x_win_logit_week_z | schedule x closing lines of the same week | same week | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| week_top_prob | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| control_unlagged_cumsum | Yahoo shares weeks 1..w (includes the week predicted) | week w itself | NOT lagged (positive control) | 0.0000 | 39.0487 | FAIL: lag or drop | positive control (must FAIL) |
| control_season_total | Yahoo shares of the whole season | end of season | NOT lagged (positive control) | 63.0608 | 39.0487 | FAIL: lag or drop | positive control (must FAIL) |
