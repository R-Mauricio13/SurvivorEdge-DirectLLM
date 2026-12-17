| feature | information_used | latest_information | lag | max_change_when_later_weeks_scrambled | max_change_when_own_week_share_scrambled | verdict | role |
|---|---|---|---|---|---|---|---|
| win_prob | own game's two closing moneylines | same week (own kickoff) | none needed: given column | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| week_rank | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| gap_to_week_max | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| win_logit_week_z | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| is_home | schedule | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| prior_share | Yahoo shares of the team in weeks 1..w-1 of the season | end of week w-1 | lagged 1 week (shift(1), then cumulative sum) | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| prior_max_share | Yahoo shares of the team in weeks 1..w-1 of the season | end of week w-1 | lagged 1 week (shift(1), then cumulative max) | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| is_divisional | schedule | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| is_neutral | schedule | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| is_thursday | schedule | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| is_primetime | schedule | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| week_n_strong_favs | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| week_top_prob | closing win prob of every game that week | same week (last kickoff of the week) | none: same week, not later-in-season | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| week_num | calendar | before the season | none needed | 0.0000 | 0.0000 | pass: no later-in-season information | model candidate |
| control_unlagged_cumsum | Yahoo shares weeks 1..w (includes the week predicted) | week w itself | NOT lagged (positive control) | 0.0000 | 55.7295 | FAIL: lag or drop | positive control (must FAIL) |
| control_season_total | Yahoo shares of the whole season | end of season | NOT lagged (positive control) | 73.0660 | 55.7295 | FAIL: lag or drop | positive control (must FAIL) |
