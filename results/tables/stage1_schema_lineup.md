| nflverse column | Yahoo column | team-week column | how |
|---|---|---|---|
| season | season | season (int64) | join key; no change |
| week | week | week (int64) | join key; no change |
| game_id | - | game_id (object) | kept as nflverse wrote it (historical codes, e.g. 2015_01_..._STL) |
| home_team / away_team | team | team (object) | reshaped: 1 game -> 2 rows; then franchise map; join key |
| away_team / home_team | - | opponent (object) | the other side of the same game; franchise map |
| (which column the team came from) | - | side (home/away) | nominal label; Neutral games keep it |
| location | - | location (Home/Neutral) | carried for the 60 Neutral games |
| home_moneyline / away_moneyline | - | team_closing_moneyline (float64) | the team's own side |
| away_moneyline / home_moneyline | - | opponent_closing_moneyline (float64) | the opponent's side |
| - | yahoo_pick_pct | yahoo_pick_pct (float64) | no change |
| - | - | normalized_pick_pct | target: yahoo_pick_pct rescaled to 100 per week |
| (other 38 nflverse columns) | - | - | not carried (scores etc. are post-game) |
