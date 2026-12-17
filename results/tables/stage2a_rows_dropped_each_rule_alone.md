| rule | description | applied | nflverse_team_rows_removed | yahoo_rows_removed | joined_rows_dropped | weeks_dropped | weeks | note |
|---|---|---|---|---|---|---|---|---|
| R1 | keep only weeks where every playing team has a share and both moneylines | after join | 0 | 0 | 63 | 2 | 2011 W15; 2017 W4 |  |
| R2 | window [98, 102] on the full Yahoo weekly total; rescale over playing teams to 100 | after join | 0 | 0 | 0 | 0 |  | Yahoo weekly totals 99.6-101.6; 3 shares on teams with no game excluded before rescaling (1.8 points in 2020 W5; 2022 W17); those weeks kept |
| R3 | drop projected-share weeks 2025 W12-18 from both files before the join | before join (both files) | 216 | 0 | 0 | 7 | 2025 W12; 2025 W13; 2025 W14; 2025 W15; 2025 W16; 2025 W17; 2025 W18 | 108 nflverse games; Yahoo file has no rows in these weeks |
| C4 | drop weeks with a nonzero Yahoo share on a team with no game (rejected) | after join | 0 | 0 | 58 | 2 | 2020 W5; 2022 W17 |  |
