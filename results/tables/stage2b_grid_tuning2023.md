| feature_set | columns | target_transform | rmse | top3_rmse | mae | rows | weeks | weeks_not_100 |
|---|---|---|---|---|---|---|---|---|
| raw | team_ml, opp_ml, is_home | none | 6.3218 | 18.1262 | 3.2389 | 544 | 18 | 0 |
| raw | team_ml, opp_ml, is_home | log1p | 6.6772 | 18.8534 | 3.1177 | 544 | 18 | 0 |
| raw | team_ml, opp_ml, is_home | log_eps0.1 | 7.7105 | 20.7620 | 3.1656 | 544 | 18 | 0 |
| raw_winsorized | team_ml_w, opp_ml_w, is_home | none | 6.4981 | 18.2341 | 3.2584 | 544 | 18 | 0 |
| raw_winsorized | team_ml_w, opp_ml_w, is_home | log1p | 6.9529 | 18.0879 | 3.1081 | 544 | 18 | 0 |
| raw_winsorized | team_ml_w, opp_ml_w, is_home | log_eps0.1 | 8.4910 | 21.2975 | 3.2214 | 544 | 18 | 0 |
| raw_plus_ml_within_week | team_ml, opp_ml, is_home, ml_week_rank, ml_week_z | none | 6.1980 | 17.5033 | 3.1822 | 544 | 18 | 0 |
| raw_plus_ml_within_week | team_ml, opp_ml, is_home, ml_week_rank, ml_week_z | log1p | 6.0287 | 16.8611 | 2.8591 | 544 | 18 | 0 |
| raw_plus_ml_within_week | team_ml, opp_ml, is_home, ml_week_rank, ml_week_z | log_eps0.1 | 6.4988 | 17.5105 | 2.7411 | 544 | 18 | 0 |
| implied | team_ip, opp_ip, is_home | none | 7.2850 | 21.5336 | 4.0789 | 544 | 18 | 0 |
| implied | team_ip, opp_ip, is_home | log1p | 6.4439 | 18.9199 | 3.3830 | 544 | 18 | 0 |
| implied | team_ip, opp_ip, is_home | log_eps0.1 | 5.8434 | 16.1817 | 2.7890 | 544 | 18 | 0 |
| devig | win_prob, is_home | none | 6.5324 | 18.9926 | 3.3715 | 544 | 18 | 0 |
| devig | win_prob, is_home | log1p | 6.0540 | 17.4218 | 3.0345 | 544 | 18 | 0 |
| devig | win_prob, is_home | log_eps0.1 | 5.7747 | 15.8254 | 2.7070 | 544 | 18 | 0 |
| devig_logit | win_logit, is_home | none | 6.4614 | 18.8164 | 3.3521 | 544 | 18 | 0 |
| devig_logit | win_logit, is_home | log1p | 5.9527 | 17.0576 | 2.9913 | 544 | 18 | 0 |
| devig_logit | win_logit, is_home | log_eps0.1 | 6.0121 | 16.2245 | 2.7043 | 544 | 18 | 0 |
| within_week | win_prob, week_rank, gap_to_week_max, win_logit_week_z, is_home | none | 6.1378 | 17.7400 | 3.2516 | 544 | 18 | 0 |
| within_week | win_prob, week_rank, gap_to_week_max, win_logit_week_z, is_home | log1p | 5.7197 | 16.2695 | 2.8779 | 544 | 18 | 0 |
| within_week | win_prob, week_rank, gap_to_week_max, win_logit_week_z, is_home | log_eps0.1 | 5.7182 | 15.4842 | 2.5998 | 544 | 18 | 0 |
| devig_logit_within_week | win_logit, week_rank, gap_to_week_max, win_logit_week_z, is_home | none | 6.1836 | 17.8933 | 3.2720 | 544 | 18 | 0 |
| devig_logit_within_week | win_logit, week_rank, gap_to_week_max, win_logit_week_z, is_home | log1p | 5.7267 | 16.2904 | 2.8802 | 544 | 18 | 0 |
| devig_logit_within_week | win_logit, week_rank, gap_to_week_max, win_logit_week_z, is_home | log_eps0.1 | 5.7369 | 15.5053 | 2.5787 | 544 | 18 | 0 |
