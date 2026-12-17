| step | applied | change | rmse_before | rmse_after | diff | features |
|---|---|---|---|---|---|---|
| 1 | S2c-05 | drop is_home | 5.7182 | 5.4021 | -0.3160 | win_prob, week_rank, gap_to_week_max, win_logit_week_z |
| 2 | S2c-06 | add prior usage (prior_share, prior_max_share) | 5.4021 | 5.1234 | -0.2787 | win_prob, week_rank, gap_to_week_max, win_logit_week_z, prior_share, prior_max_share |
| 3 | S2c-09 | add week number | 5.1234 | 4.9174 | -0.2060 | win_prob, week_rank, gap_to_week_max, win_logit_week_z, prior_share, prior_max_share, week_num |
| 4 | S2c-02 | drop gap_to_week_max | 4.9174 | 4.9140 | -0.0034 | win_prob, week_rank, win_logit_week_z, prior_share, prior_max_share, week_num |
