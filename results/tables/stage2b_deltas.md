| step_id | change | baseline | new | baseline_rmse | new_rmse | diff_rmse | baseline_top3_rmse | new_top3_rmse | diff_top3_rmse | baseline_mae | new_mae | diff_mae | eval_rows | eval_weeks | kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S2b-01 | T1 moneylines -> implied win probabilities (with vig) | raw / none | implied / none | 6.3218 | 7.2850 | +0.9632 | 18.1262 | 21.5336 | +3.4074 | 3.2389 | 4.0789 | +0.8400 | 544 | 18 | N |
| S2b-02 | T2 moneylines -> one de-vigged win probability (sides sum to 1) | raw / none | devig / none | 6.3218 | 6.5324 | +0.2106 | 18.1262 | 18.9926 | +0.8665 | 3.2389 | 3.3715 | +0.1325 | 544 | 18 | in final stack |
| S2b-03 | T3 moneylines -> logit of the de-vigged win probability | raw / none | devig_logit / none | 6.3218 | 6.4614 | +0.1396 | 18.1262 | 18.8164 | +0.6903 | 3.2389 | 3.3521 | +0.1132 | 544 | 18 | N |
| S2b-04 | T4 within-week normalization: add moneyline rank in week and within-week z-score | raw / none | raw_plus_ml_within_week / none | 6.3218 | 6.1980 | -0.1238 | 18.1262 | 17.5033 | -0.6229 | 3.2389 | 3.1822 | -0.0567 | 544 | 18 | in final stack |
| S2b-05 | T5 winsorize moneylines at +/-1000 | raw / none | raw_winsorized / none | 6.3218 | 6.4981 | +0.1763 | 18.1262 | 18.2341 | +0.1080 | 3.2389 | 3.2584 | +0.0194 | 544 | 18 | N |
| S2b-06 | T6 log1p target | raw / none | raw / log1p | 6.3218 | 6.6772 | +0.3554 | 18.1262 | 18.8534 | +0.7272 | 3.2389 | 3.1177 | -0.1212 | 544 | 18 | N |
| S2b-07 | T7 log(y + 0.1) target | raw / none | raw / log_eps0.1 | 6.3218 | 7.7105 | +1.3887 | 18.1262 | 20.7620 | +2.6358 | 3.2389 | 3.1656 | -0.0733 | 544 | 18 | in final stack |
| S2b-08 | Best combination on 2023: within_week features, log_eps0.1 target | raw / none | within_week / log_eps0.1 | 6.3218 | 5.7182 | -0.6037 | 18.1262 | 15.4842 | -2.6419 | 3.2389 | 2.5998 | -0.6392 | 544 | 18 | Y (final 2b) |
