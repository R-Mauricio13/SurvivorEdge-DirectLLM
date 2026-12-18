| stage | what | raw_baseline_rmse | stage_rmse | change_vs_raw | top3_rmse | mae | rows | weeks | tune_2023_rmse |
|---|---|---|---|---|---|---|---|---|---|
| 1 Integration (raw baseline) | OLS on raw moneylines + home flag; codes reconciled; no cleaning rules | 6.5169 | 6.5169 | 0.0000 | 19.0025 | 3.3343 | 272 | 9 | 6.3216 |
| 2a Cleaning | same model, trained on the cleaned split (R1+R2+R3) | 6.5169 | 6.5176 | 0.0007 | 19.0053 | 3.3349 | 272 | 9 | 6.3218 |
| 2b Transformation | de-vigged win probability, within-week rank/gap/z, log(y + 0.1) target | 6.5169 | 4.5675 | -1.9493 | 13.1014 | 2.2377 | 272 | 9 | 5.7182 |
| 2c Feature selection | adds prior pick share (earlier weeks, same season) and drops weak features | 6.5169 | 4.2204 | -2.2965 | 12.1051 | 2.0627 | 272 | 9 | 4.9140 |
| 3 Modeling (final model) | linear softmax share model (each week sums to 100 by construction) | 6.5169 | 3.2940 | -3.2229 | 9.2162 | 1.5050 | 272 | 9 | 3.8123 |
