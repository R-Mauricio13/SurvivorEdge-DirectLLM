# Results log

One row per data-preparation step or model change. RMSE, top-3 RMSE and MAE are in percentage points on the named evaluation rows; diff = new - baseline (negative is an improvement). Source of truth: results_log.csv (written by src/evaluate.py).

| step_id | stage | change | eval_set | eval_rows | baseline_rmse | new_rmse | diff_rmse | baseline_top3_rmse | new_top3_rmse | diff_top3_rmse | baseline_mae | new_mae | diff_mae | kept | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1-01 | 1 integration | Map all team codes to current franchise codes in both files (OAK->LV, SD->LAC, STL/LAR->LA, WSH->WAS) before join | tuning 2023 | 544 | 6.3263 | 6.3215 | -0.0048 | 18.1446 | 18.1242 | -0.0204 | 3.2422 | 3.2384 | -0.0038 | Y | baseline model OLS on raw moneylines + home flag; trained 2010-2022 |
