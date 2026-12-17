| variant | train_rows_fit | train_rows_null_ml | rmse | top3_rmse | mae | rows | weeks |
|---|---|---|---|---|---|---|---|
| baseline: join on raw codes | 6601 | 2 | 6.3263 | 18.1446 | 3.2422 | 544 | 18 |
| earlier proposal: Yahoo LAR->LA, WSH->WAS only | 6715 | 2 | 6.3215 | 18.1242 | 3.2384 | 544 | 18 |
| new: all codes -> current franchise code, both files | 6715 | 2 | 6.3215 | 18.1242 | 3.2384 | 544 | 18 |
