# SurvivorEdge

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/R-Mauricio13/SurvivorEdge-DirectLLM/blob/main/notebooks/survivoredge_pipeline.ipynb)

Predicts the percentage of NFL survivor-pool entries that pick each team each regular-season week (Yahoo's reported pick %, rescaled so each week sums to 100), plus a one-week pick recommendation tool built on top.

## Layout
- `data/raw/`: the two raw files (nflverse games, Yahoo pick shares)
- `data/processed/`: integrated table, split files and hashes
- `src/`: `discovery.py`, `build_splits.py`, `features.py`, `models.py`, `evaluate.py`, `recommend.py`, `verify.py`, `pipeline.py`, `showcase.py`
- `notebooks/survivoredge_pipeline.ipynb`: Colab showcase (badge above); each stage scored on 2026 Weeks 1–9, about 10 s
- `notebooks/survivoredge_full_pipeline.ipynb`: the full pipeline, rebuilding every stage from the raw files with every comparison and figure (about 1 min)
- `results/`: `results_log.md`, `decisions_log.md`, `tables/`, `figures/`, `predictions/`
- `docs/reviews/`: one review per stage

## Running
Open the notebook in Colab with the badge and choose Run all. On Colab it uses Colab's preinstalled packages, which reproduce every result.
Locally: `pip install -r requirements.txt`, then `python src/pipeline.py` (all stages) or `python src/pipeline.py 3 4` (chosen stages).

**Recommendation tool:** `python src/recommend.py 2024 5 --used KC,BUF --pool-size 1000` ranks that week's teams by expected share of the pot and recommends the best unused team.

**Verification:** `python src/verify.py` checks split hashes, split contents and weekly sums, and recomputes every results-log row from the saved predictions. `python src/verify.py --fresh` also rebuilds everything from the raw files in a temporary folder and compares the result.

## Results (tuning on 2023; test scored once)
| Split | Baseline (Stage 2c final) RMSE | Final RMSE | Diff | Final top-3 RMSE | Final MAE |
|---|---|---|---|---|---|
| tune 2023 | 4.9140 | 3.8123 | −1.1017 | 10.0411 | 1.6931 |
| test 2024 | 4.0295 | 3.6307 | −0.3988 | 9.0760 | 1.6493 |
| test 2025 W1–11 | 4.0071 | 3.2976 | −0.7095 | 9.2136 | 1.4890 |
| test 2026 W1–9 (frozen before the shares existed) | 4.2889 | 3.2141 | −1.0748 | 8.8213 | 1.5096 |

**2026 Weeks 1–9:** predictions were frozen and hashed before the Yahoo shares existed (`results/predictions/predict_2026_freeze.json`), then scored once when the shares arrived (`results/tables/stage4_test_2026.csv`; `docs/reviews/predict_2026_review.md`). By stage on the same 272 rows: raw baseline 6.5169, cleaning 6.5176, transformation 4.5675, feature selection 4.2204, final model 3.2940 (`stage4_test_2026_by_stage.csv`).

The final model is a linear softmax share model (each week sums to 100 by construction); see `results/final_model.json` and `docs/reviews/`.

## Status
| Stage | Status |
|---|---|
| 0 Data discovery | done |
| 1 Data integration | done |
| 2a Cleaning (splits written and hashed) | done |
| 2b Transformation | done |
| 2c Feature selection | done |
| 3 Modeling | done |
| 4 Testing (held-out 2024, 2025 W1-11; recommendation tool) | done |
| 5 Verification | in review |
