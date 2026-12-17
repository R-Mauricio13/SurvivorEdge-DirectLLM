# SurvivorEdge

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/R-Mauricio13/SurvivorEdge-DirectLLM/blob/main/notebooks/survivoredge_pipeline.ipynb)

Predicts the percentage of NFL survivor-pool entries that pick each team each regular-season week (Yahoo's reported pick %, rescaled so each week sums to 100), plus a one-week pick recommendation tool built on top.

## Layout
- `data/raw/`: the two raw files (nflverse games, Yahoo pick shares)
- `data/processed/`: integrated table, split files and hashes
- `src/`: `discovery.py`, `build_splits.py`, `features.py`, `models.py`, `evaluate.py`, `pipeline.py` (more added by stage)
- `notebooks/survivoredge_pipeline.ipynb`: Colab demo, one section per stage
- `results/`: `results_log.md`, `decisions_log.md`, `tables/`, `figures/`, `predictions/`
- `docs/reviews/`: one review per stage

## Running
Open the notebook in Colab with the badge, run the setup cell, then any stage section.
Locally: `pip install -r requirements.txt`, then `python src/pipeline.py`.

## Status
| Stage | Status |
|---|---|
| 0 Data discovery | done |
| 1 Data integration | done |
| 2a Cleaning (splits written and hashed) | done |
| 2b Transformation | done |
| 2c Feature selection | done |
| 3 Modeling | done |
| 4 Testing (held-out 2024, 2025 W1-11; recommendation tool) | in review |
