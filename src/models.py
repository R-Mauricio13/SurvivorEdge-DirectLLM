"""Models. Every model outputs a continuous share per team-week, normalized
so each week sums to 100 (see evaluate.normalize_week)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import TARGET, normalize_week


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """The raw columns of the team-week table, untransformed (Stage 2b
    measures transformations against this)."""
    return pd.DataFrame({
        "team_ml": df["team_closing_moneyline"],
        "opp_ml": df["opponent_closing_moneyline"],
        "is_home": (df["side"] == "home").astype(float),
    }, index=df.index)


class BaselineOLS:
    """Ordinary least squares: share ~ intercept + team_ml + opp_ml + is_home.
    Fit on training rows with no null feature; predictions are clipped at 0
    and rescaled so each week sums to 100."""

    name = "OLS on raw moneylines + home flag"

    def __init__(self, features=raw_features):
        self.features = features
        self.coef_: np.ndarray | None = None
        self.columns_: list[str] = []
        self.n_fit_rows_ = 0
        self.n_dropped_null_ = 0

    def fit(self, df: pd.DataFrame, target: str = TARGET) -> "BaselineOLS":
        X = self.features(df)
        ok = X.notna().all(axis=1) & df[target].notna()
        self.n_fit_rows_, self.n_dropped_null_ = int(ok.sum()), int((~ok).sum())
        self.columns_ = list(X.columns)
        A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy(float)])
        self.coef_, *_ = np.linalg.lstsq(A, df.loc[ok, target].to_numpy(float), rcond=None)
        return self

    def predict_raw(self, df: pd.DataFrame) -> pd.Series:
        X = self.features(df)
        A = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
        return pd.Series(A @ self.coef_, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        tmp = df[["season", "week"]].copy()
        tmp["raw"] = self.predict_raw(df)
        return normalize_week(tmp, "raw")

    def coefficients(self) -> pd.Series:
        return pd.Series(self.coef_, index=["intercept"] + self.columns_)
