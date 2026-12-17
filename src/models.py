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


# Target transformations: (forward, inverse). Predictions are inverted, clipped
# at 0 and rescaled to 100 per week, as for every model.
TARGET_TRANSFORMS = {
    "none": (lambda y: y, lambda z: z),
    "log1p": (np.log1p, np.expm1),
    "log_eps0.1": (lambda y: np.log(y + 0.1), lambda z: np.exp(z) - 0.1),
}


class LinearModel:
    """OLS on chosen columns of features.add_transformed(), with an optional
    target transformation. LinearModel(FEATURE_SETS['raw'], 'none') is exactly
    the Stage 1 baseline."""

    def __init__(self, columns: list[str], target_transform: str = "none"):
        self.columns = list(columns)
        self.target_transform = target_transform
        self.coef_ = None
        self.n_fit_rows_ = 0

    @property
    def name(self) -> str:
        return f"OLS[{', '.join(self.columns)}] target={self.target_transform}"

    def fit(self, df: pd.DataFrame, target: str = TARGET) -> "LinearModel":
        fwd, _ = TARGET_TRANSFORMS[self.target_transform]
        X = df[self.columns].astype(float)
        ok = X.notna().all(axis=1) & df[target].notna()
        self.n_fit_rows_ = int(ok.sum())
        A = np.column_stack([np.ones(ok.sum()), X[ok].to_numpy()])
        self.coef_, *_ = np.linalg.lstsq(A, fwd(df.loc[ok, target].to_numpy(float)), rcond=None)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        _, inv = TARGET_TRANSFORMS[self.target_transform]
        A = np.column_stack([np.ones(len(df)), df[self.columns].to_numpy(float)])
        tmp = df[["season", "week"]].copy()
        tmp["raw"] = inv(A @ self.coef_)
        return normalize_week(tmp, "raw")

    def coefficients(self) -> pd.Series:
        return pd.Series(self.coef_, index=["intercept"] + self.columns)
