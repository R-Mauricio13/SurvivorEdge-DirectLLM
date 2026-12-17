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


# ====================================================================== Stage 3
# All Stage 3 models predict a continuous share for every team-week and return
# shares that sum to 100 per week. None is a classifier.

from scipy.optimize import minimize

LOG_EPS = 0.1


def recency_weights(season: pd.Series, half_life: float | None, last: int | None = None) -> np.ndarray:
    """Weight 1 for the latest season in the data being fitted (2022 for the
    tuning fit; s-1 in the season-by-season check), halving every `half_life` seasons."""
    if not half_life:
        return np.ones(len(season))
    s = season.to_numpy(float)
    return 0.5 ** (((s.max() if last is None else last) - s) / half_life)


class _Scaler:
    def fit(self, X: np.ndarray):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd


class RidgeLogModel:
    """Linear model on log(y + 0.1) with optional L2 penalty (on standardized
    features, intercept unpenalized) and recency weights. alpha=0, half_life=None
    reproduces LinearModel(cols, 'log_eps0.1') exactly."""

    def __init__(self, columns, alpha: float = 0.0, half_life: float | None = None):
        self.columns, self.alpha, self.half_life = list(columns), alpha, half_life

    @property
    def name(self):
        return f"RidgeLog(alpha={self.alpha}, half_life={self.half_life})"

    def fit(self, df, target=TARGET):
        X = df[self.columns].to_numpy(float)
        self.sc = _Scaler().fit(X)
        A = np.column_stack([np.ones(len(X)), self.sc(X)])
        y = np.log(df[target].to_numpy(float) + LOG_EPS)
        w = recency_weights(df["season"], self.half_life)
        P = self.alpha * np.eye(A.shape[1])
        P[0, 0] = 0.0
        self.coef_ = np.linalg.solve(A.T @ (A * w[:, None]) + P, A.T @ (w * y))
        return self

    def predict(self, df):
        A = np.column_stack([np.ones(len(df)), self.sc(df[self.columns].to_numpy(float))])
        tmp = df[["season", "week"]].copy()
        tmp["raw"] = np.exp(A @ self.coef_) - LOG_EPS
        return normalize_week(tmp, "raw")


class SoftmaxShareModel:
    """Share regression with the weekly constraint built in:
        score_i = (x_i . b) * tau_w,   tau_w = exp(g * t_w)   (temperature, optional)
        share_i = 100 * exp(score_i) / sum over the same week of exp(score_j)
    t_w is a standardized week-level feature (e.g. week_top_prob): g > 0 makes picks
    more concentrated in weeks where t_w is high. Without a temperature, tau_w = 1.
    Fitted by minimizing either the squared error of the shares (loss='se', what RMSE
    scores) or the cross-entropy between actual and predicted share distributions
    (loss='ce'), with an L2 penalty alpha on standardized coefficients (b and g) and
    optional recency weights. Targets and output are continuous shares: regression."""

    def __init__(self, columns, loss: str = "se", alpha: float = 0.0, half_life: float | None = None,
                 temperature: str | None = None):
        self.columns, self.loss, self.alpha, self.half_life = list(columns), loss, alpha, half_life
        self.temperature = temperature

    @property
    def name(self):
        return (f"Softmax(loss={self.loss}, alpha={self.alpha}, half_life={self.half_life}, "
                f"temperature={self.temperature})")

    @staticmethod
    def _week_ids(df):
        return df.groupby(["season", "week"], sort=False).ngroup().to_numpy()

    @staticmethod
    def _shares(Z, wid, nweeks):
        Z = Z - np.bincount(wid, weights=Z, minlength=nweeks)[wid] / np.bincount(wid, minlength=nweeks)[wid]
        e = np.exp(Z)
        return 100 * e / np.bincount(wid, weights=e, minlength=nweeks)[wid]

    def _design(self, df):
        Xs = self.sc(df[self.columns].to_numpy(float))
        t = ((df[self.temperature].to_numpy(float) - self.t_mu) / self.t_sd) if self.temperature else np.zeros(len(df))
        return Xs, t

    def _loss_grad(self, theta, Xs, t, y, wid, nw, w):
        """Objective and analytic gradient; theta = [b, g]."""
        b, g = theta[:-1], theta[-1]
        lin = Xs @ b
        tau = np.exp(g * t)
        s = self._shares(lin * tau, wid, nw)
        if self.loss == "se":
            r = s - y
            loss = (w * r ** 2).sum() / len(y)
            inner = np.bincount(wid, weights=w * r * s, minlength=nw)[wid] / 100
            gz = 2 * s * (w * r - inner) / len(y)
        else:  # cross-entropy; weights are constant within a week (they depend on season only)
            loss = -(w * (y / 100) * np.log(s / 100 + 1e-12)).sum() / nw
            gz = w * (s - y) / 100 / nw
        grad_b = Xs.T @ (gz * tau)
        grad_g = (gz * lin * tau * t).sum()
        pen = self.alpha * (theta @ theta)
        return loss + pen, np.append(grad_b, grad_g) + 2 * self.alpha * theta

    def fit(self, df, target=TARGET):
        self.sc = _Scaler().fit(df[self.columns].to_numpy(float))
        if self.temperature:
            tv = df[self.temperature].to_numpy(float)
            self.t_mu, self.t_sd = tv.mean(), tv.std() or 1.0
        Xs, t = self._design(df)
        y = df[target].to_numpy(float)
        wid = self._week_ids(df)
        nw = wid.max() + 1
        w = recency_weights(df["season"], self.half_life)
        bounds = [(None, None)] * Xs.shape[1] + [(None, None) if self.temperature else (0.0, 0.0)]
        res = minimize(self._loss_grad, np.zeros(Xs.shape[1] + 1), args=(Xs, t, y, wid, nw, w), jac=True,
                       method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000, "gtol": 1e-9})
        self.theta_, self.opt_ = res.x, res
        self.coef_, self.g_ = res.x[:-1], res.x[-1]
        return self

    def predict(self, df):
        Xs, t = self._design(df)
        wid = self._week_ids(df)
        s = self._shares((Xs @ self.coef_) * np.exp(self.g_ * t), wid, wid.max() + 1)
        return pd.Series(s, index=df.index)

    def coefficients(self):
        c = pd.Series(self.coef_, index=self.columns)
        if self.temperature:
            c[f"temperature: {self.temperature}"] = self.g_
        return c


class TreeLogModel:
    """Tree ensemble (sklearn) on log(y + 0.1); predictions inverted, clipped,
    rescaled to 100 per week."""

    def __init__(self, columns, kind: str = "hgb", half_life: float | None = None, **params):
        self.columns, self.kind, self.half_life, self.params = list(columns), kind, half_life, params

    @property
    def name(self):
        return f"{self.kind}({self.params}, half_life={self.half_life})"

    def fit(self, df, target=TARGET):
        from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
        cls = HistGradientBoostingRegressor if self.kind == "hgb" else RandomForestRegressor
        self.m = cls(random_state=0, **self.params)
        self.m.fit(df[self.columns].to_numpy(float), np.log(df[target].to_numpy(float) + LOG_EPS),
                   sample_weight=recency_weights(df["season"], self.half_life))
        return self

    def predict(self, df):
        tmp = df[["season", "week"]].copy()
        tmp["raw"] = np.exp(self.m.predict(df[self.columns].to_numpy(float))) - LOG_EPS
        return normalize_week(tmp, "raw")
