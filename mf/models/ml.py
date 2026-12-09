"""Machine-learning models with the direct multi-step approach.

For each horizon h a separate model is trained:

    y_{t+h} = f_h(y_t, ..., y_{t-p+1}, x_t, ..., x_{t-q+1}) + e_{t+h}

Prediction bands come from out-of-sample residuals of an expanding-window
time-series cross-validation (no look-ahead).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import BAND_LEVELS, ForecastResult, Model, Param, future_index, register

ML_COMMON = r"""
**Direct multi-step setup.** For each horizon $h=1,\dots,H$ a separate model $f_h$ is
trained on the features at time $t$ and the target at $t+h$:

$$y_{t+h} = f_h\big(y_t,\dots,y_{t-p+1},\ \mathbf x_t,\dots,\mathbf x_{t-q+1}\big) + e_{t+h}.$$

The direct approach avoids feeding predictions back into a non-linear model.
**Uncertainty:** bands are $\hat y_{T+h} + Q_\tau(\hat e_h)$, where $\hat e_h$ are
out-of-sample errors from an expanding-window time-series cross-validation
(the model never sees the future; the errors come from the last 50% of the sample). Macro samples are small (100-250 quarters), so
regularisation (penalty, depth, number of leaves) matters much more than in
typical ML tasks. Use the sliders to see the effect.
"""


def make_features(y: pd.Series, X: pd.DataFrame | None, p: int, q: int) -> pd.DataFrame:
    feats = {f"y(t-{i})": y.shift(i) for i in range(p)}
    if X is not None:
        for c in X.columns:
            for i in range(q):
                feats[f"{c}(t-{i})"] = X[c].shift(i)
    return pd.DataFrame(feats)


class _DirectML(Model):
    family = "Machine learning"
    uses_exog = True

    def common_params(self):
        return [
            Param("p", "Own lags p", "int", 4, 1, 12, 1),
            Param("q", "Lags of other variables q", "int", 2, 0, 8, 1),
            Param("cv_folds", "CV folds for bands", "int", 5, 3, 10, 1),
        ]

    def make_estimator(self, **kw):
        raise NotImplementedError

    def importance(self, est, cols) -> pd.Series | None:
        return None

    def fit_forecast(self, y, X, h, p=4, q=2, cv_folds=5, **kw):
        from sklearn.model_selection import TimeSeriesSplit

        y = y.dropna()
        if X is not None and q == 0:
            X = None
        if X is not None:
            X = X.reindex(y.index).ffill()
        F = make_features(y, X, p, q)
        idx = future_index(y.index, h)
        mean = np.zeros(h)
        bands = {lv: np.zeros(h) for lv in BAND_LEVELS}
        fitted = None
        imp = None
        cv_rmse = []
        for hh in range(1, h + 1):
            target = y.shift(-hh)
            data = pd.concat([target.rename("target"), F], axis=1).dropna()
            Xtr, ytr = data.drop(columns="target").to_numpy(), data["target"].to_numpy()
            errs = []
            test_size = max(2, int(0.5 * len(Xtr) / cv_folds))  # test on the last 50% of the sample
            for tr, te in TimeSeriesSplit(n_splits=cv_folds, test_size=test_size).split(Xtr):
                # gap of hh-1 so the training targets do not overlap the test period
                tr = tr[: max(len(tr) - (hh - 1), 10)]
                est = self.make_estimator(**kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(Xtr[tr], ytr[tr])
                errs.append(ytr[te] - est.predict(Xtr[te]))
            errs = np.concatenate(errs)
            cv_rmse.append(np.sqrt(np.mean(errs**2)))
            est = self.make_estimator(**kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Xtr, ytr)
            x_last = F.ffill().iloc[[-1]].to_numpy()
            m = float(est.predict(x_last)[0])
            mean[hh - 1] = m
            for lv in BAND_LEVELS:
                bands[lv][hh - 1] = m + np.quantile(errs, lv)
            if hh == 1:
                fitted = pd.Series(est.predict(F.dropna().to_numpy()), F.dropna().index + 1)
                fitted = fitted.reindex(y.index)
                imp = self.importance(est, list(F.columns))
        tables = {"CV RMSE by horizon": pd.DataFrame({"RMSE": cv_rmse}, index=range(1, h + 1))}
        if imp is not None:
            tables["Feature importance (h = 1)"] = imp.sort_values(ascending=False).head(15).to_frame("importance")
        return ForecastResult(pd.Series(mean, idx), pd.DataFrame(bands, index=idx), fitted,
                              tables=tables,
                              notes=["Fitted line = in-sample 1-step prediction (ML models fit the sample closely; see CV RMSE)."])


@register
class ElasticNet(_DirectML):
    key = "enet"
    name = "Elastic net (LASSO / ridge)"
    description = r"""
**Elastic net regression.** Linear model with a penalty on the coefficients:

$$\hat\beta_h = \arg\min_\beta \frac{1}{2T}\sum_t \big(y_{t+h}-\beta_0-\mathbf z_t'\beta\big)^2 + \alpha\Big(\ell\,\|\beta\|_1 + \tfrac{1-\ell}{2}\|\beta\|_2^2\Big).$$

$\ell=1$ is the **LASSO** (sets some coefficients exactly to zero: variable
selection), $\ell=0$ is **ridge** (shrinks all coefficients). Features are standardised.
Larger $\alpha$ means stronger shrinkage towards the mean forecast.
""" + ML_COMMON
    references = ["Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. JRSS-B 67(2)."]

    def params(self):
        return self.common_params() + [
            Param("alpha", "Penalty α (log10)", "float", -1.0, -4.0, 1.0, 0.25),
            Param("l1_ratio", "L1 share ℓ (1 = LASSO, 0 = ridge)", "float", 0.5, 0.0, 1.0, 0.05),
        ]

    def make_estimator(self, alpha=-1.0, l1_ratio=0.5, **_):
        from sklearn.linear_model import ElasticNet as EN
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), EN(alpha=10**alpha, l1_ratio=l1_ratio, max_iter=20000))

    def importance(self, est, cols):
        return pd.Series(np.abs(est[-1].coef_), index=cols)


@register
class RandomForest(_DirectML):
    key = "rf"
    name = "Random forest"
    description = r"""
**Random forest** (Breiman, 2001). Average of $B$ regression trees, each grown on a
bootstrap sample with a random subset of features at each split:

$$\hat f_h(\mathbf z) = \frac1B\sum_{b=1}^{B} T_b(\mathbf z).$$

Trees capture non-linearities and interactions (for example: slack matters more when
inflation is already high). Averaging reduces the variance of single trees. A
random forest **cannot extrapolate**: forecasts stay inside the range of the training
targets. Goulet Coulombe (2024) extends this idea with time-varying linear parameters
in the leaves (the "macroeconomic random forest").
""" + ML_COMMON
    references = [
        "Breiman, L. (2001). Random forests. Machine Learning 45.",
        "Goulet Coulombe, P. (2024). The macroeconomy as a random forest. JAE 39(3).",
    ]

    def params(self):
        return self.common_params() + [
            Param("n_estimators", "Trees B", "int", 200, 50, 1000, 50),
            Param("max_depth", "Max depth (0 = no limit)", "int", 4, 0, 12, 1),
            Param("min_leaf", "Min samples per leaf", "int", 5, 1, 30, 1),
        ]

    def make_estimator(self, n_estimators=200, max_depth=4, min_leaf=5, **_):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth or None,
                                     min_samples_leaf=min_leaf, max_features=0.5,
                                     random_state=0, n_jobs=-1)

    def importance(self, est, cols):
        return pd.Series(est.feature_importances_, index=cols)


@register
class GradientBoosting(_DirectML):
    key = "gbm"
    name = "Gradient boosting"
    description = r"""
**Gradient boosted trees** (Friedman, 2001; histogram-based implementation of
scikit-learn, the same algorithm family as LightGBM). The model is a
sum of $M$ small trees, each fitted to the residuals (negative gradient) of the
current model:

$$F_m(\mathbf z) = F_{m-1}(\mathbf z) + \eta\, T_m(\mathbf z),\qquad
T_m = \arg\min_T \sum_t \big(r_{t}^{(m)} - T(\mathbf z_t)\big)^2,$$

with learning rate $\eta$. Small $\eta$ with more trees usually forecasts better but is
slower. With macro data, keep the trees small (few leaves) to avoid overfitting.
""" + ML_COMMON
    references = ["Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5)."]

    def params(self):
        return self.common_params() + [
            Param("n_estimators", "Trees M", "int", 200, 25, 1000, 25),
            Param("learning_rate", "Learning rate η", "float", 0.05, 0.01, 0.3, 0.01),
            Param("num_leaves", "Leaves per tree", "int", 4, 2, 31, 1),
            Param("l2", "L2 regularisation", "float", 1.0, 0.0, 10.0, 0.5),
        ]

    def make_estimator(self, n_estimators=200, learning_rate=0.05, num_leaves=4, l2=1.0, **_):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(max_iter=n_estimators, learning_rate=learning_rate,
                                             max_leaf_nodes=num_leaves, min_samples_leaf=8,
                                             l2_regularization=l2, early_stopping=False,
                                             random_state=0)


@register
class QuantileRandomForest(_DirectML):
    key = "qrf"
    name = "Quantile random forest"
    description = r"""
**Quantile regression forest** (Meinshausen, 2006), as used for euro-area inflation
density forecasts by Lenza, Moutachaker and Paredes (2023). A random forest gives
weights to the training observations: for a new point $\mathbf z$,

$$w_t(\mathbf z) = \frac1B\sum_{b=1}^B \frac{\mathbb 1\{\mathbf z_t \in L_b(\mathbf z)\}}{|L_b(\mathbf z)|},$$

where $L_b(\mathbf z)$ is the leaf of tree $b$ that contains $\mathbf z$. The predictive
distribution is $\hat F(y\mid\mathbf z)=\sum_t w_t(\mathbf z)\,\mathbb 1\{y_{t+h}\le y\}$.
So the bands come **directly from the model** and can be asymmetric (for example,
upside inflation risk when inflation is already high). The point forecast is the
median.
""" + ML_COMMON.split("**Uncertainty:**")[0]
    references = [
        "Meinshausen, N. (2006). Quantile regression forests. JMLR 7.",
        "Lenza, M., Moutachaker, I. and Paredes, J. (2023). Density forecasts of inflation: a quantile random forest approach. ECB Working Paper 2830.",
    ]

    def params(self):
        return [
            Param("p", "Own lags p", "int", 4, 1, 12, 1),
            Param("q", "Lags of other variables q", "int", 2, 0, 8, 1),
            Param("n_estimators", "Trees B", "int", 300, 50, 1000, 50),
            Param("min_leaf", "Min samples per leaf", "int", 5, 1, 30, 1),
        ]

    def fit_forecast(self, y, X, h, p=4, q=2, n_estimators=300, min_leaf=5, **_):
        from sklearn.ensemble import RandomForestRegressor

        y = y.dropna()
        if X is not None and q == 0:
            X = None
        if X is not None:
            X = X.reindex(y.index).ffill()
        F = make_features(y, X, p, q)
        idx = future_index(y.index, h)
        qs = sorted(set(BAND_LEVELS) | {0.5})
        res = {qq: np.zeros(h) for qq in qs}
        for hh in range(1, h + 1):
            data = pd.concat([y.shift(-hh).rename("target"), F], axis=1).dropna()
            Xtr, ytr = data.drop(columns="target").to_numpy(), data["target"].to_numpy()
            rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_leaf,
                                       max_features=0.5, random_state=0, n_jobs=-1).fit(Xtr, ytr)
            x_last = F.ffill().iloc[[-1]].to_numpy()
            w = qrf_weights(rf, Xtr, x_last)[0]
            for qq in qs:
                res[qq][hh - 1] = weighted_quantile(ytr, w, qq)
        bands = pd.DataFrame({qq: res[qq] for qq in BAND_LEVELS}, index=idx)
        return ForecastResult(pd.Series(res[0.5], idx), bands, None,
                              notes=["Point forecast = median of the QRF predictive distribution."])


def qrf_weights(rf, Xtr: np.ndarray, Xnew: np.ndarray) -> np.ndarray:
    """Meinshausen weights (n_new x n_train)."""
    leaves_tr = rf.apply(Xtr)  # n_train x B
    leaves_new = rf.apply(Xnew)  # n_new x B
    W = np.zeros((Xnew.shape[0], Xtr.shape[0]))
    for b in range(leaves_tr.shape[1]):
        same = leaves_new[:, [b]] == leaves_tr[:, b][None, :]
        W += same / same.sum(axis=1, keepdims=True)
    return W / leaves_tr.shape[1]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(cw, q, side="left").clip(0, len(v) - 1)])
