"""Policy learning via Inverse Propensity Weighting (IPW / AIPW).

Implements the Athey & Wager (2021) policy-learning framework using
gradient boosting.  The learned policy assigns treatment when the
boosted score is positive.

Two modes are supported:

* **IPW** — Standard Inverse Propensity Weighting.
* **AIPW** (Augmented / Doubly Robust) — Reduces variance by
  incorporating a baseline outcome model.
"""

from typing import Optional

import numpy as np
from typing_extensions import Self

from perpetual.booster import PerpetualBooster
from perpetual.perpetual import PolicyObjective

# ---------------------------------------------------------------------------
# Custom objective helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# PolicyLearner
# ---------------------------------------------------------------------------


def _stable_sigmoid(scores: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid avoiding exp overflow on large negative scores."""
    s = np.asarray(scores, dtype=float)
    pos = s >= 0.0
    out = np.empty_like(s, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-s[pos]))
    exp_s = np.exp(s[~pos])
    out[~pos] = exp_s / (1.0 + exp_s)
    return out


def _slice_rows(X, indices: np.ndarray):
    """Row-slice NumPy arrays, Pandas DataFrames, or Polars DataFrames."""
    kind = type(X).__module__.split(".")[0]
    if kind == "pandas" and hasattr(X, "iloc"):
        return X.iloc[indices]
    if kind == "polars":
        return X[indices.tolist()]
    return np.asarray(X)[indices]


class PolicyLearner:
    r"""Policy learner via Inverse Propensity Weighting.

    Learns a treatment-assignment policy :math:`\\pi(X)` that maximizes
    expected reward using the Athey & Wager (2021) policy-learning
    framework.

    The learned policy assigns :math:`W = 1` when the boosted
    score :math:`F(X) > 0`.

    Parameters
    ----------
    budget : float, default=0.5
        Fitting budget forwarded to ``PerpetualBooster``.
    mode : str, default="ipw"
        ``"ipw"`` for standard Inverse Propensity Weighting or
        ``"aipw"`` for Augmented (Doubly Robust) IPW.
    propensity_budget : float, optional
        Separate budget for the propensity model.  If ``None``, defaults to
        ``budget``.  Only used when ``propensity`` is not supplied to
        :meth:`fit`.
    **kwargs
        Additional keyword arguments forwarded to ``PerpetualBooster``.

    Attributes
    ----------
    feature_importances_ : ndarray of shape (n_features,)
        Feature importances from the policy model.

    Examples
    --------
    >>> from perpetual.policy import PolicyLearner
    >>> import numpy as np
    >>> n = 500
    >>> X = np.random.randn(n, 5)
    >>> w = np.random.binomial(1, 0.5, n)
    >>> y = X[:, 0] * w + np.random.randn(n) * 0.5
    >>> pl = PolicyLearner(budget=0.3)
    >>> pl.fit(X, w, y)  # doctest: +SKIP
    >>> policy = pl.predict(X)  # doctest: +SKIP

    References
    ----------
    Athey, S., & Wager, S. (2021). *Policy learning with observational data*.
    Econometrica, 89(1), 133-161.
    """

    def __init__(
        self,
        budget: float = 0.5,
        mode: str = "ipw",
        propensity_budget: Optional[float] = None,
        **kwargs,
    ):
        if mode not in ("ipw", "aipw"):
            raise ValueError(f"mode must be 'ipw' or 'aipw', got {mode!r}.")
        self.budget = budget
        self.mode = mode
        self.propensity_budget = (
            budget if propensity_budget is None else propensity_budget
        )
        self._kwargs = kwargs
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(
        self,
        X,
        w,
        y,
        propensity: Optional[np.ndarray] = None,
        mu_hat_1: Optional[np.ndarray] = None,
        mu_hat_0: Optional[np.ndarray] = None,
    ) -> Self:
        r"""Fit the policy learner.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariate matrix (NumPy array, Pandas DataFrame, or Polars DataFrame).
        w : array-like of shape (n_samples,)
            Observed binary treatment assignment (0 or 1).
        y : array-like of shape (n_samples,)
            Observed outcome.
        propensity : array-like of shape (n_samples,), optional
            Estimated :math:`P(W=1|X)`.  If ``None``, a propensity model is
            cross-fitted internally.
        mu_hat_1 : array-like of shape (n_samples,), optional
            Predicted outcome under treatment :math:`\hat{\mu}_1(X)`.
        mu_hat_0 : array-like of shape (n_samples,), optional
            Predicted outcome under control :math:`\hat{\mu}_0(X)`.

        Returns
        -------
        self
            Fitted estimator.
        """
        w_arr = np.asarray(w, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        if not np.all(np.isin(w_arr, [0.0, 1.0])):
            raise ValueError("Treatment 'w' must be binary (0 or 1).")

        n = len(w_arr)
        idx0 = np.flatnonzero(w_arr == 0.0)
        idx1 = np.flatnonzero(w_arr == 1.0)
        seed = int(self._kwargs.get("seed", 0))
        rng = np.random.default_rng(seed)
        k_folds = min(5, len(idx0), len(idx1))

        need_prop = propensity is None
        need_mu = self.mode == "aipw" and (mu_hat_1 is None or mu_hat_0 is None)

        if (need_prop or need_mu) and k_folds >= 2:
            shuf0 = rng.permutation(idx0)
            shuf1 = rng.permutation(idx1)
            folds = [
                np.concatenate([shuf0[k::k_folds], shuf1[k::k_folds]])
                for k in range(k_folds)
            ]
            p_oof = np.full(n, 0.5, dtype=float)
            m1_oof = np.zeros(n, dtype=float)
            m0_oof = np.zeros(n, dtype=float)

            for k in range(k_folds):
                te_idx = folds[k]
                tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != k])
                X_tr = _slice_rows(X, tr_idx)
                X_te = _slice_rows(X, te_idx)
                w_tr = w_arr[tr_idx]

                if need_prop:
                    prop_model = PerpetualBooster(
                        budget=self.propensity_budget,
                        objective="LogLoss",
                        **self._kwargs,
                    )
                    prop_model.fit(X_tr, w_tr)
                    p_oof[te_idx] = prop_model.predict_proba(X_te)[:, 1]

                if need_mu:
                    tr1 = tr_idx[w_tr == 1.0]
                    tr0 = tr_idx[w_tr == 0.0]
                    m1_model = PerpetualBooster(
                        budget=self.budget, objective="SquaredLoss", **self._kwargs
                    )
                    m0_model = PerpetualBooster(
                        budget=self.budget, objective="SquaredLoss", **self._kwargs
                    )
                    m1_model.fit(_slice_rows(X, tr1), y_arr[tr1])
                    m0_model.fit(_slice_rows(X, tr0), y_arr[tr0])
                    m1_oof[te_idx] = m1_model.predict(X_te)
                    m0_oof[te_idx] = m0_model.predict(X_te)

            p_hat = (
                np.ascontiguousarray(propensity, dtype=float)
                if propensity is not None
                else np.ascontiguousarray(p_oof, dtype=float)
            )
            m1 = (
                (np.asarray(mu_hat_1, dtype=float) if mu_hat_1 is not None else m1_oof)
                if self.mode == "aipw"
                else None
            )
            m0 = (
                (np.asarray(mu_hat_0, dtype=float) if mu_hat_0 is not None else m0_oof)
                if self.mode == "aipw"
                else None
            )
        else:
            if propensity is not None:
                p_hat = np.ascontiguousarray(propensity, dtype=float)
            else:
                prop_model = PerpetualBooster(
                    budget=self.propensity_budget, objective="LogLoss", **self._kwargs
                )
                prop_model.fit(X, w_arr)
                p_hat = np.ascontiguousarray(
                    prop_model.predict_proba(X)[:, 1], dtype=float
                )

            m1 = None
            m0 = None
            if self.mode == "aipw":
                if mu_hat_1 is not None and mu_hat_0 is not None:
                    m1 = np.asarray(mu_hat_1, dtype=float)
                    m0 = np.asarray(mu_hat_0, dtype=float)
                else:
                    if len(idx1) == 0 or len(idx0) == 0:
                        raise ValueError(
                            "AIPW PolicyLearner requires both treated (w=1) and control (w=0) samples."
                        )
                    m1_model = PerpetualBooster(
                        budget=self.budget, objective="SquaredLoss", **self._kwargs
                    )
                    m0_model = PerpetualBooster(
                        budget=self.budget, objective="SquaredLoss", **self._kwargs
                    )
                    m1_model.fit(_slice_rows(X, idx1), y_arr[idx1])
                    m0_model.fit(_slice_rows(X, idx0), y_arr[idx0])
                    m1 = m1_model.predict(X)
                    m0 = m0_model.predict(X)

        objective = PolicyObjective(
            treatment=w_arr.astype("uint8"),
            propensity=p_hat,
            mode=self.mode,
            mu_hat_1=m1,
            mu_hat_0=m0,
        )

        self._policy_model = PerpetualBooster(
            budget=self.budget, objective=objective, **self._kwargs
        )
        self._policy_model.fit(X, y_arr)
        self.feature_importances_ = self._policy_model.feature_importances_

        return self

    def predict(self, X) -> np.ndarray:
        """Predict the optimal treatment assignment.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariate matrix.

        Returns
        -------
        ndarray of shape (n_samples,)
            Binary treatment policy (1 = treat, 0 = do not treat).
        """
        scores = self.decision_function(X)
        return (scores > 0).astype(int)

    def decision_function(self, X) -> np.ndarray:
        """Return raw policy scores.

        Positive values indicate treatment is beneficial.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariate matrix.

        Returns
        -------
        ndarray of shape (n_samples,)
            Raw boosted policy scores.
        """
        return self._policy_model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Predict probability that treatment is beneficial.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariate matrix.

        Returns
        -------
        ndarray of shape (n_samples,)
            Probability of treatment being beneficial (sigmoid of score).
        """
        scores = self.decision_function(X)
        return _stable_sigmoid(scores)
