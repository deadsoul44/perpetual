"""Meta-learner strategies for heterogeneous treatment effect estimation.

Provides S-Learner, T-Learner, X-Learner, and DR-Learner wrappers around
optimized Rust implementations for estimating the Conditional Average Treatment
Effect (CATE) from observational data.

All learners follow a consistent API:
    - ``fit(X, w, y)`` - fit on covariates, binary treatment, and outcome.
    - ``predict(X)`` - return estimated CATE for each row.
    - ``feature_importances_`` - feature importance from the final effect
      model (available after ``fit``).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from typing_extensions import Self

from perpetual.perpetual import (
    DRLearner as RustDRLearner,
)
from perpetual.perpetual import (
    SLearner as RustSLearner,
)
from perpetual.perpetual import (
    TLearner as RustTLearner,
)
from perpetual.perpetual import (
    XLearner as RustXLearner,
)
from perpetual.utils import convert_input_frame, transform_input_frame, type_df


def _validate_binary_treatment(w):
    """Validate that *w* is a binary {0, 1} array."""
    w_arr = np.asarray(w)
    if not np.all(np.isin(w_arr, [0, 1])):
        raise ValueError("Treatment 'w' must be binary (0 or 1).")
    return np.ascontiguousarray(w_arr, dtype=np.float64)


def _prepare_params(budget: float, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare parameters for the Rust backend with defaults matching PerpetualBooster."""
    params = {
        "budget": budget,
        "max_bin": 256,
        "num_threads": None,
        "monotone_constraints": {},
        "interaction_constraints": None,
        "force_children_to_bound_parent": False,
        "missing": np.nan,
        "allow_missing_splits": True,
        "create_missing_branch": False,
        "terminate_missing_features": set(),
        "missing_node_treatment": "None",
        "log_iterations": 0,
        "seed": 0,
        "reset": None,
        "categorical_features": "auto",
        "max_cat": 1000,
        "timeout": None,
        "iteration_limit": None,
        "memory_limit": None,
        "stopping_rounds": None,
    }
    params.update(kwargs)
    return params


def _rust_init_params(
    params: Dict[str, Any],
    features: Optional[List[str]] = None,
    resolved_cats: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a Rust-compatible kwargs dict resolving feature names when ``features`` is given."""
    rust_p = {
        k: v for k, v in params.items() if k not in ("categorical_features", "max_cat")
    }
    mc_raw = rust_p.get("monotone_constraints") or {}
    tmf_raw = rust_p.get("terminate_missing_features") or set()
    if features is not None:
        mc_resolved: Dict[int, int] = {}
        for k, v in mc_raw.items():
            idx = k if isinstance(k, int) else features.index(k)
            mc_resolved[idx] = v
        tmf_resolved = {
            (k if isinstance(k, int) else features.index(k)) for k in tmf_raw
        }
        rust_p["monotone_constraints"] = mc_resolved
        rust_p["terminate_missing_features"] = tmf_resolved
        rust_p["categorical_features"] = set(resolved_cats) if resolved_cats else None
    else:
        rust_p["monotone_constraints"] = {
            k: v for k, v in mc_raw.items() if isinstance(k, int)
        }
        rust_p["terminate_missing_features"] = {
            k for k in tmf_raw if isinstance(k, int)
        }
        rust_p["categorical_features"] = None
    return rust_p


def _convert_fit_covariates(
    X, categorical_features, max_cat: int
) -> Tuple[List[str], np.ndarray, int, int, Optional[Any], Dict[str, Any]]:
    """Convert DataFrame, sparse matrix, NumPy array, or array-like ``X`` for fitting."""
    if type_df(X) in ("pandas_df", "polars_df", "numpy", "scipy_sparse"):
        return convert_input_frame(X, categorical_features, max_cat)
    x_arr = np.asarray(X)
    return convert_input_frame(x_arr, categorical_features, max_cat)


def _convert_predict_covariates(
    X, cat_mapping: Optional[Dict[str, Any]]
) -> Tuple[np.ndarray, int, int]:
    """Convert DataFrame, sparse matrix, NumPy array, or array-like ``X`` for prediction."""
    if type_df(X) in ("pandas_df", "polars_df", "numpy", "scipy_sparse"):
        _, flat_x, rows, cols = transform_input_frame(X, cat_mapping or {})
        return flat_x, rows, cols
    x_arr = np.asarray(X)
    _, flat_x, rows, cols = transform_input_frame(x_arr, cat_mapping or {})
    return flat_x, rows, cols


# ---------------------------------------------------------------------------
# S-Learner
# ---------------------------------------------------------------------------


class SLearner:
    """S-Learner (Single Learner) for Heterogeneous Treatment Effect (HTE) estimation.

    Uses a single model to estimate the outcome:
    ``Y ~ M(X, W)``

    The CATE is obtained by contrasting predictions under treatment and
    control: ``CATE = M(X, 1) - M(X, 0)``.
    """

    def __init__(self, budget: float = 0.5, **kwargs):
        self.budget = budget
        self._params = _prepare_params(budget, kwargs)
        self.learner = RustSLearner(**_rust_init_params(self._params))
        self._n_features: Optional[int] = None
        self.feature_names_in_: Optional[List[str]] = None
        self.cat_mapping: Dict[str, Any] = {}

    def fit(self, X, w, y) -> Self:
        w_arr = _validate_binary_treatment(w)
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        features, flat_x, rows, cols, cat_idx, cat_map = _convert_fit_covariates(
            X, self._params["categorical_features"], self._params["max_cat"]
        )
        self.feature_names_in_ = features
        self.cat_mapping = cat_map or {}
        self._n_features = cols
        self.learner = RustSLearner(
            **_rust_init_params(self._params, features, cat_idx)
        )
        self.learner.fit(flat_x, rows, cols, w_arr, y_arr)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """Feature importance of the single model (excluding treatment feature)."""
        importances_map = self.learner.calculate_feature_importance("Gain", True)
        if self._n_features is None:
            return np.zeros(0)
        return np.array([importances_map.get(i, 0.0) for i in range(self._n_features)])

    def predict(self, X) -> np.ndarray:
        flat_x, rows, cols = _convert_predict_covariates(X, self.cat_mapping)
        return self.learner.predict(flat_x, rows, cols)


# ---------------------------------------------------------------------------
# T-Learner
# ---------------------------------------------------------------------------


class TLearner:
    """T-Learner (Two Learners) for Heterogeneous Treatment Effect (HTE) estimation."""

    def __init__(self, budget: float = 0.5, **kwargs):
        self.budget = budget
        self._params = _prepare_params(budget, kwargs)
        self.learner = RustTLearner(**_rust_init_params(self._params))
        self._n_features: Optional[int] = None
        self.feature_names_in_: Optional[List[str]] = None
        self.cat_mapping: Dict[str, Any] = {}

    def fit(self, X, w, y) -> Self:
        w_arr = _validate_binary_treatment(w)
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        features, flat_x, rows, cols, cat_idx, cat_map = _convert_fit_covariates(
            X, self._params["categorical_features"], self._params["max_cat"]
        )
        self.feature_names_in_ = features
        self.cat_mapping = cat_map or {}
        self._n_features = cols
        self.learner = RustTLearner(
            **_rust_init_params(self._params, features, cat_idx)
        )
        self.learner.fit(flat_x, rows, cols, w_arr, y_arr)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """Aggregated feature importance from mu0 and mu1."""
        importances_map = self.learner.calculate_feature_importance("Gain", True)
        n = self._n_features if self._n_features is not None else 0
        return np.array([importances_map.get(i, 0.0) for i in range(n)])

    def predict(self, X) -> np.ndarray:
        flat_x, rows, cols = _convert_predict_covariates(X, self.cat_mapping)
        return self.learner.predict(flat_x, rows, cols)


# ---------------------------------------------------------------------------
# X-Learner
# ---------------------------------------------------------------------------


class XLearner:
    """X-Learner for HTE estimation (typically better for imbalanced treatment groups)."""

    def __init__(
        self,
        budget: float = 0.5,
        propensity_budget: Optional[float] = None,
        **kwargs,
    ):
        self.budget = budget
        self._params = _prepare_params(budget, kwargs)
        self._params["propensity_budget"] = propensity_budget
        self.learner = RustXLearner(**_rust_init_params(self._params))
        self._n_features: Optional[int] = None
        self.feature_names_in_: Optional[List[str]] = None
        self.cat_mapping: Dict[str, Any] = {}

    def fit(self, X, w, y) -> Self:
        w_arr = _validate_binary_treatment(w)
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        features, flat_x, rows, cols, cat_idx, cat_map = _convert_fit_covariates(
            X, self._params["categorical_features"], self._params["max_cat"]
        )
        self.feature_names_in_ = features
        self.cat_mapping = cat_map or {}
        self._n_features = cols
        self.learner = RustXLearner(
            **_rust_init_params(self._params, features, cat_idx)
        )
        self.learner.fit(flat_x, rows, cols, w_arr, y_arr)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """Aggregated feature importance from the second-stage effect models (tau0, tau1)."""
        importances_map = self.learner.calculate_feature_importance("Gain", True)
        n = self._n_features if self._n_features is not None else 0
        return np.array([importances_map.get(i, 0.0) for i in range(n)])

    def predict(self, X) -> np.ndarray:
        flat_x, rows, cols = _convert_predict_covariates(X, self.cat_mapping)
        return self.learner.predict(flat_x, rows, cols)


# ---------------------------------------------------------------------------
# DR-Learner  (Doubly Robust / AIPW)
# ---------------------------------------------------------------------------


class DRLearner:
    """Doubly Robust (DR) Learner for heterogeneous treatment effect estimation."""

    def __init__(
        self,
        budget: float = 0.5,
        propensity_budget: Optional[float] = None,
        **kwargs,
    ):
        self.budget = budget
        self._params = _prepare_params(budget, kwargs)
        self._params["propensity_budget"] = propensity_budget
        self.learner = RustDRLearner(**_rust_init_params(self._params))
        self._n_features: Optional[int] = None
        self.feature_names_in_: Optional[List[str]] = None
        self.cat_mapping: Dict[str, Any] = {}

    def fit(self, X, w, y) -> Self:
        w_arr = _validate_binary_treatment(w)
        y_arr = np.ascontiguousarray(y, dtype=np.float64)
        features, flat_x, rows, cols, cat_idx, cat_map = _convert_fit_covariates(
            X, self._params["categorical_features"], self._params["max_cat"]
        )
        self.feature_names_in_ = features
        self.cat_mapping = cat_map or {}
        self._n_features = cols
        self.learner = RustDRLearner(
            **_rust_init_params(self._params, features, cat_idx)
        )
        self.learner.fit(flat_x, rows, cols, w_arr, y_arr)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """Feature importance from the outcome model fitted on pseudo-outcomes."""
        importances_map = self.learner.calculate_feature_importance("Gain", True)
        n = self._n_features if self._n_features is not None else 0
        return np.array([importances_map.get(i, 0.0) for i in range(n)])

    def predict(self, X) -> np.ndarray:
        flat_x, rows, cols = _convert_predict_covariates(X, self.cat_mapping)
        return self.learner.predict(flat_x, rows, cols)
