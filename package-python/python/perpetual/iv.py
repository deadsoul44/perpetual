"""Boosted Instrumental Variable (BoostIV) estimator.

Implements a two-stage least-squares approach using gradient boosting to
estimate causal effects in the presence of endogeneity.
"""

from typing import Any, Dict, Iterable, Optional, Union

import numpy as np
from typing_extensions import Self

from perpetual.perpetual import IVBooster as CrateIVBooster
from perpetual.utils import (
    convert_input_array,
    convert_input_frame,
    transform_input_frame,
)


class IVBooster:
    """Two-stage instrumental-variable estimator powered by gradient boosting.

    Stage 1 regresses the treatment on the instruments, and Stage 2 regresses
    the outcome on the predicted treatment and covariates.  Both stages are
    fitted using Perpetual's self-generalizing boosting.
    """

    def __init__(
        self,
        treatment_objective: str = "SquaredLoss",
        outcome_objective: str = "SquaredLoss",
        stage1_budget: float = 0.5,
        stage2_budget: float = 0.5,
        num_threads: Optional[int] = None,
        monotone_constraints: Union[Dict[Any, int], None] = None,
        force_children_to_bound_parent: bool = False,
        missing: float = np.nan,
        allow_missing_splits: bool = True,
        create_missing_branch: bool = False,
        terminate_missing_features: Optional[Iterable[Any]] = None,
        missing_node_treatment: str = "None",
        log_iterations: int = 0,
        reset: Optional[bool] = None,
        categorical_features: Union[Iterable[int], Iterable[str], str, None] = "auto",
        timeout: Optional[float] = None,
        iteration_limit: Optional[int] = None,
        memory_limit: Optional[float] = None,
        stopping_rounds: Optional[int] = None,
        max_bin: int = 256,
        max_cat: int = 1000,
        interaction_constraints: Optional[list[list[int]]] = None,
        seed: int = 0,
        **kwargs,
    ):
        """
        Boosted Instrumental Variable (BoostIV) Estimator.

        Implements a 2-Stage Least Squares (2SLS) approach using Gradient Boosting.

        Parameters
        ----------
        treatment_objective : str, default="SquaredLoss"
            Objective for Stage 1 (Treatment Model). e.g., ``"SquaredLoss"`` or ``"LogLoss"``.
        outcome_objective : str, default="SquaredLoss"
            Objective for Stage 2 (Outcome Model). e.g., ``"SquaredLoss"``.
        stage1_budget : float, default=0.5
            Fitting budget for Stage 1. Higher values allow more boosting rounds.
        stage2_budget : float, default=0.5
            Fitting budget for Stage 2. Higher values allow more boosting rounds.
        num_threads : int, optional
            Number of threads to use during training and prediction.
        monotone_constraints : dict, optional
            Constraints mapping feature indices/names to -1, 1, or 0.
        force_children_to_bound_parent : bool, default=False
            Whether to restrict children nodes to be within the parent's range.
        missing : float, default=np.nan
            Value to consider as missing data.
        allow_missing_splits : bool, default=True
            Whether to allow splits that separate missing from non-missing values.
        create_missing_branch : bool, default=False
            Whether to create a separate branch for missing values (ternary trees).
        terminate_missing_features : iterable, optional
            Features for which missing branches are always terminated when
            ``create_missing_branch`` is True.
        missing_node_treatment : str, default="None"
            How to handle weights for missing nodes. Options: ``"None"``,
            ``"AssignToParent"``, ``"AverageLeafWeight"``, ``"AverageNodeWeight"``.
        log_iterations : int, default=0
            Logging frequency (every N iterations). 0 disables logging.
        **kwargs
            Objective-specific parameters passed to the booster core:

            - **quantile** (float): The target quantile for ``"QuantileLoss"`` and
              ``"AdaptiveHuberLoss"``. Must be between 0 and 1. Default is 0.5.
            - **delta** (float): The threshold parameter for ``"HuberLoss"``. Default is 1.0.
            - **c** (float): The scale parameter for ``"FairLoss"``. Default is 1.0.
            - **p** (float): The power parameter for ``"TweedieLoss"``. Must be between 1 and 2.
              Default is 1.5.
        reset : bool, optional
            Whether to reset the model or continue training on subsequent fits.
        categorical_features : iterable or str, default="auto"
            Feature indices or names to treat as categorical.
        timeout : float, optional
            Time limit for fitting in seconds.
        iteration_limit : int, optional
            Maximum number of boosting iterations.
        memory_limit : float, optional
            Memory limit for training in GB.
        stopping_rounds : int, optional
            Number of rounds without improvement before stopping.
        max_bin : int, default=256
            Maximum number of bins for feature discretization.
        max_cat : int, default=1000
            Maximum unique categories before a feature is treated as numerical.
        interaction_constraints : list of list of int, optional
            Groups of feature indices allowed to interact.
        """
        self.treatment_objective = treatment_objective
        self.outcome_objective = outcome_objective
        self.stage1_budget = stage1_budget
        self.stage2_budget = stage2_budget
        self.num_threads = num_threads
        self.monotone_constraints = monotone_constraints
        self.force_children_to_bound_parent = force_children_to_bound_parent
        self.missing = missing
        self.allow_missing_splits = allow_missing_splits
        self.create_missing_branch = create_missing_branch
        self.terminate_missing_features = terminate_missing_features
        self.missing_node_treatment = missing_node_treatment
        self.log_iterations = log_iterations
        self.reset = reset
        self.categorical_features = categorical_features
        self.timeout = timeout
        self.iteration_limit = iteration_limit
        self.memory_limit = memory_limit
        self.stopping_rounds = stopping_rounds
        self.max_bin = max_bin
        self.max_cat = max_cat
        self.interaction_constraints = interaction_constraints
        self.seed = seed
        self.feature_names_in_ = None
        self.n_features_ = 0
        self.cat_mapping: Dict[str, Any] = {}
        self.cat_mapping_z: Dict[str, Any] = {}

        self.booster = CrateIVBooster(
            treatment_objective=treatment_objective,
            outcome_objective=outcome_objective,
            stage1_budget=stage1_budget,
            stage2_budget=stage2_budget,
            max_bin=max_bin,
            num_threads=num_threads,
            monotone_constraints={},  # Passed during fit in PerpetualBooster
            interaction_constraints=interaction_constraints,
            force_children_to_bound_parent=force_children_to_bound_parent,
            missing=missing,
            allow_missing_splits=allow_missing_splits,
            create_missing_branch=create_missing_branch,
            terminate_missing_features=set(),
            missing_node_treatment=missing_node_treatment,
            log_iterations=log_iterations,
            seed=seed,
            reset=reset,
            categorical_features=set(),
            timeout=timeout,
            iteration_limit=iteration_limit,
            memory_limit=memory_limit,
            stopping_rounds=stopping_rounds,
        )

    def _resolve_feature_indices(self, features: list) -> tuple[Dict[int, int], set]:
        mc: Dict[int, int] = {}
        if self.monotone_constraints:
            for k, v in self.monotone_constraints.items():
                idx = k if isinstance(k, int) else features.index(k)
                mc[idx] = v
        tmf: set = set()
        if self.terminate_missing_features:
            for k in self.terminate_missing_features:
                idx = k if isinstance(k, int) else features.index(k)
                tmf.add(idx)
        return mc, tmf

    def fit(self, X, Z, y, w) -> Self:
        """
        Fit the IV model.

        Parameters
        ----------
        X : array-like
            Covariates (Controls).
        Z : array-like
            Instruments.
        y : array-like
            Outcome variable.
        w : array-like
            Treatment received.
        """
        # Feature conversion
        features_x, flat_x, rows_x, cols_x, cat_features_x, cat_mapping_x = (
            convert_input_frame(X, self.categorical_features, self.max_cat)
        )
        self.feature_names_in_ = features_x
        self.n_features_ = cols_x
        self.cat_mapping = cat_mapping_x

        # Z conversion (features)
        _, flat_z, rows_z, cols_z, cat_features_z, cat_mapping_z = convert_input_frame(
            Z, "auto", self.max_cat
        )
        self.cat_mapping_z = cat_mapping_z

        if rows_x != rows_z:
            raise ValueError("X and Z must have the same number of rows.")

        # Combine Stage-1 categorical indices: X columns keep `0..cols_x`,
        # Z columns are offset by `cols_x` (Rust IVBooster automatically filters `< cols_x` for Stage 2).
        combined_cats = set(cat_features_x or ())
        if cat_features_z:
            combined_cats.update(c + cols_x for c in cat_features_z)

        crate_mc, crate_tmf = self._resolve_feature_indices(features_x)
        self.booster = CrateIVBooster(
            treatment_objective=self.treatment_objective,
            outcome_objective=self.outcome_objective,
            stage1_budget=self.stage1_budget,
            stage2_budget=self.stage2_budget,
            max_bin=self.max_bin,
            num_threads=self.num_threads,
            monotone_constraints=crate_mc,
            interaction_constraints=self.interaction_constraints,
            force_children_to_bound_parent=self.force_children_to_bound_parent,
            missing=self.missing,
            allow_missing_splits=self.allow_missing_splits,
            create_missing_branch=self.create_missing_branch,
            terminate_missing_features=crate_tmf,
            missing_node_treatment=self.missing_node_treatment,
            log_iterations=self.log_iterations,
            seed=self.seed,
            reset=self.reset,
            categorical_features=combined_cats or None,
            timeout=self.timeout,
            iteration_limit=self.iteration_limit,
            memory_limit=self.memory_limit,
            stopping_rounds=self.stopping_rounds,
        )

        # Treatment conversion
        w_, _ = convert_input_array(w, self.treatment_objective)

        # Outcome conversion
        y_, _ = convert_input_array(y, self.outcome_objective)

        self.booster.fit(flat_x, rows_x, cols_x, flat_z, rows_z, cols_z, y_, w_)
        return self

    def predict(self, X, w_counterfactual) -> np.ndarray:
        """
        Predict Outcome given X and a counterfactual W.

        Parameters
        ----------
        X : array-like
            Covariates.
        w_counterfactual : array-like
            Treatment value to simulate.

        Returns
        -------
        preds : ndarray
            Predicted Outcome.
        """
        _, flat_x, rows_x, cols_x = transform_input_frame(
            X, getattr(self, "cat_mapping", {})
        )
        if getattr(self, "n_features_", 0) and cols_x != self.n_features_:
            raise ValueError(
                f"Columns mismatch: the data has {cols_x} features, but the model was fitted with {self.n_features_} features."
            )

        w_cf_, _ = convert_input_array(
            w_counterfactual, self.treatment_objective
        )  # Use same encoding logic as W

        preds = self.booster.predict(flat_x, rows_x, cols_x, w_cf_)
        return preds

    def to_json(self) -> str:
        """Serialize model to JSON string."""
        import json

        data = json.loads(self.booster.json_dump())
        data["_py_metadata"] = {
            "feature_names_in_": getattr(self, "feature_names_in_", None),
            "n_features_": getattr(self, "n_features_", 0),
            "cat_mapping": {
                k: list(v) for k, v in getattr(self, "cat_mapping", {}).items()
            },
            "cat_mapping_z": {
                k: list(v) for k, v in getattr(self, "cat_mapping_z", {}).items()
            },
        }
        return json.dumps(data)

    @classmethod
    def from_json(cls, json_str: str) -> "IVBooster":
        """Deserialize model from JSON string."""
        import json

        obj = cls.__new__(cls)
        obj.booster = CrateIVBooster.from_json(json_str)
        params = obj.booster.get_params()
        raw = json.loads(json_str)
        meta = raw.get("_py_metadata", {})
        obj.treatment_objective = params["treatment_objective"]
        obj.outcome_objective = params["outcome_objective"]
        obj.stage1_budget = params["stage1_budget"]
        obj.stage2_budget = params["stage2_budget"]
        obj.feature_names_in_ = meta.get("feature_names_in_")
        obj.n_features_ = meta.get("n_features_", 0)
        obj.cat_mapping = meta.get("cat_mapping", {})
        obj.cat_mapping_z = meta.get("cat_mapping_z", {})
        return obj
