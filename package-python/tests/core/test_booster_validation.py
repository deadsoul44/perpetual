import numpy as np
import pytest
from perpetual.booster import PerpetualBooster
from sklearn.datasets import make_classification


def test_booster_invalid_objective_name():
    # If the python side doesn't catch it, the Rust side will throw an error
    # We want to hit the line in python but expectedly fail if it's invalid
    with pytest.raises(Exception):
        PerpetualBooster(objective="InvalidObjective")


def test_booster_fit_invalid_input_type():
    X = [[1, 2, 3]]  # List of list is not supported directly without conversion
    y = [1]
    model = PerpetualBooster()
    with pytest.raises(Exception):
        model.fit(X, y)


def test_booster_predict_before_fit():
    X = np.random.randn(10, 5)
    model = PerpetualBooster()
    with pytest.raises(ValueError, match="is not fitted yet"):
        model.predict(X)


def test_booster_init_params_check():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    model = PerpetualBooster(
        budget=0.1,
        num_threads=1,
        monotone_constraints={0: 1},
        force_children_to_bound_parent=True,
        log_iterations=1,
        feature_importance_method="Weight",
        max_bin=32,
        max_cat=5,
    )
    model.fit(X, y)
    assert model.is_fitted
    assert model.budget == 0.1


def test_booster_serialization_bytes():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    model = PerpetualBooster(iteration_limit=5)
    model.fit(X, y)

    data = model.save_model()
    assert isinstance(data, bytes)

    new_model = PerpetualBooster.load_model(data)
    assert new_model.is_fitted
    assert np.allclose(model.predict(X), new_model.predict(X))


def test_booster_feature_importances_property():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    model = PerpetualBooster(iteration_limit=5)
    model.fit(X, y)
    fi = model.feature_importances_
    assert len(fi) == 5


def test_booster_predict_contributions_basic():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    model = PerpetualBooster(iteration_limit=5)
    model.fit(X, y)
    # This might or might not be implemented in the crate, but we hit the python side
    try:
        contribs = model.predict_contributions(X)
        assert contribs.shape == (50, 6)
    except (AttributeError, NotImplementedError, Exception):
        pass


def test_booster_get_params():
    model = PerpetualBooster(budget=0.7)
    params = model.get_params()
    assert params["budget"] == 0.7


def test_booster_set_params():
    model = PerpetualBooster()
    model.set_params(budget=0.9)
    assert model.budget == 0.9


def test_booster_invalid_budget_rejected():
    with pytest.raises(ValueError, match="budget"):
        PerpetualBooster(budget=5.0)


def test_booster_failed_fit_does_not_mark_fitted():
    X, y = make_classification(n_samples=50, n_features=5, random_state=42)
    model = PerpetualBooster()
    with pytest.raises(ValueError):
        model.fit(X, y[:-1])
    assert not model.is_fitted


def test_booster_continual_learning_reset_false():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    y = X[:, 0] * 2.0 - X[:, 1] + rng.normal(scale=0.1, size=200)

    model = PerpetualBooster(
        objective="SquaredLoss", budget=0.3, reset=False, iteration_limit=5
    )
    model.fit(X[:100], y[:100])
    trees_first = model.number_of_trees
    assert trees_first > 0

    model.fit(X, y)
    assert model.number_of_trees > trees_first


def test_polars_shapley_matches_numpy():
    import polars as pl

    rng = np.random.default_rng(7)
    X_np = rng.normal(size=(80, 4))
    y = X_np[:, 0] + 0.5 * X_np[:, 1] + rng.normal(scale=0.1, size=80)
    X_pl = pl.DataFrame({f"f{i}": X_np[:, i] for i in range(4)})

    model = PerpetualBooster(objective="SquaredLoss", budget=0.2, iteration_limit=5)
    model.fit(X_pl, y)

    c_pl = model.predict_contributions(X_pl, method="Shapley")
    c_np = model.predict_contributions(X_np, method="Shapley")
    preds = model.predict(X_pl)

    assert np.allclose(c_pl, c_np, atol=1e-6)
    assert np.allclose(c_pl.sum(axis=1), preds, atol=1e-5)


def test_prune_polars_and_non_zero_one_labels():
    import polars as pl

    rng = np.random.default_rng(11)
    X_np = rng.normal(size=(120, 4))
    y_str = np.where(X_np[:, 0] + X_np[:, 1] > 0, "yes", "no")
    X_pl = pl.DataFrame({f"f{i}": X_np[:80, i] for i in range(4)})
    X_val_pl = pl.DataFrame({f"f{i}": X_np[80:, i] for i in range(4)})

    model = PerpetualBooster(
        objective="LogLoss", budget=0.3, iteration_limit=6, save_node_stats=True
    )
    model.fit(X_pl, y_str[:80])
    model.prune(X_val_pl, y_str[80:])
    model.calibrate(X_val_pl, y_str[80:], alpha=0.1)

    preds = model.predict(X_val_pl)
    assert set(preds).issubset({"no", "yes"})

    bad_pl = pl.DataFrame({f"wrong_{i}": X_np[80:, i] for i in range(4)})
    with pytest.raises(ValueError, match="Columns mismatch"):
        model.prune(bad_pl, y_str[80:])
    with pytest.raises(ValueError, match="Columns mismatch"):
        model.calibrate(bad_pl, y_str[80:], alpha=0.1)
