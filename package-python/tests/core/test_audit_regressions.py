"""Regression tests covering Python binding, exporter, sklearn, and causal wrapper audit fixes."""

import sys

import numpy as np
import pandas as pd
import pytest
from perpetual import PerpetualBooster, PerpetualRiskEngine
from perpetual.causal_metrics import auuc, qini_coefficient
from perpetual.dml import DMLEstimator
from perpetual.iv import IVBooster
from perpetual.meta_learners import DRLearner, SLearner, TLearner, XLearner
from perpetual.policy import PolicyLearner
from perpetual.sklearn import PerpetualClassifier, PerpetualRanker, PerpetualRegressor
from perpetual.uplift import UpliftBooster
from sklearn.base import BaseEstimator, clone


def test_py2_custom_objective_exception_propagates_without_panic():
    X = np.random.default_rng(0).normal(size=(40, 2))
    y = np.random.default_rng(1).normal(size=40)

    def bad_loss(y_true, y_pred, sw, grp):
        raise RuntimeError("boom from python loss")

    def ok_grad(y_true, y_pred, sw, grp):
        return (y_pred - y_true).astype(np.float32), None

    def ok_init(y_true, sw, grp):
        return float(np.mean(y_true))

    model = PerpetualBooster(objective=(bad_loss, ok_grad, ok_init), budget=0.2)
    with pytest.raises(RuntimeError, match="boom from python loss"):
        model.fit(X, y)

    def wrong_len_grad(y_true, y_pred, sw, grp):
        return np.zeros(3, dtype=np.float32), None

    def ok_loss(y_true, y_pred, sw, grp):
        return (0.5 * (y_true - y_pred) ** 2).astype(np.float32)

    model_bad_len = PerpetualBooster(
        objective=(ok_loss, wrong_len_grad, ok_init), budget=0.2
    )
    with pytest.raises(ValueError, match="Custom gradient returned 3 elements"):
        model_bad_len.fit(X, y)


def test_py3_polars_null_mask_contributions_match_pandas():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(42)
    n = 80
    c0 = [None if i % 4 == 0 else float(rng.normal()) for i in range(n)]
    c1 = [float(rng.normal()) for _ in range(n)]
    y = np.array(
        [(-3.0 if c0[i] is None else 2.0 * c0[i]) + 0.5 * c1[i] for i in range(n)]
    )

    df_pl = pl.DataFrame({"a": c0, "b": c1})
    df_pd = pd.DataFrame({"a": c0, "b": c1})

    m_pl = PerpetualBooster(objective="SquaredLoss", budget=0.5, num_threads=1, seed=7)
    m_pl.fit(df_pl, y)

    preds_pl = m_pl.predict(df_pl)
    preds_pd = m_pl.predict(df_pd)
    np.testing.assert_allclose(preds_pl, preds_pd, rtol=1e-6, atol=1e-6)

    for method in ("Average", "Weight", "Shapley"):
        contribs_pl = m_pl.predict_contributions(df_pl, method=method)
        contribs_pd = m_pl.predict_contributions(df_pd, method=method)
        np.testing.assert_allclose(contribs_pl, contribs_pd, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            contribs_pl.sum(axis=1), preds_pl, rtol=1e-4, atol=1e-4
        )


def test_py4_onnx_and_xgboost_categorical_and_ternary_exports(tmp_path):
    xgb = pytest.importorskip("xgboost")
    if sys.version_info >= (3, 14):
        rt = pytest.importorskip("onnxruntime")
    else:
        rt = pytest.importorskip("onnxruntime")

    rng = np.random.default_rng(123)
    n = 120
    cats = rng.choice(["red", "green", "blue", "yellow"], size=n)
    num = rng.normal(size=n)
    num[::6] = np.nan
    X_df = pd.DataFrame({"color": pd.Categorical(cats), "num": num})
    y = ((cats == "red") | (cats == "yellow")).astype(float) * 4.0 + np.nan_to_num(
        num, nan=-2.0
    )

    # 1. Categorical binary model -> both XGBoost JSON and ONNX Runtime must load & match!
    model_cat = PerpetualBooster(
        objective="SquaredLoss",
        budget=0.6,
        categorical_features=("color",),  # tuple iterable (PY5)
        num_threads=1,
    )
    model_cat.fit(X_df, y)
    perp_preds = model_cat.predict(X_df)

    xgb_path = tmp_path / "cat_model.xgb.json"
    model_cat.save_as_xgboost(str(xgb_path))
    bst = xgb.Booster()
    bst.load_model(str(xgb_path))

    # Build encoded float32 matrix matching Perpetual's 1-based category codes
    from perpetual.utils import transform_input_frame

    _, flat_x, rows, cols = transform_input_frame(X_df, model_cat.cat_mapping)
    X_encoded = flat_x.reshape((rows, cols), order="F").astype(np.float32)

    dmat = xgb.DMatrix(
        X_encoded,
        feature_names=list(X_df.columns),
        feature_types=["c", "q"],
    )
    xgb_preds = bst.predict(dmat)
    np.testing.assert_allclose(perp_preds, xgb_preds, rtol=1e-3, atol=1e-3)

    onnx_cat_path = tmp_path / "cat_model.onnx"
    model_cat.save_as_onnx(str(onnx_cat_path))
    sess_cat = rt.InferenceSession(str(onnx_cat_path))
    onnx_cat_preds = sess_cat.run(None, {sess_cat.get_inputs()[0].name: X_encoded})[
        0
    ].ravel()
    np.testing.assert_allclose(perp_preds, onnx_cat_preds, rtol=1e-3, atol=1e-3)

    # 2. Ternary missing-branch model -> XGBoost raises NotImplementedError; ONNX matches!
    X_num = pd.DataFrame(
        {
            "f0": [np.nan if i % 3 == 0 else float(i) / n for i in range(n)],
            "f1": rng.normal(size=n),
        }
    )
    y_tern = np.array(
        [
            5.0 if np.isnan(X_num["f0"].iloc[i]) else -2.0 * X_num["f0"].iloc[i]
            for i in range(n)
        ]
    )
    model_tern = PerpetualBooster(
        objective="SquaredLoss",
        budget=0.6,
        create_missing_branch=True,
        missing_node_treatment="AverageLeafWeight",
        num_threads=1,
    )
    model_tern.fit(X_num, y_tern)

    # Verify if at least one ternary missing split was created, XGBoost rejects it cleanly
    has_true_ternary = any(
        (not n.is_leaf) and (n.missing_node not in (n.left_child, n.right_child))
        for tree in model_tern.get_node_lists()
        for n in tree
    )
    if has_true_ternary:
        with pytest.raises(NotImplementedError, match="ternary missing branches"):
            model_tern.save_as_xgboost(str(tmp_path / "tern.xgb.json"))

    onnx_tern_path = tmp_path / "tern.onnx"
    model_tern.save_as_onnx(str(onnx_tern_path))
    sess_tern = rt.InferenceSession(str(onnx_tern_path))
    onnx_tern_preds = sess_tern.run(
        None, {sess_tern.get_inputs()[0].name: X_num.to_numpy(dtype=np.float32)}
    )[0].ravel()
    np.testing.assert_allclose(
        model_tern.predict(X_num), onnx_tern_preds, rtol=1e-3, atol=1e-3
    )


def test_py5_null_categories_pdp_json_params_and_sklearn_base_estimator():
    # None and pd.NA in object columns must become NaN, NOT literal "None" / "<NA>" categories
    df = pd.DataFrame(
        {
            "city": ["ny", None, "sf", pd.NA, "ny", "sf", None, "ny"] * 10,
            "val": np.linspace(0.0, 1.0, 80),
        }
    )
    y = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0] * 10)

    model = PerpetualBooster(
        objective="SquaredLoss",
        budget=0.4,
        max_bin=64,
        seed=99,
        save_node_stats=True,
        categorical_features=("city",),
        monotone_constraints={"val": 1},  # sparse constraint dict!
        num_threads=1,
    )
    model.fit(df, y)
    assert "None" not in model.cat_mapping["city"]
    assert "<NA>" not in model.cat_mapping["city"]
    assert set(model.cat_mapping["city"]) == {"nan", "ny", "sf"}

    # Partial dependence on string/categorical column works without np.isnan TypeError
    pd_vals = model.partial_dependence(df, feature="city")
    assert pd_vals.shape == (2, 2)
    assert set(pd_vals[:, 0]) == {"ny", "sf"}

    # JSON round-trip preserves max_bin, seed, save_node_stats, and sparse monotone_constraints
    restored = PerpetualBooster.from_json(model.json_dump())
    assert restored.max_bin == 64
    assert restored.seed == 99
    assert restored.save_node_stats is True
    assert restored.monotone_constraints == {"val": 1}
    np.testing.assert_allclose(model.predict(df), restored.predict(df))

    # Scikit-learn BaseEstimator inheritance & clone fidelity
    for est in (
        PerpetualClassifier(budget=0.3, max_bin=128, seed=11),
        PerpetualRegressor(budget=0.3, max_bin=128, seed=11),
        PerpetualRanker(budget=0.3, max_bin=128, seed=11),
    ):
        assert isinstance(est, BaseEstimator)
        cloned = clone(est)
        assert cloned.budget == 0.3
        assert cloned.max_bin == 128
        assert cloned.seed == 11


def test_py6_risk_adverse_filter_causal_tie_invariance_and_dataframes():
    rng = np.random.default_rng(7)
    # 1. PerpetualRiskEngine only reports genuinely adverse contributors
    X = pd.DataFrame(
        {"good_feat": np.linspace(0, 1, 60), "bad_feat": np.linspace(0, 1, 60)[::-1]}
    )
    y = 3.0 * X["good_feat"] - 3.0 * X["bad_feat"]
    reg = PerpetualBooster(objective="SquaredLoss", budget=0.4, num_threads=1)
    reg.fit(X, y)
    engine = PerpetualRiskEngine(reg)
    reasons_low = engine.generate_reason_codes(
        X, threshold=100.0, n_codes=2, rejection_direction="lower"
    )
    for sample_reasons in reasons_low:
        for r in sample_reasons:
            val = float(r.split(":")[1])
            assert val < 0.0, (
                f"Positive contributor reported as adverse for 'lower': {r}"
            )

    reasons_high = engine.generate_reason_codes(
        X, threshold=-100.0, n_codes=2, rejection_direction="higher"
    )
    for sample_reasons in reasons_high:
        for r in sample_reasons:
            val = float(r.split(":")[1])
            assert val > 0.0, (
                f"Negative contributor reported as adverse for 'higher': {r}"
            )

    # 2. AUUC and Qini tie-order invariance
    y_bin = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0] * 10)
    w_bin = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0] * 10)
    tied_scores = np.array([0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1] * 10)
    perm = rng.permutation(len(y_bin))

    assert auuc(y_bin, w_bin, tied_scores) == pytest.approx(
        auuc(y_bin[perm], w_bin[perm], tied_scores[perm]), abs=1e-12
    )
    assert qini_coefficient(y_bin, w_bin, tied_scores) == pytest.approx(
        qini_coefficient(y_bin[perm], w_bin[perm], tied_scores[perm]), abs=1e-12
    )
    assert auuc(y_bin, w_bin, np.zeros_like(y_bin), normalize=True) == pytest.approx(
        0.0, abs=1e-12
    )
    assert qini_coefficient(y_bin, w_bin, np.zeros_like(y_bin)) == pytest.approx(
        0.0, abs=1e-12
    )

    # 3. Causal learners with Pandas DataFrames + categorical columns & JSON round-trip
    n = 60
    X_cat = pd.DataFrame(
        {
            "seg": pd.Categorical(["A", "B", "C"] * 20),
            "x": rng.normal(size=n),
        }
    )
    z_cat = pd.DataFrame({"inst": pd.Categorical(["Z0", "Z1"] * 30)})
    w_c = np.array([0, 1] * 30, dtype=float)
    y_c = (X_cat["seg"] == "A").astype(float).to_numpy() * 2.0 * w_c + X_cat[
        "x"
    ].to_numpy()

    for cls in (SLearner, TLearner, XLearner, DRLearner):
        learner = cls(budget=0.2, num_threads=1)
        learner.fit(X_cat, w_c, y_c)
        assert learner.predict(X_cat).shape == (n,)

    dml = DMLEstimator(budget=0.2, n_folds=2, num_threads=1)
    dml.fit(X_cat, w_c, y_c)
    assert dml.predict(X_cat).shape == (n,)
    assert np.isfinite(dml.ate_inference()["ate"])

    pl_model = PolicyLearner(
        budget=0.2, propensity_budget=0.2, mode="aipw", num_threads=1
    )
    pl_model.fit(X_cat, w_c, y_c)
    assert pl_model.predict_proba(X_cat).shape == (n,)

    iv_model = IVBooster(stage1_budget=0.2, stage2_budget=0.2, num_threads=1)
    iv_model.fit(X_cat, z_cat, y_c, w_c)
    assert iv_model.predict(X_cat, np.ones(n)).shape == (n,)

    up = UpliftBooster(
        outcome_budget=0.2, propensity_budget=0.2, effect_budget=0.2, num_threads=1
    )
    up.fit(X_cat, w_c, y_c)
    up_rt = UpliftBooster.from_json(up.to_json())
    np.testing.assert_allclose(up.predict(X_cat), up_rt.predict(X_cat))
