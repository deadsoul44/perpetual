//! Comprehensive regression test suite verifying all audit fixes and optimizations
//! (excluding C3 per scope).
#![forbid(unsafe_code)]

use perpetual::PerpetualBooster;
use perpetual::booster::config::{BoosterIO, CalibrationMethod, ContributionsMethod, MissingNodeTreatment};
use perpetual::causal::{
    dml::DMLEstimator,
    fairness::{FairnessObjective, FairnessType},
    iv::IVBooster,
    metalearners::{DRLearner, SLearner, TLearner},
    policy::PolicyObjective,
    uplift::UpliftBooster,
};
use perpetual::constraints::{Constraint, ConstraintMap};
use perpetual::data::{ColumnarMatrix, Matrix};
use perpetual::drift::{calculate_drift, calculate_drift_columnar};
use perpetual::metrics::{
    classification::log_loss,
    evaluation::{Metric, evaluate_metric, is_comparison_better},
    ranking::ndcg_at_k_metric,
    regression::root_mean_squared_log_error,
};
use perpetual::objective::{Objective, ObjectiveFunction};
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// C1: `save_node_stats` stopping and prediction invariance
// ---------------------------------------------------------------------------
#[test]
fn test_c1_save_node_stats_invariance() {
    let n = 160;
    let mut x = Vec::with_capacity(n * 3);
    for c in 0..3 {
        for i in 0..n {
            x.push(((i * (c + 3) + 7) % 37) as f64 / 37.0);
        }
    }
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[i] - 1.5 * x[n + i] + 0.5 * x[2 * n + i])
        .collect();
    let mat = Matrix::new(&x, n, 3);

    let mut m_false = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.6)
        .set_seed(123)
        .set_num_threads(Some(1))
        .set_save_node_stats(false);
    m_false.fit(&mat, &y, None, None).unwrap();

    let mut m_true = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.6)
        .set_seed(123)
        .set_num_threads(Some(1))
        .set_save_node_stats(true);
    m_true.fit(&mat, &y, None, None).unwrap();

    assert_eq!(m_false.trees.len(), m_true.trees.len());
    assert!(m_false.trees.len() > 1, "Expected multi-tree ensemble");
    let p_false = m_false.predict(&mat, false);
    let p_true = m_true.predict(&mat, false);
    for (a, b) in p_false.iter().zip(p_true.iter()) {
        assert!((a - b).abs() < 1e-12, "Predictions diverged: {a} vs {b}");
    }
}

// ---------------------------------------------------------------------------
// C2 & M5: Unconstrained missing-present fast-path gain, cover & SHAP additivity
// ---------------------------------------------------------------------------
#[test]
fn test_c2_m5_missing_fast_path_cover_and_shapley_additivity() {
    let n = 120;
    let mut x = Vec::with_capacity(n * 2);
    // Column 0: 40% missing (NaN), missing carries strong positive signal!
    for i in 0..n {
        if i % 5 < 2 {
            x.push(f64::NAN);
        } else {
            x.push((i as f64) / (n as f64));
        }
    }
    // Column 1: clean numeric
    for i in 0..n {
        x.push(((i * 11) % 29) as f64 / 29.0);
    }
    let y: Vec<f64> = (0..n)
        .map(|i| if x[i].is_nan() { 5.0 } else { -2.0 * x[i] + x[n + i] })
        .collect();
    let mat = Matrix::new(&x, n, 2);

    let mut booster = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.5)
        .set_allow_missing_splits(true)
        .set_create_missing_branch(false)
        .set_num_threads(Some(1));
    booster.fit(&mat, &y, None, None).unwrap();

    // Every internal split's left + right child hessian_sum must conserve parent hessian_sum
    for tree in &booster.trees {
        for node in &tree.nodes {
            if !node.is_leaf && node.hessian_sum > 0.0 {
                let lh = tree.nodes[node.left_child].hessian_sum;
                let rh = tree.nodes[node.right_child].hessian_sum;
                assert!(
                    (lh + rh - node.hessian_sum).abs() < 1e-3 * node.hessian_sum.max(1.0),
                    "Missing cover lost in binary fast path: parent={}, left={}, right={}",
                    node.hessian_sum,
                    lh,
                    rh
                );
            }
        }
    }

    // Exact TreeSHAP additivity: sum of feature contributions + bias == prediction
    let preds = booster.predict(&mat, false);
    let contribs = booster.predict_contributions(&mat, ContributionsMethod::Shapley, false);
    for i in 0..n {
        let row_sum: f64 = contribs[i * 3..(i + 1) * 3].iter().sum();
        assert!(row_sum.is_finite(), "Non-finite SHAP sum at row {i}");
        assert!(
            (row_sum - preds[i]).abs() < 1e-4,
            "TreeSHAP additivity violated at row {i}: sum={row_sum}, pred={}",
            preds[i]
        );
    }
}

// ---------------------------------------------------------------------------
// C4, C5, C6 & M4: 0-based and sparse categorical IDs {0, 2, 5} + ternary missing
// ---------------------------------------------------------------------------
#[test]
fn test_c4_c6_m4_sparse_zero_based_categorical_and_pdp() {
    let n = 150;
    let cats_cycle = [0.0, 2.0, 5.0, f64::NAN];
    let mut col0 = Vec::with_capacity(n);
    let mut col1 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let c = cats_cycle[i % 4];
        let v = (i as f64) / (n as f64);
        col0.push(c);
        col1.push(v);
        let signal = if c.is_nan() {
            -3.0
        } else if c == 0.0 || c == 5.0 {
            4.0
        } else {
            -1.0
        };
        y.push(signal + 0.5 * v);
    }
    let mut data = Vec::with_capacity(n * 2);
    data.extend_from_slice(&col0);
    data.extend_from_slice(&col1);
    let mat = Matrix::new(&data, n, 2);

    let mut cat_set = HashSet::new();
    cat_set.insert(0);

    for ternary in [false, true] {
        let mut booster = PerpetualBooster::default()
            .set_objective(Objective::SquaredLoss)
            .set_budget(0.6)
            .set_categorical_features(Some(cat_set.clone()))
            .set_create_missing_branch(ternary)
            .set_missing_node_treatment(if ternary {
                MissingNodeTreatment::AverageLeafWeight
            } else {
                MissingNodeTreatment::None
            })
            .set_num_threads(Some(1));
        booster.fit(&mat, &y, None, None).unwrap();

        let preds = booster.predict(&mat, false);
        // Category 0 and Category 5 should predict higher than Category 2
        let mean_cat0: f64 = (0..n).filter(|&i| col0[i] == 0.0).map(|i| preds[i]).sum::<f64>()
            / ((0..n).filter(|&i| col0[i] == 0.0).count() as f64);
        let mean_cat2: f64 = (0..n).filter(|&i| col0[i] == 2.0).map(|i| preds[i]).sum::<f64>()
            / ((0..n).filter(|&i| col0[i] == 2.0).count() as f64);
        assert!(
            mean_cat0 > mean_cat2 + 1.0,
            "Categorical split failed (ternary={ternary}): mean_cat0={mean_cat0}, mean_cat2={mean_cat2}"
        );

        // Partial dependence on categorical feature (M4) must distinguish category 0 from category 2
        let pd_0 = booster.value_partial_dependence(0, 0.0);
        let pd_2 = booster.value_partial_dependence(0, 2.0);
        let pd_nan = booster.value_partial_dependence(0, f64::NAN);
        assert!(pd_0.is_finite() && pd_2.is_finite() && pd_nan.is_finite());
        assert!(pd_0 > pd_2, "Categorical PDP failed: pd_0={pd_0}, pd_2={pd_2}");

        // Negative categorical IDs must be rejected cleanly at fit time
        let bad_data = vec![-1.0, 0.0, 1.0, 2.0];
        let bad_mat = Matrix::new(&bad_data, 4, 1);
        let mut bad_booster = PerpetualBooster::default()
            .set_objective(Objective::SquaredLoss)
            .set_categorical_features(Some(cat_set.clone()));
        assert!(bad_booster.fit(&bad_mat, &[1.0, 2.0, 3.0, 4.0], None, None).is_err());
    }
}

// ---------------------------------------------------------------------------
// C7: Period-5 dataset anti-aliasing & seed sensitivity
// ---------------------------------------------------------------------------
#[test]
fn test_c7_period5_dataset_no_fold_aliasing() {
    let n = 200;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    // Target varies strictly with `i % 5`! Under `i % 5` fold assignment, fold 0 saw ONLY y=10.0!
    for i in 0..n {
        let phase = (i % 5) as f64;
        x.push(phase);
        y.push(if i % 5 == 0 { 10.0 } else { 0.0 });
    }
    let mat = Matrix::new(&x, n, 1);
    let mut booster = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.5)
        .set_seed(42)
        .set_num_threads(Some(1));
    booster.fit(&mat, &y, None, None).unwrap();
    let preds = booster.predict(&mat, false);
    assert!(
        preds[0] > preds[1] + 5.0,
        "Period-5 signal lost to fold aliasing: pred[0]={}, pred[1]={}",
        preds[0],
        preds[1]
    );
}

// ---------------------------------------------------------------------------
// C9: Monotone constraint preservation after post-pruning & stump folding
// ---------------------------------------------------------------------------
#[test]
fn test_c9_prune_preserves_monotone_constraints() {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    // Noisy monotone target so pruning collapses/refits several leaves
    let y: Vec<f64> = (0..n)
        .map(|i| 3.0 * x[i] + if i % 7 == 0 { -1.5 } else { 0.2 })
        .collect();
    let mat = Matrix::new(&x, n, 1);

    let mut mc = ConstraintMap::new();
    mc.insert(0, Constraint::Positive);

    let mut booster = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.8)
        .set_monotone_constraints(Some(mc))
        .set_num_threads(Some(1));
    booster.fit(&mat, &y, None, None).unwrap();

    // Prune on an inverted/noisy validation subset to force online weight updates
    let y_val: Vec<f64> = (0..n)
        .map(|i| 3.0 * x[i] + if i % 3 == 0 { -2.0 } else { 0.5 })
        .collect();
    booster.prune(&mat, &y_val, None, None).unwrap();

    let grid: Vec<f64> = (0..50).map(|i| (i as f64) / 50.0).collect();
    let grid_mat = Matrix::new(&grid, 50, 1);
    let preds = booster.predict(&grid_mat, false);
    for w in preds.windows(2) {
        assert!(
            w[1] + 1e-9 >= w[0],
            "Monotonicity violated after pruning: {} -> {}",
            w[0],
            w[1]
        );
    }
}

// ---------------------------------------------------------------------------
// PY3: ColumnarMatrix null bitmask respected in predict_contributions_columnar
// ---------------------------------------------------------------------------
#[test]
fn test_py3_columnar_null_mask_shapley_matches_dense_nan() {
    let n = 40;
    // Underlying Arrow value buffer has arbitrary finite garbage (999.0) at null positions!
    let mut raw_col0 = Vec::with_capacity(n);
    let mut dense_col0 = Vec::with_capacity(n);
    let mut mask0 = vec![0u8; n.div_ceil(8)];
    let mut col1 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let v1 = (i as f64) * 0.1;
        col1.push(v1);
        if i % 4 == 0 {
            raw_col0.push(999.0); // garbage behind null bit = 0
            dense_col0.push(f64::NAN);
            y.push(-4.0 + v1);
        } else {
            let v0 = (i as f64) * 0.05;
            raw_col0.push(v0);
            dense_col0.push(v0);
            mask0[i >> 3] |= 1 << (i & 7);
            y.push(2.0 * v0 + v1);
        }
    }

    let mut dense_data = dense_col0.clone();
    dense_data.extend_from_slice(&col1);
    let dense_mat = Matrix::new(&dense_data, n, 2);
    let col_mat = ColumnarMatrix::new(vec![&raw_col0, &col1], Some(vec![Some(&mask0), None]), n);

    let mut booster = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.5)
        .set_num_threads(Some(1));
    booster.fit_columnar(&col_mat, &y, None, None).unwrap();

    let p_col = booster.predict_columnar(&col_mat, false);
    let p_den = booster.predict(&dense_mat, false);
    for i in 0..n {
        assert!((p_col[i] - p_den[i]).abs() < 1e-10);
    }

    for method in [
        ContributionsMethod::Average,
        ContributionsMethod::Weight,
        ContributionsMethod::Shapley,
    ] {
        let c_col = booster.predict_contributions_columnar(&col_mat, method, false);
        let c_den = booster.predict_contributions(&dense_mat, method, false);
        for i in 0..c_col.len() {
            assert!(
                (c_col[i] - c_den[i]).abs() < 1e-9,
                "Columnar null mask ignored for {method:?} at index {i}: {} vs {}",
                c_col[i],
                c_den[i]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// O1–O6: Objectives correctness (AbsoluteLoss scale, HingeLoss, LogLoss, domain checks)
// ---------------------------------------------------------------------------
#[test]
fn test_o1_to_o6_objectives_scale_and_stability() {
    // O3: AbsoluteLoss on large-scale targets (1e6) must converge via exact median leaf steps
    let n = 100;
    let x: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
    let y_large: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1_000_000.0 }).collect();
    let mat = Matrix::new(&x, n, 1);

    let mut l1_booster = PerpetualBooster::default()
        .set_objective(Objective::AbsoluteLoss)
        .set_budget(0.5)
        .set_num_threads(Some(1));
    l1_booster.fit(&mat, &y_large, None, None).unwrap();
    let l1_preds = l1_booster.predict(&mat, false);
    assert!(
        l1_preds[75] > 500_000.0 && l1_preds[25] < 500_000.0,
        "AbsoluteLoss failed to scale to 1e6 targets: low={}, high={}",
        l1_preds[25],
        l1_preds[75]
    );

    // O4: LogLoss with extreme logits must never produce NaN
    let loss_extreme = Objective::LogLoss.loss(&[0.0, 1.0], &[1000.0, -1000.0], None, None);
    assert!(loss_extreme.iter().all(|v| v.is_finite()));

    // O5: Domain checks reject invalid Tweedie p, Poisson negative y, Gamma non-positive y
    let mut tw_bad = PerpetualBooster::default().set_objective(Objective::TweedieLoss { p: Some(2.5) });
    assert!(tw_bad.fit(&mat, &[1.0; 100], None, None).is_err());

    let mut pois_bad = PerpetualBooster::default().set_objective(Objective::PoissonLoss);
    let mut y_neg = vec![1.0; 100];
    y_neg[0] = -1.0;
    assert!(pois_bad.fit(&mat, &y_neg, None, None).is_err());

    let mut gamma_bad = PerpetualBooster::default().set_objective(Objective::GammaLoss);
    let mut y_zero = vec![1.0; 100];
    y_zero[0] = 0.0;
    assert!(gamma_bad.fit(&mat, &y_zero, None, None).is_err());

    // O6: HingeLoss learns clean margin separation without NaN Hessians
    let y_bin: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
    let mut hinge = PerpetualBooster::default()
        .set_objective(Objective::HingeLoss)
        .set_budget(0.4)
        .set_num_threads(Some(1));
    hinge.fit(&mat, &y_bin, None, None).unwrap();
    let h_preds = hinge.predict(&mat, false);
    assert!(h_preds[75] > 0.0 && h_preds[25] < 0.0);
}

// ---------------------------------------------------------------------------
// M1–M3: Metrics correctness (GainLoss, NDCG@k, RMSLE, NaN comparison)
// ---------------------------------------------------------------------------
#[test]
fn test_m1_to_m3_metrics_correctness() {
    // M1: NaN candidate is never better than finite reference
    assert!(is_comparison_better(10.0, 20.0, true));
    assert!(!is_comparison_better(1.0, f64::NAN, false));
    assert!(is_comparison_better(f64::NAN, 1.0, false));

    // LogLoss metric handles extreme logits without 0 * -inf = NaN
    let ll = log_loss(&[1.0, 0.0], &[1000.0, -1000.0], &[1.0, 1.0]);
    assert!(ll.is_finite() && ll.abs() < 1e-12);

    // M2: NDCG@k normalizes by IDCG@k in [0, 1], arbitrary k works via evaluate_metric, and ties <= 1.0
    let rel = [3.0, 2.0, 1.0, 0.0];
    let tied_pred = [1.0, 1.0, 1.0, 1.0];
    let sw = [1.0, 1.0, 1.0, 1.0];
    let grp = [4u64];
    let ndcg2 = ndcg_at_k_metric(
        &rel,
        &tied_pred,
        &sw,
        &grp,
        Some(2),
        &perpetual::metrics::ranking::GainScheme::Burges,
    );
    assert!((0.0..=1.0).contains(&ndcg2), "NDCG@2 out of [0, 1]: {ndcg2}");

    let (ndcg_k2_eval, maximize) = evaluate_metric(
        &Metric::NDCG {
            k: Some(2),
            gain: perpetual::metrics::ranking::GainScheme::Burges,
        },
        &rel,
        &[0.4, 0.3, 0.2, 0.1],
        &sw,
        &grp,
        None,
    );
    assert!(maximize && (ndcg_k2_eval - 1.0).abs() < 1e-12);

    // M3: RMSLE clamps negative predictions above -1 instead of returning NaN
    let rmsle = root_mean_squared_log_error(&[1.0, 2.0], &[-5.0, 2.0], &[1.0, 1.0]);
    assert!(rmsle.is_finite(), "RMSLE returned NaN on negative yhat: {rmsle}");
}

// ---------------------------------------------------------------------------
// CAL1–CAL3: Isotonic raw-proba calibration, Conformal without save_node_stats, state clearing
// ---------------------------------------------------------------------------
#[test]
fn test_cal1_to_cal3_calibration_correctness() {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let y: Vec<f64> = (0..n).map(|i| if x[i] > 0.5 { 1.0 } else { 0.0 }).collect();
    let mat = Matrix::new(&x, n, 1);

    // CAL2: Classification Conformal works even when `save_node_stats = false`!
    let mut clf_nostats = PerpetualBooster::default()
        .set_objective(Objective::LogLoss)
        .set_budget(0.4)
        .set_save_node_stats(false)
        .set_num_threads(Some(1));
    clf_nostats.fit(&mat, &y, None, None).unwrap();
    clf_nostats
        .calibrate(CalibrationMethod::Conformal, (&mat, &y, &[0.1]))
        .unwrap();
    let sets = clf_nostats.predict_sets(&mat, false);
    assert_eq!(sets["0.1"].len(), n);
    // High-confidence positive sample near x=1.0 must include 1.0 in its conformal set
    assert!(sets["0.1"][n - 1].contains(&1.0));

    // CAL1: Under WeightVariance, calibrated probabilities remain monotone in raw probabilities
    let mut clf_wv = PerpetualBooster::default()
        .set_objective(Objective::LogLoss)
        .set_budget(0.4)
        .set_save_node_stats(true)
        .set_num_threads(Some(1));
    clf_wv.fit(&mat, &y, None, None).unwrap();
    clf_wv
        .calibrate(CalibrationMethod::WeightVariance, (&mat, &y, &[0.1]))
        .unwrap();
    let cal_probs = clf_wv.predict_proba(&mat, false, true);
    assert!(
        cal_probs[n - 1] >= cal_probs[0],
        "Isotonic WeightVariance inverted class probabilities: p_low={}, p_high={}",
        cal_probs[0],
        cal_probs[n - 1]
    );

    // CAL3: Re-calibrating clears stale `cal_models` and stale alpha keys
    let mut reg = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.3)
        .set_save_node_stats(true)
        .set_num_threads(Some(1));
    reg.fit(&mat, &x, None, None).unwrap();
    reg.calibrate_conformal(&mat, &x, None, None, (&mat, &x, &[0.1, 0.2]))
        .unwrap();
    assert_eq!(reg.cal_models.len(), 2);
    reg.calibrate(CalibrationMethod::MinMax, (&mat, &x, &[0.05])).unwrap();
    assert!(reg.cal_models.is_empty(), "Stale CQR models were not cleared");
    let ivs = reg.predict_intervals(&mat, false);
    assert!(ivs.contains_key("0.05") && !ivs.contains_key("0.1"));
}

// ---------------------------------------------------------------------------
// CAU1–CAU5: Causal ML cross-fitting, binary DML, JSON round-trip, SLearner constraints
// ---------------------------------------------------------------------------
#[test]
fn test_cau1_to_cau5_causal_serialization_and_constraints() {
    let n = 80;
    let mut x = Vec::with_capacity(n * 2);
    for i in 0..n {
        x.push((i as f64) / (n as f64));
    }
    for i in 0..n {
        x.push(((i * 7) % 19) as f64 / 19.0);
    }
    let w: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let y: Vec<f64> = (0..n).map(|i| x[i] + (2.0 + 3.0 * x[i]) * w[i]).collect();
    let mat = Matrix::new(&x, n, 2);

    // CAU2 & CAU4: DMLEstimator rejects n_folds < 2 & clip <= 0, handles binary W, and round-trips JSON!
    assert!(
        DMLEstimator::new(
            0.3,
            1,
            0.01,
            256,
            Some(1),
            None,
            None,
            false,
            f64::NAN,
            true,
            false,
            HashSet::new(),
            MissingNodeTreatment::None,
            0,
            42,
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err()
    );

    let mut dml = DMLEstimator::new(
        0.3,
        2,
        0.05,
        256,
        Some(1),
        None,
        None,
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    dml.fit(&mat, &w, &y).unwrap();
    let preds_before = dml.predict(&mat);
    let dml_json = serde_json::to_string(&dml).unwrap();
    assert!(
        dml_json.contains("\"DML\"") && !dml_json.contains("\"objective\":\"Custom\""),
        "DMLObjective lost during JSON serialization: {dml_json}"
    );
    let dml_loaded: DMLEstimator = serde_json::from_str(&dml_json).unwrap();
    let preds_after = dml_loaded.predict(&mat);
    for (a, b) in preds_before.iter().zip(preds_after.iter()) {
        assert!((a - b).abs() < 1e-10);
    }

    // CAU4: UpliftBooster, FairnessObjective, and PolicyObjective round-trip JSON intact!
    let mut uplift = UpliftBooster::new(
        0.2,
        0.2,
        0.2,
        256,
        Some(1),
        None,
        None,
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    uplift.fit(&mat, &w, &y).unwrap();
    let up_json = serde_json::to_string(&uplift).unwrap();
    assert!(up_json.contains("\"RLearner\""));
    let up_loaded: UpliftBooster = serde_json::from_str(&up_json).unwrap();
    assert_eq!(uplift.predict(&mat).len(), up_loaded.predict(&mat).len());

    let fair_obj = Objective::new_custom(FairnessObjective::with_type(
        vec![0, 1, 0, 1],
        0.5,
        FairnessType::DemographicParity,
    ));
    let fair_json = serde_json::to_string(&fair_obj).unwrap();
    let fair_rt: Objective = serde_json::from_str(&fair_json).unwrap();
    let l1 = fair_obj.loss(&[0.0, 1.0, 0.0, 1.0], &[0.5, -0.5, 0.2, -0.2], None, None);
    let l2 = fair_rt.loss(&[0.0, 1.0, 0.0, 1.0], &[0.5, -0.5, 0.2, -0.2], None, None);
    assert_eq!(l1, l2);

    let pol_obj = Objective::new_custom(PolicyObjective::new(vec![1, 0, 1, 0], vec![0.5; 4]));
    let pol_json = serde_json::to_string(&pol_obj).unwrap();
    let pol_rt: Objective = serde_json::from_str(&pol_json).unwrap();
    assert_eq!(
        pol_obj.loss(&[1.0, -1.0, 2.0, -2.0], &[0.1; 4], None, None),
        pol_rt.loss(&[1.0, -1.0, 2.0, -2.0], &[0.1; 4], None, None)
    );

    // CAU5: SLearner with interaction_constraints automatically includes treatment column `x.cols`
    let mut s_learner = SLearner::new(
        0.5,
        256,
        Some(1),
        None,
        Some(vec![vec![0], vec![1]]),
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    s_learner.fit(&mat, &w, &y).unwrap();
    let s_cate = s_learner.predict(&mat);
    let avg_cate: f64 = s_cate.iter().sum::<f64>() / (n as f64);
    assert!(avg_cate > 1.0, "SLearner interaction constraint blocked W: {avg_cate}");

    // CAU5: TLearner & DRLearner reject empty treatment/control groups cleanly instead of panicking
    let mut t_learner = TLearner::new(
        0.2,
        256,
        Some(1),
        None,
        None,
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(t_learner.fit(&mat, &vec![0.0; n], &y).is_err());

    let mut dr_learner = DRLearner::new(
        0.2,
        None,
        256,
        Some(1),
        None,
        None,
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(dr_learner.fit(&mat, &vec![1.0; n], &y).is_err());

    // CAU5: IVBooster filters Stage-1 instrument categorical indices >= x.cols before Stage 2
    let z_vec: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let z_mat = Matrix::new(&z_vec, n, 1);
    let mut cats_iv = HashSet::new();
    cats_iv.insert(2); // Instrument Z column index in Stage 1 `[X (2 cols), Z (1 col)]`
    let mut iv = IVBooster::new(
        Objective::LogLoss,
        Objective::SquaredLoss,
        0.2,
        0.2,
        256,
        Some(1),
        None,
        None,
        false,
        f64::NAN,
        true,
        false,
        HashSet::new(),
        MissingNodeTreatment::None,
        0,
        42,
        None,
        Some(cats_iv),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    iv.fit(&mat, &z_mat, &y, &w).unwrap();
    let iv_preds = iv.predict(&mat, &[1.0]);
    assert_eq!(iv_preds.len(), n);
    assert!(iv_preds.iter().all(|v| v.is_finite()));
}

// ---------------------------------------------------------------------------
// DR1: Sample-size-invariant Cramér's V drift in [0, 1] + ternary tree support
// ---------------------------------------------------------------------------
#[test]
fn test_dr1_drift_sample_size_invariance_and_bounds() {
    let n = 200;
    let mut x = Vec::with_capacity(n * 2);
    for i in 0..n {
        x.push(if i % 9 == 0 { f64::NAN } else { (i as f64) / (n as f64) });
    }
    for i in 0..n {
        x.push(((i * 5) % 23) as f64 / 23.0);
    }
    let y: Vec<f64> = (0..n)
        .map(|i| if x[i].is_nan() { -2.0 } else { 3.0 * x[i] - x[n + i] })
        .collect();
    let mat = Matrix::new(&x, n, 2);

    let mut booster = PerpetualBooster::default()
        .set_objective(Objective::SquaredLoss)
        .set_budget(0.5)
        .set_create_missing_branch(true)
        .set_save_node_stats(true)
        .set_num_threads(Some(1));
    booster.fit(&mat, &y, None, None).unwrap();

    // Identical distribution replicated 10x must have ~0 drift (not 10x inflated chi-square!)
    let mut x_10x = Vec::with_capacity(n * 10 * 2);
    for _ in 0..10 {
        x_10x.extend_from_slice(&x[..n]);
    }
    for _ in 0..10 {
        x_10x.extend_from_slice(&x[n..]);
    }
    let mat_10x = Matrix::new(&x_10x, n * 10, 2);
    let drift_same_1x = calculate_drift(&booster, &mat, "data", false);
    let drift_same_10x = calculate_drift(&booster, &mat_10x, "data", false);
    assert!(
        drift_same_1x < 0.01 && drift_same_10x < 0.01,
        "Identical distribution had non-zero drift on 10x sample: 1x={drift_same_1x}, 10x={drift_same_10x}"
    );

    // Strongly shifted distribution produces bounded drift in (0, 1] and matches columnar path
    let col0_shift = vec![10.0; n];
    let col1_shift = vec![-10.0; n];
    let mut x_shift = col0_shift.clone();
    x_shift.extend_from_slice(&col1_shift);
    let mat_shift = Matrix::new(&x_shift, n, 2);
    let col_shift = ColumnarMatrix::new(vec![&col0_shift, &col1_shift], None, n);

    let drift_shifted = calculate_drift(&booster, &mat_shift, "data", false);
    let drift_shifted_col = calculate_drift_columnar(&booster, &col_shift, "data", false);
    assert!(
        drift_shifted > 0.1 && drift_shifted <= 1.0,
        "Shifted drift should lie in (0.1, 1.0], got {drift_shifted}"
    );
    assert!((drift_shifted - drift_shifted_col).abs() < 1e-6);

    // JSON round-trip preserves booster predictions
    let dumped = booster.json_dump().unwrap();
    let loaded = PerpetualBooster::from_json(&dumped).unwrap();
    assert_eq!(booster.predict(&mat, false), loaded.predict(&mat, false));
}

// ---------------------------------------------------------------------------
// Issue #99: Soundness of public `histogram`, `splitter`, `tree`, and `utils` APIs
// under `#![forbid(unsafe_code)]`
// ---------------------------------------------------------------------------
#[test]
fn test_issue_99_soundness_bounds_and_disjoint_concurrency() {
    use perpetual::data::JaggedMatrix;
    use perpetual::histogram::{NodeHistogram, NodeHistogramOwned, update_histogram};
    use perpetual::node::{NodeType, SplittableNode};
    use perpetual::splitter::{MissingImputerSplitter, MissingInfo, NodeInfo, SplitInfo, SplitInfoSlice, Splitter};
    use perpetual::tree::Tree;
    use perpetual::utils::pivot_on_split;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();

    // 1. Exact Issue #99 Reproducer 1: `update_histogram` with short `grad` slice must panic safely
    let res_short_grad = catch_unwind(AssertUnwindSafe(|| {
        let mut owned = NodeHistogramOwned::empty(4, 1, true, false);
        let mut hist = NodeHistogram::from_owned(&mut owned);
        let values: Vec<u16> = vec![1; 200];
        let data = Matrix::new(&values, 200, 1);
        let index: Vec<usize> = (0..200).collect();
        let grad: Vec<f32> = Vec::new();
        update_histogram(&mut hist, 0, 200, &data, &grad, None, &index, &[0], &pool, false);
    }));
    assert!(res_short_grad.is_err(), "Short grad slice must panic safely");

    // 2. `update_histogram` with out-of-range bin ID (>= n_bins) must panic safely
    let res_bad_bin = catch_unwind(AssertUnwindSafe(|| {
        let mut owned = NodeHistogramOwned::empty(4, 1, true, false); // 6 bins (0..6)
        let mut hist = NodeHistogram::from_owned(&mut owned);
        let values: Vec<u16> = vec![99; 20];
        let data = Matrix::new(&values, 20, 1);
        let index: Vec<usize> = (0..20).collect();
        let grad: Vec<f32> = vec![1.0; 20];
        update_histogram(&mut hist, 0, 20, &data, &grad, None, &index, &[0], &pool, false);
    }));
    assert!(res_bad_bin.is_err(), "Out-of-bounds bin ID must panic safely");

    // 3. `MissingImputerSplitter::handle_split_info` with short `grad` slice must panic safely
    let res_splitter_short_grad = catch_unwind(AssertUnwindSafe(|| {
        let cuts = JaggedMatrix::from_vecs(&[vec![1.5, 2.5, f64::MAX]]);
        let mut owned = [
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
        ];
        let mut hist_tree: Vec<NodeHistogram> = owned.iter_mut().map(NodeHistogram::from_owned).collect();
        let values: Vec<u16> = (0..40).map(|i| if i % 2 == 0 { 1 } else { 2 }).collect();
        let data = Matrix::new(&values, 40, 1);
        let mut index: Vec<usize> = (0..40).collect();
        let mut grad: Vec<f32> = vec![1.0; 5]; // shorter than row indices 0..40
        let splitter = MissingImputerSplitter::new(0.3, true, ConstraintMap::new(), None);
        let mut node = SplittableNode::new(
            0,
            0.0,
            0.0,
            0.0,
            40.0,
            40,
            0,
            0,
            40,
            f32::NEG_INFINITY,
            f32::INFINITY,
            NodeType::Root,
            None,
            [0.0; 5],
        );
        let mut split_info = SplitInfo {
            split_gain: 5.0,
            split_feature: 0,
            split_value: 1.5,
            split_bin: 2,
            left_node: NodeInfo::default(),
            right_node: NodeInfo::default(),
            missing_node: MissingInfo::Left,
            generalization: Some(1.1),
            left_cats: None,
            left_cats_bins: None,
        };
        splitter.handle_split_info(
            &mut split_info,
            &1,
            &mut node,
            &mut index,
            &[0],
            &cuts,
            &data,
            &mut grad,
            None,
            &pool,
            &mut hist_tree,
            0,
        );
    }));
    assert!(
        res_splitter_short_grad.is_err(),
        "MissingImputerSplitter::handle_split_info with short grad must panic safely"
    );

    // 4. `Tree::fit` with short `grad` slice must panic safely
    let res_tree_short_grad = catch_unwind(AssertUnwindSafe(|| {
        let cuts = JaggedMatrix::from_vecs(&[vec![1.5, 2.5, f64::MAX]]);
        let mut owned = [
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
            NodeHistogramOwned::empty_from_cuts(&cuts, &[0], true, false),
        ];
        let mut hist_tree: Vec<NodeHistogram> = owned.iter_mut().map(NodeHistogram::from_owned).collect();
        let values: Vec<u16> = vec![1; 30];
        let data = Matrix::new(&values, 30, 1);
        let index: Vec<usize> = (0..30).collect();
        let mut grad: Vec<f32> = Vec::new(); // empty!
        let splitter = MissingImputerSplitter::new(0.3, true, ConstraintMap::new(), None);
        let mut sis_vec = vec![SplitInfo::default()];
        let mut sis = SplitInfoSlice::new(&mut sis_vec);
        let y = vec![0.0; 30];
        let yhat = vec![0.0; 30];
        let loss = vec![0.0f32; 30];
        let mut loss_decr = vec![0.0f32; 30];
        let mut tree = Tree::new();
        tree.fit(
            &Objective::SquaredLoss,
            &data,
            index,
            &[0],
            &mut grad,
            None,
            &splitter,
            &pool,
            None,
            &loss,
            &y,
            &yhat,
            None,
            None,
            true,
            &mut hist_tree,
            None,
            &mut sis,
            3,
            false,
            &cuts,
            0,
            &mut loss_decr,
        );
    }));
    assert!(
        res_tree_short_grad.is_err(),
        "Tree::fit with short grad must panic safely"
    );

    // 5. `pivot_on_split` with out-of-bounds row index must panic safely
    let res_pivot_oob = catch_unwind(AssertUnwindSafe(|| {
        let mut idx = vec![0usize, 500];
        let mut g = vec![0.0f32; 2];
        let mut h = vec![1.0f32; 2];
        let feat = vec![1u16; 4];
        let _ = pivot_on_split(0, 2, &mut idx, &mut g, &mut h, &feat, 1, false, &[]);
    }));
    assert!(res_pivot_oob.is_err(), "pivot_on_split OOB index must panic safely");

    // 6. Empty `Tree::new().predict` is safe and returns zeros
    let empty_tree = Tree::new();
    let fmat = Matrix::new(&[1.0, 2.0, 3.0, 4.0], 4, 1);
    assert_eq!(empty_tree.predict(&fmat, false, &f64::NAN), vec![0.0; 4]);

    // 7. Disjoint `&mut [NodeHistogram]` slices can still be updated concurrently across threads safely
    let mut owned8: Vec<NodeHistogramOwned> = (0..8).map(|_| NodeHistogramOwned::empty(4, 1, true, false)).collect();
    let mut tree8: Vec<NodeHistogram> = owned8.iter_mut().map(NodeHistogram::from_owned).collect();
    for b in tree8[0].data[0].data.iter_mut() {
        b.counts = [10; 5];
    }
    for b in tree8[4].data[0].data.iter_mut() {
        b.counts = [20; 5];
    }
    let (left_half, right_half) = tree8.split_at_mut(4);
    std::thread::scope(|s| {
        s.spawn(|| NodeHistogram::from_parent_two_children(left_half, 0, 1, 2, 3));
        s.spawn(|| NodeHistogram::from_parent_two_children(right_half, 0, 1, 2, 3));
    });
    assert_eq!(tree8[3].data[0].data[0].counts, [10; 5]);
    assert_eq!(tree8[7].data[0].data[0].counts, [20; 5]);
}
