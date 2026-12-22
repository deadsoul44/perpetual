//! Double / Debiased Machine Learning (DML) Objective
//!
//! Implements the Chernozhukov et al. (2018) partial-linear model objective
//! for the *effect model* stage in a DML pipeline.
//!
//! # Partial-Linear Model
//!
//! $$Y = \theta(X) \cdot W + g(X) + \epsilon$$
//!
//! where $\theta(X)$ is the heterogeneous treatment effect being learned.
//!
//! The DML approach orthogonalizes both the treatment and outcome with
//! respect to the nuisance function $g(X)$ and $m(X) = E[W|X]$:
//!
//! $$\tilde{Y} = Y - \hat{g}(X), \quad \tilde{W} = W - \hat{m}(X)$$
//!
//! The effect model then minimizes:
//! $$L = \bigl(\tilde{Y} - \theta(X) \cdot \tilde{W}\bigr)^2$$
//!
//! This is mathematically equivalent to the R-Learner objective, but the
//! naming and framing follow the DML literature.  The key difference from
//! [`RLearnerObjective`](super::objective::RLearnerObjective) is conceptual:
//! DML emphasizes cross-fitting for valid inference, while R-Learner is
//! framed as a meta-algorithm.  In practice, both can use this objective.
//!
//! ## Cross-fitting
//!
//! DML requires that nuisance parameters $\hat{g}(X)$ and $\hat{m}(X)$ be
//! estimated on a *separate* fold from the one used to fit $\theta(X)$.
//! This objective **does not** enforce cross-fitting internally — users
//! should provide cross-fitted residuals or use the Python-side `DRLearner`
//! which handles it automatically.

use crate::causal::{kfold_indices, subset_matrix_data};
use crate::data::Matrix;
use crate::errors::PerpetualError;
use crate::metrics::evaluation::Metric;
use crate::objective::ObjectiveFunction;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Minimum hessian floor for numerical stability.
const HESSIAN_FLOOR: f64 = 1e-6;

/// Double Machine Learning (DML) objective for heterogeneous treatment effects.
///
/// Fits $\theta(X)$ by minimizing the orthogonalized squared loss:
/// $$L = \frac{1}{2}\bigl(\tilde{Y}_i - \theta(X_i) \cdot \tilde{W}_i\bigr)^2$$
///
/// where:
/// * $\tilde{Y}_i = Y_i - \hat{g}(X_i)$ — outcome residual,
/// * $\tilde{W}_i = W_i - \hat{m}(X_i)$ — treatment residual.
///
/// # Usage
///
/// Supply pre-computed residuals from cross-fitted nuisance models.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DMLObjective {
    /// Outcome residuals: $\tilde{Y}_i = Y_i - \hat{g}(X_i)$.
    pub y_residual: Vec<f64>,
    /// Treatment residuals: $\tilde{W}_i = W_i - \hat{m}(X_i)$.
    pub w_residual: Vec<f64>,
}

impl DMLObjective {
    /// Create a new `DMLObjective`.
    ///
    /// # Arguments
    ///
    /// * `y_residual` - Outcome residuals (cross-fitted).
    /// * `w_residual` - Treatment residuals (cross-fitted).
    ///
    /// # Panics
    ///
    /// Panics if the two vectors have different lengths.
    pub fn new(y_residual: Vec<f64>, w_residual: Vec<f64>) -> Self {
        assert_eq!(
            y_residual.len(),
            w_residual.len(),
            "y_residual and w_residual must have the same length"
        );
        Self { y_residual, w_residual }
    }
}

impl ObjectiveFunction for DMLObjective {
    fn loss(&self, _y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> Vec<f32> {
        let n = yhat.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let diff = self.y_residual[i] - yhat[i] * self.w_residual[i];
            let sw = sample_weight.map_or(1.0, |w| w[i]);
            out.push((0.5 * diff * diff * sw) as f32);
        }
        out
    }

    fn gradient(
        &self,
        _y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let n = yhat.len();
        let mut grad = Vec::with_capacity(n);
        let mut hess = Vec::with_capacity(n);

        for (i, &theta) in yhat.iter().enumerate().take(n) {
            let yr = self.y_residual[i];
            let wr = self.w_residual[i];
            let sw = sample_weight.map_or(1.0, |w| w[i]);

            let g = (-wr * yr + theta * wr * wr) * sw;
            let h = ((wr * wr) * sw).max(HESSIAN_FLOOR);

            grad.push(g as f32);
            hess.push(h as f32);
        }

        (grad, Some(hess))
    }

    fn gradient_and_loss_into(
        &self,
        _y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
        grad: &mut [f32],
        hess: &mut Option<Vec<f32>>,
        loss: &mut [f32],
    ) {
        let n = yhat.len();
        let h_buf = hess.get_or_insert_with(|| vec![0.0; n]);
        if h_buf.len() != n {
            h_buf.resize(n, 0.0);
        }
        for i in 0..n {
            let yr = self.y_residual[i];
            let wr = self.w_residual[i];
            let diff = yr - yhat[i] * wr;
            let sw = sample_weight.map_or(1.0, |w| w[i]);

            grad[i] = (-wr * diff * sw) as f32;
            h_buf[i] = ((wr * wr) * sw).max(HESSIAN_FLOOR) as f32;
            loss[i] = (0.5 * diff * diff * sw) as f32;
        }
    }

    fn initial_value(&self, _y: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..self.y_residual.len() {
            let sw = sample_weight.map_or(1.0, |w| w[i]);
            let yr = self.y_residual[i];
            let wr = self.w_residual[i];
            num += sw * yr * wr;
            den += sw * wr * wr;
        }
        if den.abs() < HESSIAN_FLOOR { 0.0 } else { num / den }
    }

    fn default_metric(&self) -> Metric {
        Metric::RootMeanSquaredError
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

// Helper to create a base booster configuration
#[allow(clippy::too_many_arguments)]
fn create_booster(
    budget: f32,
    objective: crate::objective::Objective,
    max_bin: u16,
    num_threads: Option<usize>,
    monotone_constraints: Option<crate::constraints::ConstraintMap>,
    interaction_constraints: Option<Vec<Vec<usize>>>,
    force_children_to_bound_parent: bool,
    missing: f64,
    allow_missing_splits: bool,
    create_missing_branch: bool,
    terminate_missing_features: std::collections::HashSet<usize>,
    missing_node_treatment: crate::booster::config::MissingNodeTreatment,
    log_iterations: usize,
    seed: u64,
    reset: Option<bool>,
    categorical_features: Option<std::collections::HashSet<usize>>,
    timeout: Option<f32>,
    iteration_limit: Option<usize>,
    memory_limit: Option<f32>,
    stopping_rounds: Option<usize>,
) -> Result<crate::booster::core::PerpetualBooster, crate::errors::PerpetualError> {
    crate::booster::core::PerpetualBooster::new(
        objective,
        budget,
        f64::NAN, // Ensure default base_score logic
        max_bin,
        num_threads,
        monotone_constraints,
        interaction_constraints,
        force_children_to_bound_parent,
        missing,
        allow_missing_splits,
        create_missing_branch,
        terminate_missing_features,
        missing_node_treatment,
        log_iterations,
        seed,
        reset,
        categorical_features,
        timeout,
        iteration_limit,
        memory_limit,
        stopping_rounds,
        false,
    )
}

/// Native Double Machine Learning (DML) Estimator.
///
/// Implements K-fold cross-fitting and ATE inference in Rust.
#[derive(Serialize, Deserialize)]
pub struct DMLEstimator {
    /// Effect model.
    pub effect_model: crate::booster::core::PerpetualBooster,
    /// Estimated Average Treatment Effect (ATE).
    pub ate: f64,
    /// Standard error of the ATE.
    pub ate_se: f64,
    /// Lower bound of the 95% confidence interval for the ATE.
    pub ate_ci_lower: f64,
    /// Upper bound of the 95% confidence interval for the ATE.
    pub ate_ci_upper: f64,
    /// Number of folds
    n_folds: usize,
    /// Clip threshold for numerical stability
    clip: f64,
}

impl DMLEstimator {
    /// Create a new `DMLEstimator`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        budget: f32,
        n_folds: usize,
        clip: f64,
        max_bin: u16,
        num_threads: Option<usize>,
        monotone_constraints: Option<crate::constraints::ConstraintMap>,
        interaction_constraints: Option<Vec<Vec<usize>>>,
        force_children_to_bound_parent: bool,
        missing: f64,
        allow_missing_splits: bool,
        create_missing_branch: bool,
        terminate_missing_features: std::collections::HashSet<usize>,
        missing_node_treatment: crate::booster::config::MissingNodeTreatment,
        log_iterations: usize,
        seed: u64,
        reset: Option<bool>,
        categorical_features: Option<std::collections::HashSet<usize>>,
        timeout: Option<f32>,
        iteration_limit: Option<usize>,
        memory_limit: Option<f32>,
        stopping_rounds: Option<usize>,
    ) -> Result<Self, crate::errors::PerpetualError> {
        if n_folds < 2 {
            return Err(PerpetualError::InvalidParameter(
                "n_folds".to_string(),
                ">= 2".to_string(),
                n_folds.to_string(),
            ));
        }
        if !clip.is_finite() || clip <= 0.0 {
            return Err(PerpetualError::InvalidParameter(
                "clip".to_string(),
                "> 0.0".to_string(),
                clip.to_string(),
            ));
        }

        let effect_model = create_booster(
            budget,
            crate::objective::Objective::SquaredLoss, // Dummy objective initially
            max_bin,
            num_threads,
            monotone_constraints,
            interaction_constraints,
            force_children_to_bound_parent,
            missing,
            allow_missing_splits,
            create_missing_branch,
            terminate_missing_features,
            missing_node_treatment,
            log_iterations,
            seed,
            reset,
            categorical_features,
            timeout,
            iteration_limit,
            memory_limit,
            stopping_rounds,
        )?;

        Ok(Self {
            effect_model,
            ate: 0.0,
            ate_se: 0.0,
            ate_ci_lower: 0.0,
            ate_ci_upper: 0.0,
            n_folds,
            clip,
        })
    }

    pub fn fit(&mut self, x: &Matrix<f64>, w: &[f64], y: &[f64]) -> Result<(), crate::errors::PerpetualError> {
        let n = x.rows;
        if self.n_folds < 2 {
            return Err(PerpetualError::InvalidParameter(
                "n_folds".to_string(),
                ">= 2".to_string(),
                self.n_folds.to_string(),
            ));
        }
        if !self.clip.is_finite() || self.clip <= 0.0 {
            return Err(PerpetualError::InvalidParameter(
                "clip".to_string(),
                "> 0.0".to_string(),
                self.clip.to_string(),
            ));
        }
        if n < self.n_folds || w.len() != n || y.len() != n {
            return Err(PerpetualError::InvalidParameter(
                "rows".to_string(),
                format!("x.rows == w.len() == y.len() >= n_folds ({})", self.n_folds),
                format!("x.rows={n}, w.len={}, y.len={}", w.len(), y.len()),
            ));
        }

        let mut y_residual = vec![0.0; n];
        let mut w_residual = vec![0.0; n];

        let is_binary_w = w.iter().all(|&wi| wi == 0.0 || wi == 1.0) && w.contains(&0.0) && w.contains(&1.0);

        let splits = if is_binary_w {
            crate::causal::stratified_kfold_indices(w, self.n_folds, self.effect_model.cfg.seed)
        } else {
            kfold_indices(n, self.n_folds, self.effect_model.cfg.seed)
        };

        let mut base_template = self.effect_model.clone();
        base_template.cfg.objective = crate::objective::Objective::SquaredLoss;

        let clip_val = 1.0 / self.clip;

        for (train_idx, test_idx) in &splits {
            let train_x_data = subset_matrix_data(x, train_idx);
            let train_y: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
            let train_w: Vec<f64> = train_idx.iter().map(|&i| w[i]).collect();
            let train_matrix = Matrix::new(&train_x_data, train_idx.len(), x.cols);

            let test_x_data = subset_matrix_data(x, test_idx);
            let test_y: Vec<f64> = test_idx.iter().map(|&i| y[i]).collect();
            let test_w: Vec<f64> = test_idx.iter().map(|&i| w[i]).collect();
            let test_matrix = Matrix::new(&test_x_data, test_idx.len(), x.cols);

            // Outcome nuisance g(X) = E[Y | X]
            let mut g_model = base_template.clone();
            g_model.fit(&train_matrix, &train_y, None, None)?;
            let g_preds = g_model.predict(&test_matrix, true);

            // Treatment nuisance m(X) = E[W | X]
            let fold_has_both_classes = is_binary_w && train_w.contains(&0.0) && train_w.contains(&1.0);
            let m_preds = if fold_has_both_classes {
                let mut m_model = base_template.clone();
                m_model.cfg.objective = crate::objective::Objective::LogLoss;
                m_model.fit(&train_matrix, &train_w, None, None)?;
                let min_p = self.clip.min(0.49);
                m_model
                    .predict_proba(&test_matrix, true, false)
                    .into_iter()
                    .map(|p| p.clamp(min_p, 1.0 - min_p))
                    .collect::<Vec<f64>>()
            } else {
                let mut m_model = base_template.clone();
                m_model.fit(&train_matrix, &train_w, None, None)?;
                m_model.predict(&test_matrix, true)
            };

            for (i, &original_idx) in test_idx.iter().enumerate() {
                y_residual[original_idx] = test_y[i] - g_preds[i];
                let w_res = (test_w[i] - m_preds[i]).clamp(-clip_val, clip_val);
                w_residual[original_idx] = w_res;
            }
        }

        // Cross-fitted out-of-fold theta_{(-k)}(X_i) for unbiased Neyman-orthogonal ATE & SE inference
        // (Chernozhukov et al., 2018, Definition 3.2).
        let mut theta_oof = vec![0.0; n];
        for (train_idx, test_idx) in &splits {
            let train_x_data = subset_matrix_data(x, train_idx);
            let train_yr: Vec<f64> = train_idx.iter().map(|&i| y_residual[i]).collect();
            let train_wr: Vec<f64> = train_idx.iter().map(|&i| w_residual[i]).collect();
            let train_matrix = Matrix::new(&train_x_data, train_idx.len(), x.cols);

            let test_x_data = subset_matrix_data(x, test_idx);
            let test_matrix = Matrix::new(&test_x_data, test_idx.len(), x.cols);

            let mut fold_effect = base_template.clone();
            fold_effect.cfg.objective =
                crate::objective::Objective::Custom(Arc::new(DMLObjective::new(train_yr.clone(), train_wr)));
            fold_effect.fit(&train_matrix, &train_yr, None, None)?;
            let preds = fold_effect.predict(&test_matrix, true);
            for (i, &orig_idx) in test_idx.iter().enumerate() {
                theta_oof[orig_idx] = preds[i];
            }
        }

        // Fit final CATE Effect Model on all cross-fitted residuals for `predict(X)`.
        let dml_obj = DMLObjective::new(y_residual.clone(), w_residual.clone());
        self.effect_model.cfg.objective = crate::objective::Objective::Custom(Arc::new(dml_obj));
        self.effect_model.fit(x, &y_residual, None, None)?;

        let j_denom: f64 = w_residual.iter().map(|&wr| wr * wr).sum::<f64>() / (n as f64);
        let mut pseudo_ate = Vec::with_capacity(n);
        if j_denom > 1e-12 {
            for i in 0..n {
                let wr = w_residual[i];
                let yr = y_residual[i];
                let theta = theta_oof[i];
                let ortho_correction = wr * (yr - theta * wr) / j_denom;
                pseudo_ate.push(theta + ortho_correction);
            }
        } else {
            pseudo_ate.extend_from_slice(&theta_oof[..n]);
        }

        self.ate = pseudo_ate.iter().sum::<f64>() / (n as f64);

        let variance = if n > 1 {
            let sum_sq: f64 = pseudo_ate
                .iter()
                .map(|&phi| {
                    let diff = phi - self.ate;
                    diff * diff
                })
                .sum();
            sum_sq / ((n - 1) as f64)
        } else {
            0.0
        };

        self.ate_se = (variance / (n as f64)).sqrt();

        // 95% Confidence Intervals (Z = 1.959963984540054)
        const Z_95: f64 = 1.959963984540054;
        self.ate_ci_lower = self.ate - Z_95 * self.ate_se;
        self.ate_ci_upper = self.ate + Z_95 * self.ate_se;

        Ok(())
    }

    pub fn predict(&self, x: &Matrix<f64>) -> Vec<f64> {
        self.effect_model.predict(x, true)
    }
}
