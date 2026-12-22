//! Policy Gradient Objective
//!
//! An inverse-propensity-weighted (IPW) objective that learns a policy
//! maximizing expected reward via gradient boosting.
//!
//! Two modes are supported:
//!
//! * **IPW** – Standard Inverse Propensity Weighting.
//! * **AIPW** (Augmented IPW / Doubly Robust) – Reduces variance by
//!   incorporating a baseline outcome model $\hat{\mu}(X)$.
use crate::metrics::evaluation::Metric;
use crate::objective::ObjectiveFunction;
use serde::{Deserialize, Serialize};

/// Minimum propensity clip for numerical safety.
const PROPENSITY_CLIP: f64 = 1e-3;

/// Policy learning mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PolicyMode {
    /// Standard Inverse Propensity Weighting.
    IPW,
    /// Augmented / Doubly Robust IPW with baseline outcome predictions.
    AIPW {
        /// Predicted baseline outcome $\hat{\mu}_1(X)$ for treated.
        mu_hat_1: Vec<f64>,
        /// Predicted baseline outcome $\hat{\mu}_0(X)$ for control.
        mu_hat_0: Vec<f64>,
    },
}

/// Policy Gradient Objective (Inverse Propensity Weighting).
///
/// Optimizes a policy score $F(x)$ to maximize the expected reward using
/// the Athey & Wager (2021) Policy Learning approach.
///
/// The learned policy assigns treatment $W = 1$ when $\sigma(F(x)) > 0.5$
/// (equivalently $F(x) > 0$).
///
/// For binary treatment $W \in \{0, 1\}$:
/// - The IPW pseudo-outcome for each sample is:
///   $$\Gamma_i = \frac{Y_i \cdot W_i}{p_i} - \frac{Y_i \cdot (1 - W_i)}{1 - p_i}$$
/// - The objective reduces to logistic regression weighted by $|\Gamma_i|$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyObjective {
    /// Observed binary treatment assignment (0 or 1).
    pub treatment: Vec<u8>,
    /// Estimated propensity score $P(W=1|X)$ for each sample.
    pub propensity: Vec<f64>,
    /// Policy mode: IPW or AIPW.
    pub mode: PolicyMode,
}

impl PolicyObjective {
    /// Create a new IPW `PolicyObjective`.
    ///
    /// * `treatment` - Binary treatment assignments.
    /// * `propensity` - Estimated $P(W=1|X)$ for each sample.
    pub fn new(treatment: Vec<u8>, propensity: Vec<f64>) -> Self {
        Self {
            treatment,
            propensity,
            mode: PolicyMode::IPW,
        }
    }

    /// Create a new AIPW (Doubly Robust) `PolicyObjective`.
    ///
    /// * `treatment` - Binary treatment assignments.
    /// * `propensity` - Estimated $P(W=1|X)$ for each sample.
    /// * `mu_hat_1` - Predicted baseline outcome $\hat{\mu}_1(X)$ for treated.
    /// * `mu_hat_0` - Predicted baseline outcome $\hat{\mu}_0(X)$ for control.
    pub fn new_aipw(treatment: Vec<u8>, propensity: Vec<f64>, mu_hat_1: Vec<f64>, mu_hat_0: Vec<f64>) -> Self {
        Self {
            treatment,
            propensity,
            mode: PolicyMode::AIPW { mu_hat_1, mu_hat_0 },
        }
    }

    /// Compute the IPW or AIPW pseudo-outcome $\Gamma_i$ for each sample.
    ///
    /// $$\Gamma_i^{IPW} = \frac{Y_i W_i}{p_i} - \frac{Y_i (1-W_i)}{1-p_i}$$
    ///
    /// $$\Gamma_i^{AIPW} = (\hat{\mu}_1 - \hat{\mu}_0)
    ///     + \frac{W_i (Y_i - \hat{\mu}_1)}{p_i}
    ///     - \frac{(1-W_i)(Y_i - \hat{\mu}_0)}{1-p_i}$$
    #[inline]
    fn pseudo_outcome_single(&self, i: usize, yi: f64) -> f64 {
        let w = self.treatment[i] as f64;
        let p = self.propensity[i].clamp(PROPENSITY_CLIP, 1.0 - PROPENSITY_CLIP);
        match &self.mode {
            PolicyMode::IPW => yi * w / p - yi * (1.0 - w) / (1.0 - p),
            PolicyMode::AIPW { mu_hat_1, mu_hat_0 } => {
                let m1 = mu_hat_1[i];
                let m0 = mu_hat_0[i];
                (m1 - m0) + w * (yi - m1) / p - (1.0 - w) * (yi - m0) / (1.0 - p)
            }
        }
    }
}

impl ObjectiveFunction for PolicyObjective {
    fn loss(&self, y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> Vec<f32> {
        let n = y.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let g = self.pseudo_outcome_single(i, y[i]);
            let score = yhat[i];
            let target = if g >= 0.0 { 1.0 } else { 0.0 };
            let w = g.abs() * sample_weight.map_or(1.0, |sw| sw[i]);
            let bce = score.max(0.0) - target * score + (-score.abs()).exp().ln_1p();
            out.push((w * bce) as f32);
        }
        out
    }

    fn gradient(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let n = y.len();
        let mut grad = Vec::with_capacity(n);
        let mut hess = Vec::with_capacity(n);

        for i in 0..n {
            let g_pseudo = self.pseudo_outcome_single(i, y[i]);
            let score = yhat[i];
            let sigma = 1.0 / (1.0 + (-score).exp());

            let target = if g_pseudo >= 0.0 { 1.0 } else { 0.0 };
            let weight = g_pseudo.abs() * sample_weight.map_or(1.0, |sw| sw[i]);

            grad.push((weight * (sigma - target)) as f32);
            hess.push((weight * sigma * (1.0 - sigma)) as f32);
        }

        (grad, Some(hess))
    }

    fn gradient_and_loss_into(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
        grad: &mut [f32],
        hess: &mut Option<Vec<f32>>,
        loss: &mut [f32],
    ) {
        let n = y.len();
        let h_buf = hess.get_or_insert_with(|| vec![0.0; n]);
        if h_buf.len() != n {
            h_buf.resize(n, 0.0);
        }
        for i in 0..n {
            let g_pseudo = self.pseudo_outcome_single(i, y[i]);
            let score = yhat[i];
            let sigma = 1.0 / (1.0 + (-score).exp());

            let target = if g_pseudo >= 0.0 { 1.0 } else { 0.0 };
            let weight = g_pseudo.abs() * sample_weight.map_or(1.0, |sw| sw[i]);
            let bce = score.max(0.0) - target * score + (-score.abs()).exp().ln_1p();

            grad[i] = (weight * (sigma - target)) as f32;
            h_buf[i] = (weight * sigma * (1.0 - sigma)) as f32;
            loss[i] = (weight * bce) as f32;
        }
    }

    fn initial_value(&self, _y: &[f64], _sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> f64 {
        0.0
    }

    fn default_metric(&self) -> Metric {
        Metric::LogLoss
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}
