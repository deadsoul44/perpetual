//! Fairness Objective
//!
//! An in-processing fairness objective that adds a regularization penalty
//! to the standard log-loss gradient.  Two modes are supported:
//!
//! * **Demographic Parity** — penalizes correlation between $\hat{Y}$ and $S$.
//! * **Equalized Odds** — penalizes correlation between $\hat{Y}$ and $S$
//!   *conditionally* within each class of the true label $Y$.
use crate::metrics::evaluation::Metric;
use crate::objective::ObjectiveFunction;
use serde::{Deserialize, Serialize};

/// Which fairness criterion to enforce.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FairnessType {
    /// Penalize overall disparity: $\text{Mean}(\hat{p}|S\!=\!1) - \text{Mean}(\hat{p}|S\!=\!0)$.
    DemographicParity,
    /// Penalize disparity within each label class (Equalized Odds):
    /// $\sum_{y \in \{0,1\}} \bigl(\text{Mean}(\hat{p}|S\!=\!1, Y\!=\!y) - \text{Mean}(\hat{p}|S\!=\!0, Y\!=\!y)\bigr)^2$.
    EqualizedOdds,
}

/// Fairness Objective (In-processing).
///
/// Adds a regularization term to log-loss to penalize predictions that
/// correlate with a sensitive attribute $S$.
///
/// $$L = \text{LogLoss} + \lambda \cdot \text{Penalty}(\hat{Y}, S)$$
///
/// The penalty form depends on the chosen [`FairnessType`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FairnessObjective {
    /// Group membership vector (e.g., 0 or 1 for each sample).
    pub sensitive_attr: Vec<i32>,
    /// Penalty strength for the fairness regularization term.
    pub lambda: f32,
    /// Fairness criterion to enforce.
    pub fairness_type: FairnessType,
}

impl FairnessObjective {
    /// Create a new `FairnessObjective` with Demographic Parity.
    ///
    /// * `sensitive_attr` - Binary group membership for each sample.
    /// * `lambda` - Strength of the fairness penalty.
    pub fn new(sensitive_attr: Vec<i32>, lambda: f32) -> Self {
        Self {
            sensitive_attr,
            lambda,
            fairness_type: FairnessType::DemographicParity,
        }
    }

    /// Create a new `FairnessObjective` with a specific fairness type.
    pub fn with_type(sensitive_attr: Vec<i32>, lambda: f32, fairness_type: FairnessType) -> Self {
        Self {
            sensitive_attr,
            lambda,
            fairness_type,
        }
    }
}

/// Accumulator for group-conditional statistics.
#[derive(Default)]
struct GroupStats {
    sum: f64,
    count: f64,
}

impl GroupStats {
    fn mean(&self) -> f64 {
        if self.count < 1.0 { 0.0 } else { self.sum / self.count }
    }
    fn safe_count(&self) -> f64 {
        if self.count < 1.0 { 1.0 } else { self.count }
    }
}

#[inline]
fn stable_bce(y: f64, yhat: f64) -> f64 {
    yhat.max(0.0) - y * yhat + (-yhat.abs()).exp().ln_1p()
}

impl ObjectiveFunction for FairnessObjective {
    fn loss(&self, y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> Vec<f32> {
        let n = y.len();
        if n == 0 {
            return Vec::new();
        }
        let probs: Vec<f64> = yhat.iter().map(|yh| 1.0 / (1.0 + (-yh).exp())).collect();
        let mut loss = Vec::with_capacity(n);

        for i in 0..n {
            let sw = sample_weight.map_or(1.0, |w| w[i]);
            loss.push((stable_bce(y[i], yhat[i]) * sw) as f32);
        }

        let n_f64 = n as f64;

        match &self.fairness_type {
            FairnessType::DemographicParity => {
                let mut s1 = GroupStats::default();
                let mut s0 = GroupStats::default();
                for (i, &p) in probs.iter().enumerate() {
                    if self.sensitive_attr[i] == 1 {
                        s1.sum += p;
                        s1.count += 1.0;
                    } else {
                        s0.sum += p;
                        s0.count += 1.0;
                    }
                }
                let diff = s1.mean() - s0.mean();
                let p_per_n = ((self.lambda as f64) * diff * diff) as f32;
                for l in loss.iter_mut() {
                    *l += p_per_n;
                }
            }
            FairnessType::EqualizedOdds => {
                let mut s0_y0 = GroupStats::default();
                let mut s0_y1 = GroupStats::default();
                let mut s1_y0 = GroupStats::default();
                let mut s1_y1 = GroupStats::default();

                for i in 0..n {
                    let p = probs[i];
                    let label = if y[i] >= 0.5 { 1 } else { 0 };
                    let group = self.sensitive_attr[i];
                    match (group, label) {
                        (1, 1) => {
                            s1_y1.sum += p;
                            s1_y1.count += 1.0;
                        }
                        (1, 0) => {
                            s1_y0.sum += p;
                            s1_y0.count += 1.0;
                        }
                        (_, 1) => {
                            s0_y1.sum += p;
                            s0_y1.count += 1.0;
                        }
                        (_, 0) => {
                            s0_y0.sum += p;
                            s0_y0.count += 1.0;
                        }
                        _ => unreachable!(),
                    }
                }

                let diff_y0 = s1_y0.mean() - s0_y0.mean();
                let diff_y1 = s1_y1.mean() - s0_y1.mean();

                let penalty = (self.lambda as f64) * (diff_y0 * diff_y0 + diff_y1 * diff_y1) * n_f64;
                let p_per_n = (penalty / n_f64) as f32;

                for l in loss.iter_mut() {
                    *l += p_per_n;
                }
            }
        }

        loss
    }

    fn gradient(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let n = y.len();
        let mut grad = vec![0.0; n];
        let mut hess = Some(vec![0.0; n]);
        let mut loss = vec![0.0; n];
        self.gradient_and_loss_into(y, yhat, sample_weight, None, &mut grad, &mut hess, &mut loss);
        (grad, hess)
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
        if n == 0 {
            return;
        }

        let probs: Vec<f64> = yhat.iter().map(|yh| 1.0 / (1.0 + (-yh).exp())).collect();
        let n_f64 = n as f64;
        let lam = self.lambda as f64;

        match &self.fairness_type {
            FairnessType::DemographicParity => {
                let mut s1 = GroupStats::default();
                let mut s0 = GroupStats::default();
                for (i, &p) in probs.iter().enumerate() {
                    if self.sensitive_attr[i] == 1 {
                        s1.sum += p;
                        s1.count += 1.0;
                    } else {
                        s0.sum += p;
                        s0.count += 1.0;
                    }
                }
                let diff = s1.mean() - s0.mean();
                let p_per_n = (lam * diff * diff) as f32;
                let cnt1 = s1.safe_count();
                let cnt0 = s0.safe_count();

                for i in 0..n {
                    let sw = sample_weight.map_or(1.0, |w| w[i]);
                    let p = probs[i];
                    let dp = p * (1.0 - p);
                    let mut g = (p - y[i]) * sw;
                    let (sign, cnt) = if self.sensitive_attr[i] == 1 {
                        (1.0, cnt1)
                    } else {
                        (-1.0, cnt0)
                    };
                    let d_diff = sign * dp / cnt;
                    g += 2.0 * lam * diff * d_diff * n_f64;
                    let h = (dp * sw + 2.0 * lam * n_f64 * d_diff * d_diff).max(1e-16);

                    grad[i] = g as f32;
                    h_buf[i] = h as f32;
                    loss[i] = (stable_bce(y[i], yhat[i]) * sw) as f32 + p_per_n;
                }
            }
            FairnessType::EqualizedOdds => {
                let mut s0_y0 = GroupStats::default();
                let mut s0_y1 = GroupStats::default();
                let mut s1_y0 = GroupStats::default();
                let mut s1_y1 = GroupStats::default();

                for i in 0..n {
                    let p = probs[i];
                    let label = if y[i] >= 0.5 { 1 } else { 0 };
                    let group = self.sensitive_attr[i];
                    match (group, label) {
                        (1, 1) => {
                            s1_y1.sum += p;
                            s1_y1.count += 1.0;
                        }
                        (1, 0) => {
                            s1_y0.sum += p;
                            s1_y0.count += 1.0;
                        }
                        (_, 1) => {
                            s0_y1.sum += p;
                            s0_y1.count += 1.0;
                        }
                        (_, 0) => {
                            s0_y0.sum += p;
                            s0_y0.count += 1.0;
                        }
                        _ => unreachable!(),
                    }
                }

                let diff_y0 = s1_y0.mean() - s0_y0.mean();
                let diff_y1 = s1_y1.mean() - s0_y1.mean();
                let p_per_n = (lam * (diff_y0 * diff_y0 + diff_y1 * diff_y1)) as f32;

                for i in 0..n {
                    let sw = sample_weight.map_or(1.0, |w| w[i]);
                    let p = probs[i];
                    let dp = p * (1.0 - p);
                    let mut g = (p - y[i]) * sw;

                    let label = if y[i] >= 0.5 { 1 } else { 0 };
                    let (diff, cnt_s1, cnt_s0) = if label == 1 {
                        (diff_y1, s1_y1.safe_count(), s0_y1.safe_count())
                    } else {
                        (diff_y0, s1_y0.safe_count(), s0_y0.safe_count())
                    };
                    let (sign, cnt) = if self.sensitive_attr[i] == 1 {
                        (1.0, cnt_s1)
                    } else {
                        (-1.0, cnt_s0)
                    };
                    let d_diff = sign * dp / cnt;
                    g += 2.0 * lam * diff * d_diff * n_f64;
                    let h = (dp * sw + 2.0 * lam * n_f64 * d_diff * d_diff).max(1e-16);

                    grad[i] = g as f32;
                    h_buf[i] = h as f32;
                    loss[i] = (stable_bce(y[i], yhat[i]) * sw) as f32 + p_per_n;
                }
            }
        }
    }

    fn initial_value(&self, y: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> f64 {
        if y.is_empty() {
            return 0.0;
        }
        let (ytot, ntot) = match sample_weight {
            Some(sw) => {
                let mut ytot = 0.0;
                let mut ntot = 0.0;
                for i in 0..y.len() {
                    ytot += sw[i] * y[i];
                    ntot += sw[i];
                }
                (ytot, ntot)
            }
            None => (y.iter().sum::<f64>(), y.len() as f64),
        };
        if ntot <= 0.0 {
            return 0.0;
        }
        let eps = 1e-7 * ntot;
        let y_clamped = ytot.clamp(eps, ntot - eps);
        (y_clamped / (ntot - y_clamped)).ln()
    }

    fn default_metric(&self) -> Metric {
        Metric::LogLoss
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fairness_dp() {
        let sensitive = vec![1, 0, 1, 0];
        let y = vec![1.0, 1.0, 0.0, 0.0];
        let yhat = vec![0.0, 0.0, 0.0, 0.0]; // initial probs 0.5
        let obj = FairnessObjective::new(sensitive, 1.0);

        // Initial value test
        assert!((obj.initial_value(&y, None::<&[f64]>, None::<&[u64]>) - 0.0).abs() < 1e-6);

        let loss = obj.loss(&y, &yhat, None::<&[f64]>, None::<&[u64]>);
        assert_eq!(loss.len(), 4);

        let (g, h) = obj.gradient(&y, &yhat, None::<&[f64]>, None::<&[u64]>);
        assert_eq!(g.len(), 4);
        assert!(h.is_some());
    }

    #[test]
    fn test_fairness_eo() {
        let sensitive = vec![1, 0, 1, 0];
        let y = vec![1.0, 1.0, 0.0, 0.0];
        let yhat = vec![0.0, 0.0, 0.0, 0.0];
        let obj = FairnessObjective::with_type(sensitive, 1.0, FairnessType::EqualizedOdds);

        let loss = obj.loss(&y, &yhat, None::<&[f64]>, None::<&[u64]>);
        assert_eq!(loss.len(), 4);

        let (g, h) = obj.gradient(&y, &yhat, None::<&[f64]>, None::<&[u64]>);
        assert_eq!(g.len(), 4);
        assert!(h.is_some());
    }
}
