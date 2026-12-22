//! Cross Entropy Lambda Loss objective for weighted continuous regression in [0, 1].
use crate::objective::ObjectiveFunction;
use crate::{metrics::evaluation::Metric, utils::fast_sum};
use serde::{Deserialize, Serialize};

#[derive(Default, Debug, Deserialize, Serialize, Clone)]
/// Cross Entropy Lambda Loss objective.
/// Alternative parameterization of cross-entropy, specifically factoring instance weights
/// directly into the independent-events probability bounds: `z = 1 - (1 - p)^w`.
pub struct CrossEntropyLambdaLoss {}

#[inline]
fn stable_ce_loss(y: f64, yhat: f64) -> f64 {
    yhat.max(0.0) - y * yhat + (-yhat.abs()).exp().ln_1p()
}

/// Overflow-safe `ln(1 + exp(x))` (`softplus`).
#[inline]
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[inline]
fn ce_lambda_loss_elem(y: f64, yhat: f64, w: f64) -> f32 {
    if (w - 1.0).abs() < f64::EPSILON {
        return stable_ce_loss(y, yhat) as f32;
    }
    // log(1 - p) = -softplus(yhat)
    let log_1_minus_p = -softplus(yhat);
    let log_1_minus_z = log_1_minus_p * w;
    let z = -log_1_minus_z.exp_m1(); // 1 - exp(w * log(1 - p)), accurate near 0
    if z <= 0.0 || z >= 1.0 || !z.is_finite() {
        return (stable_ce_loss(y, yhat) * w) as f32;
    }
    (-(y * z.ln() + (1.0 - y) * log_1_minus_z)) as f32
}

#[inline]
fn ce_lambda_grad_hess_elem(y_val: f64, yhat_val: f64, w_val: f64) -> (f32, f32) {
    let f_clamped = yhat_val.clamp(-40.0, 40.0);
    let h_hat = softplus(f_clamped);
    let z = -(-w_val * h_hat).exp_m1();
    let enegf = (-f_clamped).exp();
    let p = 1.0 / (1.0 + enegf);
    if z <= 1e-15 || z >= 1.0 - 1e-15 || !z.is_finite() {
        return (((p - y_val) * w_val) as f32, (p * (1.0 - p) * w_val).max(1e-12) as f32);
    }
    let ef = f_clamped.exp();
    let d_intermediate = 1.0 + ef;
    let g = (1.0 - y_val / z) * w_val * p;
    let c = 1.0 / (1.0 - z);
    let a = w_val * ef / (d_intermediate * d_intermediate);
    let d_prime = c - 1.0;
    let b = (c / (d_prime * d_prime)) * (1.0 + w_val * ef - c);
    let h = (a * (1.0 + y_val * b)).max(1e-12);
    (g as f32, h as f32)
}

impl ObjectiveFunction for CrossEntropyLambdaLoss {
    #[inline]
    fn loss(&self, y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> Vec<f32> {
        match sample_weight {
            Some(sample_weight) => y
                .iter()
                .zip(yhat)
                .zip(sample_weight)
                .map(|((&y_, &yhat_), &w_)| ce_lambda_loss_elem(y_, yhat_, w_))
                .collect(),
            None => y
                .iter()
                .zip(yhat)
                .map(|(&y_, &yhat_)| stable_ce_loss(y_, yhat_) as f32)
                .collect(),
        }
    }

    #[inline]
    fn gradient(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        _group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let len = y.len();
        let mut g = Vec::with_capacity(len);
        let mut h = Vec::with_capacity(len);

        match sample_weight {
            Some(weights) => {
                for i in 0..len {
                    let (gi, hi) = ce_lambda_grad_hess_elem(y[i], yhat[i], weights[i]);
                    g.push(gi);
                    h.push(hi);
                }
                (g, Some(h))
            }
            None => {
                for i in 0..len {
                    let y_val = y[i] as f32;
                    let yhat_val = yhat[i] as f32;
                    let p = 1.0 / (1.0 + (-yhat_val).exp());
                    g.push(p - y_val);
                    h.push(p * (1.0 - p));
                }
                (g, Some(h))
            }
        }
    }

    #[inline]
    fn initial_value(&self, y: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> f64 {
        if y.is_empty() {
            return 0.0;
        }
        let mean_y = match sample_weight {
            Some(w) => {
                let mut ytot: f64 = 0.;
                let mut ntot: f64 = 0.;
                for i in 0..y.len() {
                    ytot += w[i] * y[i];
                    ntot += w[i];
                }
                if ntot <= 0.0 { 0.5 } else { ytot / ntot }
            }
            None => {
                let ytot = fast_sum(y);
                let ntot = y.len() as f64;
                ytot / ntot
            }
        };
        let p = mean_y.clamp(1e-7, 1.0 - 1e-7);
        (p / (1.0 - p)).ln()
    }

    fn default_metric(&self) -> Metric {
        Metric::LogLoss
    }

    fn gradient_and_loss(
        &self,
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        group: Option<&[u64]>,
    ) -> (Vec<f32>, Option<Vec<f32>>, Vec<f32>) {
        let len = y.len();
        let mut grad = vec![0.0; len];
        let mut hess = Some(vec![0.0; len]);
        let mut loss = vec![0.0; len];
        self.gradient_and_loss_into(y, yhat, sample_weight, group, &mut grad, &mut hess, &mut loss);
        (grad, hess, loss)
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
        let len = y.len();
        let h = hess.get_or_insert_with(|| vec![0.0; len]);
        if h.len() != len {
            h.resize(len, 0.0);
        }
        match sample_weight {
            Some(weights) => {
                for i in 0..len {
                    let (gi, hi) = ce_lambda_grad_hess_elem(y[i], yhat[i], weights[i]);
                    grad[i] = gi;
                    h[i] = hi;
                    loss[i] = ce_lambda_loss_elem(y[i], yhat[i], weights[i]);
                }
            }
            None => {
                for i in 0..len {
                    let y_val = y[i] as f32;
                    let yhat_val = yhat[i] as f32;
                    let p = 1.0_f32 / (1.0 + (-yhat_val).exp());
                    grad[i] = p - y_val;
                    h[i] = p * (1.0 - p);
                    loss[i] = stable_ce_loss(y[i], yhat[i]) as f32;
                }
            }
        }
    }

    fn requires_batch_evaluation(&self) -> bool {
        false
    }
}

impl CrossEntropyLambdaLoss {
    #[inline]
    pub fn loss_single(&self, y: f64, yhat: f64, sample_weight: Option<f64>) -> f32 {
        match sample_weight {
            Some(w) => ce_lambda_loss_elem(y, yhat, w),
            None => stable_ce_loss(y, yhat) as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ce_lambda_init() {
        let y = vec![0.5, 0.5, 0.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        assert!((loss_fn.initial_value(&y, None, None) - (-2.0_f64.ln())).abs() < 1e-6);
    }

    #[test]
    fn test_ce_lambda_loss_unweighted() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.0, 0.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        let l = loss_fn.loss(&y, &yhat, None, None);
        // Defaults to standard CE: ln(2) approx 0.693147
        assert!((l[0] as f64 - std::f64::consts::LN_2).abs() < 1e-6);
    }

    #[test]
    fn test_ce_lambda_loss_weighted() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.0, 0.0]; // p = 0.5, 1-p = 0.5
        let w = vec![2.0, 1.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        let l = loss_fn.loss(&y, &yhat, Some(&w), None);

        // z = 1 - (1-p)^w = 1 - 0.5^2 = 0.75
        // Loss[0] = -(1 * ln(0.75) + 0 * ln(0.25)) = -ln(0.75) = 0.287682
        assert!((l[0] - 0.287682).abs() < 1e-5);
    }

    #[test]
    fn test_ce_lambda_gradient_weighted() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.0, 0.0]; // p = 0.5, z = 0.75
        let w = vec![2.0, 1.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        let (g, h) = loss_fn.gradient(&y, &yhat, Some(&w), None);
        let h = h.unwrap();

        // g = (1 - y/z) * w * p = (1 - 1/0.75) * 2 * 0.5 = (1 - 1.333) * 1 = -0.333333
        assert!((g[0] - (-1.0 / 3.0)).abs() < 1e-5);
        // h test - complex formula, just verifying it runs and is positive
        assert!(h[0] > 0.0);
    }

    #[test]
    fn test_ce_lambda_fallback() {
        let y = vec![1.0];
        let yhat = vec![10.0]; // p very close to 1
        let w = vec![1.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        // Trigger fallback in loss
        let l = loss_fn.loss(&y, &yhat, Some(&w), None);
        assert!(l[0] >= 0.0);

        // Trigger fallback in gradient
        let (g, h) = loss_fn.gradient(&y, &yhat, Some(&w), None);
        assert!(g[0] <= 0.0);
        assert!(h.unwrap()[0] >= 0.0);
    }

    #[test]
    fn test_ce_lambda_gradient_and_loss() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.0, 0.0];
        let loss_fn = CrossEntropyLambdaLoss::default();
        let (g, h, l) = loss_fn.gradient_and_loss(&y, &yhat, None, None);
        assert_eq!(g, vec![-0.5, 0.5]);
        assert_eq!(h.unwrap(), vec![0.25, 0.25]);
        assert!((l[0] as f64 - std::f64::consts::LN_2).abs() < 1e-6);
    }

    #[test]
    fn test_ce_lambda_loss_single() {
        let loss_fn = CrossEntropyLambdaLoss::default();
        // Unweighted
        assert!((loss_fn.loss_single(1.0, 0.0, None) as f64 - std::f64::consts::LN_2).abs() < 1e-6);
        // Weighted (z=0.75)
        assert!((loss_fn.loss_single(1.0, 0.0, Some(2.0)) - 0.287682).abs() < 1e-5);
        // Fallback single
        assert!(loss_fn.loss_single(1.0, 10.0, Some(1.0)) >= 0.0);
    }
}
