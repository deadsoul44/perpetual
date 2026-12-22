//! Hinge Loss objective for binary classification.
use crate::metrics::evaluation::Metric;
use crate::objective::ObjectiveFunction;
use serde::{Deserialize, Serialize};

#[derive(Default, Debug, Deserialize, Serialize, Clone)]
/// Hinge Loss objective.
/// `max(0, 1 - y_binary * yhat)`, where y_binary maps {0, 1} targets to {-1, 1}.
pub struct HingeLoss {}

impl ObjectiveFunction for HingeLoss {
    #[inline]
    fn loss(&self, y: &[f64], yhat: &[f64], sample_weight: Option<&[f64]>, _group: Option<&[u64]>) -> Vec<f32> {
        match sample_weight {
            Some(sample_weight) => y
                .iter()
                .zip(yhat)
                .zip(sample_weight)
                .map(|((y_, yhat_), w_)| {
                    let y_bin = if *y_ > 0.0 { 1.0 } else { -1.0 };
                    let diff = 1.0 - y_bin * yhat_;
                    let loss = if diff > 0.0 { diff } else { 0.0 };
                    (loss * w_) as f32
                })
                .collect(),
            None => y
                .iter()
                .zip(yhat)
                .map(|(y_, yhat_)| {
                    let y_bin = if *y_ > 0.0 { 1.0 } else { -1.0 };
                    let diff = 1.0 - y_bin * yhat_;
                    let loss = if diff > 0.0 { diff } else { 0.0 };
                    loss as f32
                })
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

        // Hinge loss is piece-wise linear: subgradient is -y_bin if y_bin * yhat < 1, else 0.
        // Using unit pseudo-hessian 1.0 (matching L1 / Quantile subgradient boosting) yields
        // bounded step sizes in [-eta, +eta] instead of 1e6 explosions.
        let h_val = 1.0_f32;

        match sample_weight {
            Some(w) => {
                for i in 0..len {
                    let y_val = y[i] as f32;
                    let yhat_val = yhat[i] as f32;
                    let w_val = w[i] as f32;

                    let y_bin = if y_val > 0.0 { 1.0 } else { -1.0 };
                    let grad = if y_bin * yhat_val < 1.0 { -y_bin } else { 0.0 };

                    g.push(grad * w_val);
                    h.push(h_val * w_val);
                }
                (g, Some(h))
            }
            None => {
                for i in 0..len {
                    let y_val = y[i] as f32;
                    let yhat_val = yhat[i] as f32;

                    let y_bin = if y_val > 0.0 { 1.0 } else { -1.0 };
                    let grad = if y_bin * yhat_val < 1.0 { -y_bin } else { 0.0 };

                    g.push(grad);
                    h.push(h_val);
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
                    ytot += w[i] * if y[i] > 0.0 { 1.0 } else { 0.0 };
                    ntot += w[i];
                }
                if ntot <= 0.0 { 0.5 } else { ytot / ntot }
            }
            None => {
                let pos = y.iter().filter(|&&yi| yi > 0.0).count() as f64;
                pos / (y.len() as f64)
            }
        };
        if mean_y > 0.5 {
            1.0 // Favor class 1
        } else if mean_y < 0.5 {
            -1.0 // Favor class -1
        } else {
            0.0
        }
    }

    fn default_metric(&self) -> Metric {
        Metric::AUC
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
            Some(w) => {
                for i in 0..len {
                    let y_bin = if y[i] > 0.0 { 1.0_f64 } else { -1.0_f64 };
                    let diff = 1.0 - y_bin * yhat[i];
                    let w_i = w[i];
                    let w32 = w_i as f32;
                    grad[i] = if diff > 0.0 { (-y_bin as f32) * w32 } else { 0.0 };
                    h[i] = w32;
                    loss[i] = (if diff > 0.0 { diff * w_i } else { 0.0 }) as f32;
                }
            }
            None => {
                for i in 0..len {
                    let y_bin = if y[i] > 0.0 { 1.0_f64 } else { -1.0_f64 };
                    let diff = 1.0 - y_bin * yhat[i];
                    grad[i] = if diff > 0.0 { -y_bin as f32 } else { 0.0 };
                    h[i] = 1.0;
                    loss[i] = (if diff > 0.0 { diff } else { 0.0 }) as f32;
                }
            }
        }
    }

    fn requires_batch_evaluation(&self) -> bool {
        false
    }
}

impl HingeLoss {
    #[inline]
    pub fn loss_single(&self, y: f64, yhat: f64, sample_weight: Option<f64>) -> f32 {
        let y_bin = if y > 0.0 { 1.0 } else { -1.0 };
        let diff = 1.0 - y_bin * yhat;
        let l = if diff > 0.0 { diff } else { 0.0 };
        match sample_weight {
            Some(w) => (l * w) as f32,
            None => l as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hinge_loss_init() {
        let y = vec![1.0, 1.0, 0.0]; // Mean y = 2/3 > 0.5
        let loss_fn = HingeLoss::default();
        assert_eq!(loss_fn.initial_value(&y, None, None), 1.0);

        let y2 = vec![1.0, 0.0, 0.0]; // Mean y = 1/3 < 0.5
        assert_eq!(loss_fn.initial_value(&y2, None, None), -1.0);
    }

    #[test]
    fn test_hinge_loss() {
        let y = vec![1.0, 0.0]; // binary: 1, -1
        let yhat = vec![0.5, 0.5];
        let loss_fn = HingeLoss::default();

        let l = loss_fn.loss(&y, &yhat, None, None);
        // Loss[0]: max(0, 1 - 1*0.5) = 0.5
        // Loss[1]: max(0, 1 - (-1)*0.5) = 1.5
        assert_eq!(l, vec![0.5, 1.5]);

        let w = vec![2.0, 0.5];
        let lw = loss_fn.loss(&y, &yhat, Some(&w), None);
        assert_eq!(lw, vec![1.0, 0.75]);
    }

    #[test]
    fn test_hinge_gradient() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.5, 2.0];
        let loss_fn = HingeLoss::default();

        let (g, h) = loss_fn.gradient(&y, &yhat, None, None);
        // grad[0]: y_bin*yhat = 0.5 < 1 -> -y_bin = -1.0
        // grad[1]: y_bin*yhat = -1 * 2 = -2 < 1 -> -y_bin = 1.0
        assert_eq!(g, vec![-1.0, 1.0]);
        assert_eq!(h.unwrap(), vec![1.0, 1.0]);

        // Weighted
        let w = vec![2.0, 0.5];
        let (gw, hw) = loss_fn.gradient(&y, &yhat, Some(&w), None);
        assert_eq!(gw, vec![-2.0, 0.5]);
        assert_eq!(hw.unwrap(), vec![2.0, 0.5]);

        // Initial value weighted
        assert_eq!(loss_fn.initial_value(&[1.0, 0.0], Some(&[3.0, 1.0]), None), 1.0);
        assert_eq!(loss_fn.initial_value(&[1.0, 0.0], Some(&[1.0, 3.0]), None), -1.0);
        assert_eq!(loss_fn.initial_value(&[1.0, 0.0], Some(&[1.0, 1.0]), None), 0.0);
    }

    #[test]
    fn test_hinge_gradient_and_loss() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.5, 2.0];
        let loss_fn = HingeLoss::default();
        let (g, h, l) = loss_fn.gradient_and_loss(&y, &yhat, None, None);
        assert_eq!(g, vec![-1.0, 1.0]);
        assert_eq!(h.unwrap(), vec![1.0, 1.0]);
        assert_eq!(l, vec![0.5, 3.0]);
    }

    #[test]
    fn test_hinge_gradient_and_loss_into() {
        let y = vec![1.0, 0.0];
        let yhat = vec![0.5, 2.0];
        let loss_fn = HingeLoss::default();
        let mut grad = vec![0.0; 2];
        let mut hess = Some(vec![0.0; 2]);
        let mut loss = vec![0.0; 2];
        loss_fn.gradient_and_loss_into(&y, &yhat, None, None, &mut grad, &mut hess, &mut loss);
        assert_eq!(grad, vec![-1.0, 1.0]);
        assert_eq!(hess.unwrap(), vec![1.0, 1.0]);
        assert_eq!(loss, vec![0.5, 3.0]);
    }

    #[test]
    fn test_hinge_loss_single() {
        let loss_fn = HingeLoss::default();
        assert_eq!(loss_fn.loss_single(1.0, 0.5, None), 0.5);
        assert_eq!(loss_fn.loss_single(1.0, 0.5, Some(2.0)), 1.0);
    }
}
