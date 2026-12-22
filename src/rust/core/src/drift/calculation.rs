use crate::booster::core::PerpetualBooster;
use crate::data::{ColumnarMatrix, Matrix};
use crate::drift::stats::cramers_v_2xk;
use crate::tree::core::Tree;
use log::warn;
use rayon::prelude::*;

/// Count node visits directly into flat per-tree `Vec<usize>` buffers (zero `HashSet` allocations).
fn count_node_visits(trees: &[Tree], data: &Matrix<f64>, missing: &f64, parallel: bool) -> Vec<Vec<usize>> {
    let visit_tree = |tree: &Tree| -> Vec<usize> {
        let mut counts = vec![0usize; tree.nodes.len()];
        if tree.nodes.is_empty() {
            return counts;
        }
        let nodes = tree.nodes.as_slice();
        for &row in &data.index {
            let mut idx = 0usize;
            loop {
                counts[idx] += 1;
                let node = &nodes[idx];
                if node.is_leaf {
                    break;
                }
                idx = node.get_child_idx(data.get(row, node.split_feature), missing);
            }
        }
        counts
    };

    if parallel {
        trees.par_iter().map(visit_tree).collect()
    } else {
        trees.iter().map(visit_tree).collect()
    }
}

/// Columnar counterpart of [`count_node_visits`].
fn count_node_visits_columnar(
    trees: &[Tree],
    data: &ColumnarMatrix<f64>,
    missing: &f64,
    parallel: bool,
) -> Vec<Vec<usize>> {
    let visit_tree = |tree: &Tree| -> Vec<usize> {
        let mut counts = vec![0usize; tree.nodes.len()];
        if tree.nodes.is_empty() {
            return counts;
        }
        let nodes = tree.nodes.as_slice();
        for &row in &data.index {
            let mut idx = 0usize;
            loop {
                counts[idx] += 1;
                let node = &nodes[idx];
                if node.is_leaf {
                    break;
                }
                let val = if data.is_valid(row, node.split_feature) {
                    data.get(row, node.split_feature)
                } else {
                    missing
                };
                idx = node.get_child_idx(val, missing);
            }
        }
        counts
    };

    if parallel {
        trees.par_iter().map(visit_tree).collect()
    } else {
        trees.iter().map(visit_tree).collect()
    }
}

/// Calculate drift metrics based on the model's node distributions (mean Cramér's V in `[0, 1]`).
///
/// # Arguments
///
/// * `booster` - The trained booster model (must have been fitted with `save_node_stats = true`).
/// * `data` - The new data to evaluate for drift.
/// * `drift_type` - Type of drift: `"data"` (multivariate) or `"concept"`.
/// * `parallel` - Whether to use parallel processing.
pub fn calculate_drift(booster: &PerpetualBooster, data: &Matrix<f64>, drift_type: &str, parallel: bool) -> f32 {
    let trees = booster.get_prediction_trees();
    if trees.is_empty() || data.rows == 0 {
        return 0.0;
    }
    if !booster.cfg.save_node_stats {
        warn!("calculate_drift called on a booster fitted with save_node_stats=false; returning 0.0.");
        return 0.0;
    }
    let use_par = booster.should_parallelize(parallel);
    let new_node_counts = count_node_visits(trees, data, &booster.cfg.missing, use_par);
    calculate_drift_from_counts(trees, &new_node_counts, drift_type)
}

/// Calculate drift metrics from columnar data.
pub fn calculate_drift_columnar(
    booster: &PerpetualBooster,
    data: &ColumnarMatrix<f64>,
    drift_type: &str,
    parallel: bool,
) -> f32 {
    let trees = booster.get_prediction_trees();
    if trees.is_empty() || data.rows == 0 {
        return 0.0;
    }
    if !booster.cfg.save_node_stats {
        warn!("calculate_drift_columnar called on a booster fitted with save_node_stats=false; returning 0.0.");
        return 0.0;
    }
    let use_par = booster.should_parallelize(parallel);
    let new_node_counts = count_node_visits_columnar(trees, data, &booster.cfg.missing, use_par);
    calculate_drift_from_counts(trees, &new_node_counts, drift_type)
}

fn calculate_drift_from_counts(trees: &[Tree], new_node_counts: &[Vec<usize>], drift_type: &str) -> f32 {
    let mut sum_v = 0.0f64;
    let mut n_stats = 0usize;

    for (tree_idx, tree) in trees.iter().enumerate() {
        let counts = &new_node_counts[tree_idx];
        for node in &tree.nodes {
            if node.is_tombstone() || node.is_leaf {
                continue;
            }

            let left_idx = node.left_child;
            let right_idx = node.right_child;

            let Some(left_node) = tree.nodes.get(left_idx).filter(|n| !n.is_tombstone()) else {
                continue;
            };
            let Some(right_node) = tree.nodes.get(right_idx).filter(|n| !n.is_tombstone()) else {
                continue;
            };

            let (Some(l_s), Some(r_s)) = (left_node.stats.as_ref(), right_node.stats.as_ref()) else {
                continue;
            };

            let has_miss = node.has_missing_branch();
            let miss_node = if has_miss {
                tree.nodes.get(node.missing_node).filter(|n| !n.is_tombstone())
            } else {
                None
            };

            let should_include = match drift_type {
                "data" => true,
                "concept" => left_node.is_leaf || right_node.is_leaf || miss_node.is_some_and(|m| m.is_leaf),
                _ => false,
            };

            if !should_include {
                continue;
            }

            let train_l = l_s.count as f64;
            let train_r = r_s.count as f64;
            let new_l = counts.get(left_idx).copied().unwrap_or(0) as f64;
            let new_r = counts.get(right_idx).copied().unwrap_or(0) as f64;

            let v = if let Some(m_node) = miss_node
                && let Some(m_s) = m_node.stats.as_ref()
            {
                let train_m = m_s.count as f64;
                let new_m = counts.get(node.missing_node).copied().unwrap_or(0) as f64;
                if (train_l + train_r + train_m) <= 0.0 || (new_l + new_r + new_m) <= 0.0 {
                    continue;
                }
                cramers_v_2xk(&[train_l, train_r, train_m], &[new_l, new_r, new_m])
            } else {
                if (train_l + train_r) <= 0.0 || (new_l + new_r) <= 0.0 {
                    continue;
                }
                cramers_v_2xk(&[train_l, train_r], &[new_l, new_r])
            };

            if v.is_finite() {
                sum_v += v;
                n_stats += 1;
            }
        }
    }

    if n_stats == 0 {
        0.0
    } else {
        (sum_v / n_stats as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_drift() {
        use crate::booster::core::PerpetualBooster;
        use crate::objective::Objective;
        let mut booster = PerpetualBooster::default();
        booster.cfg.objective = Objective::SquaredLoss;
        booster.cfg.save_node_stats = true;

        let data_vec = vec![1.0, 2.0, 3.0, 4.0];
        let data = Matrix::new(&data_vec, 4, 1);
        let target = vec![0.0, 1.0, 0.0, 1.0];

        booster.fit(&data, &target, None, None).unwrap();

        let drift = calculate_drift(&booster, &data, "data", false);
        assert!(drift >= 0.0);
    }

    #[test]
    fn test_calculate_drift_types() {
        use crate::booster::core::PerpetualBooster;
        use crate::objective::Objective;
        let mut booster = PerpetualBooster::default();
        booster.cfg.objective = Objective::SquaredLoss;
        booster.cfg.save_node_stats = true;

        let data_vec = vec![1.0, 2.0, 3.0, 4.0];
        let data = Matrix::new(&data_vec, 4, 1);
        let target = vec![0.0, 1.0, 0.0, 1.0];

        booster.fit(&data, &target, None, None).unwrap();

        let drift_data = calculate_drift(&booster, &data, "data", false);
        assert!(drift_data >= 0.0);

        let drift_concept = calculate_drift(&booster, &data, "concept", false);
        assert!(drift_concept >= 0.0);

        let drift_invalid = calculate_drift(&booster, &data, "invalid", false);
        assert_eq!(drift_invalid, 0.0);
    }

    #[test]
    fn test_calculate_drift_empty() {
        let booster = PerpetualBooster::default();
        let data_vec = vec![1.0, 2.0];
        let data = Matrix::new(&data_vec, 2, 1);
        let drift = calculate_drift(&booster, &data, "data", false);
        assert_eq!(drift, 0.0);
    }

    #[test]
    fn test_calculate_drift_columnar() {
        use crate::booster::core::PerpetualBooster;
        use crate::data::ColumnarMatrix;
        use crate::objective::Objective;
        let mut booster = PerpetualBooster::default();
        booster.cfg.objective = Objective::SquaredLoss;
        booster.cfg.save_node_stats = true;

        let data_vec = vec![1.0, 2.0, 3.0, 4.0];
        let data = Matrix::new(&data_vec, 4, 1);
        let target = vec![0.0, 1.0, 0.0, 1.0];
        booster.fit(&data, &target, None, None).unwrap();

        let columnar_data = ColumnarMatrix::new(vec![&data_vec], None, 4);
        let drift = calculate_drift_columnar(&booster, &columnar_data, "data", false);
        assert!(drift >= 0.0);
    }

    #[test]
    fn test_calculate_drift_no_stats() {
        use crate::booster::core::PerpetualBooster;
        use crate::objective::Objective;
        let mut booster = PerpetualBooster::default();
        booster.cfg.objective = Objective::SquaredLoss;
        booster.cfg.save_node_stats = false; // Missing stats

        let data_vec = vec![1.0, 2.0, 3.0, 4.0];
        let data = Matrix::new(&data_vec, 4, 1);
        let target = vec![0.0, 1.0, 1.0, 0.0];
        booster.fit(&data, &target, None, None).unwrap();

        let drift = calculate_drift(&booster, &data, "data", false);
        assert_eq!(drift, 0.0);
    }
}
