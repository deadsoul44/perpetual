//! Tree Prediction Methods
//!
//! Prediction and feature-contribution logic executed on individual trees.
use crate::data::ColumnarMatrix;
use crate::tree::Tree;
use crate::{Matrix, utils::odds};
use rayon::prelude::*;
use std::collections::HashSet;

impl Tree {
    /// Compute probability-change contributions for a single row.
    ///
    /// Tracks how the predicted probability changes as the sample traverses
    /// from the root to a leaf. Only valid for `LogLoss` objective.
    pub fn predict_contributions_row_probability_change(
        &self,
        row: &[f64],
        contribs: &mut [f64],
        missing: &f64,
        current_logodds: f64,
    ) -> f64 {
        let nodes = self.nodes.as_slice();
        contribs[contribs.len() - 1] += odds(current_logodds + nodes[0].weight_value as f64) - odds(current_logodds);
        let mut node_idx = 0;
        let mut lo = current_logodds;
        loop {
            let node = &nodes[node_idx];
            let node_odds = odds(node.weight_value as f64 + current_logodds);
            if node.is_leaf {
                lo += node.weight_value as f64;
                break;
            }
            // Get change of weight given child's weight.
            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            let child_odds = odds(nodes[child_idx].weight_value as f64 + current_logodds);
            let delta = child_odds - node_odds;
            contribs[node.split_feature] += delta;
            node_idx = child_idx;
        }
        lo
    }

    /// Compute midpoint-difference contributions for a single row.
    ///
    /// At each internal node the contribution is the difference between
    /// the child's weight and the midpoint of the sibling weights.
    pub fn predict_contributions_row_midpoint_difference(&self, row: &[f64], contribs: &mut [f64], missing: &f64) {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            }
            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            let child = &nodes[child_idx];
            if node.has_missing_branch() && child_idx == node.missing_node {
                node_idx = child_idx;
                continue;
            }
            let other_child = if child_idx == node.left_child {
                &nodes[node.right_child]
            } else {
                &nodes[node.left_child]
            };
            let mid = (child.weight_value * child.hessian_sum + other_child.weight_value * other_child.hessian_sum)
                / (child.hessian_sum + other_child.hessian_sum);
            let delta = child.weight_value - mid;
            contribs[node.split_feature] += delta as f64;
            node_idx = child_idx;
        }
    }

    /// Compute branch-difference contributions for a single row.
    ///
    /// The contribution is the weight of the traversed child minus the
    /// weight of the sibling child.
    pub fn predict_contributions_row_branch_difference(&self, row: &[f64], contribs: &mut [f64], missing: &f64) {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            }
            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            if node.has_missing_branch() && child_idx == node.missing_node {
                node_idx = child_idx;
                continue;
            }
            let other_child = if child_idx == node.left_child {
                &nodes[node.right_child]
            } else {
                &nodes[node.left_child]
            };
            let delta = nodes[child_idx].weight_value - other_child.weight_value;
            contribs[node.split_feature] += delta as f64;
            node_idx = child_idx;
        }
    }

    /// Compute mode-difference contributions for a single row.
    ///
    /// The contribution is the weight of the traversed child minus the
    /// weight of whichever sibling has the greater coverage (the "mode").
    pub fn predict_contributions_row_mode_difference(&self, row: &[f64], contribs: &mut [f64], missing: &f64) {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            }

            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            if node.has_missing_branch() && child_idx == node.missing_node {
                node_idx = child_idx;
                continue;
            }
            let left_node = &nodes[node.left_child];
            let right_node = &nodes[node.right_child];
            let child_weight = nodes[child_idx].weight_value;

            let delta = if left_node.hessian_sum == right_node.hessian_sum {
                0.
            } else if left_node.hessian_sum > right_node.hessian_sum {
                child_weight - left_node.weight_value
            } else {
                child_weight - right_node.weight_value
            };
            contribs[node.split_feature] += delta as f64;
            node_idx = child_idx;
        }
    }

    /// Compute Saabas-style weight contributions for a single row.
    pub fn predict_contributions_row_weight(&self, row: &[f64], contribs: &mut [f64], missing: &f64) {
        let nodes = self.nodes.as_slice();
        contribs[contribs.len() - 1] += nodes[0].weight_value as f64;
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            }
            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            let node_weight = node.weight_value as f64;
            let child_weight = nodes[child_idx].weight_value as f64;
            let delta = child_weight - node_weight;
            contribs[node.split_feature] += delta;
            node_idx = child_idx
        }
    }

    /// Compute Saabas-style weight contributions for the entire dataset.
    pub fn predict_contributions_weight(&self, data: &Matrix<f64>, contribs: &mut [f64], missing: &f64) {
        let stride = data.cols + 1;
        data.index
            .par_iter()
            .zip(contribs.par_chunks_mut(stride))
            .for_each_init(
                || vec![0.0_f64; data.cols],
                |row_buf, (row, contribs)| {
                    data.write_row(*row, row_buf);
                    self.predict_contributions_row_weight(row_buf, contribs, missing);
                },
            );
    }

    /// Compute average (internal-node) contributions for a single row.
    pub fn predict_contributions_row_average(&self, row: &[f64], contribs: &mut [f64], weights: &[f64], missing: &f64) {
        let nodes = self.nodes.as_slice();
        contribs[contribs.len() - 1] += weights[0];
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            }
            let child_idx = node.get_child_idx(&row[node.split_feature], missing);
            let delta = weights[child_idx] - weights[node_idx];
            contribs[node.split_feature] += delta;
            node_idx = child_idx
        }
    }

    /// Compute average (internal-node) contributions for the entire dataset.
    pub fn predict_contributions_average(
        &self,
        data: &Matrix<f64>,
        contribs: &mut [f64],
        weights: &[f64],
        missing: &f64,
    ) {
        let stride = data.cols + 1;
        data.index
            .par_iter()
            .zip(contribs.par_chunks_mut(stride))
            .for_each_init(
                || vec![0.0_f64; data.cols],
                |row_buf, (row, contribs)| {
                    data.write_row(*row, row_buf);
                    self.predict_contributions_row_average(row_buf, contribs, weights, missing);
                },
            );
    }

    #[inline(always)]
    pub(crate) fn predict_row(&self, data: &Matrix<f64>, row: usize, missing: &f64) -> f64 {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() {
            return 0.0;
        }
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return node.weight_value as f64;
            } else {
                node_idx = node.get_child_idx(data.get(row, node.split_feature), missing);
            }
        }
    }

    /// Add this tree's predictions for `data.index[row_start .. row_start + tile_preds.len()]`
    /// into `tile_preds` while keeping the tree's `Vec<Node>` and the tile's feature slices L1-resident.
    #[inline]
    pub(crate) fn predict_tile_add(&self, data: &Matrix<f64>, row_start: usize, tile_preds: &mut [f64], missing: &f64) {
        if self.nodes.is_empty() {
            return;
        }
        let idx_slice = &data.index[row_start..row_start + tile_preds.len()];
        for (p, &row) in tile_preds.iter_mut().zip(idx_slice.iter()) {
            *p += self.predict_row(data, row, missing);
        }
    }

    /// Predict from a pre-sliced row (no matrix lookup).
    #[inline]
    pub fn predict_row_from_row_slice(&self, row: &[f64], missing: &f64) -> f64 {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return node.weight_value as f64;
            } else {
                node_idx = node.get_child_idx(&row[node.split_feature], missing);
            }
        }
    }

    fn predict_single_threaded(&self, data: &Matrix<f64>, missing: &f64) -> Vec<f64> {
        data.index.iter().map(|i| self.predict_row(data, *i, missing)).collect()
    }

    fn predict_parallel(&self, data: &Matrix<f64>, missing: &f64) -> Vec<f64> {
        data.index
            .par_iter()
            .map(|i| self.predict_row(data, *i, missing))
            .collect()
    }

    /// Generate predictions for a full dataset.
    pub fn predict(&self, data: &Matrix<f64>, parallel: bool, missing: &f64) -> Vec<f64> {
        if parallel {
            self.predict_parallel(data, missing)
        } else {
            self.predict_single_threaded(data, missing)
        }
    }

    fn predict_weights_row(&self, data: &Matrix<f64>, row: usize, missing: &f64) -> [f32; 5] {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return node.stats.as_ref().map_or([node.weight_value; 5], |s| s.weights);
            } else {
                node_idx = node.get_child_idx(data.get(row, node.split_feature), missing);
            }
        }
    }

    pub fn predict_weights(&self, data: &Matrix<f64>, parallel: bool, missing: &f64) -> Vec<[f32; 5]> {
        if parallel {
            data.index
                .par_iter()
                .map(|i| self.predict_weights_row(data, *i, missing))
                .collect()
        } else {
            data.index
                .iter()
                .map(|i| self.predict_weights_row(data, *i, missing))
                .collect()
        }
    }

    fn predict_nodes_row(&self, data: &Matrix<f64>, row: usize, missing: &f64) -> HashSet<usize> {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        let mut v = HashSet::new();
        v.insert(node_idx);
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                break;
            } else {
                node_idx = node.get_child_idx(data.get(row, node.split_feature), missing);
                v.insert(node_idx);
            }
        }
        v
    }

    fn predict_nodes_single_threaded(&self, data: &Matrix<f64>, missing: &f64) -> Vec<HashSet<usize>> {
        data.index
            .iter()
            .map(|i| self.predict_nodes_row(data, *i, missing))
            .collect()
    }

    fn predict_nodes_parallel(&self, data: &Matrix<f64>, missing: &f64) -> Vec<HashSet<usize>> {
        data.index
            .par_iter()
            .map(|i| self.predict_nodes_row(data, *i, missing))
            .collect()
    }

    /// Return the set of node indices visited by each sample.
    pub fn predict_nodes(&self, data: &Matrix<f64>, parallel: bool, missing: &f64) -> Vec<HashSet<usize>> {
        if parallel {
            self.predict_nodes_parallel(data, missing)
        } else {
            self.predict_nodes_single_threaded(data, missing)
        }
    }

    // Columnar matrix methods for zero-copy Polars support

    #[inline(always)]
    pub(crate) fn predict_row_columnar(&self, data: &ColumnarMatrix<f64>, row: usize, missing: &f64) -> f64 {
        let nodes = self.nodes.as_slice();
        if nodes.is_empty() {
            return 0.0;
        }
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return node.weight_value as f64;
            } else {
                let val = if data.is_valid(row, node.split_feature) {
                    data.get(row, node.split_feature)
                } else {
                    missing
                };
                node_idx = node.get_child_idx(val, missing);
            }
        }
    }

    /// Columnar counterpart of [`Self::predict_tile_add`].
    #[inline]
    pub(crate) fn predict_tile_add_columnar(
        &self,
        data: &ColumnarMatrix<f64>,
        row_start: usize,
        tile_preds: &mut [f64],
        missing: &f64,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let idx_slice = &data.index[row_start..row_start + tile_preds.len()];
        for (p, &row) in tile_preds.iter_mut().zip(idx_slice.iter()) {
            *p += self.predict_row_columnar(data, row, missing);
        }
    }

    fn predict_single_threaded_columnar(&self, data: &ColumnarMatrix<f64>, missing: &f64) -> Vec<f64> {
        data.index
            .iter()
            .map(|i| self.predict_row_columnar(data, *i, missing))
            .collect()
    }

    fn predict_parallel_columnar(&self, data: &ColumnarMatrix<f64>, missing: &f64) -> Vec<f64> {
        data.index
            .par_iter()
            .map(|i| self.predict_row_columnar(data, *i, missing))
            .collect()
    }

    /// Generate predictions from a columnar (zero-copy) dataset.
    pub fn predict_columnar(&self, data: &ColumnarMatrix<f64>, parallel: bool, missing: &f64) -> Vec<f64> {
        if parallel {
            self.predict_parallel_columnar(data, missing)
        } else {
            self.predict_single_threaded_columnar(data, missing)
        }
    }

    fn predict_weights_row_columnar(&self, data: &ColumnarMatrix<f64>, row: usize, missing: &f64) -> [f32; 5] {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return node.stats.as_ref().map_or([node.weight_value; 5], |s| s.weights);
            } else {
                let val = if data.is_valid(row, node.split_feature) {
                    data.get(row, node.split_feature)
                } else {
                    missing
                };
                node_idx = node.get_child_idx(val, missing);
            }
        }
    }

    pub fn predict_weights_columnar(&self, data: &ColumnarMatrix<f64>, parallel: bool, missing: &f64) -> Vec<[f32; 5]> {
        if parallel {
            data.index
                .par_iter()
                .map(|i| self.predict_weights_row_columnar(data, *i, missing))
                .collect()
        } else {
            data.index
                .iter()
                .map(|i| self.predict_weights_row_columnar(data, *i, missing))
                .collect()
        }
    }

    fn predict_nodes_row_columnar(&self, data: &ColumnarMatrix<f64>, row: usize, missing: &f64) -> HashSet<usize> {
        let nodes = self.nodes.as_slice();
        let mut node_idx = 0;
        let mut set = HashSet::new();
        set.insert(0);
        loop {
            let node = &nodes[node_idx];
            if node.is_leaf {
                return set;
            } else {
                let val = if data.is_valid(row, node.split_feature) {
                    data.get(row, node.split_feature)
                } else {
                    missing
                };
                node_idx = node.get_child_idx(val, missing);
                set.insert(node_idx);
            }
        }
    }

    fn predict_nodes_single_threaded_columnar(&self, data: &ColumnarMatrix<f64>, missing: &f64) -> Vec<HashSet<usize>> {
        data.index
            .iter()
            .map(|i| self.predict_nodes_row_columnar(data, *i, missing))
            .collect()
    }

    fn predict_nodes_parallel_columnar(&self, data: &ColumnarMatrix<f64>, missing: &f64) -> Vec<HashSet<usize>> {
        data.index
            .par_iter()
            .map(|i| self.predict_nodes_row_columnar(data, *i, missing))
            .collect()
    }

    /// Return the set of node indices visited by each sample (columnar variant).
    pub fn predict_nodes_columnar(
        &self,
        data: &ColumnarMatrix<f64>,
        parallel: bool,
        missing: &f64,
    ) -> Vec<HashSet<usize>> {
        if parallel {
            self.predict_nodes_parallel_columnar(data, missing)
        } else {
            self.predict_nodes_single_threaded_columnar(data, missing)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Matrix;
    use crate::node::Node;

    fn create_mock_tree() -> Tree {
        let mut tree = Tree::new();
        // Node 0: split on feat 0 at 0.5, left 1, right 2
        let root = Node {
            num: 0,
            weight_value: 0.0, // root weight doesn't matter much for predict_row
            hessian_sum: 30.0,
            split_value: 0.5,
            split_feature: 0,
            split_gain: 0.0,
            missing_node: 1,
            left_child: 1,
            right_child: 2,
            is_leaf: false,
            parent_node: 0,
            left_cats: None,
            stats: None,
        };
        let left = Node {
            num: 1,
            weight_value: 0.1,
            hessian_sum: 10.0,
            split_value: 0.0,
            split_feature: 0,
            split_gain: 0.0,
            missing_node: 1,
            left_child: 0,
            right_child: 0,
            is_leaf: true,
            parent_node: 0,
            left_cats: None,
            stats: None,
        };
        let right = Node {
            num: 2,
            weight_value: 0.2,
            hessian_sum: 20.0,
            split_value: 0.0,
            split_feature: 0,
            split_gain: 0.0,
            missing_node: 2,
            left_child: 0,
            right_child: 0,
            is_leaf: true,
            parent_node: 0,
            left_cats: None,
            stats: None,
        };
        tree.nodes = vec![root, left, right];
        tree.n_leaves = 2;
        tree
    }

    #[test]
    fn test_tree_predict_row() {
        let tree = create_mock_tree();
        // Column major: [row0_feat0, row1_feat0, row0_feat1, row1_feat1]
        let data = Matrix::new(&[0.1, 0.6, 0.0, 0.0], 2, 2);
        let missing = f64::NAN;

        let p0 = tree.predict_row(&data, 0, &missing);
        let p1 = tree.predict_row(&data, 1, &missing);
        // Compare with f32 precision as weight_value is f32
        assert_eq!(p0, 0.1f32 as f64);
        assert_eq!(p1, 0.2f32 as f64);
    }

    #[test]
    fn test_tree_predict() {
        let tree = create_mock_tree();
        let data = Matrix::new(&[0.1, 0.6, 0.0, 0.0], 2, 2);
        let missing = f64::NAN;

        let preds = tree.predict(&data, false, &missing);
        assert_eq!(preds, vec![0.1f32 as f64, 0.2f32 as f64]);
    }

    #[test]
    fn test_tree_predict_contributions_weight() {
        let tree = create_mock_tree();
        let row = [0.1, 0.0];
        let mut contribs = vec![0.0; 3]; // 2 features + 1 bias
        let missing = f64::NAN;

        tree.predict_contributions_row_weight(&row, &mut contribs, &missing);
        // Node 0 weight is 0.0, Node 1 weight is 0.1.
        // Bias (index 2) = Node 0 weight = 0.0
        // Feat 0 (index 0) = Node 1 weight - Node 0 weight = 0.1 - 0.0 = 0.1
        assert_eq!(contribs[2], 0.0);
        assert_eq!(contribs[0], 0.1f32 as f64);
    }

    #[test]
    fn test_tree_predict_contributions_average() {
        let tree = create_mock_tree();
        let row = [0.1, 0.0];
        let mut contribs = vec![0.0; 3];
        let missing = f64::NAN;

        let weights = vec![0.15, 0.1, 0.2];

        tree.predict_contributions_row_average(&row, &mut contribs, &weights, &missing);
        assert_eq!(contribs[2], 0.15);
        assert!((contribs[0] - (-0.05)).abs() < 1e-7);
    }

    #[test]
    fn test_tree_predict_contributions_probability_change() {
        let tree = create_mock_tree();
        let row = [0.1, 0.0];
        let mut contribs = vec![0.0; 3];
        let missing = f64::NAN;

        tree.predict_contributions_row_probability_change(&row, &mut contribs, &missing, 0.0);
        assert!(contribs[2].abs() < 1e-7);
        // sigmoid(0.1) - sigmoid(0.0)
        let expected = 1.0 / (1.0 + (-0.1f64).exp()) - 0.5;
        assert!((contribs[0] - expected).abs() < 1e-7);
    }

    #[test]
    fn test_tree_predict_contributions_midpoint() {
        let tree = create_mock_tree();
        let row = [0.1, 0.0];
        let mut contribs = vec![0.0; 3];
        let missing = f64::NAN;

        tree.predict_contributions_row_midpoint_difference(&row, &mut contribs, &missing);
        // Child 1 weight = 0.1, Child 2 weight = 0.2
        // Midpoint = (0.1*10 + 0.2*20)/(10+20) = 0.16666666
        // Delta = 0.1 - 0.16666666
        let expected = 0.1f32 - (0.1f32 * 10.0 + 0.2f32 * 20.0) / 30.0;
        assert!((contribs[0] - expected as f64).abs() < 1e-7);
    }
}
