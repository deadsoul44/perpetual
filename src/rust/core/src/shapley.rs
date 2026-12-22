//! Shapley
//!
//! Implementation of the TreeSHAP algorithm for explaining model predictions
//! by calculating feature contributions.
use crate::{node::Node, tree::core::Tree};

#[derive(Debug, Clone, Copy, Default)]
struct PathElement {
    feature_index: usize,
    zero_fraction: f32,
    one_fraction: f32,
    pweight: f32,
}

#[inline]
fn extend_path(
    unique_path: &mut [PathElement],
    unique_depth: usize,
    zero_fraction: f32,
    one_fraction: f32,
    feature_index: usize,
) {
    unique_path[unique_depth] = PathElement {
        feature_index,
        zero_fraction,
        one_fraction,
        pweight: if unique_depth == 0 { 1.0 } else { 0.0 },
    };
    let denom = (unique_depth + 1) as f32;
    for i in (0..unique_depth).rev() {
        let pw_i = unique_path[i].pweight;
        unique_path[i + 1].pweight += (one_fraction * pw_i * (i + 1) as f32) / denom;
        unique_path[i].pweight = (zero_fraction * pw_i * (unique_depth - i) as f32) / denom;
    }
}

#[inline]
fn unwind_path(unique_path: &mut [PathElement], unique_depth: usize, path_index: usize) {
    let one_fraction = unique_path[path_index].one_fraction;
    let zero_fraction = unique_path[path_index].zero_fraction;
    let mut next_one_portion = unique_path[unique_depth].pweight;
    let d1 = (unique_depth + 1) as f32;
    for i in (0..unique_depth).rev() {
        if one_fraction != 0.0 {
            let tmp = unique_path[i].pweight;
            let new_pw = (next_one_portion * d1) / ((i + 1) as f32 * one_fraction);
            unique_path[i].pweight = new_pw;
            next_one_portion = tmp - (new_pw * zero_fraction * (unique_depth - i) as f32) / d1;
        } else if zero_fraction != 0.0 {
            unique_path[i].pweight = (unique_path[i].pweight * d1) / (zero_fraction * (unique_depth - i) as f32);
        } else {
            unique_path[i].pweight = 0.0;
        }
    }
    for i in path_index..unique_depth {
        unique_path[i].feature_index = unique_path[i + 1].feature_index;
        unique_path[i].zero_fraction = unique_path[i + 1].zero_fraction;
        unique_path[i].one_fraction = unique_path[i + 1].one_fraction;
    }
}

#[inline]
fn unwound_path_sum(unique_path: &[PathElement], unique_depth: usize, path_index: usize) -> f32 {
    let one_fraction = unique_path[path_index].one_fraction;
    let zero_fraction = unique_path[path_index].zero_fraction;
    let mut next_one_portion = unique_path[unique_depth].pweight;
    let mut total = 0.0;
    let d1 = (unique_depth + 1) as f32;
    for i in (0..unique_depth).rev() {
        if one_fraction != 0.0 {
            let tmp = (next_one_portion * d1) / ((i + 1) as f32 * one_fraction);
            total += tmp;
            next_one_portion = unique_path[i].pweight - tmp * zero_fraction * ((unique_depth - i) as f32 / d1);
        } else if zero_fraction != 0.0 {
            total += (unique_path[i].pweight / zero_fraction) / ((unique_depth - i) as f32 / d1);
        }
    }
    total
}

#[inline]
fn get_hot_cold_children(next_node_idx: usize, node: &Node) -> ([usize; 3], usize) {
    if node.has_missing_branch() {
        let arr = if next_node_idx == node.right_child {
            [node.right_child, node.left_child, node.missing_node]
        } else if next_node_idx == node.left_child {
            [node.left_child, node.right_child, node.missing_node]
        } else {
            [node.missing_node, node.left_child, node.right_child]
        };
        (arr, 3)
    } else if next_node_idx == node.right_child {
        ([node.right_child, node.left_child, 0], 2)
    } else {
        ([node.left_child, node.right_child, 0], 2)
    }
}

#[allow(clippy::too_many_arguments)]
fn tree_shap(
    tree: &Tree,
    row: &[f64],
    contribs: &mut [f64],
    node_index: usize,
    mut unique_depth: usize,
    scratch: &mut [PathElement],
    stride: usize,
    parent_zero_fraction: f32,
    parent_one_fraction: f32,
    parent_feature_index: usize,
    missing: &f64,
) {
    let node = &tree.nodes[node_index];
    let (cur_path, rest_scratch) = scratch.split_at_mut(stride);
    extend_path(
        cur_path,
        unique_depth,
        parent_zero_fraction,
        parent_one_fraction,
        parent_feature_index,
    );
    if node.is_leaf {
        for i in 1..=unique_depth {
            let w = unwound_path_sum(cur_path, unique_depth, i);
            let el = &cur_path[i];
            contribs[el.feature_index] += f64::from(w * (el.one_fraction - el.zero_fraction) * node.weight_value);
        }
    } else {
        let next_node_idx = node.get_child_idx(&row[node.split_feature], missing);
        let (hot_cold_children, n_children) = get_hot_cold_children(next_node_idx, node);
        let mut incoming_zero_fraction = 1.0;
        let mut incoming_one_fraction = 1.0;

        let mut path_index = 0;
        while path_index <= unique_depth {
            if cur_path[path_index].feature_index == node.split_feature {
                break;
            }
            path_index += 1;
        }

        if path_index != (unique_depth + 1) {
            incoming_zero_fraction = cur_path[path_index].zero_fraction;
            incoming_one_fraction = cur_path[path_index].one_fraction;
            unwind_path(cur_path, unique_depth, path_index);
            unique_depth -= 1;
        }

        for (i, &n_idx) in hot_cold_children[..n_children].iter().enumerate() {
            let zero_fraction = if node.hessian_sum > 0.0 {
                (tree.nodes[n_idx].hessian_sum / node.hessian_sum) * incoming_zero_fraction
            } else {
                0.0
            };
            let onf = if i == 0 { incoming_one_fraction } else { 0.0 };
            // Skip zero-cover cold subtrees: they contribute identically zero and
            // recursing into them can trigger 0/0 when the same feature splits again.
            if zero_fraction == 0.0 && onf == 0.0 {
                continue;
            }
            rest_scratch[..=unique_depth].copy_from_slice(&cur_path[..=unique_depth]);
            tree_shap(
                tree,
                row,
                contribs,
                n_idx,
                unique_depth + 1,
                rest_scratch,
                stride,
                zero_fraction,
                onf,
                node.split_feature,
                missing,
            );
        }
    }
}

pub fn predict_contributions_row_shapley(tree: &Tree, row: &[f64], contribs: &mut [f64], missing: &f64) {
    if tree.nodes.is_empty() {
        return;
    }
    contribs[contribs.len() - 1] += tree.get_average_leaf_weights(0);
    // Max recursion depth is bounded by `max_depth + 1` (fallback to `nodes.len()` if depth == 0 on mock trees).
    let max_levels = (if tree.depth > 0 {
        tree.depth + 2
    } else {
        tree.nodes.len() + 1
    })
    .max(2);
    let stride = max_levels + 1;
    let needed = max_levels * stride;
    // Stack fast-path for trees up to depth 14 (16 * 17 = 272 PathElements = 4.3 KB, zero heap allocs).
    const STACK_CAP: usize = 272;
    if needed <= STACK_CAP {
        let mut stack_buf = [PathElement::default(); STACK_CAP];
        tree_shap(
            tree,
            row,
            contribs,
            0,
            0,
            &mut stack_buf[..needed],
            stride,
            1.0,
            1.0,
            row.len() + 100,
            missing,
        );
    } else {
        let mut heap_buf = vec![PathElement::default(); needed];
        tree_shap(
            tree,
            row,
            contribs,
            0,
            0,
            &mut heap_buf,
            stride,
            1.0,
            1.0,
            row.len() + 100,
            missing,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::core::{Tree, TreeStopper};

    #[test]
    fn test_tree_shapley_simple() {
        let nodes = vec![
            Node {
                num: 0,
                weight_value: 0.0,
                hessian_sum: 10.0,
                split_value: 5.0,
                split_feature: 0,
                split_gain: 1.0,
                missing_node: 1,
                left_child: 1,
                right_child: 2,
                is_leaf: false,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 1,
                weight_value: 1.0,
                hessian_sum: 5.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 1,
                left_child: 1,
                right_child: 1,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 2,
                weight_value: 2.0,
                hessian_sum: 5.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 2,
                left_child: 2,
                right_child: 2,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
        ];

        let tree = Tree {
            nodes,
            stopper: TreeStopper::MaxNodes,
            depth: 1,
            n_leaves: 2,
            leaf_bounds: Vec::new(),
            train_index: Vec::new(),
            max_generalization: 0.0,
        };

        let row = vec![1.0]; // Should go left (1.0 < 5.0)
        let mut contribs = vec![0.0; 2]; // feature 0 + bias
        predict_contributions_row_shapley(&tree, &row, &mut contribs, &f64::NAN);

        // Prediction should be 1.0
        // Bias should be average weight: (1.0 * 5.0 + 2.0 * 5.0) / 10.0 = 1.5
        // Contrib 0 should be 1.0 - 1.5 = -0.5
        assert_eq!(contribs[1], 1.5); // Bias
        assert_eq!(contribs[0], -0.5); // Feature 0
        assert_eq!(contribs[0] + contribs[1], 1.0);

        let row2 = vec![6.0]; // Should go right (6.0 > 5.0)
        let mut contribs2 = vec![0.0; 2];
        predict_contributions_row_shapley(&tree, &row2, &mut contribs2, &f64::NAN);
        assert_eq!(contribs2[1], 1.5); // Bias
        assert_eq!(contribs2[0], 0.5); // Feature 0
        assert_eq!(contribs2[0] + contribs2[1], 2.0);
    }

    #[test]
    fn test_tree_shapley_complex() {
        let nodes = vec![
            Node {
                num: 0,
                weight_value: 0.0,
                hessian_sum: 10.0,
                split_value: 5.0,
                split_feature: 0,
                split_gain: 1.0,
                missing_node: 2,
                left_child: 1,
                right_child: 2,
                is_leaf: false,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 1,
                weight_value: 0.0,
                hessian_sum: 6.0,
                split_value: 10.0,
                split_feature: 1,
                split_gain: 1.0,
                missing_node: 4,
                left_child: 3,
                right_child: 4,
                is_leaf: false,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 2,
                weight_value: 3.0,
                hessian_sum: 4.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 2,
                left_child: 2,
                right_child: 2,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 3,
                weight_value: 1.0,
                hessian_sum: 2.0,
                split_value: 0.0,
                split_feature: 1,
                split_gain: 0.0,
                missing_node: 3,
                left_child: 3,
                right_child: 3,
                is_leaf: true,
                parent_node: 1,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 4,
                weight_value: 2.0,
                hessian_sum: 4.0,
                split_value: 0.0,
                split_feature: 1,
                split_gain: 0.0,
                missing_node: 4,
                left_child: 4,
                right_child: 4,
                is_leaf: true,
                parent_node: 1,
                left_cats: None,
                stats: None,
            },
        ];

        let tree = Tree {
            nodes,
            stopper: TreeStopper::MaxNodes,
            depth: 2,
            n_leaves: 3,
            leaf_bounds: Vec::new(),
            train_index: Vec::new(),
            max_generalization: 0.0,
        };

        let row = vec![1.0, 1.0]; // Goes to Node 3 (weight 1.0)
        let mut contribs = vec![0.0; 3]; // f0, f1, bias
        predict_contributions_row_shapley(&tree, &row, &mut contribs, &f64::NAN);

        // Bias = average leaf weight
        // Node 3: 1.0 * 2.0 = 2.0
        // Node 4: 2.0 * 4.0 = 8.0
        // Node 2: 3.0 * 4.0 = 12.0
        // Total = (2 + 8 + 12) / 10 = 22 / 10 = 2.2
        assert!((contribs[2] - 2.2).abs() < 1e-7);
        assert!((contribs[0] + contribs[1] + contribs[2] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn test_tree_shapley_missing() {
        let nodes = vec![
            Node {
                num: 0,
                weight_value: 0.0,
                hessian_sum: 10.0,
                split_value: 5.0,
                split_feature: 0,
                split_gain: 1.0,
                missing_node: 3,
                left_child: 1,
                right_child: 2,
                is_leaf: false,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 1,
                weight_value: 1.0,
                hessian_sum: 4.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 1,
                left_child: 1,
                right_child: 1,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 2,
                weight_value: 2.0,
                hessian_sum: 4.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 2,
                left_child: 2,
                right_child: 2,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
            Node {
                num: 3,
                weight_value: 3.0,
                hessian_sum: 2.0,
                split_value: 0.0,
                split_feature: 0,
                split_gain: 0.0,
                missing_node: 3,
                left_child: 3,
                right_child: 3,
                is_leaf: true,
                parent_node: 0,
                left_cats: None,
                stats: None,
            },
        ];

        let tree = Tree {
            nodes,
            stopper: TreeStopper::MaxNodes,
            depth: 1,
            n_leaves: 3,
            leaf_bounds: Vec::new(),
            train_index: Vec::new(),
            max_generalization: 0.0,
        };

        let row = vec![f64::NAN]; // Goes to missing node 3
        let mut contribs = vec![0.0; 2];
        predict_contributions_row_shapley(&tree, &row, &mut contribs, &f64::NAN);

        // Bias = (1.0*4 + 2.0*4 + 3.0*2)/10 = (4 + 8 + 6)/10 = 1.8
        assert!((contribs[1] - 1.8).abs() < 1e-7);
        assert!((contribs[0] + contribs[1] - 3.0).abs() < 1e-7);
    }
}
