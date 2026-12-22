//! Tree
//!
//! The core [`Tree`] struct that holds a trained decision tree and the logic
//! for growing, fitting, and evaluating it.
use crate::data::{JaggedMatrix, Matrix};
use crate::grower::Grower;
use crate::histogram::{NodeHistogram, update_histogram_seeded_unchecked};
use crate::node::{Node, NodeType, SplittableNode};
use crate::objective::{Objective, ObjectiveFunction};
use crate::partial_dependence::tree_partial_dependence;
use crate::splitter::{SplitInfoSlice, Splitter};
use crate::utils::{fast_f64_sum, gain, gain_const_hess, weight, weight_const_hess};
use rayon::ThreadPool;
use serde::{Deserialize, Serialize};
use std::cmp::max;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt::{self, Display};

/// Reason a tree stopped growing.
#[derive(Deserialize, Serialize, Clone, PartialEq, Debug)]
pub enum TreeStopper {
    /// The generalization check signaled to stop.
    Generalization,
    /// The step-size (learning rate) became too small.
    StepSize,
    /// The maximum number of nodes was reached.
    MaxNodes,
}

/// Custom Serde module that serializes contiguous `Vec<Node>` storage as a JSON
/// object/map `{"0": node0, "1": node1, ...}` for 100% external JSON compatibility
/// (`trees_to_dataframe`, `save_as_xgboost`, `save_as_onnx`, R bindings), while
/// deserializing both JSON maps and JSON arrays into a dense `Vec<Node>`.
mod serde_nodes_map {
    use crate::node::Node;
    use serde::de::{self, MapAccess, SeqAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::collections::HashMap;
    use std::fmt;

    pub fn serialize<S>(nodes: &[Node], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let live_count = nodes.iter().filter(|n| !n.is_tombstone()).count();
        let mut map = serializer.serialize_map(Some(live_count))?;
        for node in nodes {
            if !node.is_tombstone() {
                map.serialize_entry(&node.num, node)?;
            }
        }
        map.end()
    }

    fn compact_pairs(mut pairs: Vec<(usize, Node)>) -> Vec<Node> {
        pairs.retain(|(_, n)| !n.is_tombstone());
        if pairs.is_empty() {
            return Vec::new();
        }
        pairs.sort_unstable_by_key(|(k, _)| *k);
        let already_dense = pairs.iter().enumerate().all(|(i, (k, n))| *k == i && n.num == i);
        if already_dense {
            return pairs.into_iter().map(|(_, n)| n).collect();
        }
        let remap: HashMap<usize, usize> = pairs
            .iter()
            .enumerate()
            .map(|(new_i, (old_k, _))| (*old_k, new_i))
            .collect();
        pairs
            .into_iter()
            .enumerate()
            .map(|(new_i, (_, mut node))| {
                node.num = new_i;
                node.parent_node = remap.get(&node.parent_node).copied().unwrap_or(0);
                if !node.is_leaf {
                    let has_miss = node.has_missing_branch();
                    node.left_child = remap.get(&node.left_child).copied().unwrap_or(new_i);
                    node.right_child = remap.get(&node.right_child).copied().unwrap_or(new_i);
                    if has_miss {
                        node.missing_node = remap.get(&node.missing_node).copied().unwrap_or(node.right_child);
                    } else if node.missing_node == pairs_old_key_fallback(node.missing_node, &remap, node.left_child) {
                        node.missing_node = node.left_child;
                    } else {
                        node.missing_node = remap.get(&node.missing_node).copied().unwrap_or(node.right_child);
                    }
                } else {
                    node.left_child = remap.get(&node.left_child).copied().unwrap_or(0);
                    node.right_child = remap.get(&node.right_child).copied().unwrap_or(0);
                    node.missing_node = remap.get(&node.missing_node).copied().unwrap_or(0);
                }
                node
            })
            .collect()
    }

    #[inline]
    fn pairs_old_key_fallback(old_missing: usize, remap: &HashMap<usize, usize>, mapped_left: usize) -> usize {
        if remap.get(&old_missing).copied() == Some(mapped_left) {
            old_missing
        } else {
            usize::MAX
        }
    }

    struct NodesVisitor;

    impl<'de> Visitor<'de> for NodesVisitor {
        type Value = Vec<Node>;

        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            formatter.write_str("a map of node index to Node or a sequence of Nodes")
        }

        fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut pairs = Vec::with_capacity(access.size_hint().unwrap_or(16));
            while let Some((key_str, node)) = access.next_entry::<String, Node>()? {
                let key: usize = key_str.parse().map_err(de::Error::custom)?;
                pairs.push((key, node));
            }
            Ok(compact_pairs(pairs))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut pairs = Vec::with_capacity(seq.size_hint().unwrap_or(16));
            while let Some(node) = seq.next_element::<Node>()? {
                let k = if node.is_tombstone() { pairs.len() } else { node.num };
                pairs.push((k, node));
            }
            Ok(compact_pairs(pairs))
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<Node>, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(NodesVisitor)
    }
}

/// A single decision tree in the ensemble.
///
/// Stores nodes contiguously in a `Vec<Node>` indexed by `node.num` (root = 0),
/// serialized as a JSON map `{"0": ..., "1": ...}` for backward compatibility.
#[derive(Deserialize, Serialize, Clone)]
pub struct Tree {
    /// Contiguous vector of [`Node`]s indexed by `node.num`.
    #[serde(with = "serde_nodes_map")]
    pub nodes: Vec<Node>,
    /// Reason this tree stopped growing.
    pub stopper: TreeStopper,
    /// Maximum depth of the tree.
    pub depth: usize,
    /// Number of leaf nodes.
    pub n_leaves: usize,
    /// Training-time leaf info: `(weight_value, start_idx, stop_idx)` for each leaf.
    /// Used for fast yhat updates without re-traversing the tree.
    #[serde(skip)]
    pub leaf_bounds: Vec<(f64, usize, usize)>,
    /// The rearranged index from the most recent `fit()` call.
    /// Samples belonging to the same leaf are contiguous.
    #[serde(skip)]
    pub train_index: Vec<usize>,
    /// Maximum (non-NaN) generalization ratio among the nodes created while
    /// fitting this tree. Tracked independently of `save_node_stats` so the
    /// booster's stopping logic is identical whether or not node statistics
    /// are persisted.
    #[serde(skip)]
    pub max_generalization: f32,
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    pub fn new() -> Self {
        Tree {
            nodes: Vec::with_capacity(16),
            stopper: TreeStopper::Generalization,
            depth: 0,
            n_leaves: 0,
            leaf_bounds: Vec::new(),
            train_index: Vec::new(),
            max_generalization: 0.0,
        }
    }

    fn get_interaction_constraints_allowed_features(
        &self,
        node: &SplittableNode,
        interaction_constraints: &Vec<Vec<usize>>,
    ) -> Option<HashSet<usize>> {
        // If Root, no constraints
        if node.num == 0 {
            return None;
        }

        let mut ancestor_features = HashSet::new();
        let mut curr_node_idx = node.parent_node;

        // Traverse up
        while let Some(curr_node) = self.nodes.get(curr_node_idx).filter(|n| !n.is_tombstone()) {
            ancestor_features.insert(curr_node.split_feature);
            if curr_node.num == 0 || curr_node.num == curr_node.parent_node {
                break;
            }
            curr_node_idx = curr_node.parent_node;
        }

        if ancestor_features.is_empty() {
            return None;
        }

        // Find allowed features
        let mut final_allowed: HashSet<usize> = HashSet::new();
        let mut found_valid_group = false;

        // 1. Explicit groups
        for group in interaction_constraints {
            let group_set: HashSet<usize> = group.iter().cloned().collect();
            if ancestor_features.is_subset(&group_set) {
                final_allowed.extend(group.iter());
                found_valid_group = true;
            }
        }

        // 2. Implicit singletons
        let mut constrained_universe: HashSet<usize> = HashSet::new();
        for g in interaction_constraints {
            constrained_universe.extend(g.iter().cloned());
        }

        for &anc in &ancestor_features {
            if !constrained_universe.contains(&anc) {
                // Ancestor is unlisted. Its group is {anc}.
                // Check if `ancestor_features` is subset of {anc} -> means `ancestor_features` == {anc}.
                if ancestor_features.len() == 1 && ancestor_features.contains(&anc) {
                    final_allowed.insert(anc);
                    found_valid_group = true;
                }
            }
        }

        if !found_valid_group {
            return Some(HashSet::new());
        }

        Some(final_allowed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit<T: Splitter>(
        &mut self,
        objective_function: &Objective,
        data: &Matrix<u16>,
        index: Vec<usize>,
        col_index: &[usize],
        grad: &mut [f32],
        hess: Option<&mut [f32]>,
        splitter: &T,
        pool: &ThreadPool,
        target_loss_decrement: Option<f32>,
        loss: &[f32],
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        group: Option<&[u64]>,
        is_const_hess: bool,
        hist_tree: &mut [NodeHistogram],
        cat_index: Option<&HashSet<usize>>,
        split_info_slice: &mut SplitInfoSlice,
        n_nodes_alloc: usize,
        save_node_stats: bool,
        cuts: &JaggedMatrix<f64>,
        seed: u64,
        loss_decr: &mut [f32],
    ) {
        assert!(
            !hist_tree.is_empty() && n_nodes_alloc <= hist_tree.len(),
            "n_nodes_alloc ({n_nodes_alloc}) must be in 1..=hist_tree.len() ({})",
            hist_tree.len()
        );
        let active_nodes = n_nodes_alloc.max(1);
        assert!(
            col_index.len() <= split_info_slice.data.len(),
            "col_index length ({}) exceeds split_info_slice length ({})",
            col_index.len(),
            split_info_slice.data.len()
        );
        for h in &hist_tree[..active_nodes] {
            assert!(
                col_index.len() <= h.data.len(),
                "col_index length ({}) exceeds node histogram feature count ({})",
                col_index.len(),
                h.data.len()
            );
        }
        for &col in col_index {
            assert!(
                col < data.cols && col < cuts.cols,
                "column index {col} is out of bounds for data.cols={} / cuts.cols={}",
                data.cols,
                cuts.cols
            );
        }
        assert!(
            loss_decr.len() >= y.len(),
            "loss_decr length ({}) must be >= y.len() ({})",
            loss_decr.len(),
            y.len()
        );
        if !index.is_empty() {
            let max_row = index.iter().copied().fold(0usize, usize::max);
            let mut min_buf = data.rows.min(grad.len());
            if let Some(ref h) = hess {
                min_buf = min_buf.min(h.len());
            }
            if target_loss_decrement.is_some() {
                min_buf = min_buf
                    .min(y.len())
                    .min(yhat.len())
                    .min(loss.len())
                    .min(loss_decr.len());
                if let Some(sw) = sample_weight {
                    min_buf = min_buf.min(sw.len());
                }
            }
            assert!(
                max_row < min_buf,
                "row index {max_row} in index is out of bounds for slice length {min_buf}"
            );
            for (j, &col) in col_index.iter().enumerate() {
                let cut_len = cuts.get_col(col).len();
                let mut min_bins = cut_len;
                for h in &hist_tree[..active_nodes] {
                    min_bins = min_bins.min(h.data[j].data.len());
                }
                assert!(min_bins > 0, "histogram for column {col} has 0 bins");
                let feature = data.get_col(col);
                let max_bin = if index.len() * 2 > max_row {
                    feature[..=max_row].iter().copied().fold(0u16, u16::max) as usize
                } else {
                    index.iter().map(|&r| feature[r] as usize).fold(0usize, usize::max)
                };
                assert!(
                    max_bin < min_bins,
                    "bin value {max_bin} in column {col} is out of bounds for histogram with {min_bins} bins"
                );
            }
        }
        // SAFETY: All slice bounds, node capacities, row indices, column indices, and bin IDs
        // were just validated for the lifetime of this tree fit.
        unsafe {
            self.fit_unchecked(
                objective_function,
                data,
                index,
                col_index,
                grad,
                hess,
                splitter,
                pool,
                target_loss_decrement,
                loss,
                y,
                yhat,
                sample_weight,
                group,
                is_const_hess,
                hist_tree,
                cat_index,
                split_info_slice,
                n_nodes_alloc,
                save_node_stats,
                cuts,
                seed,
                loss_decr,
            );
        }
    }

    /// Internal zero-overhead tree fitting entry point used by `PerpetualBooster` where
    /// binned data, row indices, gradients, hessians, and histogram arena sizes are
    /// guaranteed valid by construction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fit_unchecked<T: Splitter>(
        &mut self,
        objective_function: &Objective,
        data: &Matrix<u16>,
        mut index: Vec<usize>,
        col_index: &[usize],
        grad: &mut [f32],
        mut hess: Option<&mut [f32]>,
        splitter: &T,
        pool: &ThreadPool,
        target_loss_decrement: Option<f32>,
        loss: &[f32],
        y: &[f64],
        yhat: &[f64],
        sample_weight: Option<&[f64]>,
        group: Option<&[u64]>,
        is_const_hess: bool,
        hist_tree: &mut [NodeHistogram],
        cat_index: Option<&HashSet<usize>>,
        split_info_slice: &mut SplitInfoSlice,
        n_nodes_alloc: usize,
        save_node_stats: bool,
        cuts: &JaggedMatrix<f64>,
        seed: u64,
        loss_decr: &mut [f32],
    ) {
        let mut n_nodes = 1;
        self.n_leaves = 1;
        self.max_generalization = 0.0;
        objective_function.sync_adaptive_delta(y, yhat);

        let root_hist = &mut hist_tree[0];
        unsafe {
            update_histogram_seeded_unchecked(
                root_hist,
                0,
                index.len(),
                data,
                grad,
                hess.as_deref(),
                &index,
                col_index,
                Some(cuts),
                pool,
                seed,
            );
        }

        let root_node = create_root_node(&index, grad, hess.as_deref());
        self.nodes.clear();
        self.nodes.push(root_node.as_node(splitter.get_eta(), save_node_stats));

        let mut growable = BinaryHeap::<SplittableNode>::default();

        // Reuse the caller-provided buffer instead of allocating per tree.
        let loss_decr = &mut loss_decr[..y.len()];
        loss_decr.fill(0.0);
        let mut loss_decr_avg = 0.0_f32;
        let index_length = index.len() as f32;

        // Coupled losses (ranking groups / batch objectives) need the full
        // current prediction vector of the tree being grown.
        let coupled_loss = group.is_some() || objective_function.requires_batch_evaluation();
        let mut y_hat_cur: Option<Vec<f64>> = None;
        let mut quantile_scratch: Vec<f64> = Vec::new();
        let mut weighted_quantile_scratch: Vec<(f64, f64)> = Vec::new();

        // (node_num, start_idx, stop_idx); weights are read after clean-up.
        let mut leaf_node_bounds: Vec<(usize, usize, usize)> = Vec::new();

        let children_per_split = if splitter.get_create_missing_branch() { 3 } else { 2 };
        growable.add_node(root_node);
        while !growable.is_empty() {
            // If this will push us over the number of allocated nodes, break.
            if n_nodes + children_per_split > n_nodes_alloc || self.nodes.len() + children_per_split > n_nodes_alloc {
                self.stopper = TreeStopper::MaxNodes;
                break;
            }

            if target_loss_decrement.is_some_and(|tld| loss_decr_avg > tld) {
                self.stopper = TreeStopper::StepSize;
                break;
            }
            // We know there is a value here, because of how the
            // while loop is setup.
            // Grab a splitable node from the stack
            // If we can split it, and update the corresponding
            // tree nodes children.
            let mut node = growable.get_next_node();
            let n_idx = node.num;

            // For max_leaves, subtract 1 from the n_leaves
            // every time we pop from the growable stack
            // then, if we can add two children, add two to
            // n_leaves. If we can't split the node any
            // more, then just add 1 back to n_leaves
            self.n_leaves -= 1;

            // Get allowed features from interaction constraints (if configured)
            let allowed = if let Some(constraints) = splitter.get_interaction_constraints() {
                self.get_interaction_constraints_allowed_features(&node, constraints)
            } else {
                None
            };

            let new_nodes = unsafe {
                splitter.split_node_unchecked(
                    &n_nodes,
                    &mut node,
                    &mut index,
                    col_index,
                    cuts,
                    data,
                    grad,
                    hess.as_deref_mut(),
                    pool,
                    is_const_hess,
                    hist_tree,
                    cat_index,
                    split_info_slice,
                    allowed.as_ref(),
                    seed,
                )
            };

            let n_new_nodes = new_nodes.len();
            if n_new_nodes == 0 {
                self.n_leaves += 1;
                // Node couldn't be split — record as leaf
                leaf_node_bounds.push((node.num, node.start_idx, node.stop_idx));
            } else {
                if let Some(x) = self.nodes.get_mut(n_idx) {
                    x.make_parent_node(node, splitter.get_eta());
                }
                self.n_leaves += n_new_nodes;
                n_nodes += n_new_nodes;

                for n in &new_nodes {
                    if let Some(g) = n.stats.as_ref().and_then(|s| s.generalization)
                        && !g.is_nan()
                    {
                        self.max_generalization = self.max_generalization.max(g);
                    }
                }

                for mut n in new_nodes {
                    let node_indices = &index[n.start_idx..n.stop_idx];
                    if let Some(opt_step) = objective_function.optimal_node_step(
                        y,
                        yhat,
                        sample_weight,
                        node_indices,
                        &mut quantile_scratch,
                        &mut weighted_quantile_scratch,
                    ) && opt_step.is_finite()
                    {
                        let clamped = opt_step.clamp(n.lower_bound, n.upper_bound);
                        let delta_w = clamped - n.weight_value;
                        n.weight_value = clamped;
                        if let Some(s) = n.stats.as_mut() {
                            for fw in &mut s.weights {
                                *fw = (*fw + delta_w).clamp(n.lower_bound, n.upper_bound);
                            }
                        }
                    }
                    let node = n.as_node(splitter.get_eta(), save_node_stats);

                    if let Some(_tld) = target_loss_decrement {
                        let weight_f64 = node.weight_value as f64;
                        let inv_n = 1.0 / index_length;
                        if coupled_loss {
                            // Coupled objectives (softmax ranking groups, global fairness
                            // penalties): changing the rows of this node changes the loss
                            // of rows outside it, so account for the whole batch.
                            let delta_sum = Self::update_coupled_loss(
                                objective_function,
                                node_indices,
                                y,
                                yhat,
                                y_hat_cur.get_or_insert_with(|| yhat.to_vec()),
                                sample_weight,
                                group,
                                loss,
                                loss_decr,
                                weight_f64,
                            );
                            loss_decr_avg += delta_sum * inv_n;
                        } else {
                            let mut delta_sum = 0.0f32;
                            {
                                match sample_weight {
                                    Some(sw) => {
                                        for &_i in node_indices {
                                            let yhat_new = yhat[_i] + weight_f64;
                                            let loss_new =
                                                objective_function.loss_single(y[_i], yhat_new, Some(sw[_i]));
                                            let new_decr = loss[_i] - loss_new;
                                            delta_sum += new_decr - loss_decr[_i];
                                            loss_decr[_i] = new_decr;
                                        }
                                    }
                                    None => {
                                        for &_i in node_indices {
                                            let yhat_new = yhat[_i] + weight_f64;
                                            let loss_new = objective_function.loss_single(y[_i], yhat_new, None);
                                            let new_decr = loss[_i] - loss_new;
                                            delta_sum += new_decr - loss_decr[_i];
                                            loss_decr[_i] = new_decr;
                                        }
                                    }
                                }
                            }
                            loss_decr_avg += delta_sum * inv_n;
                        }
                    }

                    self.depth = max(self.depth, n.stats.as_ref().map_or(0, |s| s.depth));
                    let num_idx = node.num;
                    if num_idx == self.nodes.len() {
                        self.nodes.push(node);
                    } else {
                        if num_idx >= self.nodes.len() {
                            self.nodes.resize_with(num_idx + 1, Node::tombstone);
                        }
                        self.nodes[num_idx] = node;
                    }

                    if !n.is_missing_leaf {
                        growable.add_node(n)
                    } else {
                        // Missing-leaf nodes are terminal — record leaf bounds
                        leaf_node_bounds.push((n.num, n.start_idx, n.stop_idx));
                    }
                }
            }
        }

        // Drain remaining growable nodes — they are all leaves (early stop)
        while !growable.is_empty() {
            let remaining = growable.get_next_node();
            leaf_node_bounds.push((remaining.num, remaining.start_idx, remaining.stop_idx));
        }

        // Any final post processing required. This must run BEFORE leaf bounds
        // are materialised because it may rewrite leaf weights (e.g. average
        // missing-node treatment); otherwise the fast in-place yhat update would
        // diverge from `tree.predict`.
        splitter.clean_up_splits(self);

        self.leaf_bounds = leaf_node_bounds
            .into_iter()
            .map(|(num, start, stop)| {
                let w = self.nodes.get(num).map(|n| n.weight_value as f64).unwrap_or(0.0);
                (w, start, stop)
            })
            .collect();
        self.train_index = index;
    }

    pub fn remove_children(&mut self, node_idx: usize) {
        if node_idx == 0 {
            self.nodes.clear();
            return;
        }
        if let Some(slot) = self.nodes.get_mut(node_idx) {
            if slot.is_tombstone() {
                return;
            }
            let is_leaf = slot.is_leaf;
            let left = slot.left_child;
            let right = slot.right_child;
            let has_missing = slot.has_missing_branch();
            let missing = slot.missing_node;
            *slot = Node::tombstone();
            if !is_leaf {
                self.remove_children(left);
                self.remove_children(right);
                if has_missing {
                    self.remove_children(missing);
                }
            }
        }
    }

    /// Compact any tombstoned slots left by [`Self::remove_children`] so that
    /// `self.nodes` is strictly contiguous (`self.nodes[i].num == i`).
    pub fn compact_nodes(&mut self) {
        if self.nodes.is_empty() {
            return;
        }
        if self.nodes[0].is_tombstone() {
            self.nodes.clear();
            return;
        }
        if self
            .nodes
            .iter()
            .enumerate()
            .all(|(i, n)| !n.is_tombstone() && n.num == i)
        {
            return;
        }
        let mut remap = vec![usize::MAX; self.nodes.len()];
        let mut next_idx = 0usize;
        for (old_idx, node) in self.nodes.iter().enumerate() {
            if !node.is_tombstone() {
                remap[old_idx] = next_idx;
                next_idx += 1;
            }
        }
        let mut compacted = Vec::with_capacity(next_idx);
        for mut node in self.nodes.drain(..) {
            if node.is_tombstone() {
                continue;
            }
            let new_num = remap[node.num];
            node.num = new_num;
            node.parent_node = remap
                .get(node.parent_node)
                .copied()
                .filter(|&x| x != usize::MAX)
                .unwrap_or(0);
            if !node.is_leaf {
                node.left_child = remap[node.left_child];
                node.right_child = remap[node.right_child];
                node.missing_node = remap[node.missing_node];
            } else {
                node.left_child = 0;
                node.right_child = 0;
                node.missing_node = 0;
            }
            compacted.push(node);
        }
        self.nodes = compacted;
    }

    pub fn refresh_metadata(&mut self) {
        self.compact_nodes();
        self.n_leaves = self.nodes.iter().filter(|n| !n.is_tombstone() && n.is_leaf).count();
        self.depth = self.compute_depth(0);
    }

    fn compute_depth(&self, node_idx: usize) -> usize {
        let Some(node) = self.nodes.get(node_idx).filter(|n| !n.is_tombstone()) else {
            return 0;
        };
        if node.is_leaf {
            return 0;
        }
        let mut max_child = self
            .compute_depth(node.left_child)
            .max(self.compute_depth(node.right_child));
        if node.has_missing_branch() {
            max_child = max_child.max(self.compute_depth(node.missing_node));
        }
        1 + max_child
    }

    pub fn value_partial_dependence(&self, feature: usize, value: f64, missing: &f64) -> f64 {
        tree_partial_dependence(self, 0, feature, value, 1.0, missing)
    }

    fn distribute_node_leaf_weights(&self, i: usize, weights: &mut [f64]) -> f64 {
        let node = &self.nodes[i];
        let mut w = node.weight_value as f64;
        if !node.is_leaf {
            let left_node = &self.nodes[node.left_child];
            let right_node = &self.nodes[node.right_child];
            w = left_node.hessian_sum as f64 * self.distribute_node_leaf_weights(node.left_child, weights);
            w += right_node.hessian_sum as f64 * self.distribute_node_leaf_weights(node.right_child, weights);
            // If this a tree with a missing branch.
            if node.has_missing_branch() {
                let missing_node = &self.nodes[node.missing_node];
                w += missing_node.hessian_sum as f64 * self.distribute_node_leaf_weights(node.missing_node, weights);
            }
            w /= node.hessian_sum as f64;
        }
        weights[i] = w;
        w
    }

    pub fn distribute_leaf_weights(&self) -> Vec<f64> {
        let mut weights = vec![0.0; self.nodes.len()];
        if !self.nodes.is_empty() {
            self.distribute_node_leaf_weights(0, &mut weights);
        }
        weights
    }

    pub fn get_average_leaf_weights(&self, i: usize) -> f64 {
        let node = &self.nodes[i];
        let mut w = node.weight_value as f64;
        if node.is_leaf {
            w
        } else {
            let left_node = &self.nodes[node.left_child];
            let right_node = &self.nodes[node.right_child];
            w = left_node.hessian_sum as f64 * self.get_average_leaf_weights(node.left_child);
            w += right_node.hessian_sum as f64 * self.get_average_leaf_weights(node.right_child);
            // If this a tree with a missing branch.
            if node.has_missing_branch() {
                let missing_node = &self.nodes[node.missing_node];
                w += missing_node.hessian_sum as f64 * self.get_average_leaf_weights(node.missing_node);
            }
            w /= node.hessian_sum as f64;
            w
        }
    }

    fn calc_feature_node_stats<F>(&self, calc_stat: &F, node: &Node, stats: &mut HashMap<usize, (f32, usize)>)
    where
        F: Fn(&Node) -> f32,
    {
        if node.is_leaf {
            return;
        }
        stats
            .entry(node.split_feature)
            .and_modify(|(v, c)| {
                *v += calc_stat(node);
                *c += 1;
            })
            .or_insert((calc_stat(node), 1));
        self.calc_feature_node_stats(calc_stat, &self.nodes[node.left_child], stats);
        self.calc_feature_node_stats(calc_stat, &self.nodes[node.right_child], stats);
        if node.has_missing_branch() {
            self.calc_feature_node_stats(calc_stat, &self.nodes[node.missing_node], stats);
        }
    }

    fn get_node_stats<F>(&self, calc_stat: &F, stats: &mut HashMap<usize, (f32, usize)>)
    where
        F: Fn(&Node) -> f32,
    {
        if let Some(root) = self.nodes.first().filter(|n| !n.is_tombstone()) {
            self.calc_feature_node_stats(calc_stat, root, stats);
        }
    }

    pub fn calculate_importance_weight(&self, stats: &mut HashMap<usize, (f32, usize)>) {
        self.get_node_stats(&|_: &Node| 1., stats);
    }

    pub fn calculate_importance_gain(&self, stats: &mut HashMap<usize, (f32, usize)>) {
        self.get_node_stats(&|n: &Node| n.split_gain, stats);
    }

    pub fn calculate_importance_cover(&self, stats: &mut HashMap<usize, (f32, usize)>) {
        self.get_node_stats(&|n: &Node| n.hessian_sum, stats);
    }

    /// Update the loss decrement for coupled objectives.
    ///
    /// `y_hat_cur` holds `yhat + current leaf weight` for every row of the tree
    /// being grown. The rows of the new node are moved to the new weight, the
    /// loss is re-evaluated over the full batch, and the change in total loss
    /// decrement over **all** rows is returned.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn update_coupled_loss(
        objective_function: &Objective,
        node_indices: &[usize],
        y: &[f64],
        yhat: &[f64],
        y_hat_cur: &mut [f64],
        sample_weight: Option<&[f64]>,
        group: Option<&[u64]>,
        loss: &[f32],
        loss_decr: &mut [f32],
        weight_value: f64,
    ) -> f32 {
        for &i in node_indices {
            y_hat_cur[i] = yhat[i] + weight_value;
        }
        let loss_new = objective_function.loss(y, y_hat_cur, sample_weight, group);
        let mut delta_sum = 0.0f32;
        for ((ld, &l), &ln) in loss_decr.iter_mut().zip(loss.iter()).zip(loss_new.iter()) {
            let new_decr = l - ln;
            delta_sum += new_decr - *ld;
            *ld = new_decr;
        }
        delta_sum
    }
}

impl Display for Tree {
    // This trait requires `fmt` with this exact signature.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut print_buffer: Vec<usize> = vec![0];
        let mut r = String::new();
        while let Some(idx) = print_buffer.pop() {
            let Some(node) = self.nodes.get(idx).filter(|n| !n.is_tombstone()) else {
                continue;
            };
            if node.is_leaf {
                r += format!(
                    "{}{}\n",
                    "      ".repeat(node.stats.as_ref().map_or(0, |s| s.depth)).as_str(),
                    node
                )
                .as_str();
            } else {
                r += format!(
                    "{}{}\n",
                    "      ".repeat(node.stats.as_ref().map_or(0, |s| s.depth)).as_str(),
                    node
                )
                .as_str();
                print_buffer.push(node.right_child);
                print_buffer.push(node.left_child);
                if node.has_missing_branch() {
                    print_buffer.push(node.missing_node);
                }
            }
        }
        write!(f, "{}", r)
    }
}

pub fn create_root_node(index: &[usize], grad: &[f32], hess: Option<&[f32]>) -> SplittableNode {
    let (gradient_sum, hessian_sum) = match hess {
        Some(hess) => (fast_f64_sum(grad), fast_f64_sum(hess)),
        None => (fast_f64_sum(grad), grad.len() as f32),
    };

    let (root_gain, root_weight) = match hess {
        Some(_hess) => (gain(gradient_sum, hessian_sum), weight(gradient_sum, hessian_sum)),
        None => (
            gain_const_hess(gradient_sum, grad.len()),
            weight_const_hess(gradient_sum, grad.len()),
        ),
    };

    SplittableNode::new(
        0,
        root_weight,
        root_gain,
        gradient_sum,
        hessian_sum,
        index.len(),
        0,
        0,
        index.len(),
        f32::NEG_INFINITY,
        f32::INFINITY,
        NodeType::Root,
        None,
        [root_weight; 5],
    )
}

// Unit-testing
#[cfg(test)]
mod tests {

    use crate::binning::bin_matrix;
    use crate::constraints::{Constraint, ConstraintMap};
    use crate::histogram::NodeHistogramOwned;
    use crate::objective::{Objective, ObjectiveFunction};
    use crate::splitter::{MissingImputerSplitter, SplitInfo};
    use crate::utils::precision_round;

    use std::error::Error;
    use std::fs;

    use crate::Matrix;
    use crate::histogram::NodeHistogram;
    use crate::splitter::SplitInfoSlice;
    use crate::tree::Tree;
    use std::collections::HashSet;

    #[test]
    fn test_tree_fit() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let file =
            fs::read_to_string("resources/contiguous_no_missing.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let file = fs::read_to_string("resources/performance.csv").expect("Something went wrong reading the file");
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let yhat = vec![0.5; y.len()];
        let (mut g, mut h) = objective_function.gradient(&y, &yhat, None, None);
        let loss = objective_function.loss(&y, &yhat, None, None);

        let data = Matrix::new(&data_vec, 891, 5);
        let splitter = MissingImputerSplitter::new(0.3, true, ConstraintMap::new(), None);
        let mut tree = Tree::new();

        let b = bin_matrix(&data, None, 300, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let col_index: Vec<usize> = (0..data.cols).collect();
        let is_const_hess = false;

        let n_nodes_alloc = 100;

        let mut hist_tree_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, true))
            .collect();

        let mut hist_tree: Vec<NodeHistogram> = hist_tree_owned.iter_mut().map(NodeHistogram::from_owned).collect();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let mut split_info_vec: Vec<SplitInfo> = (0..col_index.len()).map(|_| SplitInfo::default()).collect();
        let mut split_info_slice = SplitInfoSlice::new(&mut split_info_vec);

        tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut g,
            h.as_deref_mut(),
            &splitter,
            &pool,
            Some(f32::MAX),
            &loss,
            &y,
            &yhat,
            None,
            None,
            is_const_hess,
            &mut hist_tree,
            None,
            &mut split_info_slice,
            n_nodes_alloc,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );

        println!("{}", tree);
        let preds = tree.predict(&data, false, &f64::NAN);
        println!("{:?}", &preds[0..10]);
        assert_eq!(67, tree.nodes.len());
        // Test contributions prediction...
        let weights = tree.distribute_leaf_weights();
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_average(&data, &mut contribs, &weights, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);

        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        println!("{:?}", &contribs[0..10]);
        println!("{:?}", &contribs_preds[0..10]);

        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 7), precision_round(j, 7));
        }

        // Weight contributions
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_weight(&data, &mut contribs, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);

        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        println!("{:?}", &contribs[0..10]);
        println!("{:?}", &contribs_preds[0..10]);

        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 7), precision_round(j, 7));
        }
    }

    #[test]
    fn test_tree_fit_monotone() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let file =
            fs::read_to_string("resources/contiguous_no_missing.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let file = fs::read_to_string("resources/performance.csv").expect("Something went wrong reading the file");
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let yhat = vec![0.5; y.len()];
        let (mut g, mut h) = objective_function.gradient(&y, &yhat, None, None);
        let loss = objective_function.loss(&y, &yhat, None, None);
        let is_const_hess = h.is_none();
        println!("GRADIENT -- {:?}", g);

        let data_ = Matrix::new(&data_vec, 891, 5);
        let data = Matrix::new(data_.get_col(1), 891, 1);
        let map = ConstraintMap::from([(0, Constraint::Negative)]);
        let splitter = MissingImputerSplitter::new(0.3, true, map, None);
        let mut tree = Tree::new();

        let b = bin_matrix(&data, None, 100, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let col_index: Vec<usize> = (0..data.cols).collect();
        //let is_const_hess = false;

        let n_nodes_alloc = 100;

        let mut hist_tree_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, true))
            .collect();

        let mut hist_tree: Vec<NodeHistogram> = hist_tree_owned.iter_mut().map(NodeHistogram::from_owned).collect();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let mut split_info_vec: Vec<SplitInfo> = (0..col_index.len()).map(|_| SplitInfo::default()).collect();
        let mut split_info_slice = SplitInfoSlice::new(&mut split_info_vec);

        tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut g,
            h.as_deref_mut(),
            &splitter,
            &pool,
            Some(f32::MAX),
            &loss,
            &y,
            &yhat,
            None,
            None,
            is_const_hess,
            &mut hist_tree,
            None,
            &mut split_info_slice,
            n_nodes_alloc,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );

        let mut pred_data_vec = data.get_col(0).to_owned();
        pred_data_vec.sort_by(|a, b| a.total_cmp(b));
        pred_data_vec.dedup();
        let pred_data = Matrix::new(&pred_data_vec, pred_data_vec.len(), 1);

        let preds = tree.predict(&pred_data, false, &f64::NAN);
        let increasing = preds.windows(2).all(|a| a[0] >= a[1]);
        assert!(increasing);

        let weights = tree.distribute_leaf_weights();

        // Average contributions
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_average(&data, &mut contribs, &weights, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);
        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 3), precision_round(j, 3));
        }

        // Weight contributions
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_weight(&data, &mut contribs, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);
        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 7), precision_round(j, 7));
        }
    }

    #[test]
    fn test_tree_fit_lossguide() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let file =
            fs::read_to_string("resources/contiguous_no_missing.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let file = fs::read_to_string("resources/performance.csv").expect("Something went wrong reading the file");
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let yhat = vec![0.5; y.len()];
        let (mut g, mut h) = objective_function.gradient(&y, &yhat, None, None);
        let is_const_hess = h.is_none();
        let loss = objective_function.loss(&y, &yhat, None, None);

        let data = Matrix::new(&data_vec, 891, 5);
        let splitter = MissingImputerSplitter::new(0.3, true, ConstraintMap::new(), None);
        let mut tree = Tree::new();

        let b = bin_matrix(&data, None, 300, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let col_index: Vec<usize> = (0..data.cols).collect();

        let n_nodes_alloc = 100;

        let mut hist_tree_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, true))
            .collect();

        let mut hist_tree: Vec<NodeHistogram> = hist_tree_owned.iter_mut().map(NodeHistogram::from_owned).collect();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let mut split_info_vec: Vec<SplitInfo> = (0..col_index.len()).map(|_| SplitInfo::default()).collect();
        let mut split_info_slice = SplitInfoSlice::new(&mut split_info_vec);

        tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut g,
            h.as_deref_mut(),
            &splitter,
            &pool,
            Some(f32::MAX),
            &loss,
            &y,
            &yhat,
            None,
            None,
            is_const_hess,
            &mut hist_tree,
            None,
            &mut split_info_slice,
            n_nodes_alloc,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );

        println!("{}", tree);
        // let preds = tree.predict(&data, false);
        // println!("{:?}", &preds[0..10]);
        // assert_eq!(25, tree.nodes.len());
        // Test contributions prediction...
        let weights = tree.distribute_leaf_weights();
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_average(&data, &mut contribs, &weights, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);

        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        println!("{:?}", &contribs[0..10]);
        println!("{:?}", &contribs_preds[0..10]);

        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 7), precision_round(j, 7));
        }

        // Weight contributions
        let mut contribs = vec![0.; (data.cols + 1) * data.rows];
        tree.predict_contributions_weight(&data, &mut contribs, &f64::NAN);
        let full_preds = tree.predict(&data, true, &f64::NAN);
        assert_eq!(contribs.len(), (data.cols + 1) * data.rows);

        let contribs_preds: Vec<f64> = contribs.chunks(data.cols + 1).map(|i| i.iter().sum()).collect();
        println!("{:?}", &contribs[0..10]);
        println!("{:?}", &contribs_preds[0..10]);

        assert_eq!(contribs_preds.len(), full_preds.len());
        for (i, j) in full_preds.iter().zip(contribs_preds) {
            assert_eq!(precision_round(*i, 7), precision_round(j, 7));
        }
    }

    #[test]
    fn test_tree_categorical() -> Result<(), Box<dyn Error>> {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let n_bins = 256;
        let n_rows = 712;
        let n_columns = 13;

        let file =
            fs::read_to_string("resources/titanic_train_flat.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
        let data = Matrix::new(&data_vec, n_rows, n_columns);

        let file = fs::read_to_string("resources/titanic_train_y.csv").expect("Something went wrong reading the file");
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();

        let y_avg = y.iter().sum::<f64>() / y.len() as f64;
        let yhat = vec![y_avg; y.len()];
        let (mut grad, mut hess) = objective_function.gradient(&y, &yhat, None, None);
        let is_const_hess = hess.is_none();
        let loss = objective_function.loss(&y, &yhat, None, None);

        let splitter = MissingImputerSplitter::new(0.3, true, ConstraintMap::new(), None);

        let cat_index = HashSet::from([0, 3, 4, 6, 7, 8, 10, 11]);

        let b = bin_matrix(&data, None, n_bins, f64::NAN, Some(&cat_index)).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let col_index: Vec<usize> = (0..data.cols).collect();

        let n_nodes_alloc = 100;

        let mut hist_tree_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, true))
            .collect();

        let mut hist_tree: Vec<NodeHistogram> = hist_tree_owned.iter_mut().map(NodeHistogram::from_owned).collect();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        let mut split_info_vec: Vec<SplitInfo> = (0..col_index.len()).map(|_| SplitInfo::default()).collect();
        let mut split_info_slice = SplitInfoSlice::new(&mut split_info_vec);

        let mut tree = Tree::new();
        tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut grad,
            hess.as_deref_mut(),
            &splitter,
            &pool,
            Some(f32::MAX),
            &loss,
            &y,
            &yhat,
            None,
            None,
            false,
            &mut hist_tree,
            Some(&cat_index),
            &mut split_info_slice,
            n_nodes_alloc,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );
        println!("{}", tree);
        println!("tree.nodes.len: {}", tree.nodes.len());
        println!("data.first: {:?}", data.get_row(10));
        println!("tree.predict: {}", tree.predict(&data, true, &f64::NAN)[10]);
        println!("hist_tree[0]:");
        for (i, item) in hist_tree[10].data.get(3).iter().enumerate() {
            println!("The {}th item is {:?}", i, item);
        }

        let pred_nodes = tree.predict_nodes(&data, true, &f64::NAN);
        println!("pred_nodes.len: {}", pred_nodes.len());
        println!("pred_nodes[0].len: {}", pred_nodes[0].len());
        println!("pred_nodes[0]: {:?}", pred_nodes[0]);
        println!("data.rows: {}", data.rows);
        assert_eq!(data.rows, pred_nodes.len());

        Ok(())
    }

    #[test]
    fn test_ternary_tree_small_arena_and_remove_children() {
        use crate::booster::config::MissingNodeTreatment;
        use crate::splitter::MissingBranchSplitter;
        use crate::tree::core::TreeStopper;

        let objective_function = Objective::SquaredLoss;
        // 6 rows, 2 cols with missing values so ternary branches are exercised
        let data_vec = vec![f64::NAN, 0.0, 1.0, 10.0, 11.0, 12.0, 0.0, 1.0, f64::NAN, 5.0, 6.0, 7.0];
        let y = vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0];
        let yhat = vec![5.0; y.len()];
        let (mut grad, mut hess) = objective_function.gradient(&y, &yhat, None, None);
        let is_const_hess = hess.is_none();
        let loss = objective_function.loss(&y, &yhat, None, None);

        let data = Matrix::new(&data_vec, 6, 2);
        let b = bin_matrix(&data, None, 10, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let col_index: Vec<usize> = (0..data.cols).collect();

        // n_nodes_alloc = 6 allows root (1) + 1 ternary split (+3 = 4 nodes),
        // then next ternary split would need 4 + 3 = 7 > 6 and MUST stop safely with MaxNodes
        // (previously 4 + 2 <= 6 passed the check and overflowed hist_tree[6]!).
        let n_nodes_alloc = 6;
        let mut hist_tree_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, false))
            .collect();
        let mut hist_tree: Vec<NodeHistogram> = hist_tree_owned.iter_mut().map(NodeHistogram::from_owned).collect();

        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut split_info_vec: Vec<SplitInfo> = (0..col_index.len()).map(|_| SplitInfo::default()).collect();
        let mut split_info_slice = SplitInfoSlice::new(&mut split_info_vec);

        let splitter = MissingBranchSplitter::new(
            0.3,
            true,
            ConstraintMap::new(),
            HashSet::new(),
            MissingNodeTreatment::AssignToParent,
            false,
            Some(vec![vec![0]]),
        );

        let mut tree = Tree::new();
        tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut grad,
            hess.as_deref_mut(),
            &splitter,
            &pool,
            None,
            &loss,
            &y,
            &yhat,
            None,
            None,
            is_const_hess,
            &mut hist_tree,
            None,
            &mut split_info_slice,
            n_nodes_alloc,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );

        assert_eq!(tree.nodes.len(), 4);
        assert!(matches!(tree.stopper, TreeStopper::MaxNodes));

        // Second check: deeper ternary tree with interaction_constraints = [[0], [1]]
        // (no path may split on both feature 0 and feature 1) and recursive remove_children
        // cleaning up nested missing_node subtrees.
        let n_nodes_alloc_deep = 20;
        let mut hist_deep_owned: Vec<NodeHistogramOwned> = (0..n_nodes_alloc_deep)
            .map(|_| NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, is_const_hess, false))
            .collect();
        let mut hist_deep: Vec<NodeHistogram> = hist_deep_owned.iter_mut().map(NodeHistogram::from_owned).collect();
        let (mut grad2, mut hess2) = objective_function.gradient(&y, &yhat, None, None);
        let splitter_ic = MissingBranchSplitter::new(
            0.3,
            true,
            ConstraintMap::new(),
            HashSet::new(),
            MissingNodeTreatment::AssignToParent,
            false,
            Some(vec![vec![0], vec![1]]),
        );
        let mut deep_tree = Tree::new();
        deep_tree.fit(
            &objective_function,
            &bdata,
            data.index.to_owned(),
            &col_index,
            &mut grad2,
            hess2.as_deref_mut(),
            &splitter_ic,
            &pool,
            None,
            &loss,
            &y,
            &yhat,
            None,
            None,
            is_const_hess,
            &mut hist_deep,
            None,
            &mut split_info_slice,
            n_nodes_alloc_deep,
            false,
            &b.cuts,
            0,
            &mut vec![0.0; y.len()],
        );

        let root_feat = deep_tree.nodes[0].split_feature;
        for node in &deep_tree.nodes {
            if !node.is_leaf {
                assert_eq!(node.split_feature, root_feat);
            }
        }

        // Verify remove_children removes all nested missing_node subtrees too
        deep_tree.remove_children(0);
        assert!(deep_tree.nodes.is_empty());
    }

    // TODO: add test_tree_ranking
}
