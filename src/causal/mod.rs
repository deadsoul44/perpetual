//! Causal
//!
//! This module implements causal inference methods, such as Instrumental Variables (IV),
//! Double Machine Learning (DML), uplift modelling (R-Learner), policy learning,
//! and fairness-aware objectives, allowing for the estimation of causal effects.
pub mod dml;
pub mod fairness;
pub mod iv;
pub mod metalearners;
pub mod objective;
pub mod policy;
pub mod uplift;

mod tests;

use crate::data::Matrix;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

/// Generate `n_folds` reproducible `(train_indices, test_indices)` partitions of `0..n`.
pub(crate) fn kfold_indices(n: usize, n_folds: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rng);

    let mut fold_sizes = vec![n / n_folds; n_folds];
    for size in fold_sizes.iter_mut().take(n % n_folds) {
        *size += 1;
    }

    let mut offset = 0;
    let mut test_per_fold = Vec::with_capacity(n_folds);
    for size in fold_sizes {
        let end = offset + size;
        test_per_fold.push(indices[offset..end].to_vec());
        offset = end;
    }

    let mut splits = Vec::with_capacity(n_folds);
    for k in 0..n_folds {
        let test_idx = test_per_fold[k].clone();
        let mut train_idx = Vec::with_capacity(n - test_idx.len());
        for (j, fold) in test_per_fold.iter().enumerate() {
            if j != k {
                train_idx.extend_from_slice(fold);
            }
        }
        splits.push((train_idx, test_idx));
    }
    splits
}

/// Generate stratified `n_folds` reproducible `(train_indices, test_indices)` partitions
/// preserving binary treatment proportions (`w == 0.0` vs `w != 0.0`).
pub(crate) fn stratified_kfold_indices(w: &[f64], n_folds: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut idx0: Vec<usize> = Vec::new();
    let mut idx1: Vec<usize> = Vec::new();
    for (i, &wi) in w.iter().enumerate() {
        if wi == 0.0 {
            idx0.push(i);
        } else {
            idx1.push(i);
        }
    }
    idx0.shuffle(&mut rng);
    idx1.shuffle(&mut rng);

    let mut test_per_fold: Vec<Vec<usize>> = (0..n_folds).map(|_| Vec::new()).collect();
    for (pos, &i) in idx0.iter().enumerate() {
        test_per_fold[pos % n_folds].push(i);
    }
    for (pos, &i) in idx1.iter().enumerate() {
        test_per_fold[pos % n_folds].push(i);
    }

    let n = w.len();
    let mut splits = Vec::with_capacity(n_folds);
    for k in 0..n_folds {
        let test_idx = test_per_fold[k].clone();
        let mut train_idx = Vec::with_capacity(n - test_idx.len());
        for (j, fold) in test_per_fold.iter().enumerate() {
            if j != k {
                train_idx.extend_from_slice(fold);
            }
        }
        splits.push((train_idx, test_idx));
    }
    splits
}

/// Extract a column-major subset of `x` for the given row `indices`.
pub(crate) fn subset_matrix_data(x: &Matrix<f64>, indices: &[usize]) -> Vec<f64> {
    let n = x.rows;
    let mut sub_x = Vec::with_capacity(indices.len() * x.cols);
    for col in 0..x.cols {
        let col_data = &x.data[col * n..(col + 1) * n];
        for &i in indices {
            sub_x.push(col_data[i]);
        }
    }
    sub_x
}
