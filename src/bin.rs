//! Bin
//!
//! This module defines the `Bin` struct and related utilities for handling binned data.
//! Each bin stores folded gradient, hessian, and count statistics across the 5 virtual folds.
use std::cmp::Ordering;

use crate::constants::HESSIAN_EPS;
use crate::data::FloatData;

use serde::{Deserialize, Serialize};

/// Struct to hold the folded histogram statistics of a given bin (60 bytes, 4-byte aligned).
///
/// Bin index (`0..n_bins`) and cut values are stored per-feature in `JaggedMatrix<f64>` rather
/// than duplicated inside every `Bin` across thousands of pre-allocated arena nodes.
#[derive(Debug, Deserialize, Serialize, Clone, Copy, Default)]
pub struct Bin {
    /// The folded gradient statistics.
    pub g_folded: [f32; 5],
    /// The folded hessian statistics.
    pub h_folded: [f32; 5],
    /// The folded count statistics.
    pub counts: [u32; 5],
}

impl Bin {
    /// Create an empty bin with constant hessian.
    #[inline]
    pub fn empty_const_hess() -> Self {
        Bin {
            g_folded: [f32::ZERO; 5],
            h_folded: [f32::ZERO; 5],
            counts: [0; 5],
        }
    }

    /// Create an empty bin.
    #[inline]
    pub fn empty() -> Self {
        Bin {
            g_folded: [f32::ZERO; 5],
            h_folded: [f32::ZERO; 5],
            counts: [0; 5],
        }
    }

    /// Reset all statistics in this bin to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.g_folded = [f32::ZERO; 5];
        self.h_folded = [f32::ZERO; 5];
        self.counts = [0; 5];
    }

    /// Safe reference-based bin subtraction: `update_bin = root_bin - child_bin`.
    #[inline]
    pub fn from_parent_child_ref(root_bin: &Bin, child_bin: &Bin, update_bin: &mut Bin) {
        for j in 0..5 {
            update_bin.g_folded[j] = root_bin.g_folded[j] - child_bin.g_folded[j];
            update_bin.h_folded[j] = root_bin.h_folded[j] - child_bin.h_folded[j];
            update_bin.counts[j] = root_bin.counts[j].wrapping_sub(child_bin.counts[j]);
        }
    }

    /// Safe reference-based ternary bin subtraction: `update_bin = root_bin - first_bin - second_bin`.
    #[inline]
    pub fn from_parent_two_children_ref(root_bin: &Bin, first_bin: &Bin, second_bin: &Bin, update_bin: &mut Bin) {
        for j in 0..5 {
            update_bin.g_folded[j] = root_bin.g_folded[j] - first_bin.g_folded[j] - second_bin.g_folded[j];
            update_bin.h_folded[j] = root_bin.h_folded[j] - first_bin.h_folded[j] - second_bin.h_folded[j];
            update_bin.counts[j] = root_bin.counts[j]
                .wrapping_sub(first_bin.counts[j])
                .wrapping_sub(second_bin.counts[j]);
        }
    }

    /// # Safety
    /// Updates a `Bin` by subtracting the values of another `Bin` from a parent `Bin`.
    #[inline]
    pub unsafe fn from_parent_child(root_bin: *mut Bin, child_bin: *mut Bin, update_bin: *mut Bin) {
        unsafe {
            let rb = root_bin.as_ref().unwrap_unchecked();
            let cb = child_bin.as_ref().unwrap_unchecked();
            let ub = update_bin.as_mut().unwrap_unchecked();
            for j in 0..5 {
                *ub.g_folded.get_unchecked_mut(j) = rb.g_folded.get_unchecked(j) - cb.g_folded.get_unchecked(j);
                *ub.h_folded.get_unchecked_mut(j) = rb.h_folded.get_unchecked(j) - cb.h_folded.get_unchecked(j);
                *ub.counts.get_unchecked_mut(j) = rb.counts.get_unchecked(j) - cb.counts.get_unchecked(j);
            }
        }
    }

    /// # Safety
    /// Updates a `Bin` by subtracting two children `Bin`s from a parent `Bin`.
    #[inline]
    pub unsafe fn from_parent_two_children(
        root_bin: *mut Bin,
        first_bin: *mut Bin,
        second_bin: *mut Bin,
        update_bin: *mut Bin,
    ) {
        unsafe {
            let rb = root_bin.as_ref().unwrap_unchecked();
            let fb = first_bin.as_ref().unwrap_unchecked();
            let sb = second_bin.as_ref().unwrap_unchecked();
            let ub = update_bin.as_mut().unwrap_unchecked();
            for j in 0..5 {
                *ub.g_folded.get_unchecked_mut(j) =
                    rb.g_folded.get_unchecked(j) - fb.g_folded.get_unchecked(j) - sb.g_folded.get_unchecked(j);
                *ub.h_folded.get_unchecked_mut(j) =
                    rb.h_folded.get_unchecked(j) - fb.h_folded.get_unchecked(j) - sb.h_folded.get_unchecked(j);
                *ub.counts.get_unchecked_mut(j) =
                    rb.counts.get_unchecked(j) - fb.counts.get_unchecked(j) - sb.counts.get_unchecked(j);
            }
        }
    }
}

/// Sort categorical `(bin_num, cut_value, &Bin)` entries by their bin number.
pub fn sort_cat_bins_by_num(histogram: &mut [(u16, f64, &Bin)]) {
    histogram.sort_unstable_by_key(|entry| entry.0);
}

/// Sort categorical `(bin_num, cut_value, &Bin)` entries by full-node Fisher statistics.
pub fn sort_cat_bins_by_stat(histogram: &mut [(u16, f64, &Bin)], is_const_hess: bool) {
    if is_const_hess {
        histogram.sort_unstable_by(|&(n1, _, b1), &(n2, _, b2)| {
            if n1 == 0 {
                return Ordering::Less;
            } else if n2 == 0 {
                return Ordering::Greater;
            }
            let div1: f32 = b1.g_folded.iter().sum::<f32>() / (b1.counts.iter().sum::<u32>() as f32 + HESSIAN_EPS);
            let div2: f32 = b2.g_folded.iter().sum::<f32>() / (b2.counts.iter().sum::<u32>() as f32 + HESSIAN_EPS);
            div2.total_cmp(&div1)
        });
    } else {
        histogram.sort_unstable_by(|&(n1, _, b1), &(n2, _, b2)| {
            if n1 == 0 {
                return Ordering::Less;
            } else if n2 == 0 {
                return Ordering::Greater;
            }
            let div1: f32 = b1.g_folded.iter().sum::<f32>() / (b1.h_folded.iter().sum::<f32>() + HESSIAN_EPS);
            let div2: f32 = b2.g_folded.iter().sum::<f32>() / (b2.h_folded.iter().sum::<f32>() + HESSIAN_EPS);
            div2.total_cmp(&div1)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bin() {
        let mut root_bin = Bin::empty_const_hess();
        root_bin.counts = [10, 10, 10, 10, 10];
        let mut child_bin = Bin::empty_const_hess();
        child_bin.counts = [9, 8, 7, 6, 5];
        let mut update_bin = Bin::empty_const_hess();
        unsafe {
            Bin::from_parent_child(
                &mut root_bin as *mut Bin,
                &mut child_bin as *mut Bin,
                &mut update_bin as *mut Bin,
            )
        };
        assert!(update_bin.counts == [1, 2, 3, 4, 5]);
        assert_eq!(std::mem::size_of::<Bin>(), 60);
    }

    #[test]
    fn test_from_parent_two_children() {
        let mut root = Bin::empty();
        root.g_folded = [10.0, 20.0, 30.0, 40.0, 50.0];
        root.h_folded = [5.0, 5.0, 5.0, 5.0, 5.0];
        root.counts = [100, 100, 100, 100, 100];
        let mut c1 = Bin::empty();
        c1.g_folded = [3.0, 6.0, 9.0, 12.0, 15.0];
        c1.h_folded = [1.0, 1.0, 1.0, 1.0, 1.0];
        c1.counts = [30, 30, 30, 30, 30];
        let mut c2 = Bin::empty();
        c2.g_folded = [2.0, 4.0, 6.0, 8.0, 10.0];
        c2.h_folded = [1.0, 2.0, 1.0, 2.0, 1.0];
        c2.counts = [20, 20, 20, 20, 20];
        let mut update = Bin::empty();
        unsafe {
            Bin::from_parent_two_children(
                &mut root as *mut Bin,
                &mut c1 as *mut Bin,
                &mut c2 as *mut Bin,
                &mut update as *mut Bin,
            );
        }
        assert!((update.g_folded[0] - 5.0).abs() < 1e-6);
        assert!((update.h_folded[1] - 2.0).abs() < 1e-6);
        assert_eq!(update.counts[0], 50);
    }

    #[test]
    fn test_sort_cat_bins_by_num() {
        let b1 = Bin::empty_const_hess();
        let b2 = Bin::empty_const_hess();
        let b3 = Bin::empty_const_hess();
        let mut hist: Vec<(u16, f64, &Bin)> = vec![(3, 3.0, &b1), (1, 1.0, &b2), (2, 2.0, &b3)];
        sort_cat_bins_by_num(&mut hist);
        assert_eq!(hist[0].0, 1);
        assert_eq!(hist[1].0, 2);
        assert_eq!(hist[2].0, 3);
    }

    #[test]
    fn test_sort_cat_bins_by_stat_const_hess() {
        let b0 = Bin::empty_const_hess();
        let mut b1 = Bin::empty_const_hess();
        b1.g_folded = [1.0; 5];
        b1.counts = [10; 5];
        let mut b2 = Bin::empty_const_hess();
        b2.g_folded = [5.0; 5];
        b2.counts = [10; 5];
        let mut hist: Vec<(u16, f64, &Bin)> = vec![(2, 2.0, &b2), (0, f64::NAN, &b0), (1, 1.0, &b1)];
        sort_cat_bins_by_stat(&mut hist, true);
        assert_eq!(hist[0].0, 0);
        assert_eq!(hist[1].0, 2);
        assert_eq!(hist[2].0, 1);
    }

    #[test]
    fn test_sort_cat_bins_by_stat_non_const() {
        let b0 = Bin::empty();
        let mut b1 = Bin::empty();
        b1.g_folded = [1.0; 5];
        b1.h_folded = [10.0; 5];
        let mut b2 = Bin::empty();
        b2.g_folded = [5.0; 5];
        b2.h_folded = [10.0; 5];
        let mut hist: Vec<(u16, f64, &Bin)> = vec![(2, 2.0, &b2), (0, f64::NAN, &b0), (1, 1.0, &b1)];
        sort_cat_bins_by_stat(&mut hist, false);
        assert_eq!(hist[0].0, 0);
        assert_eq!(hist[1].0, 2);
        assert_eq!(hist[2].0, 1);
    }
}
