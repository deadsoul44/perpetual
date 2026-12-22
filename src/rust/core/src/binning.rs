//! Binning
//!
//! This module handles the conversion of continuous and categorical data into discrete buckets (bins).
//! Binning is a crucial step for the histogram-based GBM algorithm to speed up split finding.
use std::collections::HashSet;

use crate::data::{ColumnarMatrix, FloatData, JaggedMatrix, Matrix};
use crate::errors::PerpetualError;
use crate::utils::{is_missing, map_bin, percentiles, percentiles_from_sorted};
use rayon::prelude::*;

/// Compute numerical cut points without redundant double sorting or unit-weight allocations.
fn compute_numerical_cuts(no_miss: &mut [f64], sample_weight: Option<&[f64]>, pcts: &[f64]) -> Vec<f64> {
    if no_miss.is_empty() {
        return vec![f64::MAX];
    }
    match sample_weight {
        None => {
            no_miss.sort_unstable_by(|a, b| a.total_cmp(b));
            // Check unique count in-place on a copy only if small, or count distinct runs
            let mut distinct = 1usize;
            for w in no_miss.windows(2) {
                if w[0] != w[1] {
                    distinct += 1;
                    if distinct > pcts.len() + 1 {
                        break;
                    }
                }
            }
            let mut col_cuts = if distinct <= pcts.len() + 1 {
                let mut u = no_miss.to_vec();
                u.dedup();
                u
            } else {
                percentiles_from_sorted(no_miss, pcts)
            };
            col_cuts.push(f64::MAX);
            col_cuts.dedup();
            col_cuts
        }
        Some(w) => {
            let mut v_u = no_miss.to_vec();
            v_u.sort_unstable_by(|a, b| a.total_cmp(b));
            v_u.dedup();
            let mut col_cuts = if v_u.len() <= pcts.len() + 1 {
                v_u
            } else {
                percentiles(no_miss, w, pcts)
            };
            col_cuts.push(f64::MAX);
            col_cuts.dedup();
            col_cuts
        }
    }
}

/// Validate and compute categorical cut points from non-missing values.
fn compute_categorical_cuts(no_miss: &[f64]) -> Result<Vec<f64>, PerpetualError> {
    let max_cat_allowed = (u16::MAX - 1) as f64;
    let mut col_cuts: Vec<f64> = Vec::new();
    let mut seen: HashSet<u16> = HashSet::new();
    for &e in no_miss {
        if !e.is_finite() || e < 0.0 || e >= max_cat_allowed {
            return Err(PerpetualError::InvalidParameter(
                "categorical_features".to_string(),
                format!("non-negative category codes < {}", u16::MAX - 1),
                e.to_string(),
            ));
        }
        let code = e as u16;
        if seen.insert(code) {
            col_cuts.push(code as f64);
        }
    }
    col_cuts.sort_unstable_by(|a, b| a.total_cmp(b));
    col_cuts.push(f64::MAX);
    Ok(col_cuts)
}

// We want to be able to bin our dataset into discrete buckets.
// First we will calculate percentiles and the number of unique values
// for each feature.
// Then we will bucket them into bins from 0 to N + 1 where N is the number
// of unique bin values created from the percentiles, and the very last
// bin is missing values.
// For now, we will just use usize, although, it would be good to see if
// we can use something smaller, u8 for instance.
// If we generated these cuts:
// [0.0, 7.8958, 14.4542, 31.0, 512.3292, inf]
// We would have a number with bins 0 (missing), 1 [MIN, 0.0), 2 (0.0, 7], 3 [], 4, 5
// a split that is [feature < 5] would translate to [feature < 31.0 ]
#[derive(Debug)]
pub struct BinnedData<T> {
    /// The binned data, where 0 represents missing values.
    pub binned_data: Vec<u16>,
    /// The cut points for each feature.
    pub cuts: JaggedMatrix<T>,
    /// The number of unique values (bins) for each feature.
    pub nunique: Vec<usize>,
}

/// Convert a matrix of data, into a binned matrix.
///
/// * `data` - Numeric data to be binned.
/// * `cuts` - A slice of Vectors, where the vectors are the corresponding
///   cut values for each of the columns.
fn bin_matrix_from_cuts<T: FloatData<T>>(data: &Matrix<T>, cuts: &JaggedMatrix<T>, missing: &T) -> Vec<u16> {
    let total = data.rows * data.cols;
    let mut result = vec![0u16; total];
    if data.rows == 0 || data.cols == 0 {
        return result;
    }
    let use_parallel = rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 && data.cols > 1;
    if use_parallel {
        result.par_chunks_mut(data.rows).enumerate().for_each(|(col, out_col)| {
            let col_data = data.get_col(col);
            let col_cuts = cuts.get_col(col);
            for (dst, v) in out_col.iter_mut().zip(col_data.iter()) {
                *dst = map_bin(col_cuts, v, missing).unwrap();
            }
        });
    } else {
        for (col, out_col) in result.chunks_mut(data.rows).enumerate() {
            let col_data = data.get_col(col);
            let col_cuts = cuts.get_col(col);
            for (dst, v) in out_col.iter_mut().zip(col_data.iter()) {
                *dst = map_bin(col_cuts, v, missing).unwrap();
            }
        }
    }
    result
}

/// Convert a columnar matrix of data into a binned matrix (column-major output).
/// This version works with ColumnarMatrix for zero-copy Arrow/Polars support.
fn bin_columnar_matrix_from_cuts<T: FloatData<T>>(
    data: &ColumnarMatrix<T>,
    cuts: &JaggedMatrix<T>,
    missing: &T,
) -> Vec<u16> {
    let total = data.rows * data.cols;
    let mut result = vec![0u16; total];
    if data.rows == 0 || data.cols == 0 {
        return result;
    }
    let use_parallel = rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 && data.cols > 1;
    if use_parallel {
        result.par_chunks_mut(data.rows).enumerate().for_each(|(col, out_col)| {
            let col_data = data.get_col(col);
            let col_cuts = cuts.get_col(col);
            for (row, (dst, v)) in out_col.iter_mut().zip(col_data.iter().take(data.rows)).enumerate() {
                *dst = if data.is_valid(row, col) {
                    map_bin(col_cuts, v, missing).unwrap()
                } else {
                    0
                };
            }
        });
    } else {
        for (col, out_col) in result.chunks_mut(data.rows).enumerate() {
            let col_data = data.get_col(col);
            let col_cuts = cuts.get_col(col);
            for (row, (dst, v)) in out_col.iter_mut().zip(col_data.iter().take(data.rows)).enumerate() {
                *dst = if data.is_valid(row, col) {
                    map_bin(col_cuts, v, missing).unwrap()
                } else {
                    0
                };
            }
        }
    }
    result
}

/// Bin a numeric matrix.
///
/// * `data` - A numeric matrix, of data to be binned.
/// * `sample_weight` - Instance weights for each row of the data.
/// * `nbins` - The number of bins each column should be binned into.
/// * `missing` - Float value to consider as missing.
pub fn bin_matrix(
    data: &Matrix<f64>,
    sample_weight: Option<&[f64]>,
    nbins: u16,
    missing: f64,
    cat_index: Option<&HashSet<usize>>,
) -> Result<BinnedData<f64>, PerpetualError> {
    let nbins_ = f64::from_u16(nbins);
    let pcts: Vec<f64> = (0..nbins).map(|i| f64::from_u16(i) / nbins_).collect();

    let compute_col = |i: usize| -> Result<Vec<f64>, PerpetualError> {
        let is_cat = cat_index.is_some_and(|c| c.contains(&i));
        let col_slice = data.get_col(i);
        match sample_weight {
            None => {
                let mut no_miss: Vec<f64> = col_slice.iter().copied().filter(|v| !is_missing(v, &missing)).collect();
                if is_cat {
                    compute_categorical_cuts(&no_miss)
                } else {
                    Ok(compute_numerical_cuts(&mut no_miss, None, &pcts))
                }
            }
            Some(weight) => {
                if is_cat {
                    let no_miss: Vec<f64> = col_slice.iter().copied().filter(|v| !is_missing(v, &missing)).collect();
                    compute_categorical_cuts(&no_miss)
                } else {
                    let mut no_miss = Vec::with_capacity(col_slice.len());
                    let mut w_no_miss = Vec::with_capacity(col_slice.len());
                    for (&v, &w) in col_slice.iter().zip(weight.iter()) {
                        if !is_missing(&v, &missing) {
                            no_miss.push(v);
                            w_no_miss.push(w);
                        }
                    }
                    Ok(compute_numerical_cuts(&mut no_miss, Some(&w_no_miss), &pcts))
                }
            }
        }
    };

    let use_parallel = rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 && data.cols > 1;
    let col_cuts_list: Vec<Vec<f64>> = if use_parallel {
        (0..data.cols)
            .into_par_iter()
            .map(compute_col)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        (0..data.cols).map(compute_col).collect::<Result<Vec<_>, _>>()?
    };

    let mut cuts = JaggedMatrix::new();
    let mut nunique = Vec::with_capacity(data.cols);
    for col_cuts in col_cuts_list {
        let l = col_cuts.len();
        nunique.push(l);
        cuts.data.extend(col_cuts);
        let e = cuts.ends.last().map_or(l, |v| v + l);
        cuts.ends.push(e);
    }
    cuts.cols = cuts.ends.len();
    cuts.n_records = cuts.data.len();

    let binned_data = bin_matrix_from_cuts(data, &cuts, &missing);

    Ok(BinnedData {
        binned_data,
        cuts,
        nunique,
    })
}

/// Bin a columnar matrix (for zero-copy Arrow/Polars support).
///
/// * `data` - A columnar matrix of data to be binned.
/// * `sample_weight` - Instance weights for each row of the data.
/// * `nbins` - The number of bins each column should be binned into.
/// * `missing` - Float value to consider as missing.
pub fn bin_columnar_matrix(
    data: &ColumnarMatrix<f64>,
    sample_weight: Option<&[f64]>,
    nbins: u16,
    missing: f64,
    cat_index: Option<&HashSet<usize>>,
) -> Result<BinnedData<f64>, PerpetualError> {
    let nbins_ = f64::from_u16(nbins);
    let pcts: Vec<f64> = (0..nbins).map(|i| f64::from_u16(i) / nbins_).collect();

    let compute_col = |i: usize| -> Result<Vec<f64>, PerpetualError> {
        let is_cat = cat_index.is_some_and(|c| c.contains(&i));
        let col_slice = &data.get_col(i)[..data.rows];
        match sample_weight {
            None => {
                let mut no_miss: Vec<f64> = col_slice
                    .iter()
                    .enumerate()
                    .filter(|(row, v)| data.is_valid(*row, i) && !is_missing(v, &missing))
                    .map(|(_, &v)| v)
                    .collect();
                if is_cat {
                    compute_categorical_cuts(&no_miss)
                } else {
                    Ok(compute_numerical_cuts(&mut no_miss, None, &pcts))
                }
            }
            Some(weight) => {
                if is_cat {
                    let no_miss: Vec<f64> = col_slice
                        .iter()
                        .enumerate()
                        .filter(|(row, v)| data.is_valid(*row, i) && !is_missing(v, &missing))
                        .map(|(_, &v)| v)
                        .collect();
                    compute_categorical_cuts(&no_miss)
                } else {
                    let mut no_miss = Vec::with_capacity(data.rows);
                    let mut w_no_miss = Vec::with_capacity(data.rows);
                    for (row, (&v, &w)) in col_slice.iter().zip(weight.iter()).enumerate() {
                        if data.is_valid(row, i) && !is_missing(&v, &missing) {
                            no_miss.push(v);
                            w_no_miss.push(w);
                        }
                    }
                    Ok(compute_numerical_cuts(&mut no_miss, Some(&w_no_miss), &pcts))
                }
            }
        }
    };

    let use_parallel = rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 && data.cols > 1;
    let col_cuts_list: Vec<Vec<f64>> = if use_parallel {
        (0..data.cols)
            .into_par_iter()
            .map(compute_col)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        (0..data.cols).map(compute_col).collect::<Result<Vec<_>, _>>()?
    };

    let mut cuts = JaggedMatrix::new();
    let mut nunique = Vec::with_capacity(data.cols);
    for col_cuts in col_cuts_list {
        let l = col_cuts.len();
        nunique.push(l);
        cuts.data.extend(col_cuts);
        let e = cuts.ends.last().map_or(l, |v| v + l);
        cuts.ends.push(e);
    }
    cuts.cols = cuts.ends.len();
    cuts.n_records = cuts.data.len();

    let binned_data = bin_columnar_matrix_from_cuts(data, &cuts, &missing);

    Ok(BinnedData {
        binned_data,
        cuts,
        nunique,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn test_bin_data() {
        let file =
            fs::read_to_string("resources/contiguous_no_missing.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let data = Matrix::new(&data_vec, 891, 5);
        let b = bin_matrix(&data, None, 10, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        for column in 0..data.cols {
            for (b_compare, cuts) in (1..).zip(b.cuts.get_col(column).windows(2)) {
                let c1 = cuts[0];
                let c2 = cuts[1];
                let mut n_v = 0;
                let mut n_b = 0;
                for (bin, value) in bdata.get_col(column).iter().zip(data.get_col(column)) {
                    if *bin == b_compare {
                        n_b += 1;
                    }
                    if (c1 <= *value) && (*value < c2) {
                        n_v += 1;
                    }
                }
                assert_eq!(n_v, n_b);
            }
        }
        println!("{:?}", b);
    }

    #[test]
    fn test_bin_data_categorical() {
        let file =
            fs::read_to_string("resources/titanic_train_flat.csv").expect("Something went wrong reading the file");
        let n_rows = 712;
        let n_columns = 13;
        let n_lines = n_columns * n_rows;
        let data_vec: Vec<f64> = file
            .lines()
            .take(n_lines)
            .map(|x| x.trim().parse::<f64>().unwrap_or(f64::NAN))
            .collect();
        let data = Matrix::new(&data_vec, n_rows, n_columns);
        let cat_index = HashSet::from([0, 3, 4, 6, 7, 8, 10, 11]);

        let b = bin_matrix(&data, None, 256, f64::NAN, Some(&cat_index)).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);

        println!("{:?}", b.cuts);
        println!("{:?}", b.nunique);

        for column in 0..data.cols {
            for (b_compare, cuts) in (1..).zip(b.cuts.get_col(column).windows(2)) {
                let c1 = cuts[0];
                let c2 = cuts[1];
                let mut n_v = 0;
                let mut n_b = 0;
                for (bin, value) in bdata.get_col(column).iter().zip(data.get_col(column)) {
                    if *bin == b_compare {
                        n_b += 1;
                    }
                    if (c1 <= *value) && (*value < c2) {
                        n_v += 1;
                    }
                }
                assert_eq!(n_v, n_b);
            }
        }
    }
}
