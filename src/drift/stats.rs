/// Calculate the Chi-squared contingency statistic for a 2x2 table.
///
/// The table is represented as:
/// [[a, b],
///  [c, d]]
///
/// Formula: (a+b+c+d) * (ad - bc)^2 / ((a+b)(c+d)(a+c)(b+d))
pub fn chi2_contingency_2x2(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let n = a + b + c + d;
    if n == 0.0 {
        return 0.0;
    }
    let numerator = n * (a * d - b * c).powi(2);
    let denominator = (a + b) * (c + d) * (a + c) * (b + d);
    if denominator == 0.0 {
        0.0
    } else {
        numerator / denominator
    }
}

/// Calculate Pearson's Chi-squared contingency statistic for a `2 x K` table
/// (`train_counts` vs `new_counts`), ignoring any column where both rows are zero.
pub fn chi2_contingency_2xk(train_counts: &[f64], new_counts: &[f64]) -> (f64, f64) {
    debug_assert_eq!(train_counts.len(), new_counts.len());
    let row_train: f64 = train_counts.iter().sum();
    let row_new: f64 = new_counts.iter().sum();
    let n = row_train + row_new;
    if row_train <= 0.0 || row_new <= 0.0 || n <= 0.0 {
        return (0.0, 0.0);
    }
    let mut active_cols = 0usize;
    let mut chi2 = 0.0f64;
    for (&tr, &nw) in train_counts.iter().zip(new_counts.iter()) {
        let col_tot = tr + nw;
        if col_tot <= 0.0 {
            continue;
        }
        active_cols += 1;
        let exp_tr = row_train * col_tot / n;
        let exp_nw = row_new * col_tot / n;
        if exp_tr > 0.0 {
            let d = tr - exp_tr;
            chi2 += (d * d) / exp_tr;
        }
        if exp_nw > 0.0 {
            let d = nw - exp_nw;
            chi2 += (d * d) / exp_nw;
        }
    }
    if active_cols < 2 {
        return (0.0, n);
    }
    (chi2, n)
}

/// Cramér's V for a `2 x K` contingency table (`sqrt(chi2 / n)` since `min(2-1, K-1) = 1`),
/// normalized to `[0, 1]` so drift scores are invariant to evaluation batch size.
#[inline]
pub fn cramers_v_2xk(train_counts: &[f64], new_counts: &[f64]) -> f64 {
    let (chi2, n) = chi2_contingency_2xk(train_counts, new_counts);
    if n <= 0.0 || chi2 <= 0.0 || !chi2.is_finite() {
        0.0
    } else {
        (chi2 / n).sqrt().min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chi2_contingency() {
        // Example case
        let stat = chi2_contingency_2x2(10.0, 5.0, 10.0, 20.0);
        // Table: [[10, 5], [10, 20]]
        // n = 45
        // (10*20 - 5*10)^2 * 45 / (15 * 30 * 20 * 25)
        // 150^2 * 45 / (225000) = 22500 * 45 / 225000 = 4.5
        assert!((stat - 4.5).abs() < 1e-7);
    }
}
