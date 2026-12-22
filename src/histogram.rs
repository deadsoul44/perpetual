//! Histogram
//!
//! Efficient histogram calculations for finding optimal splits.
//! Histograms store aggregated gradient and hessian statistics for each bin.
use crate::Matrix;
use crate::bin::Bin;
use crate::data::{FloatData, JaggedMatrix};
use rayon::{ThreadPool, prelude::*};
use std::cell::UnsafeCell;

/// All `5! = 120` permutations of `[0, 1, 2, 3, 4]`, used by [`row_fold`] to assign each
/// 5-row block a seeded pseudorandom bijection onto the 5 virtual folds.
const PERMS_5: [[u8; 5]; 120] = [
    [0, 1, 2, 3, 4],
    [0, 1, 2, 4, 3],
    [0, 1, 3, 2, 4],
    [0, 1, 3, 4, 2],
    [0, 1, 4, 2, 3],
    [0, 1, 4, 3, 2],
    [0, 2, 1, 3, 4],
    [0, 2, 1, 4, 3],
    [0, 2, 3, 1, 4],
    [0, 2, 3, 4, 1],
    [0, 2, 4, 1, 3],
    [0, 2, 4, 3, 1],
    [0, 3, 1, 2, 4],
    [0, 3, 1, 4, 2],
    [0, 3, 2, 1, 4],
    [0, 3, 2, 4, 1],
    [0, 3, 4, 1, 2],
    [0, 3, 4, 2, 1],
    [0, 4, 1, 2, 3],
    [0, 4, 1, 3, 2],
    [0, 4, 2, 1, 3],
    [0, 4, 2, 3, 1],
    [0, 4, 3, 1, 2],
    [0, 4, 3, 2, 1],
    [1, 0, 2, 3, 4],
    [1, 0, 2, 4, 3],
    [1, 0, 3, 2, 4],
    [1, 0, 3, 4, 2],
    [1, 0, 4, 2, 3],
    [1, 0, 4, 3, 2],
    [1, 2, 0, 3, 4],
    [1, 2, 0, 4, 3],
    [1, 2, 3, 0, 4],
    [1, 2, 3, 4, 0],
    [1, 2, 4, 0, 3],
    [1, 2, 4, 3, 0],
    [1, 3, 0, 2, 4],
    [1, 3, 0, 4, 2],
    [1, 3, 2, 0, 4],
    [1, 3, 2, 4, 0],
    [1, 3, 4, 0, 2],
    [1, 3, 4, 2, 0],
    [1, 4, 0, 2, 3],
    [1, 4, 0, 3, 2],
    [1, 4, 2, 0, 3],
    [1, 4, 2, 3, 0],
    [1, 4, 3, 0, 2],
    [1, 4, 3, 2, 0],
    [2, 0, 1, 3, 4],
    [2, 0, 1, 4, 3],
    [2, 0, 3, 1, 4],
    [2, 0, 3, 4, 1],
    [2, 0, 4, 1, 3],
    [2, 0, 4, 3, 1],
    [2, 1, 0, 3, 4],
    [2, 1, 0, 4, 3],
    [2, 1, 3, 0, 4],
    [2, 1, 3, 4, 0],
    [2, 1, 4, 0, 3],
    [2, 1, 4, 3, 0],
    [2, 3, 0, 1, 4],
    [2, 3, 0, 4, 1],
    [2, 3, 1, 0, 4],
    [2, 3, 1, 4, 0],
    [2, 3, 4, 0, 1],
    [2, 3, 4, 1, 0],
    [2, 4, 0, 1, 3],
    [2, 4, 0, 3, 1],
    [2, 4, 1, 0, 3],
    [2, 4, 1, 3, 0],
    [2, 4, 3, 0, 1],
    [2, 4, 3, 1, 0],
    [3, 0, 1, 2, 4],
    [3, 0, 1, 4, 2],
    [3, 0, 2, 1, 4],
    [3, 0, 2, 4, 1],
    [3, 0, 4, 1, 2],
    [3, 0, 4, 2, 1],
    [3, 1, 0, 2, 4],
    [3, 1, 0, 4, 2],
    [3, 1, 2, 0, 4],
    [3, 1, 2, 4, 0],
    [3, 1, 4, 0, 2],
    [3, 1, 4, 2, 0],
    [3, 2, 0, 1, 4],
    [3, 2, 0, 4, 1],
    [3, 2, 1, 0, 4],
    [3, 2, 1, 4, 0],
    [3, 2, 4, 0, 1],
    [3, 2, 4, 1, 0],
    [3, 4, 0, 1, 2],
    [3, 4, 0, 2, 1],
    [3, 4, 1, 0, 2],
    [3, 4, 1, 2, 0],
    [3, 4, 2, 0, 1],
    [3, 4, 2, 1, 0],
    [4, 0, 1, 2, 3],
    [4, 0, 1, 3, 2],
    [4, 0, 2, 1, 3],
    [4, 0, 2, 3, 1],
    [4, 0, 3, 1, 2],
    [4, 0, 3, 2, 1],
    [4, 1, 0, 2, 3],
    [4, 1, 0, 3, 2],
    [4, 1, 2, 0, 3],
    [4, 1, 2, 3, 0],
    [4, 1, 3, 0, 2],
    [4, 1, 3, 2, 0],
    [4, 2, 0, 1, 3],
    [4, 2, 0, 3, 1],
    [4, 2, 1, 0, 3],
    [4, 2, 1, 3, 0],
    [4, 2, 3, 0, 1],
    [4, 2, 3, 1, 0],
    [4, 3, 0, 1, 2],
    [4, 3, 0, 2, 1],
    [4, 3, 1, 0, 2],
    [4, 3, 1, 2, 0],
    [4, 3, 2, 0, 1],
    [4, 3, 2, 1, 0],
];

/// Fast deterministic block-stratified mapping of `(row_index, seed)` to one of 5 virtual folds `0..5`.
///
/// Each block of 5 consecutive rows is mapped via a seeded pseudorandom permutation of `[0, 1, 2, 3, 4]`,
/// guaranteeing exact 20% fold balance (`|n_a - n_b| <= 1`) while eliminating period-5 aliasing
/// (e.g. Mon–Fri business days) and honoring `cfg.seed`.
#[inline(always)]
pub fn row_fold(row: usize, seed: u64) -> usize {
    let block = (row / 5) as u64;
    let rem = row % 5;
    let mut z = block
        .wrapping_add(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let perm_idx = (((z ^ (z >> 27)) & 0xFFFF_FFFF).wrapping_mul(120) >> 32) as usize;
    unsafe { *PERMS_5.get_unchecked(perm_idx).get_unchecked(rem) as usize }
}

/// Owned Feature Histogram.
#[derive(Debug)]
pub struct FeatureHistogramOwned {
    /// The histogram data (bins).
    pub data: Vec<Bin>,
}

impl FeatureHistogramOwned {
    /// Create an empty histogram from cut points.
    pub fn empty_from_cuts(cuts: &[f64], _is_const_hess: bool) -> Self {
        FeatureHistogramOwned {
            data: vec![Bin::empty(); cuts.len()],
        }
    }

    /// Create an empty histogram with a maximum number of bins.
    pub fn empty(max_bin: u16, _is_const_hess: bool) -> Self {
        FeatureHistogramOwned {
            data: vec![Bin::empty(); max_bin as usize + 2],
        }
    }
}

/// Feature Histogram using UnsafeCell for concurrent mutation.
#[derive(Copy, Clone, Debug)]
pub struct FeatureHistogram<'a> {
    /// Reference to the histogram data.
    pub data: &'a [UnsafeCell<Bin>],
}

unsafe impl<'a> Send for FeatureHistogram<'a> {}
unsafe impl<'a> Sync for FeatureHistogram<'a> {}

const MAX_FLAT_BINS: usize = 300;
const MAX_FLAT: usize = MAX_FLAT_BINS * 5;

impl<'a> FeatureHistogram<'a> {
    /// Create a new FeatureHistogram from a mutable slice of bins.
    pub fn new(hist: &'a mut [Bin]) -> Self {
        let ptr = hist as *mut [Bin] as *const [UnsafeCell<Bin>];
        Self { data: unsafe { &*ptr } }
    }

    /// Return a sub-view restricted to `n_bins` active bins for the current feature.
    #[inline(always)]
    pub fn sub_view(&self, n_bins: usize) -> Self {
        let len = n_bins.min(self.data.len());
        Self {
            data: &self.data[..len],
        }
    }

    /// Updates the histogram data based on the provided gradients and Hessian values.
    ///
    /// # Safety
    /// Caller must ensure `feature` bin values are `< self.data.len()` and `index` entries
    /// are in bounds for `feature`, `sorted_grad`, and `sorted_hess`.
    #[inline]
    pub unsafe fn update(&self, feature: &[u16], sorted_grad: &[f32], sorted_hess: Option<&[f32]>, index: &[usize]) {
        unsafe { self.update_seeded(feature, sorted_grad, sorted_hess, index, 0) }
    }

    /// Seeded variant of [`FeatureHistogram::update`].
    ///
    /// # Safety
    /// Same safety requirements as [`FeatureHistogram::update`].
    pub unsafe fn update_seeded(
        &self,
        feature: &[u16],
        sorted_grad: &[f32],
        sorted_hess: Option<&[f32]>,
        index: &[usize],
        seed: u64,
    ) {
        unsafe {
            let n_bins = self.data.len();
            let n = index.len();

            if n < 64 || n_bins > MAX_FLAT_BINS {
                match sorted_hess {
                    Some(sorted_hess) => {
                        self.data.iter().for_each(|b| {
                            b.get().as_mut().unwrap_unchecked().reset();
                        });
                        for k in 0..n {
                            let i = *index.get_unchecked(k);
                            let b = self.data.get_unchecked(*feature.get_unchecked(i) as usize).get();
                            let bin = b.as_mut().unwrap_unchecked();
                            let fold = row_fold(i, seed);
                            *bin.g_folded.get_unchecked_mut(fold) += *sorted_grad.get_unchecked(i);
                            *bin.h_folded.get_unchecked_mut(fold) += *sorted_hess.get_unchecked(i);
                            *bin.counts.get_unchecked_mut(fold) += 1;
                        }
                    }
                    None => {
                        self.data.iter().for_each(|b| {
                            b.get().as_mut().unwrap_unchecked().reset();
                        });
                        for k in 0..n {
                            let i = *index.get_unchecked(k);
                            let b = self.data.get_unchecked(*feature.get_unchecked(i) as usize).get();
                            let bin = b.as_mut().unwrap_unchecked();
                            let fold = row_fold(i, seed);
                            *bin.g_folded.get_unchecked_mut(fold) += *sorted_grad.get_unchecked(i);
                            *bin.counts.get_unchecked_mut(fold) += 1;
                        }
                    }
                }
                return;
            }

            // ── Flat-buffer L1-resident histogram accumulation ──
            debug_assert!(n_bins * 5 <= MAX_FLAT, "n_bins {} exceeds flat buffer capacity", n_bins);
            let flat_len = n_bins * 5;

            let mut flat_grad_storage: std::mem::MaybeUninit<[f32; MAX_FLAT]> = std::mem::MaybeUninit::uninit();
            let mut flat_counts_storage: std::mem::MaybeUninit<[u32; MAX_FLAT]> = std::mem::MaybeUninit::uninit();
            let gp = flat_grad_storage.as_mut_ptr() as *mut f32;
            let cp = flat_counts_storage.as_mut_ptr() as *mut u32;
            core::ptr::write_bytes(gp, 0, flat_len);
            core::ptr::write_bytes(cp, 0, flat_len);
            let flat_grad = core::slice::from_raw_parts_mut(gp, flat_len);
            let flat_counts = core::slice::from_raw_parts_mut(cp, flat_len);

            match sorted_hess {
                Some(sorted_hess) => {
                    let mut flat_hess_storage: std::mem::MaybeUninit<[f32; MAX_FLAT]> = std::mem::MaybeUninit::uninit();
                    let hp = flat_hess_storage.as_mut_ptr() as *mut f32;
                    core::ptr::write_bytes(hp, 0, flat_len);
                    let flat_hess = core::slice::from_raw_parts_mut(hp, flat_len);

                    #[cfg(target_arch = "x86_64")]
                    {
                        use core::arch::x86_64::{_MM_HINT_T0, _MM_HINT_T1, _mm_prefetch};
                        const PF_FAR: usize = 16;
                        const PF_NEAR: usize = 4;
                        let n = index.len();
                        for k in 0..n {
                            if k + PF_FAR < n {
                                let far = *index.get_unchecked(k + PF_FAR);
                                _mm_prefetch(feature.as_ptr().add(far) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(sorted_grad.as_ptr().add(far) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(sorted_hess.as_ptr().add(far) as *const i8, _MM_HINT_T1);
                            }
                            if k + PF_NEAR < n {
                                let near = *index.get_unchecked(k + PF_NEAR);
                                _mm_prefetch(feature.as_ptr().add(near) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(sorted_grad.as_ptr().add(near) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(sorted_hess.as_ptr().add(near) as *const i8, _MM_HINT_T0);
                            }
                            let i = *index.get_unchecked(k);
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *flat_grad.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *flat_hess.get_unchecked_mut(slot) += *sorted_hess.get_unchecked(i);
                            *flat_counts.get_unchecked_mut(slot) += 1;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        for k in 0..index.len() {
                            let i = *index.get_unchecked(k);
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *flat_grad.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *flat_hess.get_unchecked_mut(slot) += *sorted_hess.get_unchecked(i);
                            *flat_counts.get_unchecked_mut(slot) += 1;
                        }
                    }

                    for b_idx in 0..n_bins {
                        let bin = self.data.get_unchecked(b_idx).get().as_mut().unwrap_unchecked();
                        let base = b_idx * 5;
                        bin.g_folded.copy_from_slice(flat_grad.get_unchecked(base..base + 5));
                        bin.h_folded.copy_from_slice(flat_hess.get_unchecked(base..base + 5));
                        bin.counts.copy_from_slice(flat_counts.get_unchecked(base..base + 5));
                    }
                }
                None => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        use core::arch::x86_64::{_MM_HINT_T0, _MM_HINT_T1, _mm_prefetch};
                        const PF_FAR: usize = 16;
                        const PF_NEAR: usize = 4;
                        let n = index.len();
                        for k in 0..n {
                            if k + PF_FAR < n {
                                let far = *index.get_unchecked(k + PF_FAR);
                                _mm_prefetch(feature.as_ptr().add(far) as *const i8, _MM_HINT_T1);
                                _mm_prefetch(sorted_grad.as_ptr().add(far) as *const i8, _MM_HINT_T1);
                            }
                            if k + PF_NEAR < n {
                                let near = *index.get_unchecked(k + PF_NEAR);
                                _mm_prefetch(feature.as_ptr().add(near) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(sorted_grad.as_ptr().add(near) as *const i8, _MM_HINT_T0);
                            }
                            let i = *index.get_unchecked(k);
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *flat_grad.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *flat_counts.get_unchecked_mut(slot) += 1;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        for k in 0..index.len() {
                            let i = *index.get_unchecked(k);
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *flat_grad.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *flat_counts.get_unchecked_mut(slot) += 1;
                        }
                    }

                    for b_idx in 0..n_bins {
                        let bin = self.data.get_unchecked(b_idx).get().as_mut().unwrap_unchecked();
                        let base = b_idx * 5;
                        bin.g_folded.copy_from_slice(flat_grad.get_unchecked(base..base + 5));
                        bin.counts.copy_from_slice(flat_counts.get_unchecked(base..base + 5));
                        bin.h_folded = [f32::ZERO; 5];
                    }
                }
            }
        }
    }

    /// Compatibility no-op: cut values are now looked up directly from `JaggedMatrix<f64>`.
    ///
    /// # Safety
    ///
    /// This function is a no-op retained for API compatibility and performs no unsafe operations.
    pub unsafe fn update_cuts(&self, _cuts: &[f64]) {}
}

/// Owned Node Histogram.
#[derive(Debug)]
pub struct NodeHistogramOwned {
    /// The histograms for each feature in the node.
    pub data: Vec<FeatureHistogramOwned>,
}

impl NodeHistogramOwned {
    /// Create an empty histogram matrix.
    pub fn empty_from_cuts(cuts: &JaggedMatrix<f64>, col_index: &[usize], is_const_hess: bool, parallel: bool) -> Self {
        let histograms: Vec<FeatureHistogramOwned> = if parallel {
            col_index
                .par_iter()
                .map(|col| FeatureHistogramOwned::empty_from_cuts(cuts.get_col(*col), is_const_hess))
                .collect()
        } else {
            col_index
                .iter()
                .map(|col| FeatureHistogramOwned::empty_from_cuts(cuts.get_col(*col), is_const_hess))
                .collect()
        };
        NodeHistogramOwned { data: histograms }
    }

    /// Create an empty histogram matrix.
    pub fn empty(max_bin: u16, col_amount: usize, is_const_hess: bool, parallel: bool) -> Self {
        let histograms: Vec<FeatureHistogramOwned> = if parallel {
            (0..col_amount)
                .collect::<Vec<_>>()
                .par_iter()
                .map(|_col| FeatureHistogramOwned::empty(max_bin, is_const_hess))
                .collect()
        } else {
            (0..col_amount)
                .map(|_col| FeatureHistogramOwned::empty(max_bin, is_const_hess))
                .collect()
        };
        NodeHistogramOwned { data: histograms }
    }
}

/// Arena-based bulk histogram storage.
///
/// Stores all histogram bins for all nodes in a single contiguous allocation,
/// eliminating the overhead of thousands of individual Vec allocations.
/// For n_nodes=10000 with 8 features, this replaces ~80000 heap allocations
/// with a single one, dramatically reducing allocation overhead.
pub struct HistogramArena {
    /// Single contiguous allocation of all bins.
    bins: Vec<Bin>,
    /// Number of bins per feature (same order as col_index).
    col_bin_counts: Vec<usize>,
    /// Number of nodes.
    n_nodes: usize,
}

impl HistogramArena {
    /// Number of nodes allocated in this arena.
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Create arena from cuts (variable bins per feature).
    ///
    /// Uses `alloc_zeroed` for OS demand-paged zero memory without touching physical pages
    /// upfront, so unused pre-allocated nodes incur zero memory traffic and zero physical RAM.
    pub fn from_cuts(cuts: &JaggedMatrix<f64>, col_index: &[usize], _is_const_hess: bool, n_nodes: usize) -> Self {
        let col_bin_counts: Vec<usize> = col_index.iter().map(|&col| cuts.get_col(col).len()).collect();
        let bins_per_node: usize = col_bin_counts.iter().sum();
        let total_bins = bins_per_node * n_nodes;
        let bins: Vec<Bin> = Self::alloc_zeroed_bins(total_bins);

        HistogramArena {
            bins,
            col_bin_counts,
            n_nodes,
        }
    }

    /// Create arena with fixed max_bin capacity for column-subsampled training.
    ///
    /// Uses `alloc_zeroed` without eagerly faulting unused pages.
    pub fn from_fixed(max_bin: u16, col_amount: usize, _is_const_hess: bool, n_nodes: usize) -> Self {
        let bins_per_feature = max_bin as usize + 2;
        let col_bin_counts: Vec<usize> = vec![bins_per_feature; col_amount];
        let bins_per_node = bins_per_feature * col_amount;
        let total_bins = bins_per_node * n_nodes;
        let bins: Vec<Bin> = Self::alloc_zeroed_bins(total_bins);

        HistogramArena {
            bins,
            col_bin_counts,
            n_nodes,
        }
    }

    /// Allocate a Vec<Bin> of `count` bins, all zeroed.
    /// Uses alloc_zeroed so the OS can provide demand-paged zero memory
    /// for large allocations without physical zeroing overhead.
    fn alloc_zeroed_bins(count: usize) -> Vec<Bin> {
        if count == 0 {
            return Vec::new();
        }
        unsafe {
            let layout = std::alloc::Layout::array::<Bin>(count).unwrap();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Bin;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Vec::from_raw_parts(ptr, count, count)
        }
    }

    /// Create NodeHistogram references into this arena.
    ///
    /// Returns a Vec of NodeHistogram that borrow from this arena.
    /// The arena must outlive the returned histograms.
    pub fn as_node_histograms(&mut self) -> Vec<NodeHistogram<'_>> {
        let mut result: Vec<NodeHistogram<'_>> = Vec::with_capacity(self.n_nodes);
        let n_cols = self.col_bin_counts.len();

        // Cast the entire bins slice to UnsafeCell<Bin> slice (same layout, repr(transparent))
        let all_cells: &[UnsafeCell<Bin>] = unsafe {
            let ptr = self.bins.as_ptr() as *const UnsafeCell<Bin>;
            std::slice::from_raw_parts(ptr, self.bins.len())
        };

        let mut offset = 0;
        for _node in 0..self.n_nodes {
            let mut features: Vec<FeatureHistogram<'_>> = Vec::with_capacity(n_cols);
            for &n_bins in &self.col_bin_counts {
                features.push(FeatureHistogram {
                    data: &all_cells[offset..offset + n_bins],
                });
                offset += n_bins;
            }
            result.push(NodeHistogram { data: features });
        }

        result
    }
}

/// Node Histogram.
#[derive(Debug)]
pub struct NodeHistogram<'a> {
    /// The histograms for each feature in the node.
    pub data: Vec<FeatureHistogram<'a>>,
}

impl<'a> NodeHistogram<'a> {
    /// Create a NodeHistogram from an owned one.
    pub fn from_owned(hist: &'a mut NodeHistogramOwned) -> NodeHistogram<'a> {
        let histograms = hist
            .data
            .iter_mut()
            .map(|f| FeatureHistogram::new(&mut f.data))
            .collect();
        NodeHistogram { data: histograms }
    }

    /// Calculate the histogram matrix, for a child, given the parent histogram
    /// matrix, and the other child histogram matrix. This should be used
    /// when the node has only two possible splits, left and right.
    ///
    /// The histogram at `update_num` is overwritten with
    /// `hist_tree[root_num] - hist_tree[child_num]`.
    ///
    /// # Panics
    ///
    /// Panics if any of `root_num`, `child_num` or `update_num` is out of
    /// bounds for `hist_tree`, or if `update_num` is equal to `root_num` or
    /// `child_num` (the destination histogram must not alias a source).
    pub fn from_parent_child(hist_tree: &[NodeHistogram], root_num: usize, child_num: usize, update_num: usize) {
        check_node_indices(hist_tree.len(), &[root_num, child_num], update_num);

        let root_hist = &hist_tree[root_num].data;
        let child_hist = &hist_tree[child_num].data;
        let update_hist = &hist_tree[update_num].data;

        root_hist
            .iter()
            .zip(child_hist.iter())
            .zip(update_hist.iter())
            .for_each(|((root_feat_hist, child_feat_hist), update_feat_hist)| {
                subtract_feature_child(root_feat_hist, child_feat_hist, update_feat_hist)
            });
    }

    /// Calculate the histogram matrix for a child, given the parent histogram
    /// and two other child histograms. This should be used with the node has
    /// three possible split paths, right, left, and missing.
    ///
    /// The histogram at `update_num` is overwritten with
    /// `hist_tree[root_num] - hist_tree[first_num] - hist_tree[second_num]`.
    ///
    /// # Panics
    ///
    /// Panics if any of `root_num`, `first_num`, `second_num` or `update_num`
    /// is out of bounds for `hist_tree`, or if `update_num` is equal to any of
    /// the other indices (the destination histogram must not alias a source).
    pub fn from_parent_two_children(
        hist_tree: &[NodeHistogram],
        root_num: usize,
        first_num: usize,
        second_num: usize,
        update_num: usize,
    ) {
        check_node_indices(hist_tree.len(), &[root_num, first_num, second_num], update_num);

        let root_hist = &hist_tree[root_num].data;
        let first_hist = &hist_tree[first_num].data;
        let second_hist = &hist_tree[second_num].data;
        let update_hist = &hist_tree[update_num].data;

        root_hist
            .iter()
            .zip(first_hist.iter())
            .zip(second_hist.iter())
            .zip(update_hist.iter())
            .for_each(
                |(((root_feat_hist, first_feat_hist), second_feat_hist), update_feat_hist)| {
                    subtract_feature_two_children(root_feat_hist, first_feat_hist, second_feat_hist, update_feat_hist)
                },
            );
    }
}

/// Validate node indices used by the histogram subtraction routines.
///
/// All indices must be in bounds for a histogram tree of length
/// `hist_tree_len`, and `update_num` (the destination that gets written to)
/// must not alias any of the `sources` (which are only read from). Upholding
/// both conditions is what makes the internal raw-pointer bin arithmetic sound.
#[inline]
fn check_node_indices(hist_tree_len: usize, sources: &[usize], update_num: usize) {
    for &num in sources.iter().chain(std::iter::once(&update_num)) {
        assert!(
            num < hist_tree_len,
            "histogram node index {num} is out of bounds for a histogram tree of length {hist_tree_len}"
        );
    }
    assert!(
        !sources.contains(&update_num),
        "destination histogram node index {update_num} must differ from the source node indices {sources:?}"
    );
}

/// Returns `true` if the memory regions backing the two bin slices overlap.
///
/// This is an O(1) check on the slice address ranges, so it can be done once
/// per feature histogram instead of once per bin in the hot subtraction loop.
#[inline(always)]
fn bins_overlap(a: &[UnsafeCell<Bin>], b: &[UnsafeCell<Bin>]) -> bool {
    let a = a.as_ptr_range();
    let b = b.as_ptr_range();
    a.start < b.end && b.start < a.end
}

/// Set every bin of `update` to `parent - child`, bin by bin.
///
/// Panics if the bins of `update` overlap the bins of `parent` or `child`.
#[inline]
fn subtract_feature_child(parent: &FeatureHistogram, child: &FeatureHistogram, update: &FeatureHistogram) {
    // A single range check per feature (instead of per bin) keeps the inner
    // loop identical to the unchecked version, so there is no hot-path cost.
    assert!(
        !bins_overlap(parent.data, update.data) && !bins_overlap(child.data, update.data),
        "destination bin must not alias source bins"
    );
    parent
        .data
        .iter()
        .zip(child.data.iter())
        .zip(update.data.iter())
        .for_each(|((parent_bin, child_bin), update_bin)| {
            // SAFETY: the pointers come from live `UnsafeCell`s so they are
            // valid and non-null, and the destination bins do not overlap the
            // source bins (checked above).
            unsafe { Bin::from_parent_child(parent_bin.get(), child_bin.get(), update_bin.get()) }
        });
}

/// Set every bin of `update` to `parent - first - second`, bin by bin.
///
/// Panics if the bins of `update` overlap the bins of `parent`, `first` or
/// `second`.
#[inline]
fn subtract_feature_two_children(
    parent: &FeatureHistogram,
    first: &FeatureHistogram,
    second: &FeatureHistogram,
    update: &FeatureHistogram,
) {
    assert!(
        !bins_overlap(parent.data, update.data)
            && !bins_overlap(first.data, update.data)
            && !bins_overlap(second.data, update.data),
        "destination bin must not alias source bins"
    );
    parent
        .data
        .iter()
        .zip(first.data.iter())
        .zip(second.data.iter())
        .zip(update.data.iter())
        .for_each(|(((parent_bin, first_bin), second_bin), update_bin)| {
            // SAFETY: the pointers come from live `UnsafeCell`s so they are
            // valid and non-null, and the destination bins do not overlap the
            // source bins (checked above).
            unsafe {
                Bin::from_parent_two_children(parent_bin.get(), first_bin.get(), second_bin.get(), update_bin.get())
            }
        });
}

/// Compatibility no-op: cuts live in `JaggedMatrix<f64>` and are no longer duplicated per bin.
#[allow(clippy::too_many_arguments)]
pub fn update_cuts(_hist: &NodeHistogram, _col_index: &[usize], _cuts: &JaggedMatrix<f64>, _parallel: bool) {}

/// Helper: build a single feature's histogram using 2D row-chunk parallelism on `pool`.
#[allow(clippy::too_many_arguments)]
fn update_feature_2d_chunks(
    h: FeatureHistogram<'_>,
    feature: &[u16],
    sorted_grad: &[f32],
    sorted_hess: Option<&[f32]>,
    node_index: &[usize],
    n_chunks: usize,
    seed: u64,
) {
    let n_bins = h.data.len();
    let flat_len = n_bins * 5;
    let chunk_size = node_index.len().div_ceil(n_chunks);
    match sorted_hess {
        Some(sh) => {
            let partials: Vec<(Vec<f32>, Vec<f32>, Vec<u32>)> = node_index
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut fg = vec![0.0f32; flat_len];
                    let mut fh = vec![0.0f32; flat_len];
                    let mut fc = vec![0u32; flat_len];
                    unsafe {
                        for &i in chunk {
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *fg.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *fh.get_unchecked_mut(slot) += *sh.get_unchecked(i);
                            *fc.get_unchecked_mut(slot) += 1;
                        }
                    }
                    (fg, fh, fc)
                })
                .collect();

            unsafe {
                for b_idx in 0..n_bins {
                    let bin = h.data.get_unchecked(b_idx).get().as_mut().unwrap_unchecked();
                    let base = b_idx * 5;
                    let mut g_acc = [0.0f32; 5];
                    let mut h_acc = [0.0f32; 5];
                    let mut c_acc = [0u32; 5];
                    for (fg, fh, fc) in &partials {
                        for j in 0..5 {
                            g_acc[j] += *fg.get_unchecked(base + j);
                            h_acc[j] += *fh.get_unchecked(base + j);
                            c_acc[j] += *fc.get_unchecked(base + j);
                        }
                    }
                    bin.g_folded = g_acc;
                    bin.h_folded = h_acc;
                    bin.counts = c_acc;
                }
            }
        }
        None => {
            let partials: Vec<(Vec<f32>, Vec<u32>)> = node_index
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut fg = vec![0.0f32; flat_len];
                    let mut fc = vec![0u32; flat_len];
                    unsafe {
                        for &i in chunk {
                            let bin_idx = *feature.get_unchecked(i) as usize;
                            let slot = bin_idx * 5 + row_fold(i, seed);
                            *fg.get_unchecked_mut(slot) += *sorted_grad.get_unchecked(i);
                            *fc.get_unchecked_mut(slot) += 1;
                        }
                    }
                    (fg, fc)
                })
                .collect();

            unsafe {
                for b_idx in 0..n_bins {
                    let bin = h.data.get_unchecked(b_idx).get().as_mut().unwrap_unchecked();
                    let base = b_idx * 5;
                    let mut g_acc = [0.0f32; 5];
                    let mut c_acc = [0u32; 5];
                    for (fg, fc) in &partials {
                        for j in 0..5 {
                            g_acc[j] += *fg.get_unchecked(base + j);
                            c_acc[j] += *fc.get_unchecked(base + j);
                        }
                    }
                    bin.g_folded = g_acc;
                    bin.h_folded = [f32::ZERO; 5];
                    bin.counts = c_acc;
                }
            }
        }
    }
}

/// Update the histogram with new data (default cuts = full slice, seed = 0).
#[allow(clippy::too_many_arguments)]
pub fn update_histogram(
    hist: &NodeHistogram,
    start: usize,
    stop: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    pool: &ThreadPool,
    _sort: bool,
) {
    update_histogram_seeded(hist, start, stop, data, grad, hess, index, col_index, None, pool, 0);
}

/// Update the histogram using exact per-feature bin counts from `cuts` and `seed`.
#[allow(clippy::too_many_arguments)]
pub fn update_histogram_seeded(
    hist: &NodeHistogram,
    start: usize,
    stop: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    cuts: Option<&JaggedMatrix<f64>>,
    pool: &ThreadPool,
    seed: u64,
) {
    let node_index = &index[start..stop];
    let n_samples = node_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        let use_2d = n_samples >= 16_384 && !col_index.is_empty() && num_threads >= 2 * col_index.len();
        pool.install(|| {
            if use_2d {
                let n_chunks = (num_threads / col_index.len()).clamp(2, 16).min(n_samples / 4096);
                col_index.par_iter().zip(hist.data.par_iter()).for_each(|(&col, h)| {
                    let hv = cuts.map_or(*h, |c| h.sub_view(c.get_col(col).len()));
                    if hv.data.len() <= MAX_FLAT_BINS && n_chunks >= 2 {
                        update_feature_2d_chunks(hv, data.get_col(col), grad, hess, node_index, n_chunks, seed);
                    } else {
                        unsafe { hv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                    }
                });
            } else {
                col_index
                    .par_iter()
                    .zip(hist.data.par_iter())
                    .for_each(|(&col, h)| unsafe {
                        let hv = cuts.map_or(*h, |c| h.sub_view(c.get_col(col).len()));
                        hv.update_seeded(data.get_col(col), grad, hess, node_index, seed);
                    });
            }
        });
    } else {
        col_index.iter().zip(hist.data.iter()).for_each(|(&col, h)| unsafe {
            let hv = cuts.map_or(*h, |c| h.sub_view(c.get_col(col).len()));
            hv.update_seeded(data.get_col(col), grad, hess, node_index, seed);
        });
    }
}

/// Build histogram for the smaller child AND derive the larger child's
/// histogram via subtraction from the parent.
#[allow(clippy::too_many_arguments)]
pub fn update_histogram_and_subtract(
    hist_tree: &[NodeHistogram],
    parent_num: usize,
    child_num: usize,
    update_num: usize,
    start: usize,
    stop: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    pool: &ThreadPool,
) {
    update_histogram_and_subtract_seeded(
        hist_tree, parent_num, child_num, update_num, start, stop, data, grad, hess, index, col_index, None, pool, 0,
    );
}

/// Seeded and `cuts`-sliced variant of [`update_histogram_and_subtract`].
#[allow(clippy::too_many_arguments)]
pub fn update_histogram_and_subtract_seeded(
    hist_tree: &[NodeHistogram],
    parent_num: usize,
    child_num: usize,
    update_num: usize,
    start: usize,
    stop: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    cuts: Option<&JaggedMatrix<f64>>,
    pool: &ThreadPool,
    seed: u64,
) {
    check_node_indices(hist_tree.len(), &[parent_num, child_num], update_num);
    let child_hist = &hist_tree[child_num];
    let parent_hist = &hist_tree[parent_num];
    let update_hist = &hist_tree[update_num];
    let node_index = &index[start..stop];
    let n_samples = node_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        let use_2d = n_samples >= 16_384 && !col_index.is_empty() && num_threads >= 2 * col_index.len();
        pool.install(|| {
            let n_chunks = if use_2d {
                (num_threads / col_index.len()).clamp(2, 16).min(n_samples / 4096)
            } else {
                1
            };
            col_index
                .par_iter()
                .zip(child_hist.data.par_iter())
                .zip(parent_hist.data.par_iter())
                .zip(update_hist.data.par_iter())
                .for_each(|(((&col, ch), ph), uh)| {
                    let (chv, phv, uhv) = match cuts {
                        Some(c) => {
                            let nb = c.get_col(col).len();
                            (ch.sub_view(nb), ph.sub_view(nb), uh.sub_view(nb))
                        }
                        None => (*ch, *ph, *uh),
                    };
                    if use_2d && chv.data.len() <= MAX_FLAT_BINS && n_chunks >= 2 {
                        update_feature_2d_chunks(chv, data.get_col(col), grad, hess, node_index, n_chunks, seed);
                    } else {
                        unsafe { chv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                    }
                    subtract_feature_child(&phv, &chv, &uhv);
                });
        });
    } else {
        col_index
            .iter()
            .zip(child_hist.data.iter())
            .zip(parent_hist.data.iter())
            .zip(update_hist.data.iter())
            .for_each(|(((&col, ch), ph), uh)| {
                let (chv, phv, uhv) = match cuts {
                    Some(c) => {
                        let nb = c.get_col(col).len();
                        (ch.sub_view(nb), ph.sub_view(nb), uh.sub_view(nb))
                    }
                    None => (*ch, *ph, *uh),
                };
                unsafe { chv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                subtract_feature_child(&phv, &chv, &uhv);
            });
    }
}

/// Build histograms for two smaller children AND derive the largest child's
/// histogram via subtraction from the parent.
#[allow(clippy::too_many_arguments)]
pub fn update_two_histograms_and_subtract(
    hist_tree: &[NodeHistogram],
    parent_num: usize,
    first_num: usize,
    first_start: usize,
    first_stop: usize,
    second_num: usize,
    second_start: usize,
    second_stop: usize,
    update_num: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    pool: &ThreadPool,
) {
    update_two_histograms_and_subtract_seeded(
        hist_tree,
        parent_num,
        first_num,
        first_start,
        first_stop,
        second_num,
        second_start,
        second_stop,
        update_num,
        data,
        grad,
        hess,
        index,
        col_index,
        None,
        pool,
        0,
    );
}

/// Seeded and `cuts`-sliced variant of [`update_two_histograms_and_subtract`].
#[allow(clippy::too_many_arguments)]
pub fn update_two_histograms_and_subtract_seeded(
    hist_tree: &[NodeHistogram],
    parent_num: usize,
    first_num: usize,
    first_start: usize,
    first_stop: usize,
    second_num: usize,
    second_start: usize,
    second_stop: usize,
    update_num: usize,
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    index: &[usize],
    col_index: &[usize],
    cuts: Option<&JaggedMatrix<f64>>,
    pool: &ThreadPool,
    seed: u64,
) {
    check_node_indices(hist_tree.len(), &[parent_num, first_num, second_num], update_num);
    let first_hist = &hist_tree[first_num];
    let second_hist = &hist_tree[second_num];
    let parent_hist = &hist_tree[parent_num];
    let update_hist = &hist_tree[update_num];
    let first_index = &index[first_start..first_stop];
    let second_index = &index[second_start..second_stop];
    let n_samples = first_index.len() + second_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        pool.install(|| {
            col_index
                .par_iter()
                .zip(first_hist.data.par_iter())
                .zip(second_hist.data.par_iter())
                .zip(parent_hist.data.par_iter())
                .zip(update_hist.data.par_iter())
                .for_each(|((((&col, fh), sh), ph), uh)| {
                    let (fhv, shv, phv, uhv) = match cuts {
                        Some(c) => {
                            let nb = c.get_col(col).len();
                            (fh.sub_view(nb), sh.sub_view(nb), ph.sub_view(nb), uh.sub_view(nb))
                        }
                        None => (*fh, *sh, *ph, *uh),
                    };
                    let feature = data.get_col(col);
                    unsafe {
                        fhv.update_seeded(feature, grad, hess, first_index, seed);
                        shv.update_seeded(feature, grad, hess, second_index, seed);
                    }
                    subtract_feature_two_children(&phv, &fhv, &shv, &uhv);
                });
        });
    } else {
        col_index
            .iter()
            .zip(first_hist.data.iter())
            .zip(second_hist.data.iter())
            .zip(parent_hist.data.iter())
            .zip(update_hist.data.iter())
            .for_each(|((((&col, fh), sh), ph), uh)| {
                let (fhv, shv, phv, uhv) = match cuts {
                    Some(c) => {
                        let nb = c.get_col(col).len();
                        (fh.sub_view(nb), sh.sub_view(nb), ph.sub_view(nb), uh.sub_view(nb))
                    }
                    None => (*fh, *sh, *ph, *uh),
                };
                let feature = data.get_col(col);
                unsafe {
                    fhv.update_seeded(feature, grad, hess, first_index, seed);
                    shv.update_seeded(feature, grad, hess, second_index, seed);
                }
                subtract_feature_two_children(&phv, &fhv, &shv, &uhv);
            });
    }
}

#[cfg(test)]
mod tests {
    use crate::Matrix;
    use crate::binning::bin_matrix;
    use crate::data::JaggedMatrix;
    use crate::histogram::{
        FeatureHistogram, FeatureHistogramOwned, HistogramArena, NodeHistogram, NodeHistogramOwned, update_cuts,
        update_histogram,
    };
    use crate::objective::{Objective, ObjectiveFunction};
    use approx::assert_relative_eq;
    use rayon::ThreadPoolBuilder;
    use std::collections::HashSet;
    use std::fs;

    #[test]
    fn test_simple_histogram() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let nbins = 90;

        let data_vec: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let y: Vec<f64> = (0..100).map(|i| i as f64).collect();

        let data = Matrix::new(&data_vec, data_vec.len(), 1);

        let b = bin_matrix(&data, None, nbins, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);

        let y_avg = y.iter().sum::<f64>() / y.len() as f64;
        let yhat = vec![y_avg; y.len()];
        let (g, h) = objective_function.gradient(&y, &yhat, None, None);

        let col = 0;
        let mut hist_feat_owned = FeatureHistogramOwned::empty_from_cuts(b.cuts.get_col(col), false);
        let hist_feat = FeatureHistogram::new(&mut hist_feat_owned.data);
        unsafe { hist_feat.update(bdata.get_col(col), &g, h.as_deref(), &bdata.index) };

        let mut f = bdata.get_col(col).to_owned();

        println!("histogram:");
        println!("{:?}", hist_feat);
        println!("feature_data:");
        println!("{:?}", data.get_col(col));
        println!("feature_data_bin_indices:");
        println!("{:?}", bdata.get_col(col));
        println!("data_indices:");
        println!("{:?}", bdata.index);
        println!("cuts:");
        println!("{:?}", b.cuts.get_col(col));
        f.sort();
        f.dedup();
        println!("f:");
        println!("{:?}", f);
        println!("{:?}", f.len());
        println!("{:?}", hist_feat.data.len());
        assert_eq!(f.len() + 1, hist_feat.data.len());
        println!("b.cuts:");
        println!("{:?}", b.cuts);
        println!("b.nunique:");
        println!("{:?}", b.nunique);
    }

    #[test]
    fn test_single_histogram() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

        let nbins = 10;

        let file =
            fs::read_to_string("resources/contiguous_no_missing.csv").expect("Something went wrong reading the file");
        let data_vec: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let data = Matrix::new(&data_vec, 891, 5);
        let b = bin_matrix(&data, None, nbins, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap()).collect();
        let yhat = vec![0.5; y.len()];
        let (g, h) = objective_function.gradient(&y, &yhat, None, None);

        let col_index: Vec<usize> = (0..data.cols).collect();
        let mut hist_init_owned = NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, true, false);
        let mut hist_init = NodeHistogram::from_owned(&mut hist_init_owned);

        let col = 1;

        unsafe {
            hist_init
                .data
                .get_mut(col)
                .unwrap()
                .update(bdata.get_col(col), &g, h.as_deref(), &bdata.index)
        };

        let mut f = bdata.get_col(col).to_owned();

        println!("histogram:");
        println!("{:?}", hist_init.data.get(col).unwrap());
        println!("feature_data:");
        println!("{:?}", data.get_col(col));
        println!("feature_data_bin_indices:");
        println!("{:?}", bdata.get_col(col));
        println!("data_indices:");
        println!("{:?}", bdata.index);
        println!("cuts:");
        println!("{:?}", b.cuts.get_col(col));
        f.sort();
        f.dedup();
        println!("f:");
        println!("{:?}", f);
        println!("{:?}", f.len());
        println!("{:?}", hist_init.data.get(col).unwrap().data.len());
        assert_eq!(f.len() + 1, hist_init.data.get(col).unwrap().data.len());
    }

    #[test]
    fn test_histogram_categorical() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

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
        let b = bin_matrix(
            &data,
            None,
            256,
            f64::NAN,
            Some(&HashSet::from([0, 3, 4, 6, 7, 8, 10, 11])),
        )
        .unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
        let yhat = vec![0.5; y.len()];
        let (g, h) = objective_function.gradient(&y, &yhat, None, None);

        let col_index: Vec<usize> = (0..data.cols).collect();
        let mut hist_init_owned = NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, false, false);
        let hist_init = NodeHistogram::from_owned(&mut hist_init_owned);

        let col = 0;

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        update_histogram(
            &hist_init,
            0,
            bdata.index.len(),
            &bdata,
            &g,
            h.as_deref(),
            &bdata.index,
            &col_index,
            &pool,
            false,
        );

        let mut f = bdata.get_col(col).to_owned();

        println!("histogram:");
        println!("{:?}", unsafe { hist_init.data.get_unchecked(col) });
        println!("cuts:");
        println!("{:?}", b.cuts.get_col(col));
        f.sort();
        f.dedup();
        println!("f:");
        println!("{:?}", f);
        println!("{:?}", f.len());
        println!("{:?}", unsafe { hist_init.data.get_unchecked(col) }.data.len());
        assert_eq!(f.len() + 1, unsafe { hist_init.data.get_unchecked(col) }.data.len());
    }

    #[test]
    fn test_histogram_parallel() {
        // instantiate objective function
        let objective_function = Objective::LogLoss;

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
        let b = bin_matrix(&data, None, 256, f64::NAN, Some(&HashSet::from([1]))).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let y: Vec<f64> = file.lines().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
        let yhat = vec![0.5; y.len()];
        let (g, h) = objective_function.gradient(&y, &yhat, None, None);

        let col_index: Vec<usize> = (0..data.cols).collect();

        let mut hist_init_owned1 = NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, false, false);
        let hist_init1 = NodeHistogram::from_owned(&mut hist_init_owned1);

        let mut hist_init_owned2 = NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, false, false);
        let hist_init2 = NodeHistogram::from_owned(&mut hist_init_owned2);

        let col = 1;

        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool2 = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        update_histogram(
            &hist_init1,
            0,
            bdata.index.len(),
            &bdata,
            &g,
            h.as_deref(),
            &bdata.index,
            &col_index,
            &pool1,
            false,
        );
        update_histogram(
            &hist_init2,
            0,
            bdata.index.len(),
            &bdata,
            &g,
            h.as_deref(),
            &bdata.index,
            &col_index,
            &pool2,
            false,
        );

        let bins1 = unsafe { &hist_init_owned1.data.get_unchecked(col).data };
        let bins2 = unsafe { &hist_init_owned2.data.get_unchecked(col).data };

        println!("{:?}", bins1[0].g_folded);
        println!("{:?}", bins2[0].g_folded);

        bins1.iter().zip(bins2.iter()).for_each(|(b1, b2)| {
            b1.g_folded.iter().zip(b2.g_folded.iter()).for_each(|(g1, g2)| {
                assert_relative_eq!(g1, g2);
            });
            b1.h_folded.iter().zip(b2.h_folded.iter()).for_each(|(h1, h2)| {
                assert_relative_eq!(h1, h2);
            });
        });
    }

    #[test]
    fn test_histogram_constructors_and_arena() {
        let nbins = 10;
        let col_amount = 3;
        let is_const_hess = true;
        let parallel = false;

        // Test FeatureHistogramOwned::empty
        let fh_owned = FeatureHistogramOwned::empty(nbins, is_const_hess);
        assert_eq!(fh_owned.data.len(), (nbins + 2) as usize);

        let fh_owned_var = FeatureHistogramOwned::empty(nbins, false);
        assert_eq!(fh_owned_var.data.len(), (nbins + 2) as usize);

        // Test NodeHistogramOwned::empty
        let nh_owned = NodeHistogramOwned::empty(nbins, col_amount, is_const_hess, parallel);
        assert_eq!(nh_owned.data.len(), col_amount);
        assert_eq!(nh_owned.data[0].data.len(), (nbins + 2) as usize);

        let nh_owned_par = NodeHistogramOwned::empty(nbins, col_amount, is_const_hess, true);
        assert_eq!(nh_owned_par.data.len(), col_amount);

        // Test HistogramArena::from_fixed
        let n_nodes = 2;
        let mut arena = HistogramArena::from_fixed(nbins, col_amount, is_const_hess, n_nodes);
        let n_hists = arena.as_node_histograms();
        assert_eq!(n_hists.len(), n_nodes);
        assert_eq!(n_hists[0].data.len(), col_amount);

        // Test HistogramArena::from_cuts
        let cuts_vec = vec![vec![0.1, 0.5, 0.9], vec![1.0, 2.0], vec![0.5]];
        let cuts = JaggedMatrix::from_vecs(&cuts_vec);
        let col_index = vec![0, 1, 2];
        let mut arena_cuts = HistogramArena::from_cuts(&cuts, &col_index, is_const_hess, n_nodes);
        let n_hists_cuts = arena_cuts.as_node_histograms();
        assert_eq!(n_hists_cuts.len(), n_nodes);
        assert_eq!(n_hists_cuts[0].data.len(), col_amount);

        // Test update_cuts
        update_cuts(&n_hists_cuts[0], &col_index, &cuts, false);
        update_cuts(&n_hists_cuts[1], &col_index, &cuts, true);
    }

    #[test]
    fn test_histogram_subtraction_ternary() {
        let nbins = 10;
        let n_rows = 1000;
        let data_vec: Vec<f64> = (0..n_rows).map(|i| i as f64).collect();
        let data = Matrix::new(&data_vec, n_rows, 1);
        let b = bin_matrix(&data, None, nbins, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let y = vec![0.0; n_rows];
        let yhat = vec![0.5; n_rows];
        let (g, h) = Objective::LogLoss.gradient(&y, &yhat, None, None);

        let col_index = vec![0];
        let mut arena = HistogramArena::from_cuts(&b.cuts, &col_index, false, 4);
        let hist_tree = arena.as_node_histograms();

        // Populate parent
        update_histogram(
            &hist_tree[0],
            0,
            n_rows,
            &bdata,
            &g,
            h.as_deref(),
            &bdata.index,
            &col_index,
            &ThreadPoolBuilder::new().build().unwrap(),
            false,
        );

        // Ternary split simulation: first node 0..300, second 300..600, update (missing) derived
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        // Test update_two_histograms_and_subtract parallel path
        use crate::histogram::update_two_histograms_and_subtract;
        update_two_histograms_and_subtract(
            &hist_tree,
            0, // parent
            1, // first
            0,
            300,
            2, // second
            300,
            600,
            3, // update
            &bdata,
            &g,
            h.as_deref(),
            &bdata.index,
            &col_index,
            &pool,
        );

        // Verify subtraction: parent = first + second + update
        let p_bin = unsafe { hist_tree[0].data[0].data[0].get().as_ref().unwrap() };
        let f_bin = unsafe { hist_tree[1].data[0].data[0].get().as_ref().unwrap() };
        let s_bin = unsafe { hist_tree[2].data[0].data[0].get().as_ref().unwrap() };
        let u_bin = unsafe { hist_tree[3].data[0].data[0].get().as_ref().unwrap() };

        assert_relative_eq!(
            p_bin.g_folded.iter().sum::<f32>(),
            f_bin.g_folded.iter().sum::<f32>()
                + s_bin.g_folded.iter().sum::<f32>()
                + u_bin.g_folded.iter().sum::<f32>(),
            epsilon = 1e-4
        );
    }

    // Regression tests for https://github.com/deadsoul44/perpetual/issues/34:
    // invalid node indices must panic instead of causing undefined behavior.

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_from_parent_child_out_of_bounds_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 3);
        let hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&hist_tree, 9999, 9999, 9999);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_from_parent_child_update_out_of_bounds_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 3);
        let hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&hist_tree, 0, 1, 3);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_from_parent_two_children_out_of_bounds_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 4);
        let hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_two_children(&hist_tree, 0, 1, 9999, 3);
    }

    #[test]
    #[should_panic(expected = "must differ")]
    fn test_from_parent_child_aliasing_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 3);
        let hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&hist_tree, 0, 1, 0);
    }

    #[test]
    #[should_panic(expected = "must differ")]
    fn test_from_parent_two_children_aliasing_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 4);
        let hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_two_children(&hist_tree, 0, 1, 2, 2);
    }

    #[test]
    #[should_panic(expected = "destination bin must not alias source bins")]
    fn test_from_parent_child_shared_bins_panics() {
        use crate::bin::Bin;
        use std::cell::UnsafeCell;

        let shared_bins = [UnsafeCell::new(Bin::empty())];
        let child_bins = [UnsafeCell::new(Bin::empty())];
        let hist_tree = vec![
            NodeHistogram {
                data: vec![FeatureHistogram { data: &shared_bins }],
            },
            NodeHistogram {
                data: vec![FeatureHistogram { data: &child_bins }],
            },
            NodeHistogram {
                data: vec![FeatureHistogram { data: &shared_bins }],
            },
        ];
        NodeHistogram::from_parent_child(&hist_tree, 0, 1, 2);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_update_histogram_and_subtract_out_of_bounds_panics() {
        use crate::histogram::update_histogram_and_subtract;
        let data_vec: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let data = Matrix::new(&data_vec, 10, 1);
        let b = bin_matrix(&data, None, 10, f64::NAN, None).unwrap();
        let bdata = Matrix::new(&b.binned_data, data.rows, data.cols);
        let g = vec![0.0_f32; 10];
        let col_index = vec![0];
        let mut arena = HistogramArena::from_cuts(&b.cuts, &col_index, true, 3);
        let hist_tree = arena.as_node_histograms();
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        update_histogram_and_subtract(
            &hist_tree,
            0,
            1,
            9999,
            0,
            10,
            &bdata,
            &g,
            None,
            &bdata.index,
            &col_index,
            &pool,
        );
    }

    #[test]
    fn test_from_parent_child_values() {
        let mut arena = HistogramArena::from_fixed(4, 2, false, 3);
        let hist_tree = arena.as_node_histograms();
        for (node, scale) in [(0usize, 10.0_f32), (1, 3.0)] {
            for feat in hist_tree[node].data.iter() {
                for cell in feat.data.iter() {
                    let bin = unsafe { cell.get().as_mut().unwrap() };
                    bin.g_folded = [scale; 5];
                    bin.h_folded = [scale * 2.0; 5];
                    bin.counts = [scale as u32; 5];
                }
            }
        }
        NodeHistogram::from_parent_child(&hist_tree, 0, 1, 2);
        for feat in hist_tree[2].data.iter() {
            for cell in feat.data.iter() {
                let bin = unsafe { cell.get().as_ref().unwrap() };
                assert_eq!(bin.g_folded, [7.0; 5]);
                assert_eq!(bin.h_folded, [14.0; 5]);
                assert_eq!(bin.counts, [7; 5]);
            }
        }
    }
}
