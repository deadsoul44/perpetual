//! Histogram
//!
//! Efficient histogram calculations for finding optimal splits.
//! Histograms store aggregated gradient and hessian statistics for each bin.
use crate::Matrix;
use crate::bin::Bin;
use crate::data::{FloatData, JaggedMatrix};
use rayon::{ThreadPool, prelude::*};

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

/// Feature Histogram holding an exclusive mutable slice of [`Bin`]s.
///
/// Using `&'a mut [Bin]` instead of `&'a [UnsafeCell<Bin>]` enforces exclusive write
/// access at compile time (preventing concurrent data races in safe Rust) while still
/// automatically implementing `Send` and `Sync` for read-only parallel split finding.
#[derive(Debug)]
pub struct FeatureHistogram<'a> {
    /// Exclusive mutable reference to the histogram bins.
    pub data: &'a mut [Bin],
}

const MAX_FLAT_BINS: usize = 300;
const MAX_FLAT: usize = MAX_FLAT_BINS * 5;

impl<'a> FeatureHistogram<'a> {
    /// Create a new `FeatureHistogram` from a mutable slice of bins.
    #[inline]
    pub fn new(hist: &'a mut [Bin]) -> Self {
        Self { data: hist }
    }

    /// Return a mutable sub-view restricted to `n_bins` active bins for the current feature.
    #[inline(always)]
    pub fn sub_view(&mut self, n_bins: usize) -> FeatureHistogram<'_> {
        let len = n_bins.min(self.data.len());
        FeatureHistogram {
            data: &mut self.data[..len],
        }
    }

    /// Return an immutable slice restricted to `n_bins` active bins for read-only split finding.
    #[inline(always)]
    pub fn sub_slice(&self, n_bins: usize) -> &[Bin] {
        let len = n_bins.min(self.data.len());
        &self.data[..len]
    }

    /// Updates the histogram data based on the provided gradients and Hessian values.
    ///
    /// # Safety
    /// Caller must ensure `feature` bin values at `index` positions are `< self.data.len()`
    /// and `index` entries are in bounds for `feature`, `sorted_grad`, and `sorted_hess`.
    #[inline]
    pub unsafe fn update(
        &mut self,
        feature: &[u16],
        sorted_grad: &[f32],
        sorted_hess: Option<&[f32]>,
        index: &[usize],
    ) {
        unsafe { self.update_seeded(feature, sorted_grad, sorted_hess, index, 0) }
    }

    /// Seeded variant of [`FeatureHistogram::update`].
    ///
    /// # Safety
    /// Same safety requirements as [`FeatureHistogram::update`].
    pub unsafe fn update_seeded(
        &mut self,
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
                        self.data.iter_mut().for_each(Bin::reset);
                        for k in 0..n {
                            let i = *index.get_unchecked(k);
                            let bin = self.data.get_unchecked_mut(*feature.get_unchecked(i) as usize);
                            let fold = row_fold(i, seed);
                            *bin.g_folded.get_unchecked_mut(fold) += *sorted_grad.get_unchecked(i);
                            *bin.h_folded.get_unchecked_mut(fold) += *sorted_hess.get_unchecked(i);
                            *bin.counts.get_unchecked_mut(fold) += 1;
                        }
                    }
                    None => {
                        self.data.iter_mut().for_each(Bin::reset);
                        for k in 0..n {
                            let i = *index.get_unchecked(k);
                            let bin = self.data.get_unchecked_mut(*feature.get_unchecked(i) as usize);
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
                        let bin = self.data.get_unchecked_mut(b_idx);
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
                        let bin = self.data.get_unchecked_mut(b_idx);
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
        let mut rem: &mut [Bin] = self.bins.as_mut_slice();

        for _node in 0..self.n_nodes {
            let mut features: Vec<FeatureHistogram<'_>> = Vec::with_capacity(n_cols);
            for &n_bins in &self.col_bin_counts {
                let (head, tail) = rem.split_at_mut(n_bins);
                rem = tail;
                features.push(FeatureHistogram { data: head });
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
    pub fn from_parent_child(hist_tree: &mut [NodeHistogram], root_num: usize, child_num: usize, update_num: usize) {
        check_node_indices(hist_tree.len(), &[root_num, child_num], update_num);
        if root_num == child_num {
            let [source_node, update_node] = hist_tree
                .get_disjoint_mut([root_num, update_num])
                .expect("validated distinct in-bounds histogram node indices");
            source_node
                .data
                .iter()
                .zip(update_node.data.iter_mut())
                .for_each(|(src_feat, upd_feat)| {
                    subtract_feature_child_slices(src_feat.data, src_feat.data, upd_feat.data);
                });
            return;
        }
        let [root_node, child_node, update_node] = hist_tree
            .get_disjoint_mut([root_num, child_num, update_num])
            .expect("validated distinct in-bounds histogram node indices");

        root_node
            .data
            .iter()
            .zip(child_node.data.iter())
            .zip(update_node.data.iter_mut())
            .for_each(|((root_feat_hist, child_feat_hist), update_feat_hist)| {
                subtract_feature_child_slices(root_feat_hist.data, child_feat_hist.data, update_feat_hist.data)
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
    ///
    /// # Compile-time Exclusivity (Issue #99)
    ///
    /// Taking `&mut [NodeHistogram]` prevents concurrent threads from racing on
    /// the same destination histogram in safe Rust:
    ///
    /// ```compile_fail
    /// #![forbid(unsafe_code)]
    /// use perpetual::histogram::{NodeHistogram, NodeHistogramOwned};
    /// let mut owned: Vec<NodeHistogramOwned> =
    ///     (0..4).map(|_| NodeHistogramOwned::empty(4, 1, true, false)).collect();
    /// let mut tree: Vec<NodeHistogram> = owned.iter_mut().map(NodeHistogram::from_owned).collect();
    /// let tree_ref = &tree;
    /// std::thread::scope(|s| {
    ///     for _ in 0..2 {
    ///         s.spawn(move || NodeHistogram::from_parent_two_children(tree_ref, 0, 1, 2, 3));
    ///     }
    /// });
    /// ```
    pub fn from_parent_two_children(
        hist_tree: &mut [NodeHistogram],
        root_num: usize,
        first_num: usize,
        second_num: usize,
        update_num: usize,
    ) {
        check_node_indices(hist_tree.len(), &[root_num, first_num, second_num], update_num);
        if let Ok([root_node, first_node, second_node, update_node]) =
            hist_tree.get_disjoint_mut([root_num, first_num, second_num, update_num])
        {
            root_node
                .data
                .iter()
                .zip(first_node.data.iter())
                .zip(second_node.data.iter())
                .zip(update_node.data.iter_mut())
                .for_each(
                    |(((root_feat_hist, first_feat_hist), second_feat_hist), update_feat_hist)| {
                        subtract_feature_two_children_slices(
                            root_feat_hist.data,
                            first_feat_hist.data,
                            second_feat_hist.data,
                            update_feat_hist.data,
                        )
                    },
                );
        } else {
            // Two or more read-only source indices coincided (e.g. `first_num == second_num`),
            // while `update_num` is guaranteed distinct from all sources by `check_node_indices`.
            let n_feats = hist_tree[update_num].data.len();
            for f in 0..n_feats {
                let n_bins = hist_tree[update_num].data[f]
                    .data
                    .len()
                    .min(hist_tree[root_num].data.get(f).map_or(0, |h| h.data.len()))
                    .min(hist_tree[first_num].data.get(f).map_or(0, |h| h.data.len()))
                    .min(hist_tree[second_num].data.get(f).map_or(0, |h| h.data.len()));
                for b in 0..n_bins {
                    let rb = hist_tree[root_num].data[f].data[b];
                    let fb = hist_tree[first_num].data[f].data[b];
                    let sb = hist_tree[second_num].data[f].data[b];
                    Bin::from_parent_two_children_ref(&rb, &fb, &sb, &mut hist_tree[update_num].data[f].data[b]);
                }
            }
        }
    }
}

/// Validate node indices used by the histogram subtraction routines.
///
/// All indices must be in bounds for a histogram tree of length
/// `hist_tree_len`, and `update_num` (the destination that gets written to)
/// must not alias any of the `sources` (which are only read from).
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

/// Set every bin of `update` to `parent - child`, bin by bin.
#[inline]
fn subtract_feature_child_slices(parent: &[Bin], child: &[Bin], update: &mut [Bin]) {
    parent
        .iter()
        .zip(child.iter())
        .zip(update.iter_mut())
        .for_each(|((parent_bin, child_bin), update_bin)| {
            Bin::from_parent_child_ref(parent_bin, child_bin, update_bin);
        });
}

/// Set every bin of `update` to `parent - first - second`, bin by bin.
#[inline]
fn subtract_feature_two_children_slices(parent: &[Bin], first: &[Bin], second: &[Bin], update: &mut [Bin]) {
    parent
        .iter()
        .zip(first.iter())
        .zip(second.iter())
        .zip(update.iter_mut())
        .for_each(|(((parent_bin, first_bin), second_bin), update_bin)| {
            Bin::from_parent_two_children_ref(parent_bin, first_bin, second_bin, update_bin);
        });
}

/// Compatibility no-op: cuts live in `JaggedMatrix<f64>` and are no longer duplicated per bin.
#[allow(clippy::too_many_arguments)]
pub fn update_cuts(_hist: &NodeHistogram, _col_index: &[usize], _cuts: &JaggedMatrix<f64>, _parallel: bool) {}

/// Helper: build a single feature's histogram using 2D row-chunk parallelism on `pool`.
#[allow(clippy::too_many_arguments)]
fn update_feature_2d_chunks(
    h: &mut [Bin],
    feature: &[u16],
    sorted_grad: &[f32],
    sorted_hess: Option<&[f32]>,
    node_index: &[usize],
    n_chunks: usize,
    seed: u64,
) {
    let n_bins = h.len();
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
                    let bin = h.get_unchecked_mut(b_idx);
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
                    let bin = h.get_unchecked_mut(b_idx);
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

/// Validate slice bounds, row indices, column indices, and bin IDs before entering
/// unchecked histogram accumulation loops from safe public entry points.
#[inline]
fn validate_histogram_inputs(
    hist_features: &[FeatureHistogram<'_>],
    node_indices: &[&[usize]],
    data: &Matrix<u16>,
    grad: &[f32],
    hess: Option<&[f32]>,
    col_index: &[usize],
    cuts: Option<&JaggedMatrix<f64>>,
) {
    assert!(
        col_index.len() <= hist_features.len(),
        "col_index length ({}) exceeds histogram feature count ({})",
        col_index.len(),
        hist_features.len()
    );
    for &col in col_index {
        assert!(
            col < data.cols,
            "column index {col} is out of bounds for Matrix with {} columns",
            data.cols
        );
        if let Some(c) = cuts {
            assert!(
                col < c.cols,
                "column index {col} is out of bounds for cuts JaggedMatrix with {} columns",
                c.cols
            );
        }
    }

    let total_rows: usize = node_indices.iter().map(|s| s.len()).sum();
    if total_rows == 0 || col_index.is_empty() {
        return;
    }

    let hess_len = hess.map_or(usize::MAX, |h| h.len());
    let min_buf_len = data.rows.min(grad.len()).min(hess_len);
    let mut max_row = 0usize;
    for slice in node_indices {
        for &r in *slice {
            if r > max_row {
                max_row = r;
            }
        }
    }
    assert!(
        max_row < min_buf_len,
        "row index {max_row} is out of bounds for data.rows={}, grad.len()={}, hess_len={:?}",
        data.rows,
        grad.len(),
        hess.map(|h| h.len())
    );

    for (j, &col) in col_index.iter().enumerate() {
        let hist_len = hist_features[j].data.len();
        let n_bins = cuts.map_or(hist_len, |c| c.get_col(col).len().min(hist_len));
        assert!(n_bins > 0, "histogram for column {col} has 0 bins");
        let feature = data.get_col(col);
        if total_rows * 2 > max_row {
            let max_bin = feature[..=max_row].iter().copied().fold(0u16, u16::max) as usize;
            assert!(
                max_bin < n_bins,
                "bin value {max_bin} in column {col} is out of bounds for histogram with {n_bins} bins"
            );
        } else {
            for slice in node_indices {
                for &r in *slice {
                    let b = feature[r] as usize;
                    assert!(
                        b < n_bins,
                        "bin value {b} at row {r} in column {col} is out of bounds for histogram with {n_bins} bins"
                    );
                }
            }
        }
    }
}

/// Update the histogram with new data (default cuts = full slice, seed = 0).
#[allow(clippy::too_many_arguments)]
pub fn update_histogram(
    hist: &mut NodeHistogram,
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
    hist: &mut NodeHistogram,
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
    assert!(
        start <= stop && stop <= index.len(),
        "invalid index range {start}..{stop} for index of length {}",
        index.len()
    );
    let node_index = &index[start..stop];
    validate_histogram_inputs(&hist.data, &[node_index], data, grad, hess, col_index, cuts);
    // SAFETY: all slice bounds, row indices, column indices, and bin IDs were just validated.
    unsafe {
        update_histogram_seeded_unchecked(hist, start, stop, data, grad, hess, index, col_index, cuts, pool, seed);
    }
}

/// Internal trusted counterpart of [`update_histogram_seeded`] with zero validation overhead.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn update_histogram_seeded_unchecked(
    hist: &mut NodeHistogram,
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
    let node_index = unsafe { index.get_unchecked(start..stop) };
    let n_samples = node_index.len();
    let n_cols = col_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        let use_2d = n_samples >= 16_384 && n_cols > 0 && num_threads >= 2 * n_cols;
        pool.install(|| {
            if use_2d {
                let n_chunks = (num_threads / n_cols).clamp(2, 16).min(n_samples / 4096);
                col_index
                    .par_iter()
                    .zip(hist.data[..n_cols].par_iter_mut())
                    .for_each(|(&col, h)| {
                        let mut hv = match cuts {
                            Some(c) => h.sub_view(c.get_col(col).len()),
                            None => FeatureHistogram { data: &mut h.data[..] },
                        };
                        if hv.data.len() <= MAX_FLAT_BINS && n_chunks >= 2 {
                            update_feature_2d_chunks(
                                hv.data,
                                data.get_col(col),
                                grad,
                                hess,
                                node_index,
                                n_chunks,
                                seed,
                            );
                        } else {
                            unsafe { hv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                        }
                    });
            } else {
                col_index
                    .par_iter()
                    .zip(hist.data[..n_cols].par_iter_mut())
                    .for_each(|(&col, h)| unsafe {
                        let mut hv = match cuts {
                            Some(c) => h.sub_view(c.get_col(col).len()),
                            None => FeatureHistogram { data: &mut h.data[..] },
                        };
                        hv.update_seeded(data.get_col(col), grad, hess, node_index, seed);
                    });
            }
        });
    } else {
        col_index
            .iter()
            .zip(hist.data[..n_cols].iter_mut())
            .for_each(|(&col, h)| unsafe {
                let mut hv = match cuts {
                    Some(c) => h.sub_view(c.get_col(col).len()),
                    None => FeatureHistogram { data: &mut h.data[..] },
                };
                hv.update_seeded(data.get_col(col), grad, hess, node_index, seed);
            });
    }
}

/// Build histogram for the smaller child AND derive the larger child's
/// histogram via subtraction from the parent.
#[allow(clippy::too_many_arguments)]
pub fn update_histogram_and_subtract(
    hist_tree: &mut [NodeHistogram],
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
    hist_tree: &mut [NodeHistogram],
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
    assert!(
        parent_num != child_num,
        "parent histogram node index ({parent_num}) must differ from child node index ({child_num})"
    );
    assert!(
        start <= stop && stop <= index.len(),
        "invalid index range {start}..{stop} for index of length {}",
        index.len()
    );
    assert!(
        col_index.len() <= hist_tree[parent_num].data.len() && col_index.len() <= hist_tree[update_num].data.len(),
        "col_index length exceeds parent or destination histogram feature count"
    );
    let node_index = &index[start..stop];
    validate_histogram_inputs(
        &hist_tree[child_num].data,
        &[node_index],
        data,
        grad,
        hess,
        col_index,
        cuts,
    );
    for (j, &col) in col_index.iter().enumerate() {
        let req = cuts.map_or(hist_tree[child_num].data[j].data.len(), |c| {
            c.get_col(col).len().min(hist_tree[child_num].data[j].data.len())
        });
        assert!(
            hist_tree[parent_num].data[j].data.len() >= req && hist_tree[update_num].data[j].data.len() >= req,
            "parent/update histogram bin length smaller than child bin length for column {col}"
        );
    }
    unsafe {
        update_histogram_and_subtract_seeded_unchecked(
            hist_tree, parent_num, child_num, update_num, start, stop, data, grad, hess, index, col_index, cuts, pool,
            seed,
        );
    }
}

/// Internal trusted counterpart of [`update_histogram_and_subtract_seeded`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn update_histogram_and_subtract_seeded_unchecked(
    hist_tree: &mut [NodeHistogram],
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
    let [parent_hist, child_hist, update_hist] = hist_tree
        .get_disjoint_mut([parent_num, child_num, update_num])
        .expect("distinct in-bounds parent, child, and update histogram node indices");
    let node_index = unsafe { index.get_unchecked(start..stop) };
    let n_samples = node_index.len();
    let n_cols = col_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        let use_2d = n_samples >= 16_384 && n_cols > 0 && num_threads >= 2 * n_cols;
        pool.install(|| {
            let n_chunks = if use_2d {
                (num_threads / n_cols).clamp(2, 16).min(n_samples / 4096)
            } else {
                1
            };
            col_index
                .par_iter()
                .zip(child_hist.data[..n_cols].par_iter_mut())
                .zip(parent_hist.data[..n_cols].par_iter())
                .zip(update_hist.data[..n_cols].par_iter_mut())
                .for_each(|(((&col, ch), ph), uh)| {
                    let nb = cuts.map_or(ch.data.len(), |c| c.get_col(col).len().min(ch.data.len()));
                    let mut chv = ch.sub_view(nb);
                    let ph_slice = ph.sub_slice(nb);
                    let uh_slice = uh.sub_view(nb).data;
                    if use_2d && chv.data.len() <= MAX_FLAT_BINS && n_chunks >= 2 {
                        update_feature_2d_chunks(chv.data, data.get_col(col), grad, hess, node_index, n_chunks, seed);
                    } else {
                        unsafe { chv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                    }
                    subtract_feature_child_slices(ph_slice, chv.data, uh_slice);
                });
        });
    } else {
        col_index
            .iter()
            .zip(child_hist.data[..n_cols].iter_mut())
            .zip(parent_hist.data[..n_cols].iter())
            .zip(update_hist.data[..n_cols].iter_mut())
            .for_each(|(((&col, ch), ph), uh)| {
                let nb = cuts.map_or(ch.data.len(), |c| c.get_col(col).len().min(ch.data.len()));
                let mut chv = ch.sub_view(nb);
                let ph_slice = ph.sub_slice(nb);
                let uh_slice = uh.sub_view(nb).data;
                unsafe { chv.update_seeded(data.get_col(col), grad, hess, node_index, seed) };
                subtract_feature_child_slices(ph_slice, chv.data, uh_slice);
            });
    }
}

/// Build histograms for two smaller children AND derive the largest child's
/// histogram via subtraction from the parent.
#[allow(clippy::too_many_arguments)]
pub fn update_two_histograms_and_subtract(
    hist_tree: &mut [NodeHistogram],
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
    hist_tree: &mut [NodeHistogram],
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
    assert!(
        parent_num != first_num && parent_num != second_num && first_num != second_num,
        "parent ({parent_num}), first ({first_num}), and second ({second_num}) histogram node indices must be distinct"
    );
    assert!(
        first_start <= first_stop
            && first_stop <= index.len()
            && second_start <= second_stop
            && second_stop <= index.len(),
        "invalid index ranges {first_start}..{first_stop} / {second_start}..{second_stop} for index of length {}",
        index.len()
    );
    assert!(
        col_index.len() <= hist_tree[parent_num].data.len()
            && col_index.len() <= hist_tree[second_num].data.len()
            && col_index.len() <= hist_tree[update_num].data.len(),
        "col_index length exceeds histogram feature count"
    );
    let first_index = &index[first_start..first_stop];
    let second_index = &index[second_start..second_stop];
    validate_histogram_inputs(
        &hist_tree[first_num].data,
        &[first_index, second_index],
        data,
        grad,
        hess,
        col_index,
        cuts,
    );
    for (j, &col) in col_index.iter().enumerate() {
        let req = cuts.map_or(hist_tree[first_num].data[j].data.len(), |c| {
            c.get_col(col).len().min(hist_tree[first_num].data[j].data.len())
        });
        assert!(
            hist_tree[second_num].data[j].data.len() >= req
                && hist_tree[parent_num].data[j].data.len() >= req
                && hist_tree[update_num].data[j].data.len() >= req,
            "histogram bin length mismatch across nodes for column {col}"
        );
    }
    unsafe {
        update_two_histograms_and_subtract_seeded_unchecked(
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
            cuts,
            pool,
            seed,
        );
    }
}

/// Internal trusted counterpart of [`update_two_histograms_and_subtract_seeded`].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn update_two_histograms_and_subtract_seeded_unchecked(
    hist_tree: &mut [NodeHistogram],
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
    let [parent_hist, first_hist, second_hist, update_hist] = hist_tree
        .get_disjoint_mut([parent_num, first_num, second_num, update_num])
        .expect("distinct in-bounds parent, first, second, and update histogram node indices");
    let first_index = unsafe { index.get_unchecked(first_start..first_stop) };
    let second_index = unsafe { index.get_unchecked(second_start..second_stop) };
    let n_samples = first_index.len() + second_index.len();
    let n_cols = col_index.len();
    let num_threads = pool.current_num_threads();

    if num_threads > 1 && n_samples >= 512 {
        pool.install(|| {
            col_index
                .par_iter()
                .zip(first_hist.data[..n_cols].par_iter_mut())
                .zip(second_hist.data[..n_cols].par_iter_mut())
                .zip(parent_hist.data[..n_cols].par_iter())
                .zip(update_hist.data[..n_cols].par_iter_mut())
                .for_each(|((((&col, fh), sh), ph), uh)| {
                    let nb = cuts.map_or(fh.data.len(), |c| c.get_col(col).len().min(fh.data.len()));
                    let mut fhv = fh.sub_view(nb);
                    let mut shv = sh.sub_view(nb);
                    let ph_slice = ph.sub_slice(nb);
                    let uh_slice = uh.sub_view(nb).data;
                    let feature = data.get_col(col);
                    unsafe {
                        fhv.update_seeded(feature, grad, hess, first_index, seed);
                        shv.update_seeded(feature, grad, hess, second_index, seed);
                    }
                    subtract_feature_two_children_slices(ph_slice, fhv.data, shv.data, uh_slice);
                });
        });
    } else {
        col_index
            .iter()
            .zip(first_hist.data[..n_cols].iter_mut())
            .zip(second_hist.data[..n_cols].iter_mut())
            .zip(parent_hist.data[..n_cols].iter())
            .zip(update_hist.data[..n_cols].iter_mut())
            .for_each(|((((&col, fh), sh), ph), uh)| {
                let nb = cuts.map_or(fh.data.len(), |c| c.get_col(col).len().min(fh.data.len()));
                let mut fhv = fh.sub_view(nb);
                let mut shv = sh.sub_view(nb);
                let ph_slice = ph.sub_slice(nb);
                let uh_slice = uh.sub_view(nb).data;
                let feature = data.get_col(col);
                unsafe {
                    fhv.update_seeded(feature, grad, hess, first_index, seed);
                    shv.update_seeded(feature, grad, hess, second_index, seed);
                }
                subtract_feature_two_children_slices(ph_slice, fhv.data, shv.data, uh_slice);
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
        let mut hist_feat = FeatureHistogram::new(&mut hist_feat_owned.data);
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
        let mut hist_init = NodeHistogram::from_owned(&mut hist_init_owned);

        let col = 0;

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        update_histogram(
            &mut hist_init,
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
        let mut hist_init1 = NodeHistogram::from_owned(&mut hist_init_owned1);

        let mut hist_init_owned2 = NodeHistogramOwned::empty_from_cuts(&b.cuts, &col_index, false, false);
        let mut hist_init2 = NodeHistogram::from_owned(&mut hist_init_owned2);

        let col = 1;

        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool2 = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();

        update_histogram(
            &mut hist_init1,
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
            &mut hist_init2,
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
        let mut hist_tree = arena.as_node_histograms();

        // Populate parent
        update_histogram(
            &mut hist_tree[0],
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
            &mut hist_tree,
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
        let p_bin = &hist_tree[0].data[0].data[0];
        let f_bin = &hist_tree[1].data[0].data[0];
        let s_bin = &hist_tree[2].data[0].data[0];
        let u_bin = &hist_tree[3].data[0].data[0];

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
        let mut hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&mut hist_tree, 9999, 9999, 9999);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_from_parent_child_update_out_of_bounds_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 3);
        let mut hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&mut hist_tree, 0, 1, 3);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_from_parent_two_children_out_of_bounds_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 4);
        let mut hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_two_children(&mut hist_tree, 0, 1, 9999, 3);
    }

    #[test]
    #[should_panic(expected = "must differ")]
    fn test_from_parent_child_aliasing_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 3);
        let mut hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_child(&mut hist_tree, 0, 1, 0);
    }

    #[test]
    #[should_panic(expected = "must differ")]
    fn test_from_parent_two_children_aliasing_panics() {
        let mut arena = HistogramArena::from_fixed(10, 1, false, 4);
        let mut hist_tree = arena.as_node_histograms();
        NodeHistogram::from_parent_two_children(&mut hist_tree, 0, 1, 2, 2);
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
        let mut hist_tree = arena.as_node_histograms();
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        update_histogram_and_subtract(
            &mut hist_tree,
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
        let mut hist_tree = arena.as_node_histograms();
        for (node, scale) in [(0usize, 10.0_f32), (1, 3.0)] {
            for feat in hist_tree[node].data.iter_mut() {
                for bin in feat.data.iter_mut() {
                    bin.g_folded = [scale; 5];
                    bin.h_folded = [scale * 2.0; 5];
                    bin.counts = [scale as u32; 5];
                }
            }
        }
        NodeHistogram::from_parent_child(&mut hist_tree, 0, 1, 2);
        for feat in hist_tree[2].data.iter() {
            for bin in feat.data.iter() {
                assert_eq!(bin.g_folded, [7.0; 5]);
                assert_eq!(bin.h_folded, [14.0; 5]);
                assert_eq!(bin.counts, [7; 5]);
            }
        }
    }
}
