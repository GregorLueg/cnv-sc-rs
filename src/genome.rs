//! Gene coordinates, genomic order and chromosome ranges (SPEC 1), plus the
//! cells x genes CSR count view every stage reads, and its cells x SNPs
//! allele counterpart (SPEC 12.1).
//!
//! Genes arrive in the caller's order. [`GenomeOrder`] sorts them once by
//! (chromosome, start, end, caller index); all per-gene vectors downstream
//! are in that genomic order.

use rayon::prelude::*;

use crate::errors::CnvErrors;

/////////////////////////
// Exclusion intervals //
/////////////////////////

/// Default exclusion intervals on GRCh38 (SPEC 1, **Deviation D11**).
///
/// MHC is numbat's (N/R/utils.R:147-149). The IG/TR loci span the
/// `IG_*`/`TR_*` biotype genes of Ensembl 93, orphons left out: TRA/TRD,
/// IGH, IGK, IGL, TRG, TRB.
pub const EXCLUDE_HG38: [(u32, u64, u64); 7] = [
    (6, 28_510_120, 33_480_577),
    (14, 21_621_838, 22_552_154),
    (14, 105_583_731, 106_879_812),
    (2, 88_857_161, 90_315_836),
    (22, 22_026_076, 22_923_034),
    (7, 38_239_580, 38_368_169),
    (7, 142_299_177, 142_813_399),
];

/// [`EXCLUDE_HG38`] on GRCh37. MHC is numbat's interval moved by the
/// constant 32,223 bp offset of its boundary genes (GPX6, GPX5, HLA-A,
/// HLA-DPB1); the IG/TR loci are from GENCODE v19.
pub const EXCLUDE_HG19: [(u32, u64, u64); 7] = [
    (6, 28_477_897, 33_448_354),
    (14, 22_089_991, 23_021_097),
    (14, 106_053_226, 107_288_019),
    (2, 89_156_674, 90_274_235),
    (22, 22_380_474, 23_265_203),
    (7, 38_279_181, 38_407_770),
    (7, 141_999_017, 142_511_084),
];

///////////////
// CsrCounts //
///////////////

/// Cells x genes raw counts in CSR, genes in caller order (SPEC 1).
#[derive(Clone, Copy, Debug)]
pub struct CsrCounts<'a> {
    /// Row offsets, length `n_cells + 1`
    pub indptr: &'a [u32],
    /// Gene index per nonzero, caller order, `< n_genes`
    pub indices: &'a [u32],
    /// Count per nonzero
    pub data: &'a [u32],
    /// Number of genes (columns)
    pub n_genes: usize,
}

impl<'a> CsrCounts<'a> {
    /// Validate and wrap a CSR count matrix.
    ///
    /// ### Params
    ///
    /// * `indptr` - Row offsets, length `n_cells + 1`, non-decreasing, from 0
    /// * `indices` - Gene index per nonzero, caller order, unique within a
    ///   row (any order)
    /// * `data` - Count per nonzero
    /// * `n_genes` - Number of genes
    ///
    /// ### Returns
    ///
    /// The view, or [`CnvErrors::InvalidCounts`] / [`CnvErrors::ShapeMismatch`].
    pub fn new(
        indptr: &'a [u32],
        indices: &'a [u32],
        data: &'a [u32],
        n_genes: usize,
    ) -> Result<Self, CnvErrors> {
        if indptr.is_empty() || indptr[0] != 0 {
            return Err(CnvErrors::InvalidCounts {
                what: "indptr must start at 0",
            });
        }
        if indptr.windows(2).any(|w| w[0] > w[1]) {
            return Err(CnvErrors::InvalidCounts {
                what: "indptr decreases",
            });
        }
        let nnz = *indptr.last().expect("non-empty") as usize;
        for (what, len) in [("indices", indices.len()), ("data", data.len())] {
            if len != nnz {
                return Err(CnvErrors::ShapeMismatch {
                    what,
                    expected: nnz,
                    got: len,
                });
            }
        }
        if indices.iter().any(|&j| j as usize >= n_genes) {
            return Err(CnvErrors::InvalidCounts {
                what: "gene index out of range",
            });
        }
        let dup = indptr.par_windows(2).any(|w| {
            let row = &indices[w[0] as usize..w[1] as usize];
            if row.windows(2).all(|p| p[0] < p[1]) {
                return false;
            }
            let mut r = row.to_vec();
            r.sort_unstable();
            r.windows(2).any(|p| p[0] == p[1])
        });
        if dup {
            return Err(CnvErrors::InvalidCounts {
                what: "duplicate gene index within a cell",
            });
        }
        Ok(Self {
            indptr,
            indices,
            data,
            n_genes,
        })
    }

    /// Number of cells.
    ///
    /// ### Returns
    ///
    /// Rows of the matrix.
    #[inline]
    pub fn n_cells(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Nonzeros of one cell.
    ///
    /// ### Params
    ///
    /// * `c` - Cell index
    ///
    /// ### Returns
    ///
    /// `(gene indices, counts)`, caller gene order.
    #[inline]
    pub fn row(&self, c: usize) -> (&'a [u32], &'a [u32]) {
        let (lo, hi) = (self.indptr[c] as usize, self.indptr[c + 1] as usize);
        (&self.indices[lo..hi], &self.data[lo..hi])
    }

    /// Per-gene count sums over a set of cells.
    ///
    /// Integer sums, so exact and independent of the thread count.
    ///
    /// ### Params
    ///
    /// * `cells` - Cells to sum over; `None` for all
    ///
    /// ### Returns
    ///
    /// Sum per gene, caller order, or an error for an out-of-range cell.
    pub fn gene_sums(&self, cells: Option<&[u32]>) -> Result<Vec<u64>, CnvErrors> {
        let n = self.n_genes;
        let add = |mut acc: Vec<u64>, c: usize| {
            let (idx, val) = self.row(c);
            for (&j, &y) in idx.iter().zip(val) {
                acc[j as usize] += y as u64;
            }
            acc
        };
        let merge = |mut a: Vec<u64>, b: Vec<u64>| {
            a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
            a
        };
        Ok(match cells {
            None => (0..self.n_cells())
                .into_par_iter()
                .fold(|| vec![0u64; n], add)
                .reduce(|| vec![0u64; n], merge),
            Some(cells) => {
                self.check_cells(cells)?;
                cells
                    .par_iter()
                    .fold(|| vec![0u64; n], |acc, &c| add(acc, c as usize))
                    .reduce(|| vec![0u64; n], merge)
            }
        })
    }

    /// Check that every cell index is in range.
    ///
    /// ### Params
    ///
    /// * `cells` - Cell indices
    ///
    /// ### Returns
    ///
    /// `Ok`, or [`CnvErrors::InvalidParameter`] naming the first bad index.
    pub(crate) fn check_cells(&self, cells: &[u32]) -> Result<(), CnvErrors> {
        match cells.iter().find(|&&c| c as usize >= self.n_cells()) {
            Some(&c) => Err(CnvErrors::InvalidParameter {
                name: "cells",
                value: c.to_string(),
                expected: "cell indices below n_cells",
            }),
            None => Ok(()),
        }
    }
}

impl CsrCounts<'_> {
    /// View of cells `lo..hi` without copying; row 0 of the view is cell `lo`.
    ///
    /// `indptr` of the view does not start at zero: rows index the full
    /// `indices` and `data`.
    ///
    /// ### Params
    ///
    /// * `lo` - First cell
    /// * `hi` - One past the last cell, `<= n_cells`
    ///
    /// ### Returns
    ///
    /// The view.
    fn rows(&self, lo: usize, hi: usize) -> CsrCounts<'_> {
        CsrCounts {
            indptr: &self.indptr[lo..=hi],
            indices: self.indices,
            data: self.data,
            n_genes: self.n_genes,
        }
    }
}

////////////////
// CellBlocks //
////////////////

/// A source of cells read in contiguous blocks (SPEC 10).
///
/// The pipeline passes over the cells a fixed number of times, block by
/// block in ascending order, and never holds more than one block of counts.
/// An in-memory [`CsrCounts`] implements it without copying; an on-disk
/// store implements it by reading the block into its own buffers.
pub trait CellBlocks: Sync {
    /// Number of cells.
    ///
    /// ### Returns
    ///
    /// The count.
    fn n_cells(&self) -> usize;

    /// Number of genes, caller order.
    ///
    /// ### Returns
    ///
    /// The count.
    fn n_genes(&self) -> usize;

    /// Run `f` on cells `lo..hi` as counts whose row 0 is cell `lo`.
    ///
    /// ### Params
    ///
    /// * `lo` - First cell
    /// * `hi` - One past the last cell, `<= n_cells`
    /// * `f` - Work on the block
    ///
    /// ### Returns
    ///
    /// `f`'s result, or a read error from the source.
    fn with_block<R>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&CsrCounts<'_>) -> Result<R, CnvErrors>,
    ) -> Result<R, CnvErrors>;
}

impl CellBlocks for CsrCounts<'_> {
    fn n_cells(&self) -> usize {
        CsrCounts::n_cells(self)
    }

    fn n_genes(&self) -> usize {
        self.n_genes
    }

    fn with_block<R>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&CsrCounts<'_>) -> Result<R, CnvErrors>,
    ) -> Result<R, CnvErrors> {
        if lo > hi || hi > CsrCounts::n_cells(self) {
            return Err(CnvErrors::InvalidParameter {
                name: "block",
                value: format!("{lo}..{hi}"),
                expected: "a range within 0..n_cells",
            });
        }
        f(&self.rows(lo, hi))
    }
}

///////////////
// AlleleCsr //
///////////////

/// Cells x SNPs allele counts in CSR (SPEC 12.1): one index stream, two
/// value arrays. SNP indices refer to the [`crate::joint::SnpTable`], which
/// is in genomic order, so a row read left to right is in position order.
#[derive(Clone, Copy, Debug)]
pub struct AlleleCsr<'a> {
    /// Row offsets, length `n_cells + 1`
    pub indptr: &'a [u32],
    /// SNP index per nonzero, strictly increasing within a row, `< n_snps`
    pub indices: &'a [u32],
    /// Alt allele count per nonzero
    pub ad: &'a [u32],
    /// Total depth per nonzero, `>= ad`
    pub dp: &'a [u32],
    /// Number of SNPs (columns)
    pub n_snps: usize,
}

impl<'a> AlleleCsr<'a> {
    /// Validate and wrap a CSR allele count matrix.
    ///
    /// ### Params
    ///
    /// * `indptr` - Row offsets, length `n_cells + 1`, non-decreasing, from 0
    /// * `indices` - SNP index per nonzero, strictly increasing within a row
    /// * `ad` - Alt allele count per nonzero
    /// * `dp` - Depth per nonzero; an entry with `dp = 0` counts as absent
    /// * `n_snps` - Number of SNPs
    ///
    /// ### Returns
    ///
    /// The view, or [`CnvErrors::InvalidCounts`] / [`CnvErrors::ShapeMismatch`].
    pub fn new(
        indptr: &'a [u32],
        indices: &'a [u32],
        ad: &'a [u32],
        dp: &'a [u32],
        n_snps: usize,
    ) -> Result<Self, CnvErrors> {
        if indptr.is_empty() || indptr[0] != 0 {
            return Err(CnvErrors::InvalidCounts {
                what: "allele indptr must start at 0",
            });
        }
        if indptr.windows(2).any(|w| w[0] > w[1]) {
            return Err(CnvErrors::InvalidCounts {
                what: "allele indptr decreases",
            });
        }
        let nnz = *indptr.last().expect("non-empty") as usize;
        for (what, len) in [
            ("allele indices", indices.len()),
            ("ad", ad.len()),
            ("dp", dp.len()),
        ] {
            if len != nnz {
                return Err(CnvErrors::ShapeMismatch {
                    what,
                    expected: nnz,
                    got: len,
                });
            }
        }
        if indices.iter().any(|&j| j as usize >= n_snps) {
            return Err(CnvErrors::InvalidCounts {
                what: "SNP index out of range",
            });
        }
        if ad.iter().zip(dp).any(|(a, d)| a > d) {
            return Err(CnvErrors::InvalidCounts {
                what: "AD exceeds DP",
            });
        }
        let unsorted = indptr.par_windows(2).any(|w| {
            indices[w[0] as usize..w[1] as usize]
                .windows(2)
                .any(|p| p[0] >= p[1])
        });
        if unsorted {
            return Err(CnvErrors::InvalidCounts {
                what: "SNP indices not strictly increasing within a cell",
            });
        }
        Ok(Self {
            indptr,
            indices,
            ad,
            dp,
            n_snps,
        })
    }

    /// Number of cells.
    ///
    /// ### Returns
    ///
    /// Rows of the matrix.
    #[inline]
    pub fn n_cells(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Nonzeros of one cell.
    ///
    /// ### Params
    ///
    /// * `c` - Cell index
    ///
    /// ### Returns
    ///
    /// `(SNP indices, ad, dp)`, SNPs ascending.
    #[inline]
    pub fn row(&self, c: usize) -> (&'a [u32], &'a [u32], &'a [u32]) {
        let (lo, hi) = (self.indptr[c] as usize, self.indptr[c + 1] as usize);
        (&self.indices[lo..hi], &self.ad[lo..hi], &self.dp[lo..hi])
    }

    /// Per-SNP `(AD, DP)` sums over a set of cells, the pseudobulk of
    /// SPEC 12.2 step 1.
    ///
    /// Integer sums, so exact and independent of the thread count.
    ///
    /// ### Params
    ///
    /// * `cells` - Cells to sum over; `None` for all
    ///
    /// ### Returns
    ///
    /// `(ad, dp)` sums per SNP, or an error for an out-of-range cell.
    pub fn snp_sums(&self, cells: Option<&[u32]>) -> Result<(Vec<u64>, Vec<u64>), CnvErrors> {
        let n = self.n_snps;
        let zero = || (vec![0u64; n], vec![0u64; n]);
        let add = |mut acc: (Vec<u64>, Vec<u64>), c: usize| {
            let (idx, ad, dp) = self.row(c);
            for ((&j, &a), &d) in idx.iter().zip(ad).zip(dp) {
                acc.0[j as usize] += a as u64;
                acc.1[j as usize] += d as u64;
            }
            acc
        };
        let merge = |mut a: (Vec<u64>, Vec<u64>), b: (Vec<u64>, Vec<u64>)| {
            a.0.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
            a.1.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
            a
        };
        Ok(match cells {
            None => (0..self.n_cells())
                .into_par_iter()
                .fold(zero, add)
                .reduce(zero, merge),
            Some(cells) => {
                self.check_cells(cells)?;
                cells
                    .par_iter()
                    .fold(zero, |acc, &c| add(acc, c as usize))
                    .reduce(zero, merge)
            }
        })
    }

    /// Check that every cell index is in range.
    ///
    /// ### Params
    ///
    /// * `cells` - Cell indices
    ///
    /// ### Returns
    ///
    /// `Ok`, or [`CnvErrors::InvalidParameter`] naming the first bad index.
    pub(crate) fn check_cells(&self, cells: &[u32]) -> Result<(), CnvErrors> {
        match cells.iter().find(|&&c| c as usize >= self.n_cells()) {
            Some(&c) => Err(CnvErrors::InvalidParameter {
                name: "cells",
                value: c.to_string(),
                expected: "cell indices below n_cells of the allele counts",
            }),
            None => Ok(()),
        }
    }

    /// View of cells `lo..hi` without copying; row 0 of the view is cell `lo`.
    ///
    /// ### Params
    ///
    /// * `lo` - First cell
    /// * `hi` - One past the last cell, `<= n_cells`
    ///
    /// ### Returns
    ///
    /// The view; its `indptr` indexes the full `indices`, `ad` and `dp`.
    fn rows(&self, lo: usize, hi: usize) -> AlleleCsr<'a> {
        AlleleCsr {
            indptr: &self.indptr[lo..=hi],
            ..*self
        }
    }
}

//////////////////
// AlleleBlocks //
//////////////////

/// A source of allele counts read in contiguous cell blocks, the allele
/// counterpart of [`CellBlocks`] on the same cell axis (SPEC 10, 12.1).
pub trait AlleleBlocks: Sync {
    /// Number of cells.
    ///
    /// ### Returns
    ///
    /// The count.
    fn n_cells(&self) -> usize;

    /// Number of SNPs.
    ///
    /// ### Returns
    ///
    /// The count.
    fn n_snps(&self) -> usize;

    /// Run `f` on cells `lo..hi` as allele counts whose row 0 is cell `lo`.
    ///
    /// ### Params
    ///
    /// * `lo` - First cell
    /// * `hi` - One past the last cell, `<= n_cells`
    /// * `f` - Work on the block
    ///
    /// ### Returns
    ///
    /// `f`'s result, or a read error from the source.
    fn with_block<R>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&AlleleCsr<'_>) -> Result<R, CnvErrors>,
    ) -> Result<R, CnvErrors>;
}

impl AlleleBlocks for AlleleCsr<'_> {
    fn n_cells(&self) -> usize {
        AlleleCsr::n_cells(self)
    }

    fn n_snps(&self) -> usize {
        self.n_snps
    }

    fn with_block<R>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&AlleleCsr<'_>) -> Result<R, CnvErrors>,
    ) -> Result<R, CnvErrors> {
        if lo > hi || hi > AlleleCsr::n_cells(self) {
            return Err(CnvErrors::InvalidParameter {
                name: "block",
                value: format!("{lo}..{hi}"),
                expected: "a range within 0..n_cells",
            });
        }
        f(&self.rows(lo, hi))
    }
}

/////////////////
// GenomeOrder //
/////////////////

/// Genomic sort of the caller's genes (SPEC 1).
#[derive(Clone, Debug)]
pub struct GenomeOrder {
    /// Caller index of the `i`-th gene in genomic order
    pub perm: Vec<u32>,
    /// Genomic index of caller gene `g`; inverse of `perm`
    pub rank: Vec<u32>,
    /// Chromosome per gene, genomic order
    pub chrom: Vec<u32>,
    /// Start in bp per gene, genomic order
    pub start: Vec<u64>,
    /// End in bp per gene, genomic order
    pub end: Vec<u64>,
    /// `(chrom, lo, hi)`: genes `[lo, hi)` of each chromosome, ascending ids
    pub chrom_ranges: Vec<(u32, usize, usize)>,
}

impl GenomeOrder {
    /// Sort genes by chromosome id, then start, end and caller index.
    ///
    /// ### Params
    ///
    /// * `chrom` - Chromosome id per gene, caller order
    /// * `start` - Start in bp, caller order
    /// * `end` - End in bp, caller order, `>= start`
    ///
    /// ### Returns
    ///
    /// The order, or an error on mismatched lengths, no genes, more than
    /// `u32::MAX` genes or `end < start`.
    pub fn new(chrom: &[u32], start: &[u64], end: &[u64]) -> Result<Self, CnvErrors> {
        let n = chrom.len();
        for (what, len) in [("start", start.len()), ("end", end.len())] {
            if len != n {
                return Err(CnvErrors::ShapeMismatch {
                    what,
                    expected: n,
                    got: len,
                });
            }
        }
        if n == 0 {
            return Err(CnvErrors::EmptyInput { what: "genes" });
        }
        if n > u32::MAX as usize {
            return Err(CnvErrors::InvalidParameter {
                name: "n_genes",
                value: n.to_string(),
                expected: "at most u32::MAX genes",
            });
        }
        if let Some(g) = (0..n).find(|&g| end[g] < start[g]) {
            return Err(CnvErrors::InvalidGeneInterval {
                gene: g,
                start: start[g],
                end: end[g],
            });
        }
        let mut perm: Vec<u32> = (0..n as u32).collect();
        perm.sort_unstable_by_key(|&g| {
            let g = g as usize;
            (chrom[g], start[g], end[g], g)
        });
        let mut rank = vec![0u32; n];
        for (i, &g) in perm.iter().enumerate() {
            rank[g as usize] = i as u32;
        }
        let chrom: Vec<u32> = perm.iter().map(|&g| chrom[g as usize]).collect();
        let start = perm.iter().map(|&g| start[g as usize]).collect();
        let end = perm.iter().map(|&g| end[g as usize]).collect();
        let chrom_ranges = chrom_runs(&chrom)?
            .into_iter()
            .map(|(lo, hi)| (chrom[lo], lo, hi))
            .collect();
        Ok(Self {
            perm,
            rank,
            chrom,
            start,
            end,
            chrom_ranges,
        })
    }

    /// Number of genes.
    ///
    /// ### Returns
    ///
    /// Gene count.
    #[inline]
    pub fn n_genes(&self) -> usize {
        self.perm.len()
    }

    /// Reorder a caller-order per-gene vector into genomic order.
    ///
    /// ### Params
    ///
    /// * `x` - One value per gene, caller order
    ///
    /// ### Returns
    ///
    /// The values in genomic order, or a shape error.
    pub fn to_genomic<T: Copy>(&self, x: &[T]) -> Result<Vec<T>, CnvErrors> {
        if x.len() != self.n_genes() {
            return Err(CnvErrors::ShapeMismatch {
                what: "per-gene vector",
                expected: self.n_genes(),
                got: x.len(),
            });
        }
        Ok(self.perm.iter().map(|&g| x[g as usize]).collect())
    }

    /// Genes outside every exclusion interval (SPEC 1).
    ///
    /// A gene overlaps `(chrom, lo, hi)` iff `start < hi` and `end > lo`,
    /// numbat's MHC test (N/R/utils.R:147-149) with `lo = 28510120` and
    /// `hi = 33480577` on chromosome 6.
    ///
    /// ### Params
    ///
    /// * `exclude` - `(chrom, lo, hi)` intervals in bp
    ///
    /// ### Returns
    ///
    /// Per gene in genomic order, `true` if no interval overlaps it.
    pub fn allowed_mask(&self, exclude: &[(u32, u64, u64)]) -> Vec<bool> {
        (0..self.n_genes())
            .map(|i| {
                !exclude.iter().any(|&(c, lo, hi)| {
                    self.chrom[i] == c && self.start[i] < hi && self.end[i] > lo
                })
            })
            .collect()
    }
}

/// Contiguous gene ranges per chromosome.
///
/// ### Params
///
/// * `chrom` - Chromosome per gene
///
/// ### Returns
///
/// `[lo, hi)` per run of equal ids, or an error if a chromosome reappears
/// after another one (not genomic order).
pub(crate) fn chrom_runs(chrom: &[u32]) -> Result<Vec<(usize, usize)>, CnvErrors> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut lo = 0;
    for i in 1..=chrom.len() {
        if i == chrom.len() || chrom[i] != chrom[lo] {
            if runs.iter().any(|&(a, _)| chrom[a] == chrom[lo]) {
                return Err(CnvErrors::NotGenomicOrder {
                    what: "chromosome ids are not contiguous",
                });
            }
            runs.push((lo, i));
            lo = i;
        }
    }
    Ok(runs)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chrom_runs_rejects_non_contiguous() {
        assert_eq!(chrom_runs(&[1, 1, 2, 2, 2]).unwrap(), vec![(0, 2), (2, 5)]);
        assert!(chrom_runs(&[1, 2, 1]).is_err());
        assert!(chrom_runs(&[]).unwrap().is_empty());
    }

    #[test]
    fn test_genome_order_sorts_and_inverts() {
        let o = GenomeOrder::new(&[2, 1, 2, 1], &[50, 30, 10, 5], &[60, 40, 20, 9]).unwrap();
        assert_eq!(o.perm, vec![3, 1, 2, 0]);
        for (i, &g) in o.perm.iter().enumerate() {
            assert_eq!(o.rank[g as usize] as usize, i);
        }
        assert_eq!(o.chrom_ranges, vec![(1, 0, 2), (2, 2, 4)]);
        assert_eq!(o.to_genomic(&[0, 1, 2, 3]).unwrap(), vec![3, 1, 2, 0]);
        assert!(GenomeOrder::new(&[1], &[5], &[4]).is_err());
    }

    #[test]
    fn test_allowed_mask_open_overlap() {
        let o =
            GenomeOrder::new(&[6, 6, 6, 1], &[10, 100, 200, 100], &[100, 150, 300, 150]).unwrap();
        // genomic order: (1,100) (6,10) (6,100) (6,200); interval (6, 100, 200)
        assert_eq!(
            o.allowed_mask(&[(6, 100, 200)]),
            vec![true, true, false, true]
        );
    }

    #[test]
    fn test_csr_counts_validates_and_sums() {
        assert!(CsrCounts::new(&[0, 2], &[0, 3], &[1, 1], 3).is_err());
        assert!(CsrCounts::new(&[0, 2, 1], &[0, 1], &[1, 1], 3).is_err());
        let m = CsrCounts::new(&[0, 2, 3], &[0, 2, 2], &[1, 4, 5], 3).unwrap();
        assert_eq!(m.gene_sums(None).unwrap(), vec![1, 0, 9]);
        assert_eq!(m.gene_sums(Some(&[1])).unwrap(), vec![0, 0, 5]);
        assert!(m.gene_sums(Some(&[2])).is_err());
    }

    #[test]
    fn test_allele_csr_validates_and_blocks() {
        // unsorted row, ad > dp, index out of range
        assert!(AlleleCsr::new(&[0, 2], &[1, 0], &[0, 0], &[1, 1], 3).is_err());
        assert!(AlleleCsr::new(&[0, 1], &[0], &[2], &[1], 3).is_err());
        assert!(AlleleCsr::new(&[0, 1], &[3], &[0], &[1], 3).is_err());
        let m = AlleleCsr::new(&[0, 2, 3], &[0, 2, 2], &[1, 0, 3], &[2, 1, 4], 3).unwrap();
        let (ad, dp) = m.snp_sums(None).unwrap();
        assert_eq!((ad, dp), (vec![1, 0, 3], vec![2, 0, 5]));
        let row1 = m
            .with_block(1, 2, |b| {
                assert_eq!(AlleleBlocks::n_cells(b), 1);
                Ok(b.row(0).2.to_vec())
            })
            .unwrap();
        assert_eq!(row1, vec![4]);
        assert!(m.with_block(1, 3, |_| Ok(())).is_err());
    }

    #[test]
    fn test_csr_rejects_duplicate_gene_in_row() {
        let ok = CsrCounts::new(&[0, 3], &[2, 0, 1], &[1, 1, 1], 3);
        assert!(ok.is_ok());
        let dup = CsrCounts::new(&[0, 3], &[2, 0, 2], &[1, 1, 1], 3);
        assert!(matches!(dup, Err(CnvErrors::InvalidCounts { .. })));
    }
}
