//! Per-cell allele and joint posteriors (SPEC 12.9) and the clone posterior
//! with the allele term (SPEC 12.10).
//!
//! The allele side of one cell and segment is two integers, `M = sum major`
//! and `N = sum DP` after the 250 bp spacing filter; every allele quantity
//! is closed form in them. A cell block runs in two halves, so `run_cnv`
//! drives both through its block loop: [`allele_sums`] on an
//! [`crate::genome::AlleleBlocks`] block, then [`cell_posteriors_joint`] on
//! the matching counts block, which scores expression as SPEC 8 and
//! combines it with the sums. Consensus segments live on the
//! [`PositionAxis`]; [`segments_on_genes`] maps them to gene ranges for the
//! expression side, and the haplotypes carry the SNP side.

use rayon::prelude::*;

use crate::allele_segments::HaploCall;
use crate::errors::CnvErrors;
use crate::genome::{AlleleCsr, CsrCounts, GenomeOrder};
use crate::joint::{JointBulk, PositionAxis, SnpTable};
use crate::model::bbinom::ln_choose;
use crate::posterior::{
    COL_AMP, COL_DEL, COL_LOGBF, COL_LOH, CellPosteriors, GenotypeEvent, PRIOR_FLOOR,
    clone_genotypes, clone_ln_prior, effective_state, expression_pass, mean_entropy,
};
use crate::reference::Profiles;
use crate::segments::{PostState, Segment};
use crate::utils::lse::log_sum_exp;
use crate::utils::traits::{CnvFloat, narrow, wide};

////////////
// Consts //
////////////

/// A SNP at most this many bp after the previous listed SNP of the same
/// cell and chromosome is dropped (N/R/main.R:1504-1507).
pub const ALLELE_MIN_SNP_DIST: u64 = 250;

/// Major allele fraction of the balanced states `11`, `22`, `00`
/// (N/R/main.R:1527, 1536-1537).
const BAF_BALANCED: f64 = 0.5;

/// Major allele fraction of `10` and `20` (N/R/main.R:1528, 1530).
const BAF_LOH: f64 = 0.9;

/// Major allele fraction of `21` (N/R/main.R:1532).
const BAF_21: f64 = 0.66;

/// Major allele fraction of `31` (N/R/main.R:1534).
const BAF_31: f64 = 0.75;

/// Values stored per cell and segment in [`JointPosteriors::log_odds`].
pub const N_JOINT_COLS: usize = 8;

/// Column of the joint `logBF = Z_cnv - Z_n`.
pub const JCOL_LOGBF: usize = 0;

/// Column of the joint `Z_loh - Z_n`.
pub const JCOL_LOH: usize = 1;

/// Column of the joint `Z_del - Z_n`.
pub const JCOL_DEL: usize = 2;

/// Column of the joint `Z_amp - Z_n`.
pub const JCOL_AMP: usize = 3;

/// Column of the joint `Z_bamp - Z_n`.
pub const JCOL_BAMP: usize = 4;

/// Column of the joint `Z_bdel - Z_n`.
pub const JCOL_BDEL: usize = 5;

/// Column of the expression-only `Z_bamp - Z_n`, floored priors (SPEC 8.6);
/// [`CellPosteriors`] has no balanced columns.
pub const JCOL_X_BAMP: usize = 6;

/// Column of the expression-only `Z_bdel - Z_n`, floored priors.
pub const JCOL_X_BDEL: usize = 7;

//////////////////////
// Closed-form core //
//////////////////////

/// numbat's seven state loglikelihoods of one cell and segment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StateLiks {
    /// Neutral
    pub l11: f64,
    /// Copy-neutral LOH
    pub l20: f64,
    /// Deletion
    pub l10: f64,
    /// Single-copy gain
    pub l21: f64,
    /// Two-copy gain
    pub l31: f64,
    /// Balanced gain
    pub l22: f64,
    /// Balanced deletion
    pub l00: f64,
}

impl StateLiks {
    /// Expression loglikelihoods (SPEC 8.4): `l20 = l11`, `l22 = l31`.
    ///
    /// ### Params
    ///
    /// * `l` - `l(phi)` at `phi` in `{1, 0.5, 1.5, 2, 0.25}`
    ///
    /// ### Returns
    ///
    /// The seven states.
    pub fn expression(l: &[f64; 5]) -> Self {
        Self {
            l11: l[0],
            l20: l[0],
            l10: l[1],
            l21: l[2],
            l31: l[3],
            l22: l[3],
            l00: l[4],
        }
    }

    /// Allele loglikelihoods (SPEC 12.9 step 3, N/R/main.R:1524-1538):
    /// binomial in `major` out of `total`.
    ///
    /// ### Params
    ///
    /// * `major` - Major allele count `M`
    /// * `total` - Depth `N`, `>= major`
    ///
    /// ### Returns
    ///
    /// The seven states; `l22 = l00 = l11`, `l20 = l10`.
    pub fn allele(major: u32, total: u32) -> Self {
        let lb = |p: f64| {
            let (k, n) = (major as f64, total as f64);
            ln_choose(major, total) + k * p.ln() + (n - k) * (1.0 - p).ln()
        };
        let (l11, l10) = (lb(BAF_BALANCED), lb(BAF_LOH));
        Self {
            l11,
            l20: l10,
            l10,
            l21: lb(BAF_21),
            l31: lb(BAF_31),
            l22: l11,
            l00: l11,
        }
    }

    /// State-wise sum, the joint loglikelihood (`get_joint_post`,
    /// N/R/main.R:1586-1594).
    ///
    /// ### Params
    ///
    /// * `o` - Other side
    ///
    /// ### Returns
    ///
    /// The sum.
    fn add(self, o: Self) -> Self {
        Self {
            l11: self.l11 + o.l11,
            l20: self.l20 + o.l20,
            l10: self.l10 + o.l10,
            l21: self.l21 + o.l21,
            l31: self.l31 + o.l31,
            l22: self.l22 + o.l22,
            l00: self.l00 + o.l00,
        }
    }
}

/// numbat's `compute_posterior` of one cell and segment (SPEC 8.6,
/// N/R/main.R:1415-1442).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatePosterior {
    /// `l11 + ln(1/2)`
    pub z_n: f64,
    /// `l20 + ln(pi_loh / 2)`
    pub z_loh: f64,
    /// `l10 + ln(pi_del / 2)`
    pub z_del: f64,
    /// `LSE(l21, l31) + ln(pi_amp / 4)`
    pub z_amp: f64,
    /// `l22 + ln(pi_bamp / 2)`
    pub z_bamp: f64,
    /// `l00 + ln(pi_bdel / 2)`
    pub z_bdel: f64,
    /// `LSE` of all six
    pub z: f64,
    /// `LSE` of all but `z_n`
    pub z_cnv: f64,
}

impl StatePosterior {
    /// Combine loglikelihoods and priors.
    ///
    /// ### Params
    ///
    /// * `l` - State loglikelihoods
    /// * `prior` - `(loh, del, amp, bamp, bdel)`; a 0 drops the state
    ///
    /// ### Returns
    ///
    /// The posterior terms.
    pub fn new(l: &StateLiks, prior: &[f64; 5]) -> Self {
        let [p_loh, p_del, p_amp, p_bamp, p_bdel] = *prior;
        let z_amp = log_sum_exp(&[l.l21 + (p_amp / 4.0).ln(), l.l31 + (p_amp / 4.0).ln()]);
        let z_loh = l.l20 + (p_loh / 2.0).ln();
        let z_del = l.l10 + (p_del / 2.0).ln();
        let z_bamp = l.l22 + (p_bamp / 2.0).ln();
        let z_bdel = l.l00 + (p_bdel / 2.0).ln();
        let z_n = l.l11 + 0.5f64.ln();
        Self {
            z_n,
            z_loh,
            z_del,
            z_amp,
            z_bamp,
            z_bdel,
            z: log_sum_exp(&[z_n, z_loh, z_del, z_amp, z_bamp, z_bdel]),
            z_cnv: log_sum_exp(&[z_loh, z_del, z_amp, z_bamp, z_bdel]),
        }
    }

    /// `logBF = Z_cnv - Z_n`.
    ///
    /// ### Returns
    ///
    /// The log Bayes factor.
    pub fn log_bf(&self) -> f64 {
        self.z_cnv - self.z_n
    }

    /// `Z` of one state.
    ///
    /// ### Params
    ///
    /// * `s` - State
    ///
    /// ### Returns
    ///
    /// The state's term; `z_n` for `neu`.
    pub fn z_state(&self, s: PostState) -> f64 {
        match s {
            PostState::Neu => self.z_n,
            PostState::Loh => self.z_loh,
            PostState::Del => self.z_del,
            PostState::Amp => self.z_amp,
            PostState::Bamp => self.z_bamp,
            PostState::Bdel => self.z_bdel,
        }
    }

    /// Posterior probability of one state, `exp(Z_s - Z)`.
    ///
    /// ### Params
    ///
    /// * `s` - State
    ///
    /// ### Returns
    ///
    /// The probability.
    pub fn p(&self, s: PostState) -> f64 {
        (self.z_state(s) - self.z).exp()
    }

    /// `p_cnv = exp(Z_cnv - Z)`.
    ///
    /// ### Returns
    ///
    /// The probability of any CNV.
    pub fn p_cnv(&self) -> f64 {
        (self.z_cnv - self.z).exp()
    }

    /// Log-odds of a genotype event against neutral: `logBF` for a
    /// single-state segment, `Z_s - Z_n` for state `s` of a multi-state one
    /// (`expand_states`, N/R/main.R:1740-1780).
    ///
    /// ### Params
    ///
    /// * `state` - The event's state, `None` for a single-state segment
    ///
    /// ### Returns
    ///
    /// The log-odds.
    pub fn log_odds(&self, state: Option<PostState>) -> f64 {
        state.map_or(self.z_cnv, |s| self.z_state(s)) - self.z_n
    }
}

/// Joint posterior of one cell and segment (SPEC 12.9, `get_joint_post`,
/// N/R/main.R:1554-1613): a missing side contributes 0 to every state.
///
/// ### Params
///
/// * `l_x` - Expression loglikelihoods, `None` for an unfitted cell
/// * `l_y` - Allele loglikelihoods, `None` without SNPs in the segment
/// * `prior` - Unfloored priors `(loh, del, amp, bamp, bdel)`
///
/// ### Returns
///
/// The posterior, `None` if both sides are missing (numbat has no row).
pub fn joint_posterior(
    l_x: Option<StateLiks>,
    l_y: Option<StateLiks>,
    prior: &[f64; 5],
) -> Option<StatePosterior> {
    if l_x.is_none() && l_y.is_none() {
        return None;
    }
    let l = l_x.unwrap_or_default().add(l_y.unwrap_or_default());
    Some(StatePosterior::new(&l, prior))
}

/// Logistic function, numbat's `1 / (1 + exp(-x))`.
///
/// ### Params
///
/// * `x` - Log-odds
///
/// ### Returns
///
/// The probability.
#[inline]
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Priors of the non-neutral consensus segments, unfloored.
///
/// ### Params
///
/// * `consensus` - Consensus segments
/// * `segs` - Indices of the non-neutral ones
///
/// ### Returns
///
/// `(loh, del, amp, bamp, bdel)` per segment column.
fn segment_priors(consensus: &[Segment], segs: &[usize]) -> Vec<[f64; 5]> {
    segs.iter()
        .map(|&i| {
            let r = consensus[i]
                .retest
                .expect("non-neutral segments are retested");
            [r.p_loh, r.p_del, r.p_amp, r.p_bamp, r.p_bdel]
        })
        .collect()
}

/// Indices of the non-neutral consensus segments, the posterior columns.
///
/// ### Params
///
/// * `consensus` - Consensus segments
///
/// ### Returns
///
/// The indices, ascending, as [`CellPosteriors::segs`].
fn posterior_segs(consensus: &[Segment]) -> Vec<usize> {
    (0..consensus.len())
        .filter(|&i| effective_state(&consensus[i]) != PostState::Neu)
        .collect()
}

//////////////////
// Axis mapping //
//////////////////

/// Consensus segments with `lo`/`hi` mapped from the position axis to
/// global gene indices: the genes whose axis index lies in `[lo, hi)`.
///
/// Axis indices of the genes increase with the gene index, so the map
/// keeps overlap and order. Without SNPs it is the identity. Use the result
/// for [`crate::posterior::posterior_use_loh`] too.
///
/// ### Params
///
/// * `consensus` - Segments on the axis
/// * `axis` - The position axis
///
/// ### Returns
///
/// The segments on gene indices, everything else unchanged.
pub fn segments_on_genes(consensus: &[Segment], axis: &PositionAxis) -> Vec<Segment> {
    let g = &axis.of_gene;
    consensus
        .iter()
        .map(|s| Segment {
            lo: g.partition_point(|&a| a < s.lo) as u32,
            hi: g.partition_point(|&a| a < s.hi) as u32,
            ..*s
        })
        .collect()
}

////////////////
// Haplotypes //
////////////////

/// Per-SNP haplotype of the non-neutral consensus segments (SPEC 12.9,
/// `get_haplotype_post`, N/R/main.R:1451-1478).
#[derive(Clone, Debug)]
pub struct Haplotypes {
    /// Consensus index of each segment column: the non-neutral segments in
    /// consensus order, as [`CellPosteriors::segs`]
    pub segs: Vec<usize>,
    /// Per SNP of the table, its segment column; `None` without a haplotype
    pub col: Vec<Option<u32>>,
    /// Per SNP, whether the alt allele is on the major haplotype; only
    /// meaningful where `col` is set
    pub alt_major: Vec<bool>,
}

/// A bulk that won consensus segments: its joint sequence and the
/// [`crate::allele_segments::classify_alleles`] calls per row.
pub type WinnerBulk<'a, T> = (&'a JointBulk<T>, &'a [Option<HaploCall>]);

/// Haplotypes from the bulks that won the consensus segments (SPEC 12.9).
///
/// For each non-neutral consensus segment, the SNPs of its winning bulk
/// (`Segment::bulk`) on axis rows in `[lo, hi)` that `classify_alleles`
/// called. Only that bulk's SNPs. A SNP claimed by two segments stays with
/// the first. numbat's SNPs with an `NA` call (segments with one SNP in the
/// winning bulk) would turn the cell's sums into `NA`; here they have no
/// haplotype.
///
/// ### Params
///
/// * `n_snps` - Rows of the SNP table
/// * `consensus` - Consensus segments on the axis, with retest
/// * `bulks` - Indexed by bulk id: the bulk's joint sequence and its
///   [`crate::allele_segments::classify_alleles`] calls on its consensus
///   retest; `None` for bulks that win nothing
///
/// ### Returns
///
/// The haplotypes, or an error if a winner is missing or inconsistent.
pub fn haplotypes<T: CnvFloat>(
    n_snps: usize,
    consensus: &[Segment],
    bulks: &[Option<WinnerBulk<'_, T>>],
) -> Result<Haplotypes, CnvErrors> {
    let segs = posterior_segs(consensus);
    let mut col = vec![None; n_snps];
    let mut alt_major = vec![false; n_snps];
    for (j, &s) in segs.iter().enumerate() {
        let seg = &consensus[s];
        let Some((bulk, calls)) = seg
            .bulk
            .and_then(|b| bulks.get(b as usize).copied().flatten())
        else {
            return Err(CnvErrors::InvalidParameter {
                name: "bulks",
                value: format!("consensus segment {s}, bulk {:?}", seg.bulk),
                expected: "the winning bulk of every non-neutral consensus segment",
            });
        };
        if calls.len() != bulk.len() {
            return Err(CnvErrors::ShapeMismatch {
                what: "haplotype calls",
                expected: bulk.len(),
                got: calls.len(),
            });
        }
        let lo = bulk.axis.partition_point(|&a| a < seg.lo);
        let hi = bulk.axis.partition_point(|&a| a < seg.hi);
        for i in lo..hi {
            let (Some(call), Some(k)) = (calls[i], bulk.snp[i]) else {
                continue;
            };
            let k = k as usize;
            if k >= n_snps {
                return Err(CnvErrors::InvalidParameter {
                    name: "snp",
                    value: k.to_string(),
                    expected: "an index into the SNP table",
                });
            }
            if col[k].is_none() {
                col[k] = Some(j as u32);
                alt_major[k] = call.alt_major;
            }
        }
    }
    Ok(Haplotypes {
        segs,
        col,
        alt_major,
    })
}

/////////////////
// Allele sums //
/////////////////

/// Per-cell allele sums over the segment columns (SPEC 12.9 steps 1-3).
#[derive(Clone, Debug)]
pub struct AlleleSums {
    /// Cell index per row, as passed
    pub cells: Vec<u32>,
    /// Consensus index per column, as [`Haplotypes::segs`]
    pub segs: Vec<usize>,
    /// `cells x segs` major allele count `M`, row-major
    pub major: Vec<u32>,
    /// `cells x segs` depth `N`, row-major; 0 means no SNP
    pub total: Vec<u32>,
}

/// Allele sums of a block of cells (SPEC 12.9 steps 1-3, `get_allele_post`,
/// N/R/main.R:1486-1546).
///
/// Per cell, over its SNPs with a haplotype in position order: `major = ad`
/// if the alt allele is major, else `dp - ad`; within a chromosome a SNP at
/// most [`ALLELE_MIN_SNP_DIST`] bp after the previous one in that list,
/// kept or not, is dropped; the rest sum into `M` and `N` per segment.
/// Entries with `dp = 0` are absent. Rayon over cells; integer sums, so
/// deterministic.
///
/// ### Params
///
/// * `alleles` - Allele counts; `cells` index its rows
/// * `snps` - The SNP table
/// * `haplo` - Haplotypes on that table
/// * `cells` - Cells to sum
///
/// ### Returns
///
/// The sums, or an input error.
pub fn allele_sums(
    alleles: &AlleleCsr,
    snps: &SnpTable,
    haplo: &Haplotypes,
    cells: &[u32],
) -> Result<AlleleSums, CnvErrors> {
    snps.check()?;
    for (what, len) in [
        ("allele counts SNPs", alleles.n_snps),
        ("haplotype col", haplo.col.len()),
        ("haplotype alt_major", haplo.alt_major.len()),
    ] {
        if len != snps.len() {
            return Err(CnvErrors::ShapeMismatch {
                what,
                expected: snps.len(),
                got: len,
            });
        }
    }
    alleles.check_cells(cells)?;
    let n_seg = haplo.segs.len();
    let mut major = vec![0u32; cells.len() * n_seg];
    let mut total = vec![0u32; cells.len() * n_seg];
    if n_seg > 0 {
        major
            .par_chunks_exact_mut(n_seg)
            .zip(total.par_chunks_exact_mut(n_seg))
            .zip(cells.par_iter())
            .try_for_each(|((m, n), &c)| {
                let (idx, ad, dp) = alleles.row(c as usize);
                let mut prev: Option<(u32, u64)> = None;
                for k in 0..idx.len() {
                    let j = idx[k] as usize;
                    let Some(col) = haplo.col[j].filter(|_| dp[k] > 0) else {
                        continue;
                    };
                    let (chrom, pos) = (snps.chrom[j], snps.pos[j]);
                    let close =
                        prev.is_some_and(|(pc, pp)| pc == chrom && pos - pp <= ALLELE_MIN_SNP_DIST);
                    prev = Some((chrom, pos));
                    if close {
                        continue;
                    }
                    let maj = if haplo.alt_major[j] {
                        ad[k]
                    } else {
                        dp[k] - ad[k]
                    };
                    let col = col as usize;
                    match (m[col].checked_add(maj), n[col].checked_add(dp[k])) {
                        (Some(a), Some(b)) => (m[col], n[col]) = (a, b),
                        _ => {
                            return Err(CnvErrors::InvalidCounts {
                                what: "allele depth of a cell in one segment exceeds u32",
                            });
                        }
                    }
                }
                Ok(())
            })?;
    }
    Ok(AlleleSums {
        cells: cells.to_vec(),
        segs: haplo.segs.clone(),
        major,
        total,
    })
}

/////////////////////
// JointPosteriors //
/////////////////////

/// Per-cell allele and joint posteriors over the non-neutral consensus
/// segments (SPEC 12.9). Rows and columns as the [`CellPosteriors`] of the
/// same pass.
///
/// Stored: the allele sums, which give every allele-only quantity in closed
/// form ([`JointPosteriors::allele`]), and per cell and segment the joint
/// log-odds against neutral plus the expression `bamp`/`bdel` log-odds the
/// clone posterior needs for multi-state segments.
#[derive(Clone, Debug)]
pub struct JointPosteriors<T: CnvFloat> {
    /// Caller cell index per row
    pub cells: Vec<u32>,
    /// Consensus index of each non-neutral segment (columns)
    pub segs: Vec<usize>,
    /// Unfloored priors `(loh, del, amp, bamp, bdel)` per column
    pub priors: Vec<[f64; 5]>,
    /// `cells x segs` major allele count `M`
    pub major: Vec<u32>,
    /// `cells x segs` depth `N`; 0 means no SNP
    pub total: Vec<u32>,
    /// `cells x segs x N_JOINT_COLS`, columns `JCOL_*`; all `NaN` for a
    /// cell with neither a fitted baseline nor SNPs in the segment, the two
    /// expression columns `NaN` for an unfitted cell
    pub log_odds: Vec<T>,
}

impl<T: CnvFloat> JointPosteriors<T> {
    /// Stored values of one cell and segment column.
    ///
    /// ### Params
    ///
    /// * `row` - Cell row
    /// * `col` - Segment column
    ///
    /// ### Returns
    ///
    /// The `N_JOINT_COLS` values.
    #[inline]
    pub fn at(&self, row: usize, col: usize) -> &[T] {
        let i = (row * self.segs.len() + col) * N_JOINT_COLS;
        &self.log_odds[i..i + N_JOINT_COLS]
    }

    /// Joint `p_cnv = 1 / (1 + exp(-logBF))`.
    ///
    /// ### Params
    ///
    /// * `row` - Cell row
    /// * `col` - Segment column
    ///
    /// ### Returns
    ///
    /// `p_cnv`, `NaN` without data.
    #[inline]
    pub fn p_cnv(&self, row: usize, col: usize) -> f64 {
        logistic(wide(self.at(row, col)[JCOL_LOGBF]))
    }

    /// Joint posterior of one state, the `p_cnv` of a multi-state segment's
    /// expanded row (SPEC 8.8 on 12.9).
    ///
    /// ### Params
    ///
    /// * `row` - Cell row
    /// * `col` - Segment column
    /// * `state` - State; `neu` gives `p_neu`
    ///
    /// ### Returns
    ///
    /// `exp(Z_state - Z)`, `NaN` without data.
    pub fn p_state(&self, row: usize, col: usize, state: PostState) -> f64 {
        let o = self.at(row, col);
        let bf = wide(o[JCOL_LOGBF]);
        if bf.is_nan() {
            return f64::NAN;
        }
        // Z - Z_n = ln(1 + exp(logBF))
        let z = log_sum_exp(&[0.0, bf]);
        let lo = match state {
            PostState::Neu => 0.0,
            PostState::Loh => wide(o[JCOL_LOH]),
            PostState::Del => wide(o[JCOL_DEL]),
            PostState::Amp => wide(o[JCOL_AMP]),
            PostState::Bamp => wide(o[JCOL_BAMP]),
            PostState::Bdel => wide(o[JCOL_BDEL]),
        };
        (lo - z).exp()
    }

    /// Allele-only posterior (SPEC 12.9 steps 3-4), unfloored priors.
    ///
    /// ### Params
    ///
    /// * `row` - Cell row
    /// * `col` - Segment column
    ///
    /// ### Returns
    ///
    /// The posterior, `None` without SNPs.
    pub fn allele(&self, row: usize, col: usize) -> Option<StatePosterior> {
        let i = row * self.segs.len() + col;
        (self.total[i] > 0).then(|| {
            StatePosterior::new(
                &StateLiks::allele(self.major[i], self.total[i]),
                &self.priors[col],
            )
        })
    }

    /// `p_cnv_y = 1 / (1 + exp(-logBF_y))`, 0.5 without SNPs (numbat's
    /// missing side, N/R/main.R:1575, 1597-1598).
    ///
    /// ### Params
    ///
    /// * `row` - Cell row
    /// * `col` - Segment column
    ///
    /// ### Returns
    ///
    /// The probability.
    pub fn p_cnv_y(&self, row: usize, col: usize) -> f64 {
        logistic(self.allele(row, col).map_or(0.0, |z| z.log_bf()))
    }

    /// `p_cnv_x = 1 / (1 + exp(-logBF_x))` from the expression posterior
    /// (floored priors), 0.5 for an unfitted cell.
    ///
    /// ### Params
    ///
    /// * `expr` - The [`CellPosteriors`] of the same pass
    /// * `row` - Cell row
    /// * `col` - Segment column
    ///
    /// ### Returns
    ///
    /// The probability.
    pub fn p_cnv_x(&self, expr: &CellPosteriors, row: usize, col: usize) -> f64 {
        let b = expr.at(row, col)[COL_LOGBF] as f64;
        logistic(if b.is_nan() { 0.0 } else { b })
    }

    /// Mean binary entropy of the joint `p_cnv` per segment (SPEC 12.9,
    /// N/R/main.R:465-470), over cells with data.
    ///
    /// ### Returns
    ///
    /// Entropy in bits per segment column.
    pub fn entropy(&self) -> Vec<f64> {
        mean_entropy(self.cells.len(), self.segs.len(), |c, s| self.p_cnv(c, s))
    }
}

/// Per-cell expression, allele and joint posteriors (SPEC 8, 12.9).
///
/// Scores expression exactly as [`crate::posterior::cell_posteriors`] on
/// the consensus mapped to genes, then per segment combines the cell's
/// expression loglikelihoods with its allele sums under the unfloored
/// priors. With all `N = 0` the [`CellPosteriors`] is bit-identical to
/// tier 0 and the joint side is expression with unfloored priors.
///
/// ### Params
///
/// * `counts` - Count matrix block, caller gene order
/// * `order` - Genomic order of the genes
/// * `profiles` - Reference profiles, genomic order
/// * `cells` - Cells to score, rows of `counts`
/// * `refs` - Reference profile per entry of `cells`
/// * `consensus` - Consensus segments on the axis, with retest and
///   (multi-state) priors
/// * `axis` - The position axis
/// * `use_loh` - [`crate::posterior::posterior_use_loh`] of
///   [`segments_on_genes`]
/// * `sums` - [`allele_sums`] of the same cells
///
/// ### Returns
///
/// `(expression posteriors, allele and joint posteriors)`, or an input
/// error.
#[allow(clippy::too_many_arguments)]
pub fn cell_posteriors_joint<T: CnvFloat>(
    counts: &CsrCounts,
    order: &GenomeOrder,
    profiles: &Profiles,
    cells: &[u32],
    refs: &[u32],
    consensus: &[Segment],
    axis: &PositionAxis,
    use_loh: bool,
    sums: &AlleleSums,
) -> Result<(CellPosteriors, JointPosteriors<T>), CnvErrors> {
    if axis.of_gene.len() != order.n_genes() {
        return Err(CnvErrors::ShapeMismatch {
            what: "axis genes",
            expected: order.n_genes(),
            got: axis.of_gene.len(),
        });
    }
    let segs = posterior_segs(consensus);
    if sums.cells != cells || sums.segs != segs {
        return Err(CnvErrors::InvalidParameter {
            name: "sums",
            value: "other cells or segments".into(),
            expected: "allele sums of the same cells and consensus",
        });
    }
    let n_seg = segs.len();
    let priors = segment_priors(consensus, &segs);
    let floored: Vec<[f64; 5]> = priors
        .iter()
        .map(|p| p.map(|v| if v < PRIOR_FLOOR { 0.0 } else { v }))
        .collect();
    let genes = segments_on_genes(consensus, axis);
    let hook = |row: usize, ls: Option<&[[f64; 5]]>, out: &mut [T]| {
        for s in 0..n_seg {
            let i = row * n_seg + s;
            let l_x = ls.map(|l| StateLiks::expression(&l[s]));
            let l_y = (sums.total[i] > 0).then(|| StateLiks::allele(sums.major[i], sums.total[i]));
            let o = &mut out[s * N_JOINT_COLS..(s + 1) * N_JOINT_COLS];
            if let Some(z) = joint_posterior(l_x, l_y, &priors[s]) {
                o[JCOL_LOGBF] = narrow(z.log_bf());
                for (c, st) in [
                    (JCOL_LOH, PostState::Loh),
                    (JCOL_DEL, PostState::Del),
                    (JCOL_AMP, PostState::Amp),
                    (JCOL_BAMP, PostState::Bamp),
                    (JCOL_BDEL, PostState::Bdel),
                ] {
                    o[c] = narrow(z.log_odds(Some(st)));
                }
            }
            if let Some(l_x) = l_x {
                let z = StatePosterior::new(&l_x, &floored[s]);
                o[JCOL_X_BAMP] = narrow(z.log_odds(Some(PostState::Bamp)));
                o[JCOL_X_BDEL] = narrow(z.log_odds(Some(PostState::Bdel)));
            }
        }
    };
    let (post, log_odds) = expression_pass(
        counts,
        order,
        profiles,
        cells,
        refs,
        &genes,
        use_loh,
        n_seg * N_JOINT_COLS,
        narrow::<T>(f64::NAN),
        hook,
    )?;
    Ok((
        post,
        JointPosteriors {
            cells: cells.to_vec(),
            segs,
            priors,
            major: sums.major.clone(),
            total: sums.total.clone(),
            log_odds,
        },
    ))
}

/////////////////////
// Clone posterior //
/////////////////////

/// Clone assignment per cell with the allele term (SPEC 12.10).
#[derive(Clone, Debug)]
pub struct ClonePosteriorJoint<T: CnvFloat> {
    /// Genotypes; index 0 is the normal (empty) genotype
    pub genotypes: Vec<Vec<GenotypeEvent>>,
    /// `cells x genotypes` joint posterior, row-major
    pub prob: Vec<T>,
    /// `cells x genotypes` expression-only posterior
    pub prob_x: Vec<T>,
    /// `cells x genotypes` allele-only posterior
    pub prob_y: Vec<T>,
    /// Most probable genotype per cell (joint)
    pub clone: Vec<u32>,
    /// Joint posterior summed over the tumour genotypes
    pub p_cnv: Vec<T>,
    /// Expression posterior summed over the tumour genotypes
    pub p_cnv_x: Vec<T>,
    /// Allele posterior summed over the tumour genotypes
    pub p_cnv_y: Vec<T>,
}

/// Tree-free clone posterior with the allele term (SPEC 12.10, D8;
/// `get_clone_post`, N/R/main.R:1022-1109).
///
/// Score of genotype `k`: `ln prior_k + l_x + l_y`, each side the sum of
/// its genotype events' log-odds against neutral; `Z_n` sums are equal for
/// every genotype and cancel. Expression log-odds come from SPEC 8 (floored
/// priors), allele ones from 12.9 (unfloored). A missing side counts 0, as
/// numbat's `NA -> 0`. Every non-normal genotype is tumour. A cell with
/// neither a fitted baseline nor any SNP gets `NaN` and clone 0.
///
/// ### Params
///
/// * `post` - Expression posteriors
/// * `joint` - Allele and joint posteriors of the same pass
/// * `genotypes` - Non-empty genotypes; duplicates and an empty one are
///   dropped, the normal genotype is added at index 0
///
/// ### Returns
///
/// The clone posterior, or an error on mismatched inputs.
pub fn clone_posterior_joint<T: CnvFloat>(
    post: &CellPosteriors,
    joint: &JointPosteriors<T>,
    genotypes: &[Vec<GenotypeEvent>],
) -> Result<ClonePosteriorJoint<T>, CnvErrors> {
    if post.cells != joint.cells || post.segs != joint.segs {
        return Err(CnvErrors::InvalidParameter {
            name: "joint",
            value: "other cells or segments".into(),
            expected: "joint posteriors of the same pass as post",
        });
    }
    let n_seg = joint.segs.len();
    if let Some(e) = genotypes.iter().flatten().find(|e| e.col >= n_seg) {
        return Err(CnvErrors::InvalidParameter {
            name: "genotypes",
            value: e.col.to_string(),
            expected: "segment columns below the number of posterior segments",
        });
    }
    let x = |c: usize, e: &GenotypeEvent| {
        let v = match e.state {
            None => post.at(c, e.col)[COL_LOGBF] as f64,
            Some(PostState::Loh) => post.at(c, e.col)[COL_LOH] as f64,
            Some(PostState::Del) => post.at(c, e.col)[COL_DEL] as f64,
            Some(PostState::Amp) => post.at(c, e.col)[COL_AMP] as f64,
            Some(PostState::Bamp) => wide(joint.at(c, e.col)[JCOL_X_BAMP]),
            Some(PostState::Bdel) => wide(joint.at(c, e.col)[JCOL_X_BDEL]),
            Some(PostState::Neu) => 0.0,
        };
        (!v.is_nan()).then_some(v)
    };
    let y = |c: usize, e: &GenotypeEvent| joint.allele(c, e.col).map(|z| z.log_odds(e.state));
    let valid = |c: usize| {
        !post.mu[c].is_nan()
            || joint.total[c * n_seg..(c + 1) * n_seg]
                .iter()
                .any(|&n| n > 0)
    };
    Ok(clone_kernel(
        post.cells.len(),
        clone_genotypes(genotypes),
        x,
        y,
        valid,
    ))
}

/// Per-cell softmax of the clone scores (SPEC 12.10).
///
/// ### Params
///
/// * `n_cells` - Rows
/// * `gts` - Genotypes, normal first
/// * `x` - Expression log-odds of a cell and event, `None` if missing
/// * `y` - Allele log-odds of a cell and event, `None` if missing
/// * `valid` - Whether a cell has any data
///
/// ### Returns
///
/// The clone posterior.
fn clone_kernel<T: CnvFloat>(
    n_cells: usize,
    gts: Vec<Vec<GenotypeEvent>>,
    x: impl Fn(usize, &GenotypeEvent) -> Option<f64> + Sync,
    y: impl Fn(usize, &GenotypeEvent) -> Option<f64> + Sync,
    valid: impl Fn(usize) -> bool + Sync,
) -> ClonePosteriorJoint<T> {
    let k = gts.len();
    let ln_prior = clone_ln_prior(k);
    let nan = narrow::<T>(f64::NAN);
    let mut prob = vec![nan; n_cells * k];
    let mut prob_x = vec![nan; n_cells * k];
    let mut prob_y = vec![nan; n_cells * k];
    let softmax = |z: &[f64], out: &mut [T]| {
        let tot = log_sum_exp(z);
        let mut p_cnv = 0.0;
        for (i, (o, v)) in out.iter_mut().zip(z).enumerate() {
            let p = (v - tot).exp();
            *o = narrow(p);
            if i > 0 {
                p_cnv += p;
            }
        }
        p_cnv
    };
    let per_cell: Vec<(u32, [f64; 3])> = prob
        .par_chunks_exact_mut(k)
        .zip(prob_x.par_chunks_exact_mut(k))
        .zip(prob_y.par_chunks_exact_mut(k))
        .enumerate()
        .map(|(c, ((p, px), py))| {
            if !valid(c) {
                return (0, [f64::NAN; 3]);
            }
            let mut z = Vec::with_capacity(k);
            let mut zx = Vec::with_capacity(k);
            let mut zy = Vec::with_capacity(k);
            for (g, lp) in gts.iter().zip(&ln_prior) {
                let sx: f64 = g.iter().map(|e| x(c, e).unwrap_or(0.0)).sum();
                let sy: f64 = g.iter().map(|e| y(c, e).unwrap_or(0.0)).sum();
                z.push(lp + sx + sy);
                zx.push(lp + sx);
                zy.push(lp + sy);
            }
            let mut arg = 0;
            for i in 1..k {
                if z[i] > z[arg] {
                    arg = i;
                }
            }
            (
                arg as u32,
                [softmax(&z, p), softmax(&zx, px), softmax(&zy, py)],
            )
        })
        .collect();
    let mut out = ClonePosteriorJoint {
        genotypes: gts,
        prob,
        prob_x,
        prob_y,
        clone: Vec::with_capacity(n_cells),
        p_cnv: Vec::with_capacity(n_cells),
        p_cnv_x: Vec::with_capacity(n_cells),
        p_cnv_y: Vec::with_capacity(n_cells),
    };
    for (arg, [a, b, c]) in per_cell {
        out.clone.push(arg);
        out.p_cnv.push(narrow(a));
        out.p_cnv_x.push(narrow(b));
        out.p_cnv_y.push(narrow(c));
    }
    out
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmm::CnState;
    use crate::reference::tests::read_tsv;
    use crate::segments::{Genome, Retest};
    use std::collections::HashMap;

    /// Parse an R number.
    fn num(s: &str) -> f64 {
        match s {
            "NA" => f64::NAN,
            "Inf" => f64::INFINITY,
            "-Inf" => f64::NEG_INFINITY,
            _ => s.parse().unwrap(),
        }
    }

    /// Relative difference; exact equality (also of infinities) is 0.
    fn rel(got: f64, want: f64) -> f64 {
        if got == want {
            0.0
        } else {
            (got - want).abs() / want.abs()
        }
    }

    /// The fixture inputs: SNP table, haplotypes, allele counts, priors.
    struct Fx {
        /// SNP positions
        pos: Vec<u64>,
        /// SNP chromosomes
        chrom: Vec<u32>,
        /// SNP cM, unused
        cm: Vec<f64>,
        /// SNP phase, unused
        hap1: Vec<bool>,
        /// SNP genes, unused
        gene: Vec<Option<u32>>,
        /// Haplotypes
        haplo: Haplotypes,
        /// Allele CSR offsets
        indptr: Vec<u32>,
        /// Allele CSR SNP indices
        indices: Vec<u32>,
        /// Alt counts
        ad: Vec<u32>,
        /// Depths
        dp: Vec<u32>,
        /// Unfloored priors per segment column
        priors: Vec<[f64; 5]>,
    }

    /// Load the `apost_*` inputs (reference/allele_posterior.R).
    fn fixture() -> Fx {
        let snps = read_tsv("apost_snps.tsv");
        let n = snps.len();
        let pos: Vec<u64> = snps.iter().map(|r| r[0].parse().unwrap()).collect();
        let col: Vec<Option<u32>> = snps
            .iter()
            .map(|r| r[1].parse::<i64>().unwrap())
            .map(|s| (s >= 0).then_some(s as u32))
            .collect();
        let alt_major: Vec<bool> = snps.iter().map(|r| r[2] == "1").collect();
        let (mut indptr, mut indices, mut ad, mut dp) = (vec![0u32], vec![], vec![], vec![]);
        for r in read_tsv("apost_counts.tsv") {
            let c: usize = r[0].parse().unwrap();
            while indptr.len() <= c {
                indptr.push(indices.len() as u32);
            }
            indices.push(r[1].parse().unwrap());
            ad.push(r[2].parse().unwrap());
            dp.push(r[3].parse().unwrap());
        }
        indptr.push(indices.len() as u32);
        let priors = read_tsv("apost_segs.tsv")
            .iter()
            .map(|r| [num(&r[1]), num(&r[2]), num(&r[3]), num(&r[4]), num(&r[5])])
            .collect();
        Fx {
            pos,
            chrom: vec![5; n],
            cm: vec![0.0; n],
            hap1: vec![false; n],
            gene: vec![None; n],
            haplo: Haplotypes {
                segs: vec![1, 2, 3],
                col,
                alt_major,
            },
            indptr,
            indices,
            ad,
            dp,
            priors,
        }
    }

    /// Allele sums of all fixture cells.
    fn fixture_sums(fx: &Fx) -> AlleleSums {
        let snps = SnpTable {
            chrom: &fx.chrom,
            pos: &fx.pos,
            cm: &fx.cm,
            alt_on_hap1: &fx.hap1,
            gene: &fx.gene,
        };
        let a = AlleleCsr::new(&fx.indptr, &fx.indices, &fx.ad, &fx.dp, fx.pos.len()).unwrap();
        let cells: Vec<u32> = (0..a.n_cells() as u32).collect();
        allele_sums(&a, &snps, &fx.haplo, &cells).unwrap()
    }

    /// Largest relative error against the fixture's `zcols` from column
    /// `i`: z_n, z_cnv, z, logbf, p_neu, p_loh, p_del, p_amp, p_bamp,
    /// p_bdel, p_cnv.
    fn zcols_err(z: &StatePosterior, r: &[String], i: usize) -> f64 {
        let got = [
            z.z_n,
            z.z_cnv,
            z.z,
            z.log_bf(),
            z.p(PostState::Neu),
            z.p(PostState::Loh),
            z.p(PostState::Del),
            z.p(PostState::Amp),
            z.p(PostState::Bamp),
            z.p(PostState::Bdel),
            z.p_cnv(),
        ];
        got.iter()
            .enumerate()
            .map(|(k, &g)| rel(g, num(&r[i + k])))
            .fold(0.0, f64::max)
    }

    /// Expression loglikelihoods of the fixture per `(cell, seg)`.
    fn exp_liks() -> HashMap<(usize, usize), StateLiks> {
        read_tsv("apost_exp.tsv")
            .iter()
            .map(|r| {
                let l = [num(&r[2]), num(&r[3]), num(&r[4]), num(&r[5]), num(&r[6])];
                (
                    (r[0].parse().unwrap(), r[1].parse().unwrap()),
                    StateLiks::expression(&l),
                )
            })
            .collect()
    }

    /// Floor priors as SPEC 8.5.
    fn floor(p: &[f64; 5]) -> [f64; 5] {
        p.map(|v| if v < PRIOR_FLOOR { 0.0 } else { v })
    }

    #[test]
    fn test_allele_post_matches_numbat() {
        let fx = fixture();
        let sums = fixture_sums(&fx);
        let n_seg = 3;
        let want = read_tsv("apost_allele.tsv");
        let mut seen = vec![false; sums.total.len()];
        let mut max_err = 0.0f64;
        for r in &want {
            let (c, s): (usize, usize) = (r[0].parse().unwrap(), r[1].parse().unwrap());
            let i = c * n_seg + s;
            seen[i] = true;
            assert_eq!(
                sums.major[i],
                r[2].parse::<u32>().unwrap(),
                "M cell {c} seg {s}"
            );
            assert_eq!(
                sums.total[i],
                r[3].parse::<u32>().unwrap(),
                "N cell {c} seg {s}"
            );
            let l = StateLiks::allele(sums.major[i], sums.total[i]);
            for (k, g) in [l.l11, l.l10, l.l21, l.l31].into_iter().enumerate() {
                max_err = max_err.max(rel(g, num(&r[4 + k])));
            }
            let z = StatePosterior::new(&l, &fx.priors[s]);
            max_err = max_err.max(zcols_err(&z, r, 8));
        }
        // a cell numbat has no row for has no SNP left after the filter
        for (i, s) in seen.iter().enumerate() {
            if !s {
                assert_eq!(sums.total[i], 0);
            }
        }
        assert!(seen.iter().any(|s| !s), "fixture lacks a cell without SNPs");
        // the 250 bp filter drops some listed SNPs
        let listed: u64 = (0..fx.indices.len())
            .filter(|&k| fx.haplo.col[fx.indices[k] as usize].is_some())
            .map(|k| fx.dp[k] as u64)
            .sum();
        let kept: u64 = sums.total.iter().map(|&n| n as u64).sum();
        assert!(kept < listed);
        println!("allele post: max rel err {max_err:.2e}, depth kept {kept} of {listed}");
        assert!(max_err < 1e-10);
    }

    #[test]
    fn test_joint_post_matches_numbat() {
        let fx = fixture();
        let sums = fixture_sums(&fx);
        let n_seg = 3;
        let lx = exp_liks();
        let mut max_err = 0.0f64;
        for r in read_tsv("apost_exp.tsv") {
            let (c, s): (usize, usize) = (r[0].parse().unwrap(), r[1].parse().unwrap());
            let z = StatePosterior::new(&lx[&(c, s)], &floor(&fx.priors[s]));
            max_err = max_err.max(zcols_err(&z, &r, 7));
        }
        // JointPosteriors in f64, filled as cell_posteriors_joint does
        let n_cells = sums.cells.len();
        let mut jp = JointPosteriors::<f64> {
            cells: sums.cells.clone(),
            segs: sums.segs.clone(),
            priors: fx.priors.clone(),
            major: sums.major.clone(),
            total: sums.total.clone(),
            log_odds: vec![f64::NAN; n_cells * n_seg * N_JOINT_COLS],
        };
        let l_y_of =
            |i: usize| (sums.total[i] > 0).then(|| StateLiks::allele(sums.major[i], sums.total[i]));
        for c in 0..n_cells {
            for s in 0..n_seg {
                let i = c * n_seg + s;
                let l_x = lx.get(&(c, s)).copied();
                if let Some(z) = joint_posterior(l_x, l_y_of(i), &fx.priors[s]) {
                    let o = &mut jp.log_odds[i * N_JOINT_COLS..(i + 1) * N_JOINT_COLS];
                    o[JCOL_LOGBF] = z.log_bf();
                    o[JCOL_LOH] = z.log_odds(Some(PostState::Loh));
                    o[JCOL_DEL] = z.log_odds(Some(PostState::Del));
                    o[JCOL_AMP] = z.log_odds(Some(PostState::Amp));
                    o[JCOL_BAMP] = z.log_odds(Some(PostState::Bamp));
                    o[JCOL_BDEL] = z.log_odds(Some(PostState::Bdel));
                }
            }
        }
        let entropy = jp.entropy();
        let (mut n_x_missing, mut n_y_missing) = (0, 0);
        for r in read_tsv("apost_joint.tsv") {
            let (c, s): (usize, usize) = (r[0].parse().unwrap(), r[1].parse().unwrap());
            let l_x = lx.get(&(c, s)).copied();
            let l_y = l_y_of(c * n_seg + s);
            n_x_missing += l_x.is_none() as usize;
            n_y_missing += l_y.is_none() as usize;
            let z = joint_posterior(l_x, l_y, &fx.priors[s]).unwrap();
            max_err = max_err.max(zcols_err(&z, &r, 2));
            let p_cnv_x = l_x.map_or(0.5, |l| {
                logistic(StatePosterior::new(&l, &floor(&fx.priors[s])).log_bf())
            });
            max_err = max_err
                .max(rel(p_cnv_x, num(&r[13])))
                .max(rel(jp.p_cnv_y(c, s), num(&r[14])))
                .max(rel(jp.p_cnv(c, s), num(&r[12])))
                .max(rel(entropy[s], num(&r[15])));
            for st in [
                PostState::Neu,
                PostState::Loh,
                PostState::Del,
                PostState::Amp,
            ] {
                max_err = max_err.max(rel(jp.p_state(c, s, st), z.p(st)));
            }
        }
        assert!(n_x_missing > 0 && n_y_missing > 0);
        // multi-state expansion of 5c (column 1)
        for r in read_tsv("apost_expand.tsv") {
            let c: usize = r[0].parse().unwrap();
            let st = if r[1].ends_with("amp") {
                PostState::Amp
            } else {
                PostState::Loh
            };
            let z = match r[2].as_str() {
                "x" => StatePosterior::new(&lx[&(c, 1)], &floor(&fx.priors[1])),
                "y" => jp.allele(c, 1).unwrap(),
                _ => {
                    max_err = max_err.max(rel(jp.p_state(c, 1, st), num(&r[3])));
                    let l_x = lx.get(&(c, 1)).copied();
                    joint_posterior(l_x, l_y_of(c * n_seg + 1), &fx.priors[1]).unwrap()
                }
            };
            max_err = max_err
                .max(rel(z.p(st), num(&r[3])))
                .max(rel(z.z_state(st), num(&r[4])))
                .max(rel(z.z_n, num(&r[5])));
        }
        println!("joint post: max rel err {max_err:.2e}");
        assert!(max_err < 1e-10);
    }

    /// The clone fixture's genotypes as events.
    fn fixture_genotypes() -> Vec<Vec<GenotypeEvent>> {
        let e = |col, state| GenotypeEvent { col, state };
        vec![
            vec![e(0, None)],
            vec![e(0, None), e(1, Some(PostState::Amp))],
            vec![e(0, None), e(2, None), e(1, Some(PostState::Loh))],
        ]
    }

    #[test]
    fn test_clone_post_matches_numbat() {
        let fx = fixture();
        let sums = fixture_sums(&fx);
        let n_seg = 3;
        let lx = exp_liks();
        let n_cells = sums.cells.len();
        let x = |c: usize, e: &GenotypeEvent| {
            lx.get(&(c, e.col))
                .map(|l| StatePosterior::new(l, &floor(&fx.priors[e.col])).log_odds(e.state))
        };
        let y = |c: usize, e: &GenotypeEvent| {
            let i = c * n_seg + e.col;
            (sums.total[i] > 0).then(|| {
                StatePosterior::new(
                    &StateLiks::allele(sums.major[i], sums.total[i]),
                    &fx.priors[e.col],
                )
                .log_odds(e.state)
            })
        };
        let cp: ClonePosteriorJoint<f64> =
            clone_kernel(n_cells, clone_genotypes(&fixture_genotypes()), x, y, |_| {
                true
            });
        assert_eq!(cp.genotypes.len(), 4);
        let mut max_err = 0.0f64;
        let want = read_tsv("apost_clone.tsv");
        assert_eq!(want.len(), n_cells);
        for r in &want {
            let c: usize = r[0].parse().unwrap();
            assert_eq!(cp.clone[c] + 1, r[1].parse::<u32>().unwrap(), "cell {c}");
            for k in 0..4 {
                max_err = max_err
                    .max(rel(cp.prob[c * 4 + k], num(&r[2 + k])))
                    .max(rel(cp.prob_x[c * 4 + k], num(&r[6 + k])))
                    .max(rel(cp.prob_y[c * 4 + k], num(&r[10 + k])));
            }
            max_err = max_err
                .max(rel(cp.p_cnv[c], num(&r[14])))
                .max(rel(cp.p_cnv_x[c], num(&r[15])))
                .max(rel(cp.p_cnv_y[c], num(&r[16])));
        }
        println!("clone post: max rel err {max_err:.2e}");
        assert!(max_err < 1e-10);

        // public entry point, expression log-odds stored as f32
        let segs = vec![1, 2, 3];
        let mut post = CellPosteriors {
            cells: sums.cells.clone(),
            segs: segs.clone(),
            log_odds: vec![f32::NAN; n_cells * n_seg * 4],
            mu: vec![f32::NAN; n_cells],
            sigma: vec![f32::NAN; n_cells],
        };
        let mut jp = JointPosteriors::<f64> {
            cells: sums.cells.clone(),
            segs,
            priors: fx.priors.clone(),
            major: sums.major.clone(),
            total: sums.total.clone(),
            log_odds: vec![f64::NAN; n_cells * n_seg * N_JOINT_COLS],
        };
        for (&(c, s), l) in &lx {
            post.mu[c] = 0.0;
            let z = StatePosterior::new(l, &floor(&fx.priors[s]));
            let i = c * n_seg + s;
            let o = &mut post.log_odds[i * 4..(i + 1) * 4];
            o[COL_LOGBF] = z.log_bf() as f32;
            o[COL_LOH] = z.log_odds(Some(PostState::Loh)) as f32;
            o[COL_DEL] = z.log_odds(Some(PostState::Del)) as f32;
            o[COL_AMP] = z.log_odds(Some(PostState::Amp)) as f32;
            jp.log_odds[i * N_JOINT_COLS + JCOL_X_BAMP] = z.log_odds(Some(PostState::Bamp));
            jp.log_odds[i * N_JOINT_COLS + JCOL_X_BDEL] = z.log_odds(Some(PostState::Bdel));
        }
        let cp2 = clone_posterior_joint(&post, &jp, &fixture_genotypes()).unwrap();
        for c in 0..n_cells {
            approx::assert_abs_diff_eq!(cp2.p_cnv[c], cp.p_cnv[c], epsilon = 1e-4);
            approx::assert_abs_diff_eq!(cp2.p_cnv_y[c], cp.p_cnv_y[c], epsilon = 1e-12);
        }
        let bad = vec![vec![GenotypeEvent {
            col: 3,
            state: None,
        }]];
        assert!(clone_posterior_joint(&post, &jp, &bad).is_err());
    }

    #[test]
    fn test_allele_sums_spacing_and_phase() {
        // one cell; SNPs at 100, 300 (dropped: 200 bp), 600 (kept: 300 bp
        // after the dropped one), 650 without haplotype, 700 (dropped: 100
        // bp after 600), chrom 2 at 710 (new chromosome, kept)
        let chrom = [1, 1, 1, 1, 1, 2];
        let pos = [100, 300, 600, 650, 700, 710];
        let cm = [0.0; 6];
        let hap1 = [false; 6];
        let gene = [None; 6];
        let snps = SnpTable {
            chrom: &chrom,
            pos: &pos,
            cm: &cm,
            alt_on_hap1: &hap1,
            gene: &gene,
        };
        let haplo = Haplotypes {
            segs: vec![0, 1],
            col: vec![Some(0), Some(0), Some(0), None, Some(0), Some(1)],
            alt_major: vec![true, true, false, true, true, false],
        };
        let a = AlleleCsr::new(
            &[0, 6],
            &[0, 1, 2, 3, 4, 5],
            &[1, 5, 1, 9, 7, 2],
            &[3, 5, 4, 9, 7, 6],
            6,
        )
        .unwrap();
        let s = allele_sums(&a, &snps, &haplo, &[0]).unwrap();
        // seg 0: SNP 0 (ad 1 of 3) + SNP 2 (alt minor: 4 - 1 = 3 of 4)
        assert_eq!((s.major[0], s.total[0]), (4, 7));
        // seg 1: SNP 5, alt minor: 6 - 2 of 6
        assert_eq!((s.major[1], s.total[1]), (4, 6));
    }

    #[test]
    fn test_haplotypes_from_winning_bulks() {
        let bulk = JointBulk::<f64> {
            axis: vec![0, 2, 3, 5, 7],
            chrom: vec![1; 5],
            pos: vec![10, 20, 30, 50, 70],
            gene: vec![None; 5],
            snp: vec![Some(0), None, Some(1), Some(2), Some(3)],
            y: vec![None; 5],
            lambda: vec![0.0; 5],
            pad: vec![1, 0, 1, 1, 1],
            dp: vec![2, 0, 2, 2, 2],
            p_s: vec![0.0; 5],
            d: 1.0,
        };
        let call = |alt_major| {
            Some(HaploCall {
                p_up: 0.9,
                alt_major,
            })
        };
        let calls = [call(true), None, call(false), call(true), None];
        let loh = cseg(1, 0, 0, PostState::Loh, [1.0, 0.0, 0.0, 0.0, 0.0]).retest;
        let seg = |lo, hi, retest| Segment {
            bulk: Some(1),
            lo,
            hi,
            retest,
            ..cseg(1, 0, 0, PostState::Neu, [0.0; 5])
        };
        // neutral [0, 3), then non-neutral [3, 6) and [6, 8)
        let consensus = vec![seg(0, 3, None), seg(3, 6, loh), seg(6, 8, loh)];
        let bulks = [None, Some((&bulk, &calls[..]))];
        let h = haplotypes(5, &consensus, &bulks).unwrap();
        assert_eq!(h.segs, vec![1, 2]);
        // SNP 1 (axis 3) and SNP 2 (axis 5) in column 0; SNP 3 has no call
        assert_eq!(h.col, vec![None, Some(0), Some(0), None, None]);
        assert_eq!(&h.alt_major[1..3], &[false, true]);
        // a winner whose bulk is missing
        assert!(haplotypes(5, &consensus, &[Some((&bulk, &calls[..]))]).is_err());
    }

    /// A consensus segment with retest priors.
    fn cseg(chrom: u32, lo: u32, hi: u32, post: PostState, p: [f64; 5]) -> Segment {
        let retest = (post != PostState::Neu).then_some(Retest {
            phi_hat: 1.0,
            s_phi: 0.1,
            llr: 50.0,
            llr_x: 50.0,
            p_neu: 0.0,
            p_loh: p[0],
            p_amp: p[1],
            p_del: p[2],
            p_bamp: p[3],
            p_bdel: p[4],
            state_post: post,
            allele: None,
        });
        Segment {
            bulk: Some(0),
            chrom,
            seg: 1,
            lo,
            hi,
            start: 0,
            end: 0,
            n_genes: hi - lo,
            state: if post == PostState::Neu {
                CnState::Neu
            } else {
                CnState::Amp1
            },
            retest,
        }
    }

    #[test]
    fn test_joint_without_alleles_keeps_tier0_on_snp_axis() {
        use crate::posterior::cell_posteriors;
        let genes = read_tsv("post_genes.tsv");
        let counts = read_tsv("post_counts.tsv");
        let (n_genes, n_cells) = (genes.len(), counts[0].len());
        let chrom: Vec<u32> = genes.iter().map(|r| r[0].parse().unwrap()).collect();
        let lambda: Vec<f64> = genes.iter().map(|r| r[1].parse().unwrap()).collect();
        let start: Vec<u64> = (0..n_genes as u64).map(|i| i * 1000).collect();
        let end: Vec<u64> = start.iter().map(|s| s + 500).collect();
        let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
        for c in 0..n_cells {
            for (g, row) in counts.iter().enumerate() {
                let y: u32 = row[c].parse().unwrap();
                if y > 0 {
                    indices.push(g as u32);
                    data.push(y);
                }
            }
            indptr.push(indices.len() as u32);
        }
        let csr = CsrCounts::new(&indptr, &indices, &data, n_genes).unwrap();
        let order = GenomeOrder::new(&chrom, &start, &end).unwrap();
        let profiles = Profiles { n_ref: 1, lambda };
        let amp = [0.03, 0.70, 0.02, 0.25, 0.0];
        let del = [0.10, 0.04, 0.80, 0.0, 0.06];
        let on_genes = vec![
            cseg(1, 0, 400, PostState::Neu, [0.0; 5]),
            cseg(1, 400, 600, PostState::Amp, amp),
            cseg(2, 600, 700, PostState::Amp, amp),
            cseg(2, 700, 1200, PostState::Del, del),
        ];
        // a SNP every 7th gene, 200 bp into it
        let snp_pos: Vec<u64> = (0..n_genes).step_by(7).map(|g| start[g] + 200).collect();
        let snp_chrom: Vec<u32> = (0..n_genes).step_by(7).map(|g| chrom[g]).collect();
        let ns = snp_pos.len();
        let (cm, hap1, sgene) = (vec![0.0; ns], vec![false; ns], vec![None; ns]);
        let snps = SnpTable {
            chrom: &snp_chrom,
            pos: &snp_pos,
            cm: &cm,
            alt_on_hap1: &hap1,
            gene: &sgene,
        };
        let genome = Genome {
            chrom: &order.chrom,
            pos: &order.start,
        };
        let axis = PositionAxis::new(&genome, &snps).unwrap();
        let of = |g: u32| {
            if g as usize == n_genes {
                axis.chrom.len() as u32
            } else {
                axis.of_gene[g as usize]
            }
        };
        let on_axis: Vec<Segment> = on_genes
            .iter()
            .map(|s| Segment {
                lo: of(s.lo),
                hi: of(s.hi),
                ..*s
            })
            .collect();
        assert_ne!(on_axis, on_genes);
        assert_eq!(segments_on_genes(&on_axis, &axis), on_genes);

        let cells: Vec<u32> = (0..n_cells as u32).collect();
        let refs = vec![0; n_cells];
        let tier0 =
            cell_posteriors(&csr, &order, &profiles, &cells, &refs, &on_genes, false).unwrap();
        let haplo = Haplotypes {
            segs: vec![1, 2, 3],
            col: vec![None; ns],
            alt_major: vec![false; ns],
        };
        let empty_ptr = vec![0u32; n_cells + 1];
        let empty = AlleleCsr::new(&empty_ptr, &[], &[], &[], ns).unwrap();
        let sums = allele_sums(&empty, &snps, &haplo, &cells).unwrap();
        let (post, joint) = cell_posteriors_joint::<f32>(
            &csr, &order, &profiles, &cells, &refs, &on_axis, &axis, false, &sums,
        )
        .unwrap();
        assert_eq!(post.log_odds, tier0.log_odds);
        assert_eq!(post.mu, tier0.mu);
        assert_eq!(post.sigma, tier0.sigma);
        // without alleles the joint per-state log-odds are expression's;
        // only logBF differs, by the floored amp prior (0.04)
        for c in 0..n_cells {
            assert_eq!(joint.p_cnv_y(c, 2), 0.5);
            let (x, j) = (tier0.at(c, 2), joint.at(c, 2));
            approx::assert_relative_eq!(j[JCOL_DEL], x[COL_DEL], max_relative = 1e-5);
            approx::assert_relative_eq!(j[JCOL_LOH], x[COL_LOH], max_relative = 1e-5);
            assert!(j[JCOL_LOGBF] >= x[COL_LOGBF]);
            assert!(j[JCOL_X_BDEL].is_finite());
        }
    }
}
