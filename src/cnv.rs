//! The pipeline (SPEC 10, with alleles SPEC 12).
//!
//! Reference choice, smoothed bins, cell hierarchy, pseudobulk HMMs,
//! consensus, retest, per-cell posteriors and the clone posterior. Each stage
//! is a function of its own module; this file only wires them and owns the
//! pseudobulk construction (SPEC 7.2, 12.2).
//!
//! Without allele data this is tier 0, one pass. With allele data the
//! passes from the pseudobulks onwards run on the joint gene and SNP
//! sequence and repeat up to `max_iter` times, regrouping cells by their
//! clone (SPEC 12.10, D13).

use std::time::Instant;

use ann_search_rs::Verbosity;
use bonsai_rs::tree::linkage::LinkageParams;

use rayon::prelude::*;

use crate::allele_posterior::{
    ClonePosteriorJoint, Haplotypes, JointPosteriors, WinnerBulk, allele_sums,
    cell_posteriors_joint, clone_posterior_joint, haplotypes, segments_on_genes,
};
use crate::allele_segments::{
    annot_segs_joint, classify_alleles, retest_consensus_joint, retest_segments_joint,
    smooth_segs_joint,
};
use crate::cluster::{Group, ward_groups};
use crate::diploid::{DiploidParams, find_common_diploid};
use crate::errors::CnvErrors;
use crate::genome::{AlleleBlocks, CellBlocks, EXCLUDE_HG38, GenomeOrder};
use crate::hmm::{BulkHmmInput, CnState, HmmParams, STATES, decode_bulk, decode_joint};
use crate::joint::{
    JointBulk, JointParams, PositionAxis, SnpTable, build_joint, drop_excluded_snps, snp_excluded,
    snp_genes,
};
use crate::model::pln::LnpoisFit;
use crate::posterior::{
    CellPosteriors, ClonePosterior, GenotypeEvent, cell_posteriors, clone_posterior,
    effective_state, posterior_use_loh,
};
use crate::reference::{
    Profiles, Reference, choose_ref_cor, filter_genes_from_sums, fit_ref_sse, lambdas_bar,
    profile_from_sums, profiles_genomic,
};
use crate::segments::{
    BulkGenes, ConsensusParams, Genome, PostState, Segment, annot_segs, check_lens, fit_baseline,
    retest_consensus, retest_segments, segs_consensus, smooth_segs, test_multi_allelic, use_loh,
};
use crate::smooth::{SmoothParams, SmoothedBins, smooth_bins};
use crate::utils::traits::CnvFloat;

/// Pseudobulk genes with `|logFC|` at or above this are dropped unless their
/// count is 0 (N/R/utils.R:368).
const BULK_MAX_ABS_LOGFC: f64 = 5.0;

/// Default cells per block read from a [`CellBlocks`] source. Our choice:
/// enough cells per block to keep every thread busy, small enough that one
/// block of counts is a minor share of memory.
pub const BLOCK_CELLS: usize = 8192;

////////////
// Params //
////////////

/// Parameters of [`run_cnv`]. Defaults are numbat's (N/R/main.R:68-77).
#[derive(Clone, Debug)]
pub struct CnvParams {
    /// Genes overlapping any `(chrom, start, end)` are excluded (SPEC 1);
    /// [`EXCLUDE_HG38`] by default, [`EXCLUDE_HG19`](crate::genome::EXCLUDE_HG19) for GRCh37
    pub exclude: Vec<(u32, u64, u64)>,
    /// Smoothing and binning (SPEC 3)
    pub smooth: SmoothParams,
    /// Leaf clusters of the k-cut, `init_k`
    pub init_k: usize,
    /// Groups need more than this many cells, `min_cells`
    pub min_cells: usize,
    /// HMM parameters (SPEC 5)
    pub hmm: HmmParams,
    /// Segments up to this many genes are smoothed away, `min_genes`
    pub min_genes: usize,
    /// Consensus parameters (SPEC 6.5)
    pub consensus: ConsensusParams,
    /// Segments with a higher mean `p_cnv` entropy are not confident, `max_entropy`
    pub max_entropy: f64,
    /// Probability threshold of the multi-state test, `p_multi`
    pub p_multi: f64,
    /// kNN-Ward knobs, `None` for bonsai's defaults
    pub linkage: Option<LinkageParams>,
    /// Cells per block read from the source, `>= 1`
    pub block_cells: usize,
    /// Allele parameters (SPEC 12.11); only read when allele data are given.
    /// `gamma` and `theta_min` are in `hmm`
    pub alleles: AlleleParams,
}

impl Default for CnvParams {
    fn default() -> Self {
        Self {
            exclude: EXCLUDE_HG38.to_vec(),
            smooth: SmoothParams::default(),
            init_k: 3,
            min_cells: 50,
            hmm: HmmParams::default(),
            min_genes: 10,
            consensus: ConsensusParams::default(),
            max_entropy: 0.5,
            p_multi: 1.0 - 1e-4,
            linkage: None,
            block_cells: BLOCK_CELLS,
            alleles: AlleleParams::default(),
        }
    }
}

/// Allele parameters of [`run_cnv`] (SPEC 12.11). Defaults are numbat's
/// (N/R/main.R:70-72).
#[derive(Clone, Copy, Debug)]
pub struct AlleleParams {
    /// Phase switch rate per cM, `nu`
    pub nu: f64,
    /// SNPs with a lower pseudobulk depth are dropped, `min_depth`
    pub min_depth: u32,
    /// Edge threshold of the common diploid search (SPEC 12.5), `alpha`
    pub alpha: f64,
    /// One diploid region across all group bulks (SPEC 12.5) rather than
    /// one per bulk, `common_diploid`
    pub common_diploid: bool,
    /// Passes from the pseudobulks to the clone posterior (SPEC 12.10,
    /// D13), `>= 1`
    pub max_iter: usize,
}

impl AlleleParams {
    /// Create parameters.
    ///
    /// ### Params
    ///
    /// * `nu` - Phase switch rate per cM, `>= 0`
    /// * `min_depth` - Minimum pseudobulk depth of a SNP
    /// * `alpha` - Edge threshold of the common diploid search
    /// * `common_diploid` - Common diploid region across bulks
    /// * `max_iter` - Number of passes, `>= 1`
    ///
    /// ### Returns
    ///
    /// The parameter struct.
    pub fn new(nu: f64, min_depth: u32, alpha: f64, common_diploid: bool, max_iter: usize) -> Self {
        Self {
            nu,
            min_depth,
            alpha,
            common_diploid,
            max_iter,
        }
    }
}

impl Default for AlleleParams {
    fn default() -> Self {
        Self {
            nu: 1.0,
            min_depth: 0,
            alpha: 1e-4,
            common_diploid: true,
            max_iter: 2,
        }
    }
}

/// Phased het SNPs and their counts (SPEC 12.1), the allele input of
/// [`run_cnv`].
///
/// The SNP columns are the [`SnpTable`] without its gene: `run_cnv` maps
/// each SNP to a gene itself (SPEC 12.1 step 3, D12), because the gene
/// index is genomic order. Column `j` of `counts` is SNP `j`.
pub struct AlleleInput<'a, A: AlleleBlocks> {
    /// Chromosome per SNP, contiguous runs in ascending id order
    pub chrom: &'a [u32],
    /// Position per SNP, non-decreasing within a chromosome
    pub pos: &'a [u64],
    /// Genetic map position in cM; non-finite drops the SNP
    pub cm: &'a [f64],
    /// Whether the alt allele is on haplotype 1 (`GT == '1|0'`)
    pub alt_on_hap1: &'a [bool],
    /// Cells x SNPs allele counts, same cell axis as the expression counts
    pub counts: &'a A,
}

////////////
// Result //
////////////

/// Output of [`run_cnv`].
#[derive(Clone, Debug)]
pub struct CnvResult<T: CnvFloat> {
    /// Genomic order of the genes
    pub order: GenomeOrder,
    /// Reference profile per input cell, `None` for dropped cells
    pub refs: Vec<Option<u32>>,
    /// Cells used: non-zero total and a reference
    pub cells: Vec<u32>,
    /// Smoothed bins, one row per input cell
    pub bins: SmoothedBins<T>,
    /// Groups that passed `min_cells`; internal first, then leaves
    pub groups: Vec<Group>,
    /// Consensus segments after the retest on consensus (SPEC 6.6, 6.7)
    pub consensus: Vec<Segment>,
    /// Per consensus segment, its states if multi-state
    pub multi_state: Vec<Option<Vec<PostState>>>,
    /// Per-cell posteriors; `None` if no segment is non-neutral
    pub posteriors: Option<CellPosteriors>,
    /// Mean `p_cnv` entropy per posterior segment column
    pub entropy: Vec<f64>,
    /// Whether each posterior segment column is a confident CNV (SPEC 8.7)
    pub confident: Vec<bool>,
    /// Clone posterior; `None` if no segment is non-neutral, and with
    /// alleles (see `clones_joint`)
    pub clones: Option<ClonePosterior>,
    /// Position axis of genes and SNPs (SPEC 12.3), with alleles. Then the
    /// `lo`/`hi` of `consensus` are axis indices; map them to genes with
    /// [`segments_on_genes`]. Each segment's `retest.allele` holds its
    /// `theta`
    pub axis: Option<PositionAxis>,
    /// Per-SNP haplotypes of the posterior segments (SPEC 12.9), with
    /// alleles and a non-neutral consensus
    pub haplotypes: Option<Haplotypes>,
    /// Per-cell allele sums and joint posteriors (SPEC 12.9), with alleles
    /// and a non-neutral consensus; `posteriors` then holds the expression
    /// side
    pub joint: Option<JointPosteriors<T>>,
    /// Clone posterior with the allele term and `p_x`/`p_y` (SPEC 12.10),
    /// with alleles and a non-neutral consensus
    pub clones_joint: Option<ClonePosteriorJoint<T>>,
    /// Passes run (SPEC 12.10); 1 without alleles
    pub n_iter: usize,
}

////////////////
// Pseudobulk //
////////////////

/// One pseudobulk restricted to its genes (SPEC 7.2).
struct Bulk {
    /// Global genomic gene index per gene, ascending
    gene: Vec<u32>,
    /// Chromosome per gene
    chrom: Vec<u32>,
    /// Gene start per gene
    pos: Vec<u64>,
    /// Summed counts
    y: Vec<u32>,
    /// The bulk's `lambda_bar`
    lambda: Vec<f64>,
    /// Library size over all genes
    d: f64,
    /// Genes that passed `filter_genes` (SPEC 2.2) but not the `|logFC|`
    /// filter, for [`build_joint`]
    dropped: Vec<u32>,
}

impl Bulk {
    /// Borrow as the segments' bulk view.
    ///
    /// ### Returns
    ///
    /// The view.
    fn genes(&self) -> BulkGenes<'_, f64> {
        BulkGenes {
            gene: &self.gene,
            y: &self.y,
            lambda: &self.lambda,
            d: self.d,
        }
    }
}

/// Build a pseudobulk (SPEC 7.2) from its gene sums: fit the reference
/// mixture, filter genes, drop extreme `logFC` and `lambda = 0`.
///
/// ### Params
///
/// * `sums` - The group's summed counts per gene, caller order
/// * `order` - Genomic order
/// * `profiles` - Reference profiles
/// * `allowed` - Exclusion mask, genomic order
///
/// ### Returns
///
/// The bulk, or an error (including a count beyond `u32`).
fn make_bulk(
    sums: &[u64],
    order: &GenomeOrder,
    profiles: &Profiles,
    allowed: &[bool],
) -> Result<Bulk, CnvErrors> {
    let y_all = order.to_genomic(sums)?;
    let fit = fit_ref_sse(&y_all, profiles)?;
    let d = y_all.iter().sum::<u64>() as f64;
    let keep = filter_genes_from_sums(&y_all, &fit.lambda_bar, allowed)?;
    let mut b = Bulk {
        gene: Vec::new(),
        chrom: Vec::new(),
        pos: Vec::new(),
        y: Vec::new(),
        lambda: Vec::new(),
        d,
        dropped: Vec::new(),
    };
    for g in 0..order.n_genes() {
        let (y, lam) = (y_all[g], fit.lambda_bar[g]);
        if !keep[g] || lam <= 0.0 {
            continue;
        }
        let logfc = (y as f64 / d).log2() - lam.log2();
        if y != 0 && logfc.abs() >= BULK_MAX_ABS_LOGFC {
            b.dropped.push(g as u32);
            continue;
        }
        let y = u32::try_from(y).map_err(|_| CnvErrors::CountOverflow { gene: g, count: y })?;
        b.gene.push(g as u32);
        b.chrom.push(order.chrom[g]);
        b.pos.push(order.start[g]);
        b.y.push(y);
        b.lambda.push(lam);
    }
    if b.gene.is_empty() {
        return Err(CnvErrors::EmptyInput {
            what: "pseudobulk genes",
        });
    }
    Ok(b)
}

/// HMM, segment smoothing and retest on one bulk (SPEC 5, 6.1 to 6.4).
///
/// ### Params
///
/// * `bulk` - The bulk
/// * `id` - Bulk id stamped on the segments
/// * `params` - Pipeline parameters
///
/// ### Returns
///
/// Retested segments of the bulk.
fn call_bulk(bulk: &Bulk, id: u32, params: &CnvParams) -> Result<Vec<Segment>, CnvErrors> {
    let base = fit_baseline(&bulk.y, &bulk.lambda, bulk.d, &vec![true; bulk.y.len()])?;
    let path = decode_bulk(
        &BulkHmmInput {
            chrom: &bulk.chrom,
            y: &bulk.y,
            lambda: &bulk.lambda,
            d: bulk.d,
            mu: base.mu,
            sigma: base.sigma,
        },
        &params.hmm,
    )?;
    let states: Vec<CnState> = path.iter().map(|&s| STATES[s as usize].cn).collect();
    let states = smooth_segs(&bulk.chrom, &states, params.min_genes)?;
    let mut segs = annot_segs(Some(id), &bulk.chrom, &bulk.pos, &bulk.gene, &states)?;
    retest_segments(&bulk.genes(), &mut segs, &base, params.hmm.logphi_min)?;
    Ok(segs)
}

/// Block ranges covering `0..n`.
///
/// ### Params
///
/// * `n` - Number of cells
/// * `block` - Cells per block, `>= 1`
///
/// ### Returns
///
/// `(lo, hi)` per block, ascending.
fn blocks(n: usize, block: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n)
        .step_by(block)
        .map(move |lo| (lo, (lo + block).min(n)))
}

/// Members of an ascending cell list inside `lo..hi`, relative to `lo`.
///
/// ### Params
///
/// * `cells` - Ascending cell indices
/// * `lo` - First cell of the block
/// * `hi` - One past the last cell of the block
///
/// ### Returns
///
/// `(range in cells, block-relative indices)`.
fn in_block(cells: &[u32], lo: usize, hi: usize) -> (std::ops::Range<usize>, Vec<u32>) {
    let a = cells.partition_point(|&c| (c as usize) < lo);
    let b = cells.partition_point(|&c| (c as usize) < hi);
    (a..b, cells[a..b].iter().map(|&c| c - lo as u32).collect())
}

/// Add one vector of sums into another.
///
/// ### Params
///
/// * `acc` - Accumulator
/// * `x` - Sums to add, same length
fn add_sums(acc: &mut [u64], x: &[u64]) {
    acc.iter_mut().zip(x).for_each(|(a, b)| *a += b);
}

/// Print a stage timing line.
///
/// ### Params
///
/// * `v` - Verbosity
/// * `stage` - Stage name
/// * `t` - Stage start
fn log_stage(v: Verbosity, stage: &str, t: Instant) {
    if v.normal_verbosity() {
        println!(" {stage} in {:.2}s", t.elapsed().as_secs_f64());
    }
}

//////////////
// Pipeline //
//////////////

/// CNV inference from expression, and from alleles when given (SPEC 10,
/// 12).
///
/// Without alleles (tier 0) it reads the cells four times, block by block
/// (SPEC 10): reference choice and gene sums, smoothing to bins, pseudobulk
/// sums, per-cell posteriors. Between passes it holds only per-gene sums,
/// the bins and the outputs, so counts never need to be in memory as a
/// whole.
///
/// With alleles the first two passes and the hierarchy are the same. Each
/// iteration then reads the cells twice more, counts and allele counts
/// block by block together: group gene and SNP sums, then per-cell sums
/// and posteriors. Per-SNP sums per group are the only extra resident
/// state.
///
/// ### Params
///
/// * `counts` - Cells x genes raw counts, caller gene order, read in blocks
/// * `chrom` - Chromosome id per gene, caller order
/// * `start` - Gene start per gene
/// * `end` - Gene end per gene
/// * `reference` - Reference profiles or normal cells
/// * `alleles` - Phased het SNPs and their counts on the same cells; `None`
///   for tier 0 (`None::<AlleleInput<AlleleCsr>>`)
/// * `params` - `None` for numbat's defaults
/// * `verbosity` - Stage timing lines at `Normal`
///
/// ### Returns
///
/// The result. If the consensus has no non-neutral segment, posteriors and
/// clones are `None`.
#[allow(clippy::too_many_arguments)]
pub fn run_cnv<T: CnvFloat, A: AlleleBlocks>(
    counts: &impl CellBlocks,
    chrom: &[u32],
    start: &[u64],
    end: &[u64],
    reference: &Reference<'_, T>,
    alleles: Option<AlleleInput<'_, A>>,
    params: Option<CnvParams>,
    verbosity: Verbosity,
) -> Result<CnvResult<T>, CnvErrors> {
    let params = params.unwrap_or_default();
    if params.block_cells == 0 {
        return Err(CnvErrors::InvalidParameter {
            name: "block_cells",
            value: "0".into(),
            expected: ">= 1",
        });
    }
    let t = Instant::now();
    let order = GenomeOrder::new(chrom, start, end)?;
    let (n_cells, n_genes) = (counts.n_cells(), order.n_genes());
    if counts.n_genes() != n_genes {
        return Err(CnvErrors::ShapeMismatch {
            what: "genes in counts",
            expected: n_genes,
            got: counts.n_genes(),
        });
    }
    let alleles = alleles
        .map(|a| AlleleSetup::new(a, &order, &params, n_cells))
        .transpose()?;
    let allowed = order.allowed_mask(&params.exclude);
    let profiles = match *reference {
        Reference::Profiles { lambda, n_ref } => profiles_genomic(lambda, n_ref, &order)?,
        Reference::Cells(_) | Reference::Groups { .. } => {
            let lists = reference
                .cell_groups(n_cells)?
                .expect("cell references have groups");
            let mut sums = vec![vec![0u64; n_genes]; lists.len()];
            for (lo, hi) in blocks(n_cells, params.block_cells) {
                let rel: Vec<Vec<u32>> = lists.iter().map(|l| in_block(l, lo, hi).1).collect();
                if rel.iter().all(|r| r.is_empty()) {
                    continue;
                }
                counts.with_block(lo, hi, |b| {
                    for (acc, r) in sums.iter_mut().zip(&rel) {
                        if !r.is_empty() {
                            add_sums(acc, &b.gene_sums(Some(r))?);
                        }
                    }
                    Ok(())
                })?;
            }
            let mut lambda = Vec::with_capacity(lists.len() * n_genes);
            for s in &sums {
                lambda.extend(profile_from_sums(&order.to_genomic(s)?)?);
            }
            Profiles {
                n_ref: lists.len(),
                lambda,
            }
        }
    };

    // pass 1: reference per cell, kept cells, their gene sums
    let mut refs = Vec::with_capacity(n_cells);
    let mut cells = Vec::new();
    let mut sums = vec![0u64; n_genes];
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        counts.with_block(lo, hi, |b| {
            let r = choose_ref_cor(b, &order, &profiles)?;
            let kept: Vec<u32> = (0..b.n_cells())
                .filter(|&c| r[c].is_some() && b.row(c).1.iter().any(|&v| v > 0))
                .map(|c| c as u32)
                .collect();
            add_sums(&mut sums, &b.gene_sums(Some(&kept))?);
            cells.extend(kept.iter().map(|&c| c + lo as u32));
            refs.extend(r);
            Ok(())
        })?;
    }
    if cells.is_empty() {
        return Err(CnvErrors::EmptyInput {
            what: "cells with counts",
        });
    }
    let lambda_bar = lambdas_bar(&profiles, &refs)?;
    log_stage(verbosity, "reference", t);

    // pass 2: smoothing
    let t = Instant::now();
    let keep = filter_genes_from_sums(&order.to_genomic(&sums)?, &lambda_bar, &allowed)?;
    drop(sums);
    let mut bins: Option<SmoothedBins<T>> = None;
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        let part: SmoothedBins<T> = counts.with_block(lo, hi, |b| {
            smooth_bins(b, &order, &keep, &lambda_bar, Some(params.smooth))
        })?;
        match bins.as_mut() {
            None => {
                let mut first = part;
                first.data.reserve_exact(first.bins.len() * (n_cells - hi));
                bins = Some(first);
            }
            Some(acc) => {
                acc.data.extend_from_slice(&part.data);
                acc.n_cells += part.n_cells;
            }
        }
    }
    let bins = bins.expect("n_cells > 0 since cells is non-empty");
    log_stage(verbosity, "smoothing", t);

    let t = Instant::now();
    let nb = bins.bins.len();
    let mut rows = Vec::with_capacity(cells.len() * nb);
    for &c in &cells {
        rows.extend_from_slice(&bins.data[c as usize * nb..(c as usize + 1) * nb]);
    }
    let groups: Vec<Group> = ward_groups(&rows, &cells, nb, params.init_k, params.linkage)?
        .into_iter()
        .filter(|g| g.cells.len() > params.min_cells)
        .collect();
    drop(rows);
    if groups.is_empty() {
        return Err(CnvErrors::EmptyInput {
            what: "groups with more than min_cells cells",
        });
    }
    log_stage(verbosity, "clustering", t);

    if let Some(al) = alleles {
        let prep = Prepared {
            order,
            profiles,
            allowed,
            refs,
            cells,
            bins,
            groups,
        };
        return run_joint(counts, al, prep, &params, verbosity);
    }

    let t = Instant::now();
    // pass 3: pseudobulk sums
    let mut group_sums = vec![vec![0u64; n_genes]; groups.len()];
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        counts.with_block(lo, hi, |b| {
            for (g, acc) in groups.iter().zip(group_sums.iter_mut()) {
                let (_, rel) = in_block(&g.cells, lo, hi);
                if !rel.is_empty() {
                    add_sums(acc, &b.gene_sums(Some(&rel))?);
                }
            }
            Ok(())
        })?;
    }
    let bulks: Vec<Bulk> = group_sums
        .iter()
        .map(|y| make_bulk(y, &order, &profiles, &allowed))
        .collect::<Result<_, _>>()?;
    drop(group_sums);
    let mut segs = Vec::new();
    for (i, b) in bulks.iter().enumerate() {
        segs.extend(call_bulk(b, i as u32, &params)?);
    }
    log_stage(verbosity, "bulk HMMs", t);

    let t = Instant::now();
    let genome = Genome {
        chrom: &order.chrom,
        pos: &order.start,
    };
    let lp = params.hmm.logphi_min;
    let min_llr = params.consensus.min_llr;
    let first = segs_consensus(&segs, &genome, &params.consensus)?;
    // numbat's group retest never passes `use_loh` (N/R/main.R:340), so its
    // default FALSE applies; only the leaf retest uses the bp rule (SPEC 6.6).
    let mut retested = Vec::new();
    for (i, b) in bulks.iter().enumerate() {
        retested.extend(retest_consensus(
            &b.genes(),
            i as u32,
            &first,
            false,
            lp,
            min_llr,
        )?);
    }
    let mut consensus = segs_consensus(&retested, &genome, &params.consensus)?;
    let ul = use_loh(&consensus);
    let leaf_ids: Vec<usize> = (0..groups.len())
        .filter(|&i| groups[i].leaf.is_some())
        .collect();
    let leaves: Vec<Vec<Segment>> = leaf_ids
        .iter()
        .map(|&i| retest_consensus(&bulks[i].genes(), i as u32, &consensus, ul, lp, min_llr))
        .collect::<Result<_, _>>()?;
    let multi_state = test_multi_allelic(&mut consensus, &leaves, min_llr, params.p_multi)?;
    log_stage(verbosity, "consensus", t);

    let mut out = CnvResult {
        order,
        refs,
        cells,
        bins,
        groups,
        consensus,
        multi_state,
        posteriors: None,
        entropy: Vec::new(),
        confident: Vec::new(),
        clones: None,
        axis: None,
        haplotypes: None,
        joint: None,
        clones_joint: None,
        n_iter: 1,
    };
    if out
        .consensus
        .iter()
        .all(|s| effective_state(s) == PostState::Neu)
    {
        return Ok(out);
    }

    let t = Instant::now();
    let cell_refs: Vec<u32> = out
        .cells
        .iter()
        .map(|&c| out.refs[c as usize].expect("kept cells have a reference"))
        .collect();
    // pass 4: per-cell posteriors
    let post_ul = posterior_use_loh(&out.consensus);
    let mut post: Option<CellPosteriors> = None;
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        let (range, rel) = in_block(&out.cells, lo, hi);
        if rel.is_empty() {
            continue;
        }
        let part = counts.with_block(lo, hi, |b| {
            cell_posteriors(
                b,
                &out.order,
                &profiles,
                &rel,
                &cell_refs[range.clone()],
                &out.consensus,
                post_ul,
            )
        })?;
        match post.as_mut() {
            None => {
                let mut first = part;
                first.cells = out.cells.clone();
                let row = first.log_odds.len() / rel.len();
                first
                    .log_odds
                    .reserve_exact(row * (out.cells.len() - rel.len()));
                post = Some(first);
            }
            Some(acc) => {
                acc.log_odds.extend_from_slice(&part.log_odds);
                acc.mu.extend_from_slice(&part.mu);
                acc.sigma.extend_from_slice(&part.sigma);
            }
        }
    }
    let post = post.expect("cells is non-empty");
    out.entropy = post.entropy();
    out.confident = post
        .segs
        .iter()
        .zip(&out.entropy)
        .map(|(&i, &h)| {
            h < params.max_entropy && out.consensus[i].retest.is_some_and(|r| r.llr > min_llr)
        })
        .collect();
    log_stage(verbosity, "cell posteriors", t);

    // genotypes: per leaf, its confident segments called non-neutral (SPEC 9)
    let genotypes: Vec<Vec<GenotypeEvent>> = leaves
        .iter()
        .map(|leaf| {
            post.segs
                .iter()
                .enumerate()
                .filter(|&(col, _)| out.confident[col])
                .filter_map(|(col, &i)| {
                    let st = effective_state(&leaf[i]);
                    (st != PostState::Neu).then(|| GenotypeEvent {
                        col,
                        state: out.multi_state[i].as_ref().map(|_| st),
                    })
                })
                .collect()
        })
        .collect();
    out.clones = Some(clone_posterior(&post, &genotypes));
    out.posteriors = Some(post);
    Ok(out)
}

/////////////
// Alleles //
/////////////

/// Validated allele input with its derived per-SNP columns and the
/// position axis (SPEC 12.1, 12.3).
struct AlleleSetup<'a, A: AlleleBlocks> {
    /// The caller's input
    input: AlleleInput<'a, A>,
    /// Global gene index per SNP (D12)
    gene: Vec<Option<u32>>,
    /// Per SNP, whether an exclusion interval holds it
    excluded: Vec<bool>,
    /// Genes and SNPs merged in genomic order, built once
    axis: PositionAxis,
}

impl<'a, A: AlleleBlocks> AlleleSetup<'a, A> {
    /// Check the allele input against the counts and build the axis.
    ///
    /// ### Params
    ///
    /// * `input` - The caller's allele input
    /// * `order` - Genomic order of the genes
    /// * `params` - Pipeline parameters
    /// * `n_cells` - Cells of the expression counts
    ///
    /// ### Returns
    ///
    /// The setup, or an input error.
    fn new(
        input: AlleleInput<'a, A>,
        order: &GenomeOrder,
        params: &CnvParams,
        n_cells: usize,
    ) -> Result<Self, CnvErrors> {
        if params.alleles.max_iter == 0 {
            return Err(CnvErrors::InvalidParameter {
                name: "max_iter",
                value: "0".into(),
                expected: ">= 1",
            });
        }
        if input.counts.n_cells() != n_cells {
            return Err(CnvErrors::ShapeMismatch {
                what: "cells in allele counts",
                expected: n_cells,
                got: input.counts.n_cells(),
            });
        }
        check_lens(
            input.chrom.len(),
            &[
                ("snp pos", input.pos.len()),
                ("snp cm", input.cm.len()),
                ("snp alt_on_hap1", input.alt_on_hap1.len()),
                ("SNPs in allele counts", input.counts.n_snps()),
            ],
        )?;
        let gene = snp_genes(order, input.chrom, input.pos);
        let excluded = snp_excluded(&params.exclude, input.chrom, input.pos);
        let snps = SnpTable {
            chrom: input.chrom,
            pos: input.pos,
            cm: input.cm,
            alt_on_hap1: input.alt_on_hap1,
            gene: &gene,
        };
        let genome = Genome {
            chrom: &order.chrom,
            pos: &order.start,
        };
        let axis = PositionAxis::new(&genome, &snps)?;
        Ok(Self {
            input,
            gene,
            excluded,
            axis,
        })
    }

    /// The SNP table with the mapped genes.
    ///
    /// ### Returns
    ///
    /// A view on the input and the gene column.
    fn snps(&self) -> SnpTable<'_> {
        SnpTable {
            chrom: self.input.chrom,
            pos: self.input.pos,
            cm: self.input.cm,
            alt_on_hap1: self.input.alt_on_hap1,
            gene: &self.gene,
        }
    }
}

/// What the allele pipeline takes over from passes 1 and 2 and the
/// hierarchy.
struct Prepared<T: CnvFloat> {
    /// Genomic order of the genes
    order: GenomeOrder,
    /// Reference profiles, genomic order
    profiles: Profiles,
    /// Exclusion mask, genomic order
    allowed: Vec<bool>,
    /// Reference per input cell
    refs: Vec<Option<u32>>,
    /// Kept cells, ascending
    cells: Vec<u32>,
    /// Smoothed bins
    bins: SmoothedBins<T>,
    /// Groups of SPEC 7.1 that passed `min_cells`
    groups: Vec<Group>,
}

/// Inputs shared by every allele iteration.
struct JointCtx<'a, C: CellBlocks, A: AlleleBlocks> {
    /// Expression counts
    counts: &'a C,
    /// Allele counts
    alleles: &'a A,
    /// SNP table with mapped genes
    snps: SnpTable<'a>,
    /// Per SNP, whether it is excluded
    excluded: &'a [bool],
    /// Position axis
    axis: &'a PositionAxis,
    /// Genomic order
    order: &'a GenomeOrder,
    /// Reference profiles
    profiles: &'a Profiles,
    /// Exclusion mask of the genes
    allowed: &'a [bool],
    /// Kept cells, ascending
    cells: &'a [u32],
    /// Reference profile per kept cell
    cell_refs: &'a [u32],
    /// Pipeline parameters
    params: &'a CnvParams,
    /// Verbosity of the stage lines
    verbosity: Verbosity,
}

/// Outputs of one allele iteration (SPEC 12.10).
struct JointPass<T: CnvFloat> {
    /// Consensus on the axis after the retest on consensus (6.6, 6.7)
    consensus: Vec<Segment>,
    /// Multi-state segments
    multi_state: Vec<Option<Vec<PostState>>>,
    /// Haplotypes from the winning bulks
    haplotypes: Option<Haplotypes>,
    /// Expression side of the per-cell posteriors
    post: Option<CellPosteriors>,
    /// Allele and joint per-cell posteriors
    joint: Option<JointPosteriors<T>>,
    /// Mean joint `p_cnv` entropy per posterior segment column
    entropy: Vec<f64>,
    /// Confident CNV per posterior segment column
    confident: Vec<bool>,
    /// Clone posterior with the allele term
    clones: Option<ClonePosteriorJoint<T>>,
}

/// Narrow per-SNP sums to `u32`.
///
/// ### Params
///
/// * `x` - Sums per SNP
///
/// ### Returns
///
/// The sums, or [`CnvErrors::AlleleCountOverflow`] for the first that
/// does not fit.
fn narrow_snp_sums(x: &[u64]) -> Result<Vec<u32>, CnvErrors> {
    x.iter()
        .enumerate()
        .map(|(snp, &count)| {
            u32::try_from(count).map_err(|_| CnvErrors::AlleleCountOverflow { snp, count })
        })
        .collect()
}

/// Joint Viterbi paths of a set of bulks (SPEC 12.5, 12.6; `run_group_hmms`,
/// N/R/main.R:798-862).
///
/// The baseline (SPEC 6.1) is fitted on the rows the common diploid search
/// calls diploid: over all bulks together with `common_diploid`, else per
/// bulk, as numbat's `analyze_bulk(find_diploid = TRUE)` does.
///
/// ### Params
///
/// * `joints` - Joint sequences
/// * `params` - Pipeline parameters
///
/// ### Returns
///
/// Per bulk, its state path and baseline.
fn joint_paths(
    joints: &[JointBulk<f64>],
    params: &CnvParams,
) -> Result<Vec<(Vec<u8>, LnpoisFit)>, CnvErrors> {
    let h = &params.hmm;
    let dp = DiploidParams::new(
        h.t,
        h.theta_min,
        h.gamma,
        params.min_genes,
        h.logphi_min.exp2(),
        params.alleles.alpha,
    );
    let diploid: Vec<Vec<bool>> = if params.alleles.common_diploid {
        find_common_diploid(joints, &dp)?.diploid
    } else {
        joints
            .iter()
            .map(|j| {
                let mut d = find_common_diploid(std::slice::from_ref(j), &dp)?.diploid;
                Ok(d.pop().expect("one bulk in, one row set out"))
            })
            .collect::<Result<_, CnvErrors>>()?
    };
    joints
        .iter()
        .zip(&diploid)
        .map(|(j, dip)| {
            let (rows, y, l) = j.expression();
            let d: Vec<bool> = rows.iter().map(|&i| dip[i]).collect();
            let base = fit_baseline(&y, &l, j.d, &d)?;
            let path = decode_joint(&j.hmm_input(base.mu, base.sigma), h)?;
            Ok((path, base))
        })
        .collect()
}

/// Groups of the next iteration (SPEC 12.10, D13): all cells, then one
/// group per genotype holding the cells whose clone argmax it is, each kept
/// if it has more than `min_cells` cells.
///
/// ### Params
///
/// * `cells` - Kept cells, ascending, the clone posterior's rows
/// * `clones` - The clone posterior
/// * `min_cells` - Size threshold
///
/// ### Returns
///
/// The groups; genotype groups carry the genotype index as `leaf`.
fn regroup<T: CnvFloat>(
    cells: &[u32],
    clones: &ClonePosteriorJoint<T>,
    min_cells: usize,
) -> Vec<Group> {
    let mut out = vec![Group {
        cells: cells.to_vec(),
        leaf: None,
    }];
    for k in 0..clones.genotypes.len() as u32 {
        out.push(Group {
            cells: cells
                .iter()
                .zip(&clones.clone)
                .filter(|&(_, &c)| c == k)
                .map(|(&c, _)| c)
                .collect(),
            leaf: Some(k),
        });
    }
    out.retain(|g| g.cells.len() > min_cells);
    out
}

/// The allele pipeline after the hierarchy: iterations of [`joint_pass`],
/// regrouping by the clone argmax in between (SPEC 12.10, D13).
///
/// A later iteration replaces the earlier one only if it has genotype
/// groups and a non-neutral consensus. Otherwise the run stops with the
/// earlier result, where numbat stops with a message and leaves the earlier
/// iteration's files behind.
///
/// numbat's final clone pass after the loop (N/R/main.R:623-656) reruns the
/// clone bulks with `common_diploid = FALSE` and only writes
/// `bulk_clones_final.tsv`; nothing downstream reads it, so it has no
/// counterpart here.
///
/// ### Params
///
/// * `counts` - Expression counts
/// * `al` - Allele setup
/// * `prep` - State from passes 1, 2 and the hierarchy
/// * `params` - Pipeline parameters
/// * `verbosity` - Stage timing lines at `Normal`
///
/// ### Returns
///
/// The result.
fn run_joint<T: CnvFloat, C: CellBlocks, A: AlleleBlocks>(
    counts: &C,
    al: AlleleSetup<'_, A>,
    prep: Prepared<T>,
    params: &CnvParams,
    verbosity: Verbosity,
) -> Result<CnvResult<T>, CnvErrors> {
    let cell_refs: Vec<u32> = prep
        .cells
        .iter()
        .map(|&c| prep.refs[c as usize].expect("kept cells have a reference"))
        .collect();
    let ctx = JointCtx {
        counts,
        alleles: al.input.counts,
        snps: al.snps(),
        excluded: &al.excluded,
        axis: &al.axis,
        order: &prep.order,
        profiles: &prep.profiles,
        allowed: &prep.allowed,
        cells: &prep.cells,
        cell_refs: &cell_refs,
        params,
        verbosity,
    };
    let mut groups = prep.groups.clone();
    let mut pass = joint_pass(&ctx, &groups, 1)?;
    let mut n_iter = 1;
    while n_iter < params.alleles.max_iter {
        let Some(clones) = pass.clones.as_ref() else {
            break;
        };
        let next = regroup(&prep.cells, clones, params.min_cells);
        if next.iter().all(|g| g.leaf.is_none()) {
            break;
        }
        let p = joint_pass(&ctx, &next, n_iter + 1)?;
        if p.post.is_none() {
            break;
        }
        (pass, groups) = (p, next);
        n_iter += 1;
    }
    Ok(CnvResult {
        order: prep.order,
        refs: prep.refs,
        cells: prep.cells,
        bins: prep.bins,
        groups,
        consensus: pass.consensus,
        multi_state: pass.multi_state,
        posteriors: pass.post,
        entropy: pass.entropy,
        confident: pass.confident,
        clones: None,
        axis: Some(al.axis),
        haplotypes: pass.haplotypes,
        joint: pass.joint,
        clones_joint: pass.clones,
        n_iter,
    })
}

/// One allele iteration over a set of groups: SPEC 7.2 and 12.2-12.3 to
/// 12.10, in the order of numbat's loop body (N/R/main.R:282-610).
///
/// 1. Pass 3: group gene sums and SNP sums, block by block.
/// 2. Joint sequence per group; excluded SNPs go after `p_s`.
/// 3. Common diploid and joint HMM per group, smoothing, retest (12.5-12.8).
/// 4. Consensus, retest on consensus, consensus again (6.5, 6.6).
/// 5. Leaf bulks: their own joint HMM run (diploid region across leaves),
///    retest on consensus, multi-state (6.7).
/// 6. Haplotypes from the winning bulks (12.9).
/// 7. Pass 4: per-cell allele sums and posteriors, block by block.
/// 8. Entropy of the joint `p_cnv`, confident segments, clone posterior
///    over the leaf genotypes (12.10).
///
/// The group retest on consensus runs with `use_loh = false`, the leaf retest
/// with the bp rule (SPEC 6.6), as numbat.
///
/// ### Params
///
/// * `ctx` - Shared inputs
/// * `groups` - Groups; leaves carry `leaf`
/// * `iter` - Iteration number, for the stage lines
///
/// ### Returns
///
/// The iteration's outputs; posteriors and clones `None` if the consensus
/// is all neutral.
fn joint_pass<T: CnvFloat, C: CellBlocks, A: AlleleBlocks>(
    ctx: &JointCtx<'_, C, A>,
    groups: &[Group],
    iter: usize,
) -> Result<JointPass<T>, CnvErrors> {
    let params = ctx.params;
    let (n_cells, n_genes, n_snps) = (ctx.counts.n_cells(), ctx.order.n_genes(), ctx.snps.len());
    let log = |stage: &str, t: Instant| log_stage(ctx.verbosity, &format!("{stage} ({iter})"), t);

    let t = Instant::now();
    // pass 3: group gene and SNP sums
    let n_g = groups.len();
    let mut gene_sums = vec![vec![0u64; n_genes]; n_g];
    let mut ad_sums = vec![vec![0u64; n_snps]; n_g];
    let mut dp_sums = vec![vec![0u64; n_snps]; n_g];
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        let rel: Vec<Vec<u32>> = groups
            .iter()
            .map(|g| in_block(&g.cells, lo, hi).1)
            .collect();
        if rel.iter().all(|r| r.is_empty()) {
            continue;
        }
        ctx.counts.with_block(lo, hi, |b| {
            ctx.alleles.with_block(lo, hi, |a| {
                for k in 0..n_g {
                    if rel[k].is_empty() {
                        continue;
                    }
                    add_sums(&mut gene_sums[k], &b.gene_sums(Some(&rel[k]))?);
                    let (ad, dp) = a.snp_sums(Some(&rel[k]))?;
                    add_sums(&mut ad_sums[k], &ad);
                    add_sums(&mut dp_sums[k], &dp);
                }
                Ok(())
            })
        })?;
    }
    let bulks: Vec<Bulk> = gene_sums
        .iter()
        .map(|y| make_bulk(y, ctx.order, ctx.profiles, ctx.allowed))
        .collect::<Result<_, _>>()?;
    drop(gene_sums);
    let jp = JointParams::new(params.alleles.nu, params.alleles.min_depth);
    let joints: Vec<JointBulk<f64>> = (0..n_g)
        .into_par_iter()
        .map(|k| {
            let ad = narrow_snp_sums(&ad_sums[k])?;
            let dp = narrow_snp_sums(&dp_sums[k])?;
            let mut j = build_joint(
                ctx.axis,
                &ctx.snps,
                &ad,
                &dp,
                &bulks[k].genes(),
                &bulks[k].dropped,
                &jp,
            )?;
            drop_excluded_snps(&mut j, ctx.excluded);
            Ok(j)
        })
        .collect::<Result<_, CnvErrors>>()?;
    drop((ad_sums, dp_sums, bulks));
    log("allele bulks", t);

    let t = Instant::now();
    let paths = joint_paths(&joints, params)?;
    let mut segs = Vec::new();
    for (i, (j, (path, base))) in joints.iter().zip(&paths).enumerate() {
        let states: Vec<CnState> = path.iter().map(|&s| STATES[s as usize].cn).collect();
        let states = smooth_segs_joint(j, &states, params.min_genes)?;
        let mut s = annot_segs_joint(Some(i as u32), j, &states)?;
        retest_segments_joint(j, path, &mut s, base, &params.hmm)?;
        segs.extend(s);
    }
    log("joint HMMs", t);

    let t = Instant::now();
    let genome = ctx.axis.genome();
    let min_llr = params.consensus.min_llr;
    let first = segs_consensus(&segs, &genome, &params.consensus)?;
    // Group retest with `use_loh = FALSE`, as numbat (N/R/main.R:340).
    let retested: Vec<Vec<Segment>> = joints
        .iter()
        .zip(&paths)
        .enumerate()
        .map(|(i, (j, (path, _)))| {
            retest_consensus_joint(j, path, i as u32, &first, false, &params.hmm, min_llr)
                .map(|r| r.0)
        })
        .collect::<Result<_, _>>()?;
    let mut consensus = segs_consensus(&retested.concat(), &genome, &params.consensus)?;
    let ul = use_loh(&consensus);
    let leaf_ids: Vec<usize> = (0..n_g).filter(|&i| groups[i].leaf.is_some()).collect();
    let leaf_joints: Vec<JointBulk<f64>> = leaf_ids.iter().map(|&i| joints[i].clone()).collect();
    let leaf_paths = joint_paths(&leaf_joints, params)?;
    let leaves: Vec<Vec<Segment>> = leaf_ids
        .iter()
        .zip(&leaf_joints)
        .zip(&leaf_paths)
        .map(|((&i, j), (path, _))| {
            retest_consensus_joint(j, path, i as u32, &consensus, ul, &params.hmm, min_llr)
                .map(|r| r.0)
        })
        .collect::<Result<_, _>>()?;
    drop(leaf_joints);
    let multi_state = test_multi_allelic(&mut consensus, &leaves, min_llr, params.p_multi)?;
    log("consensus", t);

    let mut out = JointPass {
        consensus,
        multi_state,
        haplotypes: None,
        post: None,
        joint: None,
        entropy: Vec::new(),
        confident: Vec::new(),
        clones: None,
    };
    if out
        .consensus
        .iter()
        .all(|s| effective_state(s) == PostState::Neu)
    {
        return Ok(out);
    }

    let t = Instant::now();
    // haplotypes from the bulks that won a posterior segment
    let mut won = vec![false; n_g];
    for s in &out.consensus {
        if let Some(b) = s.bulk.filter(|_| effective_state(s) != PostState::Neu) {
            won[b as usize] = true;
        }
    }
    let calls: Vec<Option<Vec<_>>> = (0..n_g)
        .map(|i| {
            won[i]
                .then(|| classify_alleles(&joints[i], &retested[i], ctx.snps.alt_on_hap1))
                .transpose()
        })
        .collect::<Result<_, _>>()?;
    let winners: Vec<Option<WinnerBulk<'_, f64>>> = calls
        .iter()
        .zip(&joints)
        .map(|(c, j)| c.as_deref().map(|c| (j, c)))
        .collect();
    let haplo = haplotypes(n_snps, &out.consensus, &winners)?;
    drop(winners);
    drop((calls, joints));

    // pass 4: per-cell allele sums and posteriors
    let post_ul = posterior_use_loh(&segments_on_genes(&out.consensus, ctx.axis));
    let mut post: Option<(CellPosteriors, JointPosteriors<T>)> = None;
    for (lo, hi) in blocks(n_cells, params.block_cells) {
        let (range, rel) = in_block(ctx.cells, lo, hi);
        if rel.is_empty() {
            continue;
        }
        let (p, j) = ctx.counts.with_block(lo, hi, |b| {
            ctx.alleles.with_block(lo, hi, |a| {
                let sums = allele_sums(a, &ctx.snps, &haplo, &rel)?;
                cell_posteriors_joint::<T>(
                    b,
                    ctx.order,
                    ctx.profiles,
                    &rel,
                    &ctx.cell_refs[range.clone()],
                    &out.consensus,
                    ctx.axis,
                    post_ul,
                    &sums,
                )
            })
        })?;
        match post.as_mut() {
            None => {
                let (mut p, mut j) = (p, j);
                p.cells = ctx.cells.to_vec();
                j.cells = ctx.cells.to_vec();
                post = Some((p, j));
            }
            Some((pa, ja)) => {
                pa.log_odds.extend_from_slice(&p.log_odds);
                pa.mu.extend_from_slice(&p.mu);
                pa.sigma.extend_from_slice(&p.sigma);
                ja.major.extend_from_slice(&j.major);
                ja.total.extend_from_slice(&j.total);
                ja.log_odds.extend_from_slice(&j.log_odds);
            }
        }
    }
    let (post, joint) = post.expect("cells is non-empty");
    out.entropy = joint.entropy();
    out.confident = post
        .segs
        .iter()
        .zip(&out.entropy)
        .map(|(&i, &h)| {
            h < params.max_entropy && out.consensus[i].retest.is_some_and(|r| r.llr > min_llr)
        })
        .collect();
    log("cell posteriors", t);

    // genotypes: per leaf, its confident segments called non-neutral (SPEC 9)
    let genotypes: Vec<Vec<GenotypeEvent>> = leaves
        .iter()
        .map(|leaf| {
            post.segs
                .iter()
                .enumerate()
                .filter(|&(col, _)| out.confident[col])
                .filter_map(|(col, &i)| {
                    let st = effective_state(&leaf[i]);
                    (st != PostState::Neu).then(|| GenotypeEvent {
                        col,
                        state: out.multi_state[i].as_ref().map(|_| st),
                    })
                })
                .collect()
        })
        .collect();
    out.clones = Some(clone_posterior_joint(&post, &joint, &genotypes)?);
    out.haplotypes = Some(haplo);
    out.post = Some(post);
    out.joint = Some(joint);
    Ok(out)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::{AlleleCsr, CsrCounts};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Beta, Binomial, Distribution, LogNormal, Normal, Poisson};

    /// Tier 0: no allele input.
    const NO_ALLELES: Option<AlleleInput<'static, AlleleCsr<'static>>> = None;

    /// 4 chromosomes x 750 genes. 200 normal cells, clone A (200) with a gain
    /// on chr 2 genes 0..400, clone B (200) with that gain plus a loss on
    /// chr 3 genes 200..600. Cell rows are shuffled. Returns CSR, chrom,
    /// start, end, reference profile and the truth per cell (0 normal, 1 A,
    /// 2 B).
    #[allow(clippy::type_complexity)]
    fn simulate(
        seed: u64,
    ) -> (
        Vec<u32>,
        Vec<u32>,
        Vec<u32>,
        Vec<u32>,
        Vec<u64>,
        Vec<u64>,
        Vec<f64>,
        Vec<u8>,
    ) {
        let mut rng = StdRng::seed_from_u64(seed);
        let (n_chr, per) = (4u32, 750usize);
        let g = n_chr as usize * per;
        let ln = LogNormal::new(0.0, 1.5).unwrap();
        let mut lambda: Vec<f64> = (0..g).map(|_| ln.sample(&mut rng)).collect();
        let tot: f64 = lambda.iter().sum();
        lambda.iter_mut().for_each(|l| *l /= tot);
        let chrom: Vec<u32> = (0..g).map(|i| 1 + (i / per) as u32).collect();
        let start: Vec<u64> = (0..g).map(|i| 1_000 + 10_000 * (i % per) as u64).collect();
        let end: Vec<u64> = start.iter().map(|s| s + 5_000).collect();
        let phi = |clone: u8, i: usize| {
            let (c, j) = (i / per, i % per);
            if clone >= 1 && c == 1 && j < 400 {
                1.5
            } else if clone == 2 && c == 2 && (200..600).contains(&j) {
                0.5
            } else {
                1.0
            }
        };
        let mut truth: Vec<u8> = (0..600).map(|c| (c / 200) as u8).collect();
        // Fisher-Yates with the same rng
        for i in (1..truth.len()).rev() {
            let j = (rand::Rng::random::<u64>(&mut rng) % (i as u64 + 1)) as usize;
            truth.swap(i, j);
        }
        let noise = Normal::<f64>::new(0.0, 0.3).unwrap();
        let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
        for &clone in &truth {
            let d = 4_000.0 * (0.5 + rand::Rng::random::<f64>(&mut rng));
            for i in 0..g {
                let rate = d * lambda[i] * phi(clone, i) * noise.sample(&mut rng).exp();
                let y = Poisson::new(rate.max(1e-12)).unwrap().sample(&mut rng) as u32;
                if y > 0 {
                    indices.push(i as u32);
                    data.push(y);
                }
            }
            indptr.push(indices.len() as u32);
        }
        (indptr, indices, data, chrom, start, end, lambda, truth)
    }

    #[test]
    fn test_run_cnv_recovers_planted_clones() {
        let (indptr, indices, data, chrom, start, end, lambda, truth) = simulate(7);
        let counts = CsrCounts::new(&indptr, &indices, &data, chrom.len()).unwrap();
        let reference = Reference::Profiles {
            lambda: &lambda,
            n_ref: 1,
        };
        let params = CnvParams {
            init_k: 3,
            ..Default::default()
        };
        let res = run_cnv::<f64, AlleleCsr>(
            &counts,
            &chrom,
            &start,
            &end,
            &reference,
            NO_ALLELES,
            Some(params),
            Verbosity::Normal,
        )
        .unwrap();
        let calls: Vec<(u32, u32, u32, PostState)> = res
            .consensus
            .iter()
            .map(|s| (s.chrom, s.lo, s.hi, effective_state(s)))
            .filter(|c| c.3 != PostState::Neu)
            .collect();
        println!("calls {calls:?}");
        let clones = res.clones.as_ref().expect("CNVs called");
        println!("genotypes {:?}", clones.genotypes);
        // tumour/normal split
        let (mut tp, mut tn, mut n) = (0, 0, 0);
        for (row, &c) in res.cells.iter().enumerate() {
            let tumour = clones.p_tumour[row] > 0.5;
            let truth_t = truth[c as usize] > 0;
            n += 1;
            if tumour && truth_t {
                tp += 1;
            }
            if !tumour && !truth_t {
                tn += 1;
            }
        }
        let acc = (tp + tn) as f64 / n as f64;
        println!("tumour/normal accuracy {acc:.3}");
        // clone: the genotype's event count is the truth label here
        let hit = res
            .cells
            .iter()
            .enumerate()
            .filter(|&(row, &c)| {
                clones.genotypes[clones.clone[row] as usize].len() == truth[c as usize] as usize
            })
            .count();
        let clone_acc = hit as f64 / n as f64;
        println!("clone accuracy {clone_acc:.3}");
        assert!(clone_acc > 0.9);
        assert!(calls.iter().any(|c| c.0 == 2 && c.3 == PostState::Amp));
        assert!(calls.iter().any(|c| c.0 == 3 && c.3 == PostState::Del));
        assert!(acc > 0.95);
    }

    /// A source that copies each block into its own buffers, as a store would.
    struct Copying<'a>(CsrCounts<'a>);

    impl CellBlocks for Copying<'_> {
        fn n_cells(&self) -> usize {
            self.0.n_cells()
        }

        fn n_genes(&self) -> usize {
            self.0.n_genes
        }

        fn with_block<R>(
            &self,
            lo: usize,
            hi: usize,
            f: impl FnOnce(&CsrCounts<'_>) -> Result<R, CnvErrors>,
        ) -> Result<R, CnvErrors> {
            let (a, b) = (self.0.indptr[lo] as usize, self.0.indptr[hi] as usize);
            let indptr: Vec<u32> = self.0.indptr[lo..=hi]
                .iter()
                .map(|&p| p - a as u32)
                .collect();
            let (idx, val) = (self.0.indices[a..b].to_vec(), self.0.data[a..b].to_vec());
            f(&CsrCounts::new(&indptr, &idx, &val, self.0.n_genes)?)
        }
    }

    #[test]
    fn test_run_cnv_blocks_match_single_pass() {
        let (indptr, indices, data, chrom, start, end, lambda, truth) = simulate(7);
        // two empty cells first: with one-cell blocks, the leading blocks have
        // no kept cells
        let n_empty = 2u32;
        let indptr: Vec<u32> = std::iter::repeat_n(0, n_empty as usize)
            .chain(indptr)
            .collect();
        let counts = CsrCounts::new(&indptr, &indices, &data, chrom.len()).unwrap();
        let normal: Vec<u32> = (0..truth.len() as u32)
            .filter(|&c| truth[c as usize] == 0)
            .map(|c| c + n_empty)
            .rev()
            .collect();
        // a second profile with chr 4 shifted, renormalised
        let mut second: Vec<f64> = lambda
            .iter()
            .zip(&chrom)
            .map(|(&l, &c)| if c == 4 { 1.6 * l } else { l })
            .collect();
        let tot: f64 = second.iter().sum();
        second.iter_mut().for_each(|l| *l /= tot);
        let two: Vec<f64> = lambda.iter().chain(&second).copied().collect();
        let parity: Vec<u32> = normal.iter().map(|&c| c % 2).collect();
        let refs = [
            Reference::Profiles {
                lambda: &lambda,
                n_ref: 1,
            },
            Reference::Profiles {
                lambda: &two,
                n_ref: 2,
            },
            Reference::Cells(&normal),
            Reference::Groups {
                cells: &normal,
                group: &parity,
                n_ref: 2,
            },
        ];
        let copied = Copying(counts);
        let params = |block_cells| {
            Some(CnvParams {
                block_cells,
                ..Default::default()
            })
        };
        for (k, reference) in refs.iter().enumerate() {
            let whole = run_cnv(
                &counts,
                &chrom,
                &start,
                &end,
                reference,
                NO_ALLELES,
                params(usize::MAX),
                Verbosity::Quiet,
            )
            .unwrap();
            assert!(whole.cells.iter().all(|&c| c >= n_empty));
            if k == 1 {
                // both profiles are chosen by some cells, so the per-cell
                // reference path is exercised
                for r in 0..2 {
                    assert!(whole.refs.contains(&Some(r)), "profile {r} unused");
                }
            }
            for block_cells in [37, 1] {
                let blocked = run_cnv(
                    &copied,
                    &chrom,
                    &start,
                    &end,
                    reference,
                    NO_ALLELES,
                    params(block_cells),
                    Verbosity::Quiet,
                )
                .unwrap();
                assert_eq!(whole.refs, blocked.refs);
                assert_eq!(whole.cells, blocked.cells);
                assert_eq!(whole.bins.data, blocked.bins.data);
                assert_eq!(whole.bins.n_cells, blocked.bins.n_cells);
                let segs = |r: &CnvResult<f64>| -> Vec<(u32, u32, u32)> {
                    r.consensus.iter().map(|s| (s.chrom, s.lo, s.hi)).collect()
                };
                assert_eq!(segs(&whole), segs(&blocked));
                let (pw, pb) = (
                    whole.posteriors.as_ref().unwrap(),
                    blocked.posteriors.as_ref().unwrap(),
                );
                assert_eq!(pw.cells, pb.cells);
                assert_eq!(pw.log_odds, pb.log_odds);
                assert_eq!(pw.mu, pb.mu);
                assert_eq!(
                    whole.clones.as_ref().unwrap().p_tumour,
                    blocked.clones.as_ref().unwrap().p_tumour
                );
            }
        }
    }

    #[test]
    fn test_run_cnv_groups_match_cells_and_profiles() {
        let (indptr, indices, data, chrom, start, end, _, truth) = simulate(7);
        let counts = CsrCounts::new(&indptr, &indices, &data, chrom.len()).unwrap();
        let normal: Vec<u32> = (0..truth.len() as u32)
            .filter(|&c| truth[c as usize] == 0)
            .collect();
        let run = |reference: &Reference<'_, f64>| {
            run_cnv(
                &counts,
                &chrom,
                &start,
                &end,
                reference,
                NO_ALLELES,
                None,
                Verbosity::Quiet,
            )
            .unwrap()
        };
        let same = |a: &CnvResult<f64>, b: &CnvResult<f64>| {
            assert_eq!(a.refs, b.refs);
            assert_eq!(a.cells, b.cells);
            assert_eq!(a.bins.data, b.bins.data);
            assert_eq!(
                a.clones.as_ref().unwrap().p_tumour,
                b.clones.as_ref().unwrap().p_tumour
            );
        };

        // one label is the pooled reference
        let zeros = vec![0u32; normal.len()];
        let cells = run(&Reference::Cells(&normal));
        let one = run(&Reference::Groups {
            cells: &normal,
            group: &zeros,
            n_ref: 1,
        });
        same(&cells, &one);

        // two labels equal the profiles pooled from the same cells
        let parity: Vec<u32> = normal.iter().map(|&c| c % 2).collect();
        let groups = run(&Reference::Groups {
            cells: &normal,
            group: &parity,
            n_ref: 2,
        });
        let mut lambda = Vec::new();
        for r in 0..2 {
            let list: Vec<u32> = normal.iter().copied().filter(|&c| c % 2 == r).collect();
            lambda.extend(profile_from_sums(&counts.gene_sums(Some(&list)).unwrap()).unwrap());
        }
        let profiles = run(&Reference::Profiles {
            lambda: &lambda,
            n_ref: 2,
        });
        same(&groups, &profiles);
        for r in 0..2 {
            assert!(groups.refs.contains(&Some(r)), "profile {r} unused");
        }
    }

    /// Expression and phased allele counts of normal cells and one tumour
    /// clone (SPEC 12).
    struct AlleleSim {
        /// CSR row offsets of the counts
        indptr: Vec<u32>,
        /// Gene per nonzero
        indices: Vec<u32>,
        /// Count per nonzero
        data: Vec<u32>,
        /// Chromosome per gene
        chrom: Vec<u32>,
        /// Start per gene
        start: Vec<u64>,
        /// End per gene
        end: Vec<u64>,
        /// Reference profile
        lambda: Vec<f64>,
        /// Tumour flag per cell
        tumour: Vec<bool>,
        /// Chromosome per SNP
        s_chrom: Vec<u32>,
        /// Position per SNP
        s_pos: Vec<u64>,
        /// cM per SNP
        s_cm: Vec<f64>,
        /// Given phase per SNP
        s_hap1: Vec<bool>,
        /// CSR row offsets of the allele counts
        a_indptr: Vec<u32>,
        /// SNP per nonzero
        a_indices: Vec<u32>,
        /// Alt count per nonzero
        a_ad: Vec<u32>,
        /// Depth per nonzero
        a_dp: Vec<u32>,
    }

    /// 4 chromosomes x 750 genes, 250 normal and 350 tumour cells, rows
    /// shuffled. The tumour carries copy-neutral LOH on chr 2 genes 0..400
    /// (expression unchanged) and a single-copy deletion on chr 3 genes
    /// 200..600. One het SNP inside each gene plus one between genes; a cell
    /// reads a SNP with probability 0.05 at depth `1 + Poisson(1)`, alt
    /// counts beta-binomial (gamma 20) around the share of the alt
    /// haplotype. The given phase is the truth with switch errors at rate
    /// 0.02 per SNP.
    fn simulate_alleles(seed: u64) -> AlleleSim {
        let mut rng = StdRng::seed_from_u64(seed);
        let (n_chr, per) = (4u32, 750usize);
        let g = n_chr as usize * per;
        let ln = LogNormal::new(0.0, 1.5).unwrap();
        let mut lambda: Vec<f64> = (0..g).map(|_| ln.sample(&mut rng)).collect();
        let tot: f64 = lambda.iter().sum();
        lambda.iter_mut().for_each(|l| *l /= tot);
        let chrom: Vec<u32> = (0..g).map(|i| 1 + (i / per) as u32).collect();
        let start: Vec<u64> = (0..g).map(|i| 1_000 + 10_000 * (i % per) as u64).collect();
        let end: Vec<u64> = start.iter().map(|s| s + 5_000).collect();
        let loh = |i: usize| i / per == 1 && i % per < 400;
        let del = |i: usize| i / per == 2 && (200..600).contains(&(i % per));
        let mut tumour: Vec<bool> = (0..600).map(|c| c >= 250).collect();
        for i in (1..tumour.len()).rev() {
            let j = (rand::Rng::random::<u64>(&mut rng) % (i as u64 + 1)) as usize;
            tumour.swap(i, j);
        }
        let noise = Normal::<f64>::new(0.0, 0.3).unwrap();
        let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
        for &t in &tumour {
            let d = 4_000.0 * (0.5 + rand::Rng::random::<f64>(&mut rng));
            for i in 0..g {
                let phi = if t && del(i) { 0.5 } else { 1.0 };
                let rate = d * lambda[i] * phi * noise.sample(&mut rng).exp();
                let y = Poisson::new(rate.max(1e-12)).unwrap().sample(&mut rng) as u32;
                if y > 0 {
                    indices.push(i as u32);
                    data.push(y);
                }
            }
            indptr.push(indices.len() as u32);
        }

        // SNPs: inside gene i, then between genes i and i + 1
        let mut snp_gene = Vec::new();
        let (mut s_chrom, mut s_pos) = (Vec::new(), Vec::new());
        for i in 0..g {
            for off in [2_000, 7_500] {
                snp_gene.push(i);
                s_chrom.push(chrom[i]);
                s_pos.push(start[i] + off);
            }
        }
        let n_snps = s_pos.len();
        let s_cm: Vec<f64> = s_pos.iter().map(|&p| p as f64 / 1e6).collect();
        let alt_a: Vec<bool> = (0..n_snps)
            .map(|_| rand::Rng::random_bool(&mut rng, 0.5))
            .collect();
        let mut flip = false;
        let s_hap1: Vec<bool> = (0..n_snps)
            .map(|j| {
                if j > 0 && (s_chrom[j] != s_chrom[j - 1] || rand::Rng::random_bool(&mut rng, 0.02))
                {
                    flip = !flip;
                }
                alt_a[j] ^ flip
            })
            .collect();
        let depth = Poisson::new(1.0).unwrap();
        let (mut a_indptr, mut a_indices, mut a_ad, mut a_dp) =
            (vec![0u32], Vec::new(), Vec::new(), Vec::new());
        for &t in &tumour {
            for j in 0..n_snps {
                if !rand::Rng::random_bool(&mut rng, 0.05) {
                    continue;
                }
                let dp = 1 + depth.sample(&mut rng) as u32;
                // haplotype A share: LOH and the deletion keep A only
                let i = snp_gene[j];
                let a = if t && (loh(i) || del(i)) { 0.99 } else { 0.5 };
                let p_alt = if alt_a[j] { a } else { 1.0 - a };
                let p = Beta::new(20.0 * p_alt, 20.0 * (1.0 - p_alt))
                    .unwrap()
                    .sample(&mut rng);
                let ad = Binomial::new(dp as u64, p).unwrap().sample(&mut rng) as u32;
                a_indices.push(j as u32);
                a_ad.push(ad);
                a_dp.push(dp);
            }
            a_indptr.push(a_indices.len() as u32);
        }
        AlleleSim {
            indptr,
            indices,
            data,
            chrom,
            start,
            end,
            lambda,
            tumour,
            s_chrom,
            s_pos,
            s_cm,
            s_hap1,
            a_indptr,
            a_indices,
            a_ad,
            a_dp,
        }
    }

    impl AlleleSim {
        /// The allele counts.
        fn alleles(&self) -> AlleleCsr<'_> {
            AlleleCsr::new(
                &self.a_indptr,
                &self.a_indices,
                &self.a_ad,
                &self.a_dp,
                self.s_pos.len(),
            )
            .unwrap()
        }

        /// The allele input on some allele source.
        fn input<'a, A: AlleleBlocks>(&'a self, counts: &'a A) -> AlleleInput<'a, A> {
            AlleleInput {
                chrom: &self.s_chrom,
                pos: &self.s_pos,
                cm: &self.s_cm,
                alt_on_hap1: &self.s_hap1,
                counts,
            }
        }

        /// Run the pipeline.
        fn run<A: AlleleBlocks>(
            &self,
            counts: &impl CellBlocks,
            alleles: Option<AlleleInput<'_, A>>,
            params: CnvParams,
        ) -> CnvResult<f64> {
            run_cnv(
                counts,
                &self.chrom,
                &self.start,
                &self.end,
                &Reference::Profiles {
                    lambda: &self.lambda,
                    n_ref: 1,
                },
                alleles,
                Some(params),
                Verbosity::Quiet,
            )
            .unwrap()
        }
    }

    /// Non-neutral consensus calls as `(chrom, gene lo, gene hi, state)`.
    fn calls(res: &CnvResult<f64>) -> Vec<(u32, u32, u32, PostState)> {
        let segs = match res.axis.as_ref() {
            Some(axis) => segments_on_genes(&res.consensus, axis),
            None => res.consensus.clone(),
        };
        segs.iter()
            .map(|s| (s.chrom, s.lo, s.hi, effective_state(s)))
            .filter(|c| c.3 != PostState::Neu)
            .collect()
    }

    #[test]
    fn test_run_cnv_alleles_call_loh_and_tumour() {
        let sim = simulate_alleles(3);
        let counts = CsrCounts::new(&sim.indptr, &sim.indices, &sim.data, sim.chrom.len()).unwrap();
        let alleles = sim.alleles();

        let tier0 = sim.run(&counts, NO_ALLELES, CnvParams::default());
        let c0 = calls(&tier0);
        println!("tier 0 calls {c0:?}");
        // copy-neutral LOH is invisible to expression
        assert!(c0.iter().all(|c| c.0 != 2));

        let res = sim.run(&counts, Some(sim.input(&alleles)), CnvParams::default());
        let c1 = calls(&res);
        println!("allele calls {c1:?}, iterations {}", res.n_iter);
        assert_eq!(res.n_iter, 2);
        let per = 750u32;
        let overlap = |c: &(u32, u32, u32, PostState), lo: u32, hi: u32| {
            c.2.min(hi).saturating_sub(c.1.max(lo)) as f64 / (hi - lo) as f64
        };
        assert!(
            c1.iter()
                .any(|c| c.0 == 2 && c.3 == PostState::Loh && overlap(c, per, per + 400) > 0.8),
            "LOH on chr 2 not called"
        );
        assert!(
            c1.iter().any(|c| c.0 == 3
                && c.3 == PostState::Del
                && overlap(c, 2 * per + 200, 2 * per + 600) > 0.8),
            "deletion on chr 3 not called"
        );
        assert!(c1.iter().all(|c| c.0 == 2 || c.0 == 3));

        let cl = res.clones_joint.as_ref().expect("CNVs called");
        assert!(res.clones.is_none());
        let hit = res
            .cells
            .iter()
            .enumerate()
            .filter(|&(row, &c)| (cl.p_cnv[row] > 0.5) == sim.tumour[c as usize])
            .count();
        let acc = hit as f64 / res.cells.len() as f64;
        println!("tumour/normal accuracy {acc:.3}");
        assert!(acc > 0.98);
    }

    #[test]
    fn test_run_cnv_alleles_independent_of_blocks_and_threads() {
        let sim = simulate_alleles(5);
        let counts = CsrCounts::new(&sim.indptr, &sim.indices, &sim.data, sim.chrom.len()).unwrap();
        let alleles = sim.alleles();
        let copied = Copying(counts);
        let params = |block_cells| CnvParams {
            block_cells,
            ..Default::default()
        };
        let same = |a: &CnvResult<f64>, b: &CnvResult<f64>| {
            assert_eq!(a.n_iter, b.n_iter);
            assert_eq!(a.consensus, b.consensus);
            assert_eq!(a.multi_state, b.multi_state);
            let (ha, hb) = (
                a.haplotypes.as_ref().unwrap(),
                b.haplotypes.as_ref().unwrap(),
            );
            assert_eq!(ha.col, hb.col);
            assert_eq!(ha.alt_major, hb.alt_major);
            let (ja, jb) = (a.joint.as_ref().unwrap(), b.joint.as_ref().unwrap());
            assert_eq!(ja.major, jb.major);
            assert_eq!(ja.total, jb.total);
            // NaN marks missing sides, so compare bits
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&ja.log_odds), bits(&jb.log_odds));
            assert_eq!(a.entropy, b.entropy);
            let (ca, cb) = (
                a.clones_joint.as_ref().unwrap(),
                b.clones_joint.as_ref().unwrap(),
            );
            assert_eq!(ca.clone, cb.clone);
            assert_eq!(bits(&ca.prob), bits(&cb.prob));
        };
        let whole = sim.run(&counts, Some(sim.input(&alleles)), params(usize::MAX));
        assert!(whole.clones_joint.is_some());
        for block_cells in [37, 1] {
            let blocked = sim.run(&copied, Some(sim.input(&alleles)), params(block_cells));
            same(&whole, &blocked);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let single = pool.install(|| sim.run(&counts, Some(sim.input(&alleles)), params(64)));
        same(&whole, &single);
    }

    #[test]
    fn test_run_cnv_alleles_check_cell_axis() {
        let sim = simulate_alleles(3);
        let counts = CsrCounts::new(&sim.indptr, &sim.indices, &sim.data, sim.chrom.len()).unwrap();
        let n = sim.a_indptr.len() - 1;
        let short = AlleleCsr::new(
            &sim.a_indptr[..n],
            &sim.a_indices[..sim.a_indptr[n - 1] as usize],
            &sim.a_ad[..sim.a_indptr[n - 1] as usize],
            &sim.a_dp[..sim.a_indptr[n - 1] as usize],
            sim.s_pos.len(),
        )
        .unwrap();
        let err = run_cnv(
            &counts,
            &sim.chrom,
            &sim.start,
            &sim.end,
            &Reference::Profiles {
                lambda: &sim.lambda,
                n_ref: 1,
            },
            Some(sim.input(&short)),
            None,
            Verbosity::Quiet,
        );
        assert!(matches!(err, Err(CnvErrors::ShapeMismatch { .. })));
    }
}
