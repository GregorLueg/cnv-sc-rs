//! Common diploid region across pseudobulks (SPEC 12.5,
//! `find_common_diploid`, N/R/utils.R:1114-1338).
//!
//! Per bulk, the 5-state allele HMM marks allelically balanced stretches.
//! Balanced stretches with enough SNPs and genes become candidates; the
//! candidates whose expression level is indistinguishable across all bulks
//! form cliques of a graph, and the clique with the lowest expression is the
//! diploid one if another clique sits clearly above it (a 4-copy balanced
//! gain). Bulks run in parallel for the HMM; the rest is small.

use rayon::prelude::*;
use statrs::function::beta::checked_beta_reg;

use crate::allele_segments::n_distinct_genes;
use crate::errors::CnvErrors;
use crate::genome::chrom_runs;
use crate::hmm::HmmParams;
use crate::hmm::allele_s5::decode_allele_s5;
use crate::joint::JointBulk;
use crate::segments::{Ranges, reduce_ranges, setdiff_ranges, smooth_labels};
use crate::utils::traits::CnvFloat;

////////////
// Consts //
////////////

/// A candidate needs more than this many SNPs with `DP >= BAL_MIN_DEPTH` in
/// some bulk (N/R/utils.R:1197).
const BAL_MIN_SNPS: usize = 50;

/// Depth a SNP needs to count towards [`BAL_MIN_SNPS`] (N/R/utils.R:1193).
const BAL_MIN_DEPTH: u32 = 5;

/// A candidate needs more than this many rows with a gene in the same bulk
/// (N/R/utils.R:1197).
const BAL_MIN_GENES: usize = 50;

///////////
// Types //
///////////

/// Parameters of the common diploid search (SPEC 12.5).
#[derive(Clone, Copy, Debug)]
pub struct DiploidParams {
    /// Transition probability of the 5-state allele HMM
    pub t: f64,
    /// Imbalance of the `theta_1` states
    pub theta_min: f64,
    /// Beta-binomial dispersion
    pub gamma: f64,
    /// Runs with at most this many distinct genes are smoothed away
    pub min_genes: usize,
    /// Fold change between cliques that enables the quadruploid split
    pub fc_min: f64,
    /// Holm-adjusted p-value above which two candidates are linked
    pub alpha: f64,
}

impl DiploidParams {
    /// Create parameters.
    ///
    /// ### Params
    ///
    /// * `t` - Transition probability, in `(0, 1]`
    /// * `theta_min` - Imbalance of the `theta_1` states, in `[0, 0.5)`
    /// * `gamma` - Beta-binomial dispersion, `> 0`
    /// * `min_genes` - Smoothing threshold
    /// * `fc_min` - Fold change threshold, `> 0`
    /// * `alpha` - Edge threshold on the adjusted p-value
    ///
    /// ### Returns
    ///
    /// The parameter struct.
    pub fn new(
        t: f64,
        theta_min: f64,
        gamma: f64,
        min_genes: usize,
        fc_min: f64,
        alpha: f64,
    ) -> Self {
        Self {
            t,
            theta_min,
            gamma,
            min_genes,
            fc_min,
            alpha,
        }
    }
}

impl Default for DiploidParams {
    /// numbat's `find_common_diploid` defaults as `run_group_hmms` calls it
    /// (N/R/utils.R:1114-1116, N/R/main.R:820).
    fn default() -> Self {
        Self {
            t: 1e-5,
            theta_min: 0.08,
            gamma: 20.0,
            min_genes: 10,
            fc_min: 0.25f64.exp2(),
            alpha: 1e-4,
        }
    }
}

/// Smoothed allele label of a row (`cnv_state` of the 5-state HMM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Balance {
    /// Balanced (`neu`)
    Neu,
    /// `theta_1_up` or `theta_1_down`
    Theta1,
    /// `theta_2_up` or `theta_2_down`
    Theta2,
}

/// One pairwise test of two candidates (SPEC 12.5 step 5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairTest {
    /// First candidate, partition index
    pub i: usize,
    /// Second candidate, partition index
    pub j: usize,
    /// Simes combination over bulks, unclamped
    pub p: f64,
    /// Holm-adjusted `p`
    pub q: f64,
}

/// Result of [`find_common_diploid`].
#[derive(Clone, Debug)]
pub struct CommonDiploid {
    /// Partition segments `(chrom, start, end)`, closed, sorted; numbat names
    /// them chromosome plus letter in this order
    pub partition: Vec<(u32, u64, u64)>,
    /// Whether each partition segment comes from the imbalanced union
    pub imbalanced: Vec<bool>,
    /// Balanced candidates, partition indices in partition order
    pub candidates: Vec<usize>,
    /// Pairwise tests (empty with fewer than two candidates)
    pub tests: Vec<PairTest>,
    /// Maximal cliques of partition indices, members ascending, cliques in
    /// lexicographic order (D14)
    pub cliques: Vec<Vec<usize>>,
    /// `bulks x cliques` row-major mean `lnFC`; `NaN` rows for bulks without
    /// candidate genes
    pub fc: Vec<f64>,
    /// Diploid partition segments, ascending
    pub diploid_segs: Vec<usize>,
    /// numbat's `bamp`: true when no candidate exists or the quadruploid
    /// split fired
    pub quadruploid: bool,
    /// Per bulk and row, its partition segment; `None` where numbat's inner
    /// join drops the row (outside every segment)
    pub seg: Vec<Vec<Option<u32>>>,
    /// Per bulk and row, whether it is diploid (false where `seg` is `None`)
    pub diploid: Vec<Vec<bool>>,
}

/////////////
// Helpers //
/////////////

/// Smoothed allele labels of one bulk (SPEC 12.5 steps 1-2).
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `params` - Search parameters
///
/// ### Returns
///
/// The label per row, or an input error.
fn balance_labels<T: CnvFloat>(
    bulk: &JointBulk<T>,
    params: &DiploidParams,
) -> Result<Vec<Balance>, CnvErrors> {
    bulk.check()?;
    let hmm = HmmParams {
        t: params.t,
        theta_min: params.theta_min,
        gamma: params.gamma,
        ..HmmParams::default()
    };
    let path = decode_allele_s5(&bulk.chrom, &bulk.pad, &bulk.dp, &bulk.p_s, &hmm)?;
    let raw: Vec<Balance> = path
        .iter()
        .map(|&s| match s {
            0 => Balance::Neu,
            1 | 2 => Balance::Theta1,
            _ => Balance::Theta2,
        })
        .collect();
    smooth_labels(
        &bulk.chrom,
        &raw,
        params.min_genes,
        Balance::Neu,
        |lo, hi| n_distinct_genes(&bulk.gene[lo..hi]),
    )
}

/// Closed bp ranges of the label runs of one bulk, split into balanced and
/// imbalanced.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `labels` - Smoothed labels
///
/// ### Returns
///
/// `(neutral, imbalanced)` ranges, or an input error.
fn label_ranges<T: CnvFloat>(
    bulk: &JointBulk<T>,
    labels: &[Balance],
) -> Result<(Ranges, Ranges), CnvErrors> {
    let (mut neu, mut imbal) = (Vec::new(), Vec::new());
    for (clo, chi) in chrom_runs(&bulk.chrom)? {
        let mut lo = clo;
        for i in clo + 1..=chi {
            if i == chi || labels[i] != labels[lo] {
                let p = &bulk.pos[lo..i];
                let iv = (
                    bulk.chrom[lo],
                    *p.iter().min().expect("non-empty run"),
                    *p.iter().max().expect("non-empty run"),
                );
                if labels[lo] == Balance::Neu {
                    neu.push(iv);
                } else {
                    imbal.push(iv);
                }
                lo = i;
            }
        }
    }
    Ok((neu, imbal))
}

/// Partition segment holding a position.
///
/// ### Params
///
/// * `part` - Disjoint sorted closed ranges
/// * `chrom` - Chromosome
/// * `pos` - Base pair
///
/// ### Returns
///
/// The index, `None` outside every range.
fn find_segment(part: &[(u32, u64, u64)], chrom: u32, pos: u64) -> Option<u32> {
    let k = part.partition_point(|&(c, s, _)| (c, s) <= (chrom, pos));
    let (c, _, e) = *part.get(k.checked_sub(1)?)?;
    (c == chrom && pos <= e).then_some((k - 1) as u32)
}

/// R's `mean`: the sum divided by `n`, then one refinement pass.
///
/// ### Params
///
/// * `x` - Values, non-empty
///
/// ### Returns
///
/// The mean.
fn mean(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    m + x.iter().map(|v| v - m).sum::<f64>() / n
}

/// Welch two-sample t-test p-value (`t_test_pval`, N/R/utils.R:1788-1794,
/// with R's `t.test` defaults).
///
/// `p = 2 P(T_df < -|t|) = I_{df / (df + t^2)}(df / 2, 1 / 2)`. numbat
/// errors when both samples are constant (zero standard error); this
/// returns 1 there.
///
/// ### Params
///
/// * `x` - First sample
/// * `y` - Second sample
///
/// ### Returns
///
/// The two-sided p-value; 1 if either sample has at most one value.
fn welch_p(x: &[f64], y: &[f64]) -> f64 {
    if x.len() <= 1 || y.len() <= 1 {
        return 1.0;
    }
    let var =
        |v: &[f64], m: f64| v.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (v.len() - 1) as f64;
    let (mx, my) = (mean(x), mean(y));
    let sx = var(x, mx) / x.len() as f64;
    let sy = var(y, my) / y.len() as f64;
    let se2 = sx + sy;
    if se2 <= 0.0 {
        return 1.0;
    }
    let df = se2 * se2 / (sx * sx / (x.len() - 1) as f64 + sy * sy / (y.len() - 1) as f64);
    let t = (mx - my) / se2.sqrt();
    checked_beta_reg(df / 2.0, 0.5, df / (df + t * t)).unwrap_or(f64::NAN)
}

/// Holm's step-down adjustment (`p.adjust(method = "holm")`).
///
/// ### Params
///
/// * `p` - p-values
///
/// ### Returns
///
/// Adjusted values, clamped to 1, in input order.
fn holm(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut o: Vec<usize> = (0..n).collect();
    o.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut q = vec![0.0; n];
    let mut run = f64::NEG_INFINITY;
    for (i, &k) in o.iter().enumerate() {
        run = run.max((n - i) as f64 * p[k]);
        q[k] = run.min(1.0);
    }
    q
}

/// Maximal cliques by Bron-Kerbosch with pivoting, in D14 order.
///
/// ### Params
///
/// * `adj` - Symmetric adjacency, no self loops
///
/// ### Returns
///
/// Every maximal clique (isolated vertices included), members ascending,
/// cliques sorted lexicographically.
///
/// ### References
///
/// Bron and Kerbosch, Communications of the ACM 16(9):575 (1973); pivoting
/// after Tomita et al., Theoretical Computer Science 363(1):28 (2006).
fn maximal_cliques(adj: &[Vec<bool>]) -> Vec<Vec<usize>> {
    /// One Bron-Kerbosch step.
    ///
    /// ### Params
    ///
    /// * `r` - Current clique
    /// * `p` - Candidates that extend `r`
    /// * `x` - Vertices already tried
    /// * `adj` - Adjacency
    /// * `out` - Collected cliques
    fn step(
        r: &mut Vec<usize>,
        mut p: Vec<usize>,
        mut x: Vec<usize>,
        adj: &[Vec<bool>],
        out: &mut Vec<Vec<usize>>,
    ) {
        let Some(&u) = p.iter().chain(&x).max_by_key(|&&u| {
            // first vertex with the most neighbours in p
            (
                p.iter().filter(|&&v| adj[u][v]).count(),
                std::cmp::Reverse(u),
            )
        }) else {
            let mut c = r.clone();
            c.sort_unstable();
            out.push(c);
            return;
        };
        let branch: Vec<usize> = p.iter().copied().filter(|&v| !adj[u][v]).collect();
        for v in branch {
            r.push(v);
            let p2 = p.iter().copied().filter(|&w| adj[v][w]).collect();
            let x2 = x.iter().copied().filter(|&w| adj[v][w]).collect();
            step(r, p2, x2, adj, out);
            r.pop();
            p.retain(|&w| w != v);
            x.push(v);
        }
    }
    let mut out = Vec::new();
    step(
        &mut Vec::new(),
        (0..adj.len()).collect(),
        Vec::new(),
        adj,
        &mut out,
    );
    out.sort();
    out
}

//////////
// Main //
//////////

/// Find the common diploid region of a set of pseudobulks (SPEC 12.5,
/// `find_common_diploid` with `grouping = 'clique'`).
///
/// 1. Per bulk, the 5-state allele HMM, labels stripped of `_up`/`_down`,
///    smoothed on distinct genes (`min_genes`, D3).
/// 2. The partition: the union of all imbalanced runs, plus the union of
///    balanced runs minus it (pieces with `end > start` only), sorted.
///    Rows map to the segment holding their position; a row outside all of
///    them is dropped, as numbat's inner join does.
/// 3. Candidates: segments of the balanced fill (never the imbalanced
///    union: numbat's `cnv_state == 'neu'` reads the partition's label after
///    `annot_consensus`, N/R/utils.R:1188-1199) where some bulk has more than
///    50 rows with a gene and more than 50 SNPs with `DP >= 5`.
/// 4. None: every segment holding a row is diploid. One: it is. Otherwise
///    Welch t-tests on `lnFC` per bulk and pair, Simes over bulks
///    (unclamped), Holm over pairs, an edge where `q > alpha`, maximal
///    cliques (D14 order), the clique with the lowest mean `lnFC` (per-bulk
///    argmin, its modes, then the lowest minimum over bulks; ties to the
///    first), and the quadruploid split if `exp(max FC - FC*) > fc_min`.
///
/// Where numbat errors on degenerate input (both t-test samples constant,
/// `NA` in the fold change matrix), this carries on: the t-test gives 1,
/// `NaN` fold changes are skipped, and with no finite clique minimum the
/// first mode wins.
///
/// Candidates come in partition order; numbat sorts segment names with
/// `mixedsort`, which differs after 26 segments on a chromosome (`aa`
/// before `z`). That only moves ties (D14).
///
/// ### Params
///
/// * `bulks` - Joint sequences of all bulks; rows of a bulk in axis order
/// * `params` - Search parameters
///
/// ### Returns
///
/// The partition, the tests and the per-row diploid flags, or an input
/// error.
pub fn find_common_diploid<T: CnvFloat>(
    bulks: &[JointBulk<T>],
    params: &DiploidParams,
) -> Result<CommonDiploid, CnvErrors> {
    // steps 1-2
    let labels: Vec<Vec<Balance>> = bulks
        .par_iter()
        .map(|b| balance_labels(b, params))
        .collect::<Result<_, _>>()?;
    let (mut neu, mut imbal): (Ranges, Ranges) = (Vec::new(), Vec::new());
    for (b, lab) in bulks.iter().zip(&labels) {
        let (n, i) = label_ranges(b, lab)?;
        neu.extend(n);
        imbal.extend(i);
    }
    let imbal = reduce_ranges(imbal);
    let gaps = setdiff_ranges(neu, imbal.clone());
    let mut part: Vec<((u32, u64, u64), bool)> = imbal.into_iter().map(|r| (r, true)).collect();
    part.extend(gaps.into_iter().filter(|r| r.2 > r.1).map(|r| (r, false)));
    part.sort_unstable();
    let partition: Vec<(u32, u64, u64)> = part.iter().map(|p| p.0).collect();
    let imbalanced: Vec<bool> = part.iter().map(|p| p.1).collect();
    let seg: Vec<Vec<Option<u32>>> = bulks
        .iter()
        .map(|b| {
            (0..b.len())
                .map(|i| find_segment(&partition, b.chrom[i], b.pos[i]))
                .collect()
        })
        .collect();

    // step 3
    let n_part = partition.len();
    let mut is_cand = vec![false; n_part];
    for (b, sg) in bulks.iter().zip(&seg) {
        let mut snps = vec![0usize; n_part];
        let mut genes = vec![0usize; n_part];
        for i in 0..b.len() {
            let Some(p) = sg[i] else { continue };
            if imbalanced[p as usize] {
                continue;
            }
            snps[p as usize] += usize::from(b.dp[i] >= BAL_MIN_DEPTH);
            genes[p as usize] += usize::from(b.gene[i].is_some());
        }
        for p in 0..n_part {
            is_cand[p] |= genes[p] > BAL_MIN_GENES && snps[p] > BAL_MIN_SNPS;
        }
    }
    let candidates: Vec<usize> = (0..n_part).filter(|&p| is_cand[p]).collect();

    let mut out = CommonDiploid {
        partition,
        imbalanced,
        candidates,
        tests: Vec::new(),
        cliques: Vec::new(),
        fc: Vec::new(),
        diploid_segs: Vec::new(),
        quadruploid: false,
        diploid: Vec::new(),
        seg,
    };

    // step 4
    match out.candidates.len() {
        0 => {
            let mut held: Vec<usize> = out
                .seg
                .iter()
                .flatten()
                .flatten()
                .map(|&p| p as usize)
                .collect();
            held.sort_unstable();
            held.dedup();
            out.diploid_segs = held;
            out.quadruploid = true;
        }
        1 => out.diploid_segs = out.candidates.clone(),
        _ => test_candidates(bulks, &mut out, params),
    }
    let mut is_dip = vec![false; n_part];
    for &p in &out.diploid_segs {
        is_dip[p] = true;
    }
    out.diploid = out
        .seg
        .iter()
        .map(|sg| {
            sg.iter()
                .map(|p| p.is_some_and(|p| is_dip[p as usize]))
                .collect()
        })
        .collect();
    Ok(out)
}

/// Tests, cliques and the diploid clique for two or more candidates
/// (SPEC 12.5 step 5, N/R/utils.R:1210-1320).
///
/// ### Params
///
/// * `bulks` - Joint sequences
/// * `out` - Result with partition, candidates and row segments; tests,
///   cliques, `fc`, `diploid_segs` and `quadruploid` are filled
/// * `params` - Search parameters
fn test_candidates<T: CnvFloat>(
    bulks: &[JointBulk<T>],
    out: &mut CommonDiploid,
    params: &DiploidParams,
) {
    let cand = out.candidates.clone();
    let m = cand.len();
    let mut slot = vec![usize::MAX; out.partition.len()];
    for (k, &p) in cand.iter().enumerate() {
        slot[p] = k;
    }
    // lnFC per bulk and candidate, rows in order
    let lnfc: Vec<Vec<Vec<f64>>> = bulks
        .iter()
        .zip(&out.seg)
        .map(|(b, sg)| {
            let mut v = vec![Vec::new(); m];
            for i in 0..b.len() {
                let Some(p) = sg[i] else { continue };
                let k = slot[p as usize];
                if k == usize::MAX {
                    continue;
                }
                if let Some(x) = b.ln_fc(i) {
                    v[k].push(x);
                }
            }
            v
        })
        .collect();
    let present: Vec<usize> = (0..bulks.len())
        .filter(|&b| lnfc[b].iter().any(|v| !v.is_empty()))
        .collect();

    let mut pairs = Vec::with_capacity(m * (m - 1) / 2);
    for a in 0..m {
        for c in a + 1..m {
            let mut ps: Vec<f64> = present
                .iter()
                .map(|&b| welch_p(&lnfc[b][a], &lnfc[b][c]))
                .collect();
            ps.sort_by(f64::total_cmp);
            let simes = ps
                .iter()
                .enumerate()
                .map(|(k, p)| p / (k + 1) as f64)
                .fold(f64::INFINITY, f64::min);
            pairs.push((a, c, ps.len() as f64 * simes));
        }
    }
    let q = holm(&pairs.iter().map(|x| x.2).collect::<Vec<_>>());
    let mut adj = vec![vec![false; m]; m];
    for (&(a, c, p), &q) in pairs.iter().zip(&q) {
        if q > params.alpha {
            adj[a][c] = true;
            adj[c][a] = true;
        }
        out.tests.push(PairTest {
            i: cand[a],
            j: cand[c],
            p,
            q,
        });
    }
    let cliques = maximal_cliques(&adj);
    let n_k = cliques.len();

    // FC[b, k]: mean lnFC of bulk b over the genes of clique k
    let mut fc = vec![f64::NAN; bulks.len() * n_k];
    for &b in &present {
        for (k, cl) in cliques.iter().enumerate() {
            let vals: Vec<f64> = cl
                .iter()
                .flat_map(|&a| lnfc[b][a].iter().copied())
                .collect();
            if !vals.is_empty() {
                fc[b * n_k + k] = mean(&vals);
            }
        }
    }
    let row = |b: usize| &fc[b * n_k..(b + 1) * n_k];

    // per-bulk argmin (which.min skips NaN), then its modes in order of first
    // appearance
    let mut mins: Vec<usize> = Vec::new();
    for &b in &present {
        let r = row(b);
        let best =
            (0..n_k)
                .filter(|&k| !r[k].is_nan())
                .fold(None, |acc: Option<usize>, k| match acc {
                    Some(a) if r[a] <= r[k] => Some(a),
                    _ => Some(k),
                });
        mins.extend(best);
    }
    let mut uniq: Vec<(usize, usize)> = Vec::new();
    for &k in &mins {
        match uniq.iter_mut().find(|u| u.0 == k) {
            Some(u) => u.1 += 1,
            None => uniq.push((k, 1)),
        }
    }
    let top = uniq.iter().map(|u| u.1).max().unwrap_or(0);
    let modes: Vec<usize> = uniq.iter().filter(|u| u.1 == top).map(|u| u.0).collect();
    // lowest minimum over bulks; min propagates NaN, as R's min
    let col_min = |k: usize| {
        present
            .iter()
            .map(|&b| row(b)[k])
            .fold(f64::INFINITY, |a, v| {
                if a.is_nan() || v.is_nan() {
                    f64::NAN
                } else {
                    a.min(v)
                }
            })
    };
    let k_star = modes
        .iter()
        .copied()
        .filter(|&k| !col_min(k).is_nan())
        .fold(None, |acc: Option<usize>, k| match acc {
            Some(a) if col_min(a) <= col_min(k) => Some(a),
            _ => Some(k),
        })
        .or(modes.first().copied())
        .unwrap_or(0);
    let mut d_max = f64::NEG_INFINITY;
    for &b in &present {
        let r = row(b);
        for k in 0..n_k {
            let v = r[k] - r[k_star];
            if !v.is_nan() {
                d_max = d_max.max(v);
            }
        }
    }
    if d_max.exp() > params.fc_min {
        out.diploid_segs = cliques[k_star].iter().map(|&a| cand[a]).collect();
        out.quadruploid = true;
    } else {
        out.diploid_segs = cand.clone();
    }
    out.cliques = cliques
        .into_iter()
        .map(|c| c.into_iter().map(|a| cand[a]).collect())
        .collect();
    out.fc = fc;
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/fixtures");

    /// Rows of a TSV fixture, header dropped.
    fn read_tsv(name: &str) -> Vec<Vec<String>> {
        let s = std::fs::read_to_string(format!("{FIXTURES}/{name}"))
            .unwrap_or_else(|e| panic!("{name}: {e}; run reference/allele_segments.R"));
        s.lines()
            .skip(1)
            .map(|l| l.split('\t').map(|c| c.trim().to_string()).collect())
            .collect()
    }

    /// Parse an R number, `NA` as `NaN`.
    fn num(s: &str) -> f64 {
        if s == "NA" {
            f64::NAN
        } else {
            s.parse().unwrap()
        }
    }

    /// numbat's `generate_postfix`.
    fn postfix(mut i: usize) -> String {
        let mut s = Vec::new();
        while i > 0 {
            s.push(b'a' + ((i - 1) % 26) as u8);
            i = (i - 1) / 26;
        }
        s.reverse();
        String::from_utf8(s).unwrap()
    }

    /// numbat's names of the partition segments.
    fn names(part: &[(u32, u64, u64)]) -> Vec<String> {
        let mut out = Vec::new();
        let mut k = 0;
        for (i, p) in part.iter().enumerate() {
            k = if i > 0 && part[i - 1].0 == p.0 {
                k + 1
            } else {
                1
            };
            out.push(format!("{}{}", p.0, postfix(k)));
        }
        out
    }

    /// Bulks of a `aseg_dip_*_in.tsv` fixture, rows in file order.
    fn bulks(case: &str) -> (Vec<JointBulk<f64>>, Vec<Vec<String>>) {
        let rows = read_tsv(&format!("aseg_dip_{case}_in.tsv"));
        let real = case == "real";
        let off = usize::from(real);
        let mut ids: HashMap<String, u32> = HashMap::new();
        let mut out: Vec<JointBulk<f64>> = Vec::new();
        let mut sample = String::new();
        for r in &rows {
            if r[0] != sample {
                sample = r[0].clone();
                out.push(JointBulk {
                    axis: vec![],
                    chrom: vec![],
                    pos: vec![],
                    gene: vec![],
                    snp: vec![],
                    y: vec![],
                    lambda: vec![],
                    pad: vec![],
                    dp: vec![],
                    p_s: vec![],
                    d: if real { f64::NAN } else { 1e6 },
                });
            }
            let b = out.last_mut().unwrap();
            if real && b.d.is_nan() && r[6] != "NA" {
                b.d = num(&r[6]);
            }
            let n = ids.len() as u32;
            b.axis.push(b.axis.len() as u32);
            b.chrom.push(r[1].parse().unwrap());
            b.pos.push(r[2].parse().unwrap());
            b.gene
                .push((r[3] != "NA").then(|| *ids.entry(r[3].clone()).or_insert(n)));
            b.y.push(r[4].parse().ok());
            b.lambda.push(if r[5] == "NA" { 0.0 } else { num(&r[5]) });
            let dp: Option<u32> = r[7 + off].parse().ok();
            b.snp.push(dp.map(|_| b.snp.len() as u32));
            b.pad.push(r[6 + off].parse().unwrap_or(0));
            b.dp.push(dp.unwrap_or(0));
            b.p_s.push(num(&r[8 + off]));
        }
        (out, rows)
    }

    /// Check the per-row segments, their labels and the diploid flags
    /// against numbat. `cnv_state` in numbat's output is the partition
    /// segment's label after `annot_consensus`.
    fn check_rows(case: &str, res: &CommonDiploid) {
        let want = read_tsv(&format!("aseg_dip_{case}_rows.tsv"));
        let nm = names(&res.partition);
        let mut k = 0;
        for (b, segs) in res.seg.iter().enumerate() {
            for (i, p) in segs.iter().enumerate() {
                let w = &want[k];
                let p = p.unwrap_or_else(|| panic!("{case} bulk {b} row {i} unmapped")) as usize;
                assert_eq!(nm[p], w[5], "{case} bulk {b} row {i}");
                assert_eq!(res.imbalanced[p], w[4] != "neu", "{case} bulk {b} row {i}");
                assert_eq!(res.diploid[b][i], w[6] == "TRUE", "{case} bulk {b} row {i}");
                k += 1;
            }
        }
        assert_eq!(k, want.len());
    }

    #[test]
    fn test_find_common_diploid_synthetic_vs_numbat() {
        for case in ["synth_a", "synth_b"] {
            let (b, _) = bulks(case);
            let res = find_common_diploid(&b, &DiploidParams::default()).unwrap();
            check_rows(case, &res);
            let nm = names(&res.partition);

            let part = read_tsv(&format!("aseg_dip_{case}_part.tsv"));
            assert_eq!(res.partition.len(), part.len(), "{case}");
            for (k, w) in part.iter().enumerate() {
                assert_eq!(nm[k], w[0]);
                let p = res.partition[k];
                assert_eq!(
                    (p.0, p.1, p.2),
                    (
                        w[1].parse().unwrap(),
                        w[2].parse().unwrap(),
                        w[3].parse().unwrap()
                    ),
                    "{case}"
                );
                assert_eq!(res.imbalanced[k], w[4] != "neu", "{case}");
            }

            let out = &read_tsv(&format!("aseg_dip_{case}_out.tsv"))[0];
            let join = |v: &[usize]| {
                v.iter()
                    .map(|&p| nm[p].as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            assert_eq!(join(&res.candidates), out[0], "{case}");
            assert_eq!(join(&res.diploid_segs), out[1], "{case}");
            assert_eq!(res.quadruploid, out[2] == "TRUE", "{case}");

            let tests = read_tsv(&format!("aseg_dip_{case}_tests.tsv"));
            assert_eq!(res.tests.len(), tests.len());
            for (t, w) in res.tests.iter().zip(&tests) {
                assert_eq!(
                    (nm[t.i].as_str(), nm[t.j].as_str()),
                    (w[0].as_str(), w[1].as_str())
                );
                for (g, x) in [(t.p, num(&w[2])), (t.q, num(&w[3]))] {
                    assert!((g - x).abs() <= 1e-9 * x, "{case} {w:?}: {t:?}");
                }
            }

            let cliques = read_tsv(&format!("aseg_dip_{case}_cliques.tsv"));
            let mut got: Vec<String> = res.cliques.iter().map(|c| join(c)).collect();
            let mut want: Vec<String> = cliques.iter().map(|w| w[1].clone()).collect();
            // igraph's clique order is its own (D14): compare as sets, and
            // match FC columns by membership
            let col_of: Vec<usize> = got
                .iter()
                .map(|g| want.iter().position(|w| w == g).unwrap())
                .collect();
            got.sort();
            want.sort();
            assert_eq!(got, want, "{case}");

            let fc = read_tsv(&format!("aseg_dip_{case}_fc.tsv"));
            let n_k = res.cliques.len();
            for (b, w) in fc.iter().enumerate() {
                for k in 0..n_k {
                    let x = num(&w[1 + col_of[k]]);
                    let g = res.fc[b * n_k + k];
                    assert!(
                        (g - x).abs() <= 1e-12,
                        "{case} bulk {b} clique {k}: {g} vs {x}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_find_common_diploid_real_bulks_vs_numbat() {
        let (b, _) = bulks("real");
        assert_eq!(b.len(), 3);
        let res = find_common_diploid(&b, &DiploidParams::default()).unwrap();
        check_rows("real", &res);
        assert!(res.candidates.is_empty() && res.quadruploid);
    }

    #[test]
    fn test_s5_paths_vs_numbat() {
        let names = [
            "neu",
            "theta_1_up",
            "theta_1_down",
            "theta_2_up",
            "theta_2_down",
        ];
        let p = DiploidParams::default();
        let hmm = HmmParams {
            t: p.t,
            theta_min: p.theta_min,
            gamma: p.gamma,
            ..HmmParams::default()
        };
        for case in ["synth_a", "synth_b", "real"] {
            let (b, _) = bulks(case);
            let want = read_tsv(&format!("aseg_dip_{case}_rows.tsv"));
            let mut k = 0;
            for bulk in &b {
                let path =
                    decode_allele_s5(&bulk.chrom, &bulk.pad, &bulk.dp, &bulk.p_s, &hmm).unwrap();
                for (i, &s) in path.iter().enumerate() {
                    assert_eq!(names[s as usize], want[k][3], "{case} row {i}");
                    k += 1;
                }
            }
        }
    }

    #[test]
    fn test_holm_and_welch_edges() {
        // p.adjust(c(0.01, 0.04, 0.03, 0.5), "holm")
        let q = holm(&[0.01, 0.04, 0.03, 0.5]);
        let want = [0.04, 0.09, 0.09, 0.5];
        for (a, b) in q.iter().zip(want) {
            assert!((a - b).abs() < 1e-15, "{q:?}");
        }
        assert_eq!(welch_p(&[1.0], &[1.0, 2.0]), 1.0);
        assert_eq!(welch_p(&[1.0, 1.0], &[2.0, 2.0]), 1.0);
    }

    #[test]
    fn test_maximal_cliques_d14_order() {
        // a square 0-1-2-3-0 with chord 0-2, plus isolated 4
        let mut adj = vec![vec![false; 5]; 5];
        for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)] {
            adj[a][b] = true;
            adj[b][a] = true;
        }
        assert_eq!(
            maximal_cliques(&adj),
            vec![vec![0, 1, 2], vec![0, 2, 3], vec![4]]
        );
    }
}
