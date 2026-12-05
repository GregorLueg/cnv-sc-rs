//! Segments of the joint sequence: smoothing, the retest with alleles,
//! `classify_alleles` and the retest on consensus (SPEC 12.3, 12.8, 6.6).
//!
//! Segments live on the [`crate::joint::PositionAxis`]: `lo`/`hi` are axis
//! indices, and a bulk's rows inside `[lo, hi)` are the segment's rows. The
//! phase of each SNP comes from the bulk's own joint Viterbi path.

use rayon::prelude::*;

use crate::errors::CnvErrors;
use crate::hmm::{CnState, HmmParams, Phase, STATES};
use crate::joint::JointBulk;
use crate::model::allele::{AlleleSeq, allele_llr, allele_posterior_up, approx_theta_post};
use crate::model::pln::LnpoisFit;
use crate::segments::{
    AlleleTest, PostState, Retest, Segment, allele_intervals, annot_runs, assign_genes, check_lens,
    fit_baseline, phi_side, retest_probs, smooth_labels,
};
use crate::utils::traits::CnvFloat;

////////////
// Consts //
////////////

/// Beta-binomial dispersion of `classify_alleles`: numbat hard-codes 20
/// whatever `gamma` the run uses (N/R/utils.R:809).
const CLASSIFY_GAMMA: f64 = 20.0;

///////////
// Types //
///////////

/// Haplotype call of one SNP (SPEC 12.8 step 9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaploCall {
    /// Posterior probability that `pAD` sits on the major haplotype
    pub p_up: f64,
    /// Whether the alt allele sits on the major haplotype (`haplo_post ==
    /// 'major'`)
    pub alt_major: bool,
}

///////////////////
// Annot, smooth //
///////////////////

/// Number of distinct genes among some rows (numbat's
/// `length(na.omit(unique(gene)))`, N/R/utils.R:968).
///
/// ### Params
///
/// * `gene` - Gene per row
///
/// ### Returns
///
/// The count.
pub(crate) fn n_distinct_genes(gene: &[Option<u32>]) -> usize {
    let mut g: Vec<u32> = gene.iter().flatten().copied().collect();
    g.sort_unstable();
    g.dedup();
    g.len()
}

/// Run-length segments of a joint sequence (SPEC 6.2 on 12.3, `annot_segs`).
///
/// `lo`/`hi` are axis indices; `n_genes` counts distinct genes, as numbat
/// does once SNP rows share genes.
///
/// ### Params
///
/// * `bulk_id` - Bulk id stamped on the segments
/// * `bulk` - The joint sequence
/// * `states` - Copy number label per row
///
/// ### Returns
///
/// Segments in genomic order, untested, or an input error.
pub fn annot_segs_joint<T: CnvFloat>(
    bulk_id: Option<u32>,
    bulk: &JointBulk<T>,
    states: &[CnState],
) -> Result<Vec<Segment>, CnvErrors> {
    annot_runs(
        bulk_id,
        &bulk.chrom,
        &bulk.pos,
        &bulk.axis,
        states,
        |lo, hi| n_distinct_genes(&bulk.gene[lo..hi]),
    )
}

/// Smooth the labels of a joint sequence (SPEC 6.3 on 12.3, `smooth_segs`):
/// runs with at most `min_genes` distinct genes lose their label. D3 as in
/// [`crate::segments::smooth_segs`].
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `states` - Copy number label per row
/// * `min_genes` - Runs with at most this many distinct genes are dropped
///
/// ### Returns
///
/// Smoothed labels per row; call [`annot_segs_joint`] on them again.
pub fn smooth_segs_joint<T: CnvFloat>(
    bulk: &JointBulk<T>,
    states: &[CnState],
    min_genes: usize,
) -> Result<Vec<CnState>, CnvErrors> {
    smooth_labels(&bulk.chrom, states, min_genes, CnState::Neu, |lo, hi| {
        n_distinct_genes(&bulk.gene[lo..hi])
    })
}

////////////
// Retest //
////////////

/// Retest one segment with expression and alleles (SPEC 12.8 steps 1-8).
///
/// No D5 folding; `LLR = logBF`. Probabilities that come out `NaN` are 0.
///
/// ### Params
///
/// * `y` - Counts of the segment's expression rows
/// * `lambda` - Their reference proportions, all `> 0`
/// * `d` - Library size
/// * `mu` - Baseline `mu`
/// * `sigma` - Baseline `sigma`
/// * `pad` - `pAD` of the segment's SNPs, in order
/// * `dp` - `DP` of the SNPs
/// * `p_s` - Phase switch probability into each SNP
/// * `major` - Per SNP, whether `pAD` is on the major haplotype (step 1)
/// * `params` - `logphi_min`, `theta_min` and `gamma` are used
///
/// ### Returns
///
/// The [`Retest`] with its allele side, or an input error.
#[allow(clippy::too_many_arguments)]
pub fn retest_segment_joint<T: CnvFloat>(
    y: &[u32],
    lambda: &[T],
    d: f64,
    mu: f64,
    sigma: f64,
    pad: &[u32],
    dp: &[u32],
    p_s: &[f64],
    major: &[bool],
    params: &HmmParams,
) -> Result<Retest, CnvErrors> {
    check_lens(pad.len(), &[("major", major.len())])?;
    let seq = AlleleSeq::new(pad, dp, p_s)?;
    let (phi_hat, s_phi, llr_x) = phi_side(y, lambda, d, mu, sigma)?;
    let theta = approx_theta_post(&seq, params.gamma)?;
    let l_y = allele_intervals(theta.theta_mle, theta.theta_sigma, params.theta_min);
    let mut r = retest_probs(phi_hat, s_phi, params.logphi_min, l_y);
    r.llr_x = llr_x;
    let (mut n_major, mut n_all) = (0u64, 0u64);
    for i in 0..pad.len() {
        n_major += u64::from(if major[i] { pad[i] } else { dp[i] - pad[i] });
        n_all += u64::from(dp[i]);
    }
    r.allele = Some(AlleleTest {
        n_snps: pad.len() as u32,
        theta_hat: n_major as f64 / n_all as f64 - 0.5,
        theta_mle: theta.theta_mle,
        theta_sigma: theta.theta_sigma,
        llr_y: allele_llr(&seq, theta.theta_mle, params.gamma),
    });
    Ok(r)
}

/// Check a joint bulk against its Viterbi path.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `path` - State index into [`STATES`] per row
///
/// ### Returns
///
/// `Ok(())` or an input error.
fn check_path<T: CnvFloat>(bulk: &JointBulk<T>, path: &[u8]) -> Result<(), CnvErrors> {
    bulk.check()?;
    check_lens(bulk.len(), &[("path", path.len())])?;
    if path.iter().any(|&s| s as usize >= STATES.len()) {
        return Err(CnvErrors::InvalidParameter {
            name: "path",
            value: "a state index >= 15".into(),
            expected: "indices into STATES",
        });
    }
    Ok(())
}

/// Retest the rows of one segment (SPEC 12.8).
///
/// Haplotype per SNP (`annot_theta_roll`, N/R/utils.R:835-865): `major` for
/// an `_up` Viterbi state, `minor` for `_down`, else `major` iff
/// `pBAF > 0.5`.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `path` - Its Viterbi path
/// * `rows` - The segment's rows, in order
/// * `mu` - Baseline `mu`
/// * `sigma` - Baseline `sigma`
/// * `params` - HMM parameters
///
/// ### Returns
///
/// The [`Retest`], or an input error.
fn retest_rows<T: CnvFloat>(
    bulk: &JointBulk<T>,
    path: &[u8],
    rows: &[usize],
    mu: f64,
    sigma: f64,
    params: &HmmParams,
) -> Result<Retest, CnvErrors> {
    let (mut y, mut l) = (Vec::new(), Vec::new());
    let (mut pad, mut dp, mut p_s, mut major) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &i in rows {
        if let Some(v) = bulk.y[i] {
            y.push(v);
            l.push(bulk.lambda[i]);
        }
        if bulk.dp[i] > 0 {
            pad.push(bulk.pad[i]);
            dp.push(bulk.dp[i]);
            p_s.push(bulk.p_s[i]);
            major.push(match STATES[path[i] as usize].phase {
                Phase::Up => true,
                Phase::Down => false,
                Phase::Unphased => 2 * bulk.pad[i] > bulk.dp[i],
            });
        }
    }
    retest_segment_joint(&y, &l, bulk.d, mu, sigma, &pad, &dp, &p_s, &major, params)
}

/// Rows of a bulk per segment: each row goes to the first segment whose
/// axis range holds it.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `segs` - Segments on the axis
///
/// ### Returns
///
/// Rows per segment, in order.
fn segment_rows<T: CnvFloat>(bulk: &JointBulk<T>, segs: &[Segment]) -> Vec<Vec<usize>> {
    let mut members = vec![Vec::new(); segs.len()];
    for (i, o) in assign_genes(&bulk.axis, segs).into_iter().enumerate() {
        if let Some(s) = o {
            members[s].push(i);
        }
    }
    members
}

/// Retest every non-neutral segment of a bulk with alleles, in parallel
/// (SPEC 12.8, first pass).
///
/// ### Params
///
/// * `bulk` - The joint sequence the segments were called on
/// * `path` - Its joint Viterbi path (state indices into [`STATES`])
/// * `segs` - Its segments on the axis; non-`neu` ones get `retest` filled
/// * `baseline` - Bulk baseline (SPEC 6.1, 12.6)
/// * `params` - HMM parameters
///
/// ### Returns
///
/// `Ok(())`, or the first input error.
pub fn retest_segments_joint<T: CnvFloat>(
    bulk: &JointBulk<T>,
    path: &[u8],
    segs: &mut [Segment],
    baseline: &LnpoisFit,
    params: &HmmParams,
) -> Result<(), CnvErrors> {
    check_path(bulk, path)?;
    let members = segment_rows(bulk, segs);
    segs.par_iter_mut()
        .zip(&members)
        .try_for_each(|(seg, rows)| {
            if seg.state == CnState::Neu {
                return Ok(());
            }
            seg.retest = Some(retest_rows(
                bulk,
                path,
                rows,
                baseline.mu,
                baseline.sigma,
                params,
            )?);
            Ok(())
        })
}

/// Phase posteriors of the SNPs in non-neutral segments (SPEC 12.8 step 9,
/// `classify_alleles`, N/R/utils.R:794-829).
///
/// For each segment with `state_post != neu` and more than one SNP, `P(up)`
/// of the two-state allele HMM at the segment's `theta_mle` with gamma 20.
/// `alt_major` is `(P(up) >= 0.5) == alt_on_hap1`.
///
/// In the retest on consensus numbat classifies before it sets
/// `LLR < min_LLR` segments to `neu`; [`retest_consensus_joint`] has
/// already done that. Such segments never win a consensus, so 12.9 sees the
/// same haplotypes.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `segs` - Its retested segments on the axis
/// * `alt_on_hap1` - Per SNP of the table, whether the alt allele is on
///   haplotype 1
///
/// ### Returns
///
/// Per row, the call; `None` for rows without a SNP or outside such a
/// segment.
pub fn classify_alleles<T: CnvFloat>(
    bulk: &JointBulk<T>,
    segs: &[Segment],
    alt_on_hap1: &[bool],
) -> Result<Vec<Option<HaploCall>>, CnvErrors> {
    bulk.check()?;
    if let Some(s) = bulk
        .snp
        .iter()
        .flatten()
        .find(|&&s| s as usize >= alt_on_hap1.len())
    {
        return Err(CnvErrors::InvalidParameter {
            name: "snp",
            value: s.to_string(),
            expected: "an index into alt_on_hap1",
        });
    }
    let members = segment_rows(bulk, segs);
    let calls: Vec<Vec<(usize, HaploCall)>> = segs
        .par_iter()
        .zip(&members)
        .map(|(seg, rows)| {
            let Some(r) = seg.retest else {
                return Ok(Vec::new());
            };
            let Some(a) = r.allele.filter(|_| r.state_post != PostState::Neu) else {
                return Ok(Vec::new());
            };
            let snp_rows: Vec<usize> = rows.iter().copied().filter(|&i| bulk.dp[i] > 0).collect();
            let pad: Vec<u32> = snp_rows.iter().map(|&i| bulk.pad[i]).collect();
            let dp: Vec<u32> = snp_rows.iter().map(|&i| bulk.dp[i]).collect();
            let p_s: Vec<f64> = snp_rows.iter().map(|&i| bulk.p_s[i]).collect();
            let seq = AlleleSeq::new(&pad, &dp, &p_s)?;
            let Some(post) = allele_posterior_up(&seq, a.theta_mle, CLASSIFY_GAMMA) else {
                return Ok(Vec::new());
            };
            Ok(snp_rows
                .iter()
                .zip(post)
                .map(|(&i, p_up)| {
                    let hap1 = bulk.snp[i].is_some_and(|s| alt_on_hap1[s as usize]);
                    (
                        i,
                        HaploCall {
                            p_up,
                            alt_major: (p_up >= 0.5) == hap1,
                        },
                    )
                })
                .collect())
        })
        .collect::<Result<_, CnvErrors>>()?;
    let mut out = vec![None; bulk.len()];
    for (i, c) in calls.into_iter().flatten() {
        out[i] = Some(c);
    }
    Ok(out)
}

/// Retest consensus segments on one bulk with alleles (SPEC 6.6 with 12.8,
/// `retest_bulks`, N/R/main.R:1622-1673).
///
/// As [`crate::segments::retest_consensus`]: rows map to the first
/// consensus segment covering them and unmapped rows are dropped; the
/// baseline is re-fitted on expression rows of `neu` segments (plus `loh_*`
/// with `use_loh`); every non-`neu` segment is retested with 12.8, phases
/// from the bulk's own Viterbi path; `state_post` becomes `neu` if
/// `LLR < min_llr`. numbat itself runs `retest_bulks` with `use_loh =
/// FALSE` (its default, not passed at N/R/main.R:340); the caller decides.
///
/// ### Params
///
/// * `bulk` - The joint sequence
/// * `path` - Its joint Viterbi path from the first pass
/// * `bulk_id` - Id stamped on the output
/// * `consensus` - Consensus segments on the axis (SPEC 6.5)
/// * `use_loh` - Whether `loh_*` segments join the baseline
/// * `params` - HMM parameters
/// * `min_llr` - `LLR` threshold
///
/// ### Returns
///
/// One segment per consensus segment, in the same order, and the baseline;
/// or an error.
#[allow(clippy::too_many_arguments)]
pub fn retest_consensus_joint<T: CnvFloat>(
    bulk: &JointBulk<T>,
    path: &[u8],
    bulk_id: u32,
    consensus: &[Segment],
    use_loh: bool,
    params: &HmmParams,
    min_llr: f64,
) -> Result<(Vec<Segment>, LnpoisFit), CnvErrors> {
    check_path(bulk, path)?;
    let owner = assign_genes(&bulk.axis, consensus);
    let (mut y, mut l, mut diploid) = (Vec::new(), Vec::new(), Vec::new());
    let mut members = vec![Vec::new(); consensus.len()];
    for (i, o) in owner.into_iter().enumerate() {
        let Some(s) = o else { continue };
        members[s].push(i);
        if let Some(v) = bulk.y[i] {
            let st = consensus[s].state;
            y.push(v);
            l.push(bulk.lambda[i]);
            diploid.push(st == CnState::Neu || (use_loh && st.is_loh()));
        }
    }
    if y.is_empty() {
        return Err(CnvErrors::EmptyInput {
            what: "bulk genes inside consensus segments",
        });
    }
    let base = fit_baseline(&y, &l, bulk.d, &diploid)?;
    let mut out: Vec<Segment> = consensus
        .iter()
        .map(|s| Segment {
            bulk: Some(bulk_id),
            retest: None,
            ..*s
        })
        .collect();
    out.par_iter_mut()
        .zip(&members)
        .try_for_each(|(seg, rows)| {
            if seg.state == CnState::Neu || rows.is_empty() {
                return Ok::<(), CnvErrors>(());
            }
            let mut r = retest_rows(bulk, path, rows, base.mu, base.sigma, params)?;
            if r.llr < min_llr {
                r.state_post = PostState::Neu;
            }
            seg.retest = Some(r);
            Ok(())
        })?;
    Ok((out, base))
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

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

    /// numbat's copy number label.
    fn cn(s: &str) -> CnState {
        match s {
            "neu" => CnState::Neu,
            "del_1" => CnState::Del1,
            "loh_1" => CnState::Loh1,
            "amp_1" => CnState::Amp1,
            _ => panic!("{s}"),
        }
    }

    /// numbat's retest label.
    fn post(s: &str) -> PostState {
        match s {
            "neu" => PostState::Neu,
            "loh" => PostState::Loh,
            "amp" => PostState::Amp,
            "del" => PostState::Del,
            "bamp" => PostState::Bamp,
            "bdel" => PostState::Bdel,
            _ => panic!("{s}"),
        }
    }

    /// hahmmr's state names in [`STATES`] order.
    const STATE_NAMES: [&str; 15] = [
        "neu",
        "del_1_up",
        "del_1_down",
        "del_2_up",
        "del_2_down",
        "loh_1_up",
        "loh_1_down",
        "loh_2_up",
        "loh_2_down",
        "amp_1_up",
        "amp_1_down",
        "amp_2_up",
        "amp_2_down",
        "bamp",
        "bdel",
    ];

    /// `bulk_example` as a joint bulk on its own axis, with its Viterbi path,
    /// SNP phases and the baseline.
    struct Example {
        bulk: JointBulk<f64>,
        path: Vec<u8>,
        hap1: Vec<bool>,
        base: LnpoisFit,
        rows: Vec<Vec<String>>,
    }

    fn example() -> Example {
        let rows = read_tsv("aseg_retest_rows.tsv");
        let meta = &read_tsv("aseg_retest_meta.tsv")[0];
        let n = rows.len();
        let int = |s: &str| if s == "NA" { 0 } else { s.parse().unwrap() };
        let y: Vec<Option<u32>> = rows.iter().map(|r| r[1].parse().ok()).collect();
        let bulk = JointBulk {
            axis: (0..n as u32).collect(),
            chrom: vec![5; n],
            pos: rows.iter().map(|r| r[0].parse().unwrap()).collect(),
            gene: y
                .iter()
                .enumerate()
                .map(|(i, v)| v.map(|_| i as u32))
                .collect(),
            snp: rows
                .iter()
                .enumerate()
                .map(|(i, r)| (r[4] != "NA").then_some(i as u32))
                .collect(),
            lambda: rows
                .iter()
                .map(|r| if r[2] == "NA" { 0.0 } else { num(&r[2]) })
                .collect(),
            y,
            pad: rows.iter().map(|r| int(&r[3])).collect(),
            dp: rows.iter().map(|r| int(&r[4])).collect(),
            p_s: rows.iter().map(|r| num(&r[5])).collect(),
            d: num(&meta[0]),
        };
        let path = rows
            .iter()
            .map(|r| STATE_NAMES.iter().position(|s| *s == r[7]).unwrap() as u8)
            .collect();
        let hap1 = rows.iter().map(|r| r[6] == "TRUE").collect();
        let base = LnpoisFit {
            mu: num(&meta[1]),
            sigma: num(&meta[2]),
            loglik: f64::NAN,
            iterations: 0,
        };
        Example {
            bulk,
            path,
            hap1,
            base,
            rows,
        }
    }

    /// Segments from a per-row segment name and label column.
    fn segments(ex: &Example, seg_col: usize, state_col: usize) -> (Vec<Segment>, Vec<String>) {
        let (mut segs, mut names) = (Vec::new(), Vec::new());
        let rows = &ex.rows;
        let mut lo = 0;
        for i in 1..=rows.len() {
            if i == rows.len() || rows[i][seg_col] != rows[lo][seg_col] {
                segs.push(Segment {
                    bulk: Some(1),
                    chrom: 5,
                    seg: segs.len() as u32 + 1,
                    lo: lo as u32,
                    hi: i as u32,
                    start: ex.bulk.pos[lo],
                    end: ex.bulk.pos[i - 1],
                    n_genes: 0,
                    state: cn(&rows[lo][state_col]),
                    retest: None,
                });
                names.push(rows[lo][seg_col].clone());
                lo = i;
            }
        }
        (segs, names)
    }

    /// Absolute-or-relative closeness.
    fn close(a: f64, b: f64, tol: f64) -> bool {
        a == b || (a - b).abs() <= tol * (1.0 + b.abs())
    }

    #[test]
    fn test_retest_maths_with_alleles_vs_numbat() {
        // R's own posteriors through our interval maths
        for r in read_tsv("aseg_retest_out.tsv") {
            let l_y = allele_intervals(num(&r[5]), num(&r[6]), 0.08);
            for (k, w) in l_y.iter().zip(&r[9..12]) {
                assert!(close(*k, num(w), 1e-9), "{r:?}");
            }
            let got = retest_probs(num(&r[7]), num(&r[8]), 0.25, l_y);
            assert!(
                close(got.llr, num(&r[12]), 1e-9),
                "{} vs {}",
                got.llr,
                r[12]
            );
            let p = [
                got.p_neu, got.p_loh, got.p_amp, got.p_del, got.p_bamp, got.p_bdel,
            ];
            for (g, w) in p.iter().zip(&r[13..19]) {
                assert!((g - num(w)).abs() <= 1e-9, "{r:?}: {p:?}");
            }
            assert_eq!(got.state_post, post(&r[22]), "{r:?}");
        }
    }

    #[test]
    fn test_retest_segments_joint_vs_numbat() {
        let ex = example();
        let params = HmmParams::default();
        let want = read_tsv("aseg_retest_out.tsv");
        for (case, seg_col, state_col) in [("orig", 9, 8), ("mod", 11, 10)] {
            let (mut segs, names) = segments(&ex, seg_col, state_col);
            retest_segments_joint(&ex.bulk, &ex.path, &mut segs, &ex.base, &params).unwrap();
            for (seg, name) in segs.iter().zip(&names) {
                let Some(w) = want.iter().find(|w| w[0] == case && w[1] == *name) else {
                    assert!(seg.retest.is_none(), "{case} {name}");
                    continue;
                };
                let r = seg.retest.unwrap();
                let a = r.allele.unwrap();
                let at = format!("{case} {name}");
                assert_eq!(a.n_snps, w[3].parse::<u32>().unwrap(), "{at}");
                assert!(close(a.theta_hat, num(&w[4]), 1e-12), "{at}");
                assert!((a.theta_mle - num(&w[5])).abs() <= 1e-5, "{at}: {a:?}");
                assert!(close(a.theta_sigma, num(&w[6]), 1e-3), "{at}: {a:?}");
                // R's L-BFGS-B phi is loose on the flat 8-gene segment 5c
                assert!(close(r.phi_hat, num(&w[7]), 1e-4), "{at}: {r:?}");
                assert!(close(r.s_phi, num(&w[8]), 1e-4), "{at}: {r:?}");
                assert!(
                    close(r.llr, num(&w[12]), 1e-4),
                    "{at}: {} vs {}",
                    r.llr,
                    w[12]
                );
                let p = [r.p_neu, r.p_loh, r.p_amp, r.p_del, r.p_bamp, r.p_bdel];
                for (g, x) in p.iter().zip(&w[13..19]) {
                    assert!((g - num(x)).abs() <= 1e-4, "{at}: {p:?} vs {w:?}");
                }
                assert!(close(r.llr_x, num(&w[19]), 1e-6), "{at}: {}", r.llr_x);
                // R's L-BFGS-B stops short of the maximum: ours is not lower
                let ly = num(&w[20]);
                assert!(
                    a.llr_y >= ly - 1e-9 * ly.abs().max(1.0),
                    "{at}: {}",
                    a.llr_y
                );
                assert!(close(a.llr_y, ly, 1e-6), "{at}: {} vs {ly}", a.llr_y);
                assert_eq!(r.state_post, post(&w[22]), "{at}");
            }
        }
    }

    #[test]
    fn test_classify_alleles_vs_numbat() {
        let ex = example();
        let params = HmmParams::default();
        let want = read_tsv("aseg_classify.tsv");
        for (case, seg_col, state_col) in [("orig", 9, 8), ("mod", 11, 10)] {
            let (mut segs, _) = segments(&ex, seg_col, state_col);
            retest_segments_joint(&ex.bulk, &ex.path, &mut segs, &ex.base, &params).unwrap();
            let calls = classify_alleles(&ex.bulk, &segs, &ex.hap1).unwrap();
            let rows: Vec<&Vec<String>> = want.iter().filter(|w| w[0] == case).collect();
            assert_eq!(calls.iter().flatten().count(), rows.len(), "{case}");
            let mut max_d = 0.0f64;
            for w in rows {
                let i: usize = w[1].parse().unwrap();
                let c = calls[i].unwrap_or_else(|| panic!("{case} row {i}"));
                let p = num(&w[2]);
                max_d = max_d.max((c.p_up - p).abs());
                // a theta_mle off by < 1e-5 moves P(up) a little; the call
                // flips only next to 0.5
                if (p - 0.5).abs() > 1e-3 {
                    assert_eq!(c.alt_major, w[3] == "TRUE", "{case} row {i}");
                }
            }
            assert!(max_d < 1e-4, "{case}: max |dP(up)| {max_d:e}");
        }
    }

    #[test]
    fn test_retest_consensus_joint_vs_numbat() {
        let ex = example();
        let cons_rows = read_tsv("aseg_cons_in.tsv");
        let cons: Vec<Segment> = cons_rows
            .iter()
            .enumerate()
            .map(|(k, r)| {
                let (start, end): (u64, u64) = (r[1].parse().unwrap(), r[2].parse().unwrap());
                let lo = ex.bulk.pos.partition_point(|&p| p < start) as u32;
                let hi = ex.bulk.pos.partition_point(|&p| p <= end) as u32;
                Segment {
                    bulk: None,
                    chrom: 5,
                    seg: k as u32 + 1,
                    lo,
                    hi,
                    start,
                    end,
                    n_genes: 0,
                    state: cn(&r[3]),
                    retest: None,
                }
            })
            .collect();
        let params = HmmParams::default();
        let (out, base) =
            retest_consensus_joint(&ex.bulk, &ex.path, 1, &cons, false, &params, 5.0).unwrap();
        let want = read_tsv("aseg_retest_cons.tsv");
        assert!(close(base.mu, num(&want[0][2]), 1e-6), "{base:?}");
        assert!(close(base.sigma, num(&want[0][3]), 1e-6), "{base:?}");
        for (seg, w) in out.iter().zip(&want) {
            assert_eq!(seg.bulk, Some(1));
            let st = seg.retest.map_or(PostState::Neu, |r| r.state_post);
            assert_eq!(st, post(&w[1]), "{w:?}");
            let Some(r) = seg.retest else {
                assert_eq!(num(&w[8]), 0.0);
                continue;
            };
            let a = r.allele.unwrap();
            assert!((a.theta_mle - num(&w[4])).abs() <= 1e-5, "{a:?}");
            assert!(close(a.theta_sigma, num(&w[5]), 1e-3), "{a:?}");
            assert!(close(r.phi_hat, num(&w[6]), 1e-5), "{r:?}");
            assert!(close(r.llr, num(&w[8]), 1e-4), "{r:?}");
            // the refitted baseline is not bit-equal to hahmmr's; LLR_x moves with it
            assert!(close(r.llr_x, num(&w[9]), 1e-5), "{r:?}");
            assert!(close(a.llr_y, num(&w[10]), 1e-6), "{a:?}");
            assert!((r.p_del - num(&w[14])).abs() <= 1e-6, "{r:?}");
        }
    }

    #[test]
    fn test_joint_without_alleles_matches_tier0_retest() {
        // a joint bulk with no SNP rows retests like tier 0 before D5
        let ex = example();
        let keep: Vec<usize> = (0..ex.bulk.len())
            .filter(|&i| ex.bulk.y[i].is_some())
            .collect();
        let b = &ex.bulk;
        let y: Vec<u32> = keep.iter().map(|&i| b.y[i].unwrap()).collect();
        let l: Vec<f64> = keep.iter().map(|&i| b.lambda[i]).collect();
        let none: [u32; 0] = [];
        let r = retest_segment_joint(
            &y,
            &l,
            b.d,
            ex.base.mu,
            ex.base.sigma,
            &none,
            &none,
            &[],
            &[],
            &HmmParams::default(),
        )
        .unwrap();
        let t0 =
            crate::segments::retest_segment(&y, &l, b.d, ex.base.mu, ex.base.sigma, 0.25).unwrap();
        // L_y = 1 on both sides cancels: same LLR, phi and LLR_x
        assert_eq!((r.llr, r.phi_hat, r.llr_x), (t0.llr, t0.phi_hat, t0.llr_x));
        assert_eq!(r.allele.unwrap().llr_y, 0.0);
        assert_eq!(r.llr_xy(), t0.llr_xy());
    }

    #[test]
    fn test_smooth_and_annot_joint_count_distinct_genes() {
        // 12 rows of one gene then 3 of another: the first run has 1 gene
        let n = 15;
        let gene: Vec<Option<u32>> = (0..n).map(|i| Some(u32::from(i >= 12))).collect();
        let bulk = JointBulk::<f64> {
            axis: (0..n as u32).map(|i| 2 * i).collect(),
            chrom: vec![1; n],
            pos: (0..n as u64).map(|i| 100 * i).collect(),
            gene,
            snp: vec![None; n],
            y: vec![None; n],
            lambda: vec![0.0; n],
            pad: vec![0; n],
            dp: vec![0; n],
            p_s: vec![0.0; n],
            d: 1.0,
        };
        let mut states = vec![CnState::Del1; n];
        states[12..].fill(CnState::Neu);
        let segs = annot_segs_joint(Some(0), &bulk, &states).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[0].lo, segs[0].hi, segs[0].n_genes), (0, 23, 1));
        // tier 0 keeps the 12-row run and fills the 3-row one from it; on
        // distinct genes both runs are short and D3 sets the chromosome neu
        assert_eq!(
            crate::segments::smooth_segs(&bulk.chrom, &states, 10).unwrap(),
            vec![CnState::Del1; n]
        );
        assert_eq!(
            smooth_segs_joint(&bulk, &states, 10).unwrap(),
            vec![CnState::Neu; n]
        );
    }
}
