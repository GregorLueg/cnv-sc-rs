//! Two-state allele HMM over a segment's phased SNPs (SPEC 12.2, 12.7, 12.8).
//!
//! States `up` and `down`: the haplotype carrying `pAD` is the major one, or
//! the minor one. Phase switches between neighbouring SNPs with probability
//! `p_s` from the genetic distance. Gives the segment loglikelihood at a given
//! imbalance `theta`, the per-SNP phase posterior, the Laplace posterior of
//! `theta` and `LLR_y`.
//!
//! Sequential on purpose: callers parallelise over segments and bulks.

use crate::errors::CnvErrors;
use crate::model::bbinom::{ln_bbinom, ln_choose};
use crate::utils::optim::maximise_1d;

////////////
// Consts //
////////////

/// Floor on the phase switch probability (N/R/utils.R:463).
pub const SWITCH_P_MIN: f64 = 1e-10;

/// Bounds of `theta` for [`approx_theta_post`] (N/R/utils.R:1449).
pub const THETA_BOUNDS: (f64, f64) = (0.001, 0.499);

/// With at most this many SNPs, [`approx_theta_post`] returns `theta = 0`,
/// `sigma = 0` (N/R/utils.R:1457).
pub const THETA_MIN_SNPS: usize = 10;

/// Finite-difference step of numbat's Hessian: `optim`'s default `ndeps`.
/// `optim(hessian = TRUE)` differentiates a central-difference gradient
/// with the same step, so its 1-D Hessian is a central second difference
/// with step `2 * THETA_HESS_STEP`, unclamped at the bounds.
const THETA_HESS_STEP: f64 = 1e-3;

/// Absolute tolerance on `theta_mle`. Our choice: far below any `theta_sigma`
/// the data can support.
const THETA_TOL: f64 = 1e-10;

/// Iteration cap for the `theta` search. Our choice; Brent needs well under
/// 100 on `[0.001, 0.499]` at [`THETA_TOL`].
const THETA_MAX_ITER: usize = 200;

///////////////
// AlleleSeq //
///////////////

/// Phased allele counts of one segment, in genomic order.
#[derive(Clone, Copy, Debug)]
pub struct AlleleSeq<'a> {
    /// Count on haplotype 1 (`pAD`)
    pad: &'a [u32],
    /// Total count (`DP`)
    dp: &'a [u32],
    /// Phase switch probability into each SNP; entry 0 is unused
    p_s: &'a [f64],
}

impl<'a> AlleleSeq<'a> {
    /// Check and wrap a segment's allele counts.
    ///
    /// ### Params
    ///
    /// * `pad` - Count on haplotype 1 per SNP
    /// * `dp` - Total count per SNP
    /// * `p_s` - Phase switch probability into each SNP, in `[0, 1]`
    ///
    /// ### Returns
    ///
    /// The sequence, or an error on mismatched lengths, `pad > dp` or a
    /// `p_s` outside `[0, 1]`.
    pub fn new(pad: &'a [u32], dp: &'a [u32], p_s: &'a [f64]) -> Result<Self, CnvErrors> {
        for (what, len) in [("dp", dp.len()), ("p_s", p_s.len())] {
            if len != pad.len() {
                return Err(CnvErrors::ShapeMismatch {
                    what,
                    expected: pad.len(),
                    got: len,
                });
            }
        }
        if pad.iter().zip(dp).any(|(k, n)| k > n) {
            return Err(CnvErrors::InvalidCounts {
                what: "pAD exceeds DP",
            });
        }
        if p_s.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(CnvErrors::InvalidParameter {
                name: "p_s",
                value: "outside [0, 1]".into(),
                expected: "probabilities",
            });
        }
        Ok(Self { pad, dp, p_s })
    }

    /// Number of SNPs.
    ///
    /// ### Returns
    ///
    /// The count.
    pub fn len(&self) -> usize {
        self.pad.len()
    }

    /// Whether the segment has no SNPs.
    ///
    /// ### Returns
    ///
    /// `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.pad.is_empty()
    }
}

/// Posterior of the imbalance `theta` (SPEC 12.8 step 3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThetaPost {
    /// Maximiser of the segment loglikelihood
    pub theta_mle: f64,
    /// Laplace standard deviation; 0 when not identifiable
    pub theta_sigma: f64,
}

/////////////
// Helpers //
/////////////

/// Phase switch probability from a genetic distance (SPEC 12.2 step 5,
/// N/R/utils.R:463-475).
///
/// ### Params
///
/// * `d` - Distance in cM to the previous SNP; `None` for the first SNP
/// * `nu` - Phase switch rate
///
/// ### Returns
///
/// `max((1 - exp(-2 nu d)) / 2, 1e-10)`; 0 for `None` or `nu == 0`.
pub fn switch_prob_cm(d: Option<f64>, nu: f64) -> f64 {
    match d {
        Some(d) if nu != 0.0 => (-(-2.0 * nu * d).exp_m1() / 2.0).max(SWITCH_P_MIN),
        _ => 0.0,
    }
}

/// Log emissions of the `up` and `down` states at one SNP.
///
/// `up` has shapes `(a, b)`, `down` the swap. The `ln B(a, b)` term is the
/// same for both and passed in.
///
/// ### Params
///
/// * `k` - `pAD`
/// * `n` - `DP`
/// * `a` - `gamma (0.5 + theta)`
/// * `b` - `gamma (0.5 - theta)`
/// * `lg_ab` - `lgamma(a + b) - lgamma(a) - lgamma(b)`
///
/// ### Returns
///
/// `(e_up, e_down)`.
#[inline]
fn emissions(k: u32, n: u32, a: f64, b: f64, lg_ab: f64) -> (f64, f64) {
    let (kf, nf) = (k as f64, n as f64);
    let base = ln_choose(k, n) + lg_ab - libm::lgamma(nf + a + b);
    let up = base + libm::lgamma(kf + a) + libm::lgamma(nf - kf + b);
    let down = base + libm::lgamma(kf + b) + libm::lgamma(nf - kf + a);
    (up, down)
}

/// Shapes and the shared beta term for an imbalance.
///
/// ### Params
///
/// * `theta` - Imbalance, `|theta| < 0.5`
/// * `gamma` - Beta-binomial dispersion
///
/// ### Returns
///
/// `(a, b, lgamma(a + b) - lgamma(a) - lgamma(b))`.
#[inline]
fn shapes(theta: f64, gamma: f64) -> (f64, f64, f64) {
    let a = gamma * (0.5 + theta);
    let b = gamma * (0.5 - theta);
    (
        a,
        b,
        libm::lgamma(gamma) - libm::lgamma(a) - libm::lgamma(b),
    )
}

///////////////
// Inference //
///////////////

/// Forward loglikelihood of the two-state allele HMM (SPEC 12.7,
/// `calc_allele_lik`, N/R/hmm.R:57-61).
///
/// Prior `(0.5, 0.5)`; the transition into SNP `i` flips phase with
/// probability `p_s[i]`. Exact, not up to a constant.
///
/// ### Params
///
/// * `seq` - The segment's allele counts
/// * `theta` - Imbalance
/// * `gamma` - Beta-binomial dispersion
///
/// ### Returns
///
/// The loglikelihood; 0 for an empty segment.
pub fn allele_loglik(seq: &AlleleSeq<'_>, theta: f64, gamma: f64) -> f64 {
    let (a, b, lg_ab) = shapes(theta, gamma);
    let (mut fu, mut fd) = (0.5_f64, 0.5_f64);
    let mut ll = 0.0;
    for i in 0..seq.len() {
        if i > 0 {
            let p = seq.p_s[i];
            (fu, fd) = (fu * (1.0 - p) + fd * p, fu * p + fd * (1.0 - p));
        }
        let (eu, ed) = emissions(seq.pad[i], seq.dp[i], a, b, lg_ab);
        let m = eu.max(ed);
        fu *= (eu - m).exp();
        fd *= (ed - m).exp();
        let s = fu + fd;
        ll += m + s.ln();
        fu /= s;
        fd /= s;
    }
    ll
}

/// Posterior probability of the `up` state at each SNP (SPEC 12.7,
/// `forward_back_allele`, H/R/hahmmr.R:145-172).
///
/// ### Params
///
/// * `seq` - The segment's allele counts
/// * `theta` - Imbalance
/// * `gamma` - Beta-binomial dispersion
///
/// ### Returns
///
/// `P(up)` per SNP, or `None` for fewer than two SNPs (numbat's `NA`).
pub fn allele_posterior_up(seq: &AlleleSeq<'_>, theta: f64, gamma: f64) -> Option<Vec<f64>> {
    let n = seq.len();
    if n < 2 {
        return None;
    }
    let (a, b, lg_ab) = shapes(theta, gamma);
    // Emissions as likelihoods shifted by the per-SNP max; the shift cancels
    // in the per-SNP normalisation of both passes.
    let mut eu = vec![0.0; n];
    let mut ed = vec![0.0; n];
    for i in 0..n {
        let (u, d) = emissions(seq.pad[i], seq.dp[i], a, b, lg_ab);
        let m = u.max(d);
        eu[i] = (u - m).exp();
        ed[i] = (d - m).exp();
    }
    let mut fwd = vec![(0.0, 0.0); n];
    let (mut fu, mut fd) = (0.5_f64, 0.5_f64);
    for i in 0..n {
        if i > 0 {
            let p = seq.p_s[i];
            (fu, fd) = (fu * (1.0 - p) + fd * p, fu * p + fd * (1.0 - p));
        }
        fu *= eu[i];
        fd *= ed[i];
        let s = fu + fd;
        fu /= s;
        fd /= s;
        fwd[i] = (fu, fd);
    }
    let mut post = vec![0.0; n];
    let (mut bu, mut bd) = (1.0_f64, 1.0_f64);
    for i in (0..n).rev() {
        let (pu, pd) = (fwd[i].0 * bu, fwd[i].1 * bd);
        post[i] = pu / (pu + pd);
        if i > 0 {
            let p = seq.p_s[i];
            let (mu, md) = (eu[i] * bu, ed[i] * bd);
            (bu, bd) = (mu * (1.0 - p) + md * p, mu * p + md * (1.0 - p));
            let s = bu + bd;
            bu /= s;
            bd /= s;
        }
    }
    Some(post)
}

/// Laplace posterior of the imbalance (SPEC 12.8 step 3, `approx_theta_post`,
/// N/R/utils.R:1450-1479).
///
/// Brent's method on `[0.001, 0.499]`, then numbat's Hessian: a central
/// second difference with step `2e-3` ([`THETA_HESS_STEP`]). numbat starts
/// L-BFGS-B at `theta_hat`; Brent needs no start, and the two agree whenever
/// the loglikelihood is unimodal on the interval.
///
/// ### Params
///
/// * `seq` - The segment's allele counts
/// * `gamma` - Beta-binomial dispersion
///
/// ### Returns
///
/// `theta_mle` and `theta_sigma`; both 0 with at most [`THETA_MIN_SNPS`]
/// SNPs. `theta_sigma` is 0 where `1 / H` is negative or NaN, as in numbat.
pub fn approx_theta_post(seq: &AlleleSeq<'_>, gamma: f64) -> Result<ThetaPost, CnvErrors> {
    if seq.len() <= THETA_MIN_SNPS {
        return Ok(ThetaPost {
            theta_mle: 0.0,
            theta_sigma: 0.0,
        });
    }
    let (theta, l0) = maximise_1d(
        |t| allele_loglik(seq, t, gamma),
        THETA_BOUNDS.0,
        THETA_BOUNDS.1,
        THETA_TOL,
        THETA_MAX_ITER,
        "approx_theta_post",
    )?;
    let h = 2.0 * THETA_HESS_STEP;
    let lp = allele_loglik(seq, theta + h, gamma);
    let lm = allele_loglik(seq, theta - h, gamma);
    let hess = -(lp - 2.0 * l0 + lm) / (h * h);
    let sigma = (1.0 / hess).sqrt();
    Ok(ThetaPost {
        theta_mle: theta,
        theta_sigma: if sigma.is_nan() { 0.0 } else { sigma },
    })
}

/// Allelic loglikelihood ratio of a segment (SPEC 12.8 step 7,
/// `calc_allele_LLR`, N/R/utils.R:1652-1659).
///
/// ### Params
///
/// * `seq` - The segment's allele counts
/// * `theta_mle` - Imbalance under the alternative
/// * `gamma` - Beta-binomial dispersion
///
/// ### Returns
///
/// `L(theta_mle)` minus the balanced beta-binomial loglikelihood; 0 with at
/// most one SNP.
pub fn allele_llr(seq: &AlleleSeq<'_>, theta_mle: f64, gamma: f64) -> f64 {
    if seq.len() <= 1 {
        return 0.0;
    }
    let half = 0.5 * gamma;
    let l0: f64 = seq
        .pad
        .iter()
        .zip(seq.dp)
        .map(|(&k, &n)| ln_bbinom(k, n, half, half))
        .sum();
    allele_loglik(seq, theta_mle, gamma) - l0
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::collections::HashMap;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/fixtures");
    const GAMMA: f64 = 20.0;

    /// Rows of a TSV fixture as strings, header dropped.
    fn read_tsv(name: &str) -> Vec<Vec<String>> {
        let s = std::fs::read_to_string(format!("{FIXTURES}/{name}"))
            .unwrap_or_else(|e| panic!("{name}: {e}; run reference/allele.R"));
        s.lines()
            .skip(1)
            .map(|l| l.split('\t').map(|c| c.trim().to_string()).collect())
            .collect()
    }

    /// One segment's `(pAD, DP, p_s)`.
    type Seg = (Vec<u32>, Vec<u32>, Vec<f64>);

    /// SNP rows of `bulk_example` per segment.
    fn segments() -> HashMap<String, Seg> {
        let mut out: HashMap<String, Seg> = HashMap::new();
        for r in read_tsv("allele_bulk.tsv") {
            if r[5] == "NA" {
                continue;
            }
            let e = out.entry(r[2].clone()).or_default();
            e.0.push(r[5].parse().unwrap());
            e.1.push(r[4].parse().unwrap());
            e.2.push(r[8].parse().unwrap());
        }
        out
    }

    #[test]
    fn test_switch_prob_cm_matches_numbat() {
        for r in read_tsv("allele_switch.tsv") {
            let d = (r[0] != "NA").then(|| r[0].parse::<f64>().unwrap());
            let nu: f64 = r[1].parse().unwrap();
            let want: f64 = r[2].parse().unwrap();
            assert_relative_eq!(switch_prob_cm(d, nu), want, max_relative = 1e-13);
        }
    }

    #[test]
    fn test_allele_loglik_matches_hahmmr() {
        let segs = segments();
        for r in read_tsv("allele_lik.tsv") {
            let (pad, dp, p_s) = &segs[&r[0]];
            let seq = AlleleSeq::new(pad, dp, p_s).unwrap();
            let theta: f64 = r[1].parse().unwrap();
            let want: f64 = r[2].parse().unwrap();
            assert_relative_eq!(
                allele_loglik(&seq, theta, GAMMA),
                want,
                max_relative = 1e-11
            );
        }
    }

    #[test]
    fn test_allele_posterior_matches_hahmmr() {
        let segs = segments();
        let mut n_rows = 0;
        let mut cache: HashMap<(String, String), Vec<f64>> = HashMap::new();
        for r in read_tsv("allele_fb.tsv") {
            let post = cache
                .entry((r[0].clone(), r[1].clone()))
                .or_insert_with(|| {
                    let (pad, dp, p_s) = &segs[&r[0]];
                    let seq = AlleleSeq::new(pad, dp, p_s).unwrap();
                    allele_posterior_up(&seq, r[1].parse().unwrap(), GAMMA).unwrap()
                });
            let i: usize = r[2].parse().unwrap();
            let want: f64 = r[3].parse().unwrap();
            assert_relative_eq!(post[i], want, epsilon = 1e-10);
            n_rows += 1;
        }
        assert!(n_rows > 1000);
    }

    #[test]
    fn test_approx_theta_post_and_llr_match_numbat() {
        let segs = segments();
        for r in read_tsv("allele_theta.tsv") {
            let (pad, dp, p_s) = match r[0].as_str() {
                "5b_first10" => {
                    let (a, b, c) = &segs["5b"];
                    (a[..10].to_vec(), b[..10].to_vec(), c[..10].to_vec())
                }
                s => segs[s].clone(),
            };
            let seq = AlleleSeq::new(&pad, &dp, &p_s).unwrap();
            let post = approx_theta_post(&seq, GAMMA).unwrap();
            let (theta, sigma, llr): (f64, f64, f64) = (
                r[3].parse().unwrap(),
                r[4].parse().unwrap(),
                r[5].parse().unwrap(),
            );
            assert_relative_eq!(post.theta_mle, theta, epsilon = 1e-5);
            assert_relative_eq!(post.theta_sigma, sigma, max_relative = 1e-3);
            if r[0] == "5b_first10" {
                assert_relative_eq!(allele_llr(&seq, 0.2, GAMMA), llr, max_relative = 1e-11);
                continue;
            }
            // R's L-BFGS-B stops short of the maximum: ours must not be lower.
            let got = allele_llr(&seq, post.theta_mle, GAMMA);
            assert!(
                got >= llr - 1e-9 * llr.abs().max(1.0),
                "{}: {got} < {llr}",
                r[0]
            );
            assert_relative_eq!(got, llr, max_relative = 1e-6);
        }
    }

    #[test]
    fn test_allele_posterior_single_snp_is_none() {
        let seq = AlleleSeq::new(&[1], &[2], &[0.0]).unwrap();
        assert!(allele_posterior_up(&seq, 0.1, GAMMA).is_none());
        assert_eq!(allele_llr(&seq, 0.1, GAMMA), 0.0);
    }

    #[test]
    fn test_allele_seq_rejects_bad_input() {
        assert!(AlleleSeq::new(&[3], &[2], &[0.0]).is_err());
        assert!(AlleleSeq::new(&[1, 1], &[2], &[0.0, 0.1]).is_err());
        assert!(AlleleSeq::new(&[1], &[2], &[1.5]).is_err());
    }
}
