//! HMM engine and the 15-state joint model (SPEC 5, 12.6).
//!
//! Emissions are the PLN density at five distinct `phi` values plus the
//! beta-binomial at five distinct allele levels, each computed once per
//! position and scattered to the 15 states. Transitions depend on the
//! position only through the phase switch probability `p_s`, which touches
//! the same-label phased pairs; Viterbi patches those entries in place
//! instead of rebuilding the matrix. Expression only (tier 0) is the special
//! case `p_s = 0` with no allele data. One Viterbi is sequential;
//! independent sequences (chromosomes, bulks) run in parallel.

pub mod allele_s5;

use rayon::prelude::*;

use crate::errors::CnvErrors;
use crate::genome::chrom_runs;
use crate::model::bbinom::ln_bbinom;
use crate::model::pln::ln_pln;
use crate::utils::traits::{CnvFloat, wide};

////////////
// States //
////////////

/// Number of HMM states (SPEC 5.1).
pub const N_STATES: usize = 15;

/// Number of distinct `phi` values across the states (SPEC 5.1).
pub const N_PHI: usize = 5;

/// Number of distinct allele levels across the states (SPEC 12.6).
pub const N_ALLELE: usize = 5;

/// Copy number label of a state, `cnv_state` in numbat: the state name with
/// `_up`/`_down` stripped (H/R/hahmmr.R:568).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CnState {
    /// Neutral
    Neu,
    /// Single-copy deletion
    Del1,
    /// Two-copy deletion
    Del2,
    /// Copy-neutral LOH
    Loh1,
    /// Two-copy LOH
    Loh2,
    /// Single-copy gain
    Amp1,
    /// Two-copy gain
    Amp2,
    /// Balanced gain
    Bamp,
    /// Balanced deletion
    Bdel,
}

impl CnState {
    /// Relative abundance `w` of the copy number state (H/R/hahmmr.R:573).
    ///
    /// ### Returns
    ///
    /// The weight used in the off-diagonal transitions.
    pub const fn weight(self) -> f64 {
        match self {
            CnState::Neu | CnState::Del1 | CnState::Loh1 | CnState::Amp1 => 1.0,
            CnState::Bamp => 1e-4,
            CnState::Del2 | CnState::Loh2 | CnState::Amp2 | CnState::Bdel => 1e-10,
        }
    }

    /// Whether the label is copy-neutral LOH (`loh_1` or `loh_2`).
    ///
    /// ### Returns
    ///
    /// `true` for the LOH labels.
    pub const fn is_loh(self) -> bool {
        matches!(self, CnState::Loh1 | CnState::Loh2)
    }
}

/// All nine copy number labels, in hahmmr's order of `w`.
const CN_ALL: [CnState; 9] = [
    CnState::Neu,
    CnState::Del1,
    CnState::Del2,
    CnState::Loh1,
    CnState::Loh2,
    CnState::Amp1,
    CnState::Amp2,
    CnState::Bamp,
    CnState::Bdel,
];

/// Haplotype phase of a state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No phase (`neu`, `bamp`, `bdel`)
    Unphased,
    /// `_up`
    Up,
    /// `_down`
    Down,
}

/// One HMM state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HmmState {
    /// Copy number label
    pub cn: CnState,
    /// Phase
    pub phase: Phase,
    /// Column of the distinct-`phi` emission table, see [`state_phis`]
    pub phi_col: usize,
    /// Column of the distinct allele level table, see [`state_alleles`]
    pub a_col: usize,
}

/// Shorthand for the state table.
///
/// ### Params
///
/// * `cn` - Copy number label
/// * `phase` - Phase
/// * `phi_col` - Column into [`state_phis`]
/// * `a_col` - Column into [`state_alleles`]
///
/// ### Returns
///
/// The state.
const fn st(cn: CnState, phase: Phase, phi_col: usize, a_col: usize) -> HmmState {
    HmmState {
        cn,
        phase,
        phi_col,
        a_col,
    }
}

/// The 15 states in hahmmr's order (H/R/hahmmr.R:565-570, 615-626).
pub const STATES: [HmmState; N_STATES] = [
    st(CnState::Neu, Phase::Unphased, 0, 0),
    st(CnState::Del1, Phase::Up, 1, 1),
    st(CnState::Del1, Phase::Down, 1, 2),
    st(CnState::Del2, Phase::Up, 2, 3),
    st(CnState::Del2, Phase::Down, 2, 4),
    st(CnState::Loh1, Phase::Up, 0, 1),
    st(CnState::Loh1, Phase::Down, 0, 2),
    st(CnState::Loh2, Phase::Up, 0, 3),
    st(CnState::Loh2, Phase::Down, 0, 4),
    st(CnState::Amp1, Phase::Up, 3, 1),
    st(CnState::Amp1, Phase::Down, 3, 2),
    st(CnState::Amp2, Phase::Up, 4, 3),
    st(CnState::Amp2, Phase::Down, 4, 4),
    st(CnState::Bamp, Phase::Unphased, 3, 0),
    st(CnState::Bdel, Phase::Unphased, 1, 0),
];

/// `phi` of a two-copy deletion (H/R/hahmmr.R:626).
const PHI_DEL2: f64 = 0.5;
/// `phi` of a two-copy gain (H/R/hahmmr.R:626).
const PHI_AMP2: f64 = 2.5;

/// The five distinct `phi` values, indexed by [`HmmState::phi_col`].
///
/// ### Params
///
/// * `logphi_min` - `log2` fold change of a single-copy event (numbat 0.25)
///
/// ### Returns
///
/// `[1, 2^-logphi_min, 0.5, 2^logphi_min, 2.5]`.
pub fn state_phis(logphi_min: f64) -> [f64; N_PHI] {
    [
        1.0,
        (-logphi_min).exp2(),
        PHI_DEL2,
        logphi_min.exp2(),
        PHI_AMP2,
    ]
}

/// Allele fraction of the `_up` two-copy states (H/R/hahmmr.R:615).
const A_TWO_UP: f64 = 0.9;
/// Allele fraction of the `_down` two-copy states (H/R/hahmmr.R:616).
const A_TWO_DOWN: f64 = 0.1;

/// The five distinct allele levels, indexed by [`HmmState::a_col`]
/// (SPEC 12.6, H/R/hahmmr.R:612-623).
///
/// Each level is the pair `(u, d)` of fractions giving the beta-binomial
/// shapes `gamma u` and `gamma d`. `d` is written as hahmmr writes it, not as
/// `1 - u`, so the shapes match to the last bit.
///
/// ### Params
///
/// * `theta_min` - Imbalance of a single-copy state, in `[0, 0.5)`
///
/// ### Returns
///
/// `[(0.5, 0.5), (0.5 + theta, 0.5 - theta), (0.5 - theta, 0.5 + theta),
/// (0.9, 0.1), (0.1, 0.9)]`.
pub fn state_alleles(theta_min: f64) -> [(f64, f64); N_ALLELE] {
    [
        (0.5, 0.5),
        (0.5 + theta_min, 0.5 - theta_min),
        (0.5 - theta_min, 0.5 + theta_min),
        (A_TWO_UP, A_TWO_DOWN),
        (A_TWO_DOWN, A_TWO_UP),
    ]
}

////////////
// Params //
////////////

/// Parameters of the joint HMM (SPEC 5, 12.6, 12.11).
#[derive(Clone, Copy, Debug)]
pub struct HmmParams {
    /// Transition probability between copy number states (SPEC 5.2)
    pub t: f64,
    /// `log2` fold change of a single-copy event (SPEC 5.1)
    pub logphi_min: f64,
    /// Allele imbalance of a single-copy state (SPEC 12.6)
    pub theta_min: f64,
    /// Beta-binomial overdispersion (SPEC 12.4)
    pub gamma: f64,
}

impl HmmParams {
    /// Create parameters.
    ///
    /// ### Params
    ///
    /// * `t` - Transition probability, in `(0, 1]`
    /// * `logphi_min` - `log2` fold change of a single-copy event, `> 0`
    /// * `theta_min` - Allele imbalance of a single-copy state, in `[0, 0.5)`
    /// * `gamma` - Beta-binomial overdispersion, `> 0`
    ///
    /// ### Returns
    ///
    /// The parameter struct.
    pub fn new(t: f64, logphi_min: f64, theta_min: f64, gamma: f64) -> Self {
        Self {
            t,
            logphi_min,
            theta_min,
            gamma,
        }
    }

    /// Check the allele parameters.
    ///
    /// ### Returns
    ///
    /// `Ok(())`, or an `InvalidParameter` error for `theta_min` outside
    /// `[0, 0.5)` or a `gamma` that is not finite and positive.
    fn check_allele(&self) -> Result<(), CnvErrors> {
        if !(0.0..0.5).contains(&self.theta_min) {
            return Err(CnvErrors::InvalidParameter {
                name: "theta_min",
                value: self.theta_min.to_string(),
                expected: "in [0, 0.5)",
            });
        }
        if !(self.gamma > 0.0 && self.gamma.is_finite()) {
            return Err(CnvErrors::InvalidParameter {
                name: "gamma",
                value: self.gamma.to_string(),
                expected: "finite and > 0",
            });
        }
        Ok(())
    }
}

impl Default for HmmParams {
    /// numbat defaults, N/R/main.R:68-77 and N/R/utils.R:504.
    fn default() -> Self {
        Self {
            t: 1e-5,
            logphi_min: 0.25,
            theta_min: 0.08,
            gamma: 20.0,
        }
    }
}

/////////////////
// Transitions //
/////////////////

/// Transition probability between two states, `p_s = 0`
/// (`get_trans_probs_s15`, H/R/hahmmr.R:700-728).
///
/// ### Params
///
/// * `t` - Transition probability between copy number states
/// * `from` - Origin state
/// * `to` - Destination state
///
/// ### Returns
///
/// The probability (not log).
fn trans_prob(t: f64, from: HmmState, to: HmmState) -> f64 {
    if from.cn == to.cn {
        if from.phase == to.phase { 1.0 - t } else { 0.0 }
    } else {
        // sum of w over the other copy number states, in hahmmr's order
        let denom: f64 = CN_ALL
            .iter()
            .filter(|&&c| c != from.cn)
            .map(|c| c.weight())
            .sum();
        let p = t * to.cn.weight() / denom;
        if to.phase == Phase::Unphased {
            p
        } else {
            p / 2.0
        }
    }
}

/// Check `t` lies in `(0, 1]`.
///
/// ### Params
///
/// * `t` - Transition probability
///
/// ### Returns
///
/// `Ok(())` or an `InvalidParameter` error.
fn check_t(t: f64) -> Result<(), CnvErrors> {
    if t > 0.0 && t <= 1.0 {
        Ok(())
    } else {
        Err(CnvErrors::InvalidParameter {
            name: "t",
            value: t.to_string(),
            expected: "in (0, 1]",
        })
    }
}

/// Log transition matrix (SPEC 5.2, `calc_trans_mat_s15` with `p_s = 0`).
///
/// ### Params
///
/// * `t` - Transition probability between copy number states, in `(0, 1]`
///
/// ### Returns
///
/// `N_STATES x N_STATES` row-major, `[from * N_STATES + to]`; impossible
/// transitions are `-inf`.
pub fn log_transitions(t: f64) -> Result<Vec<f64>, CnvErrors> {
    check_t(t)?;
    let mut a = Vec::with_capacity(N_STATES * N_STATES);
    for from in STATES {
        for to in STATES {
            a.push(trans_prob(t, from, to).ln());
        }
    }
    Ok(a)
}

/// Log transitions of a same-label phased pair at switch probability `p`
/// (SPEC 12.6, H/R/hahmmr.R:715-719; the 5-state allele HMM uses the same
/// form, H/R/hahmmr.R:234-243).
///
/// ### Params
///
/// * `t` - Transition probability between copy number states
/// * `p` - Phase switch probability into the position, in `[0, 1]`
///
/// ### Returns
///
/// `(ln((1 - t)(1 - p)), ln((1 - t) p))`: same phase, opposite phase.
#[inline]
fn switch_log_probs(t: f64, p: f64) -> (f64, f64) {
    (((1.0 - t) * (1.0 - p)).ln(), ((1.0 - t) * p).ln())
}

/// The same-label phased pairs of [`STATES`], the only transitions that
/// depend on `p_s` (SPEC 12.6).
///
/// ### Returns
///
/// `(from, to, same_phase)` per pair.
fn phase_pairs() -> Vec<(usize, usize, bool)> {
    let mut pairs = Vec::new();
    for (k, from) in STATES.iter().enumerate() {
        for (j, to) in STATES.iter().enumerate() {
            if from.cn == to.cn && from.phase != Phase::Unphased {
                pairs.push((k, j, from.phase == to.phase));
            }
        }
    }
    pairs
}

/// Log transition matrix into a position with switch probability `p`
/// (SPEC 12.6, `calc_trans_mat_s15`).
///
/// ### Params
///
/// * `t` - Transition probability between copy number states, in `(0, 1]`
/// * `p` - Phase switch probability, in `[0, 1]`
///
/// ### Returns
///
/// `N_STATES x N_STATES` row-major, `[from * N_STATES + to]`; impossible
/// transitions are `-inf`. `p = 0` gives [`log_transitions`].
pub fn log_transitions_at(t: f64, p: f64) -> Result<Vec<f64>, CnvErrors> {
    check_p(p)?;
    let mut a = log_transitions(t)?;
    let (stay, flip) = switch_log_probs(t, p);
    for (k, j, same) in phase_pairs() {
        a[k * N_STATES + j] = if same { stay } else { flip };
    }
    Ok(a)
}

/// Check a phase switch probability lies in `[0, 1]`.
///
/// ### Params
///
/// * `p` - Probability
///
/// ### Returns
///
/// `Ok(())` or an `InvalidParameter` error.
fn check_p(p: f64) -> Result<(), CnvErrors> {
    if (0.0..=1.0).contains(&p) {
        Ok(())
    } else {
        Err(CnvErrors::InvalidParameter {
            name: "p_s",
            value: p.to_string(),
            expected: "in [0, 1]",
        })
    }
}

/// Log initial distribution (SPEC 5.3): transitions out of `neu` with
/// `t' = min(100 t, 1)`.
///
/// ### Params
///
/// * `t` - Transition probability between copy number states, in `(0, 1]`
///
/// ### Returns
///
/// `ln delta` per state.
pub fn log_initial(t: f64) -> Result<[f64; N_STATES], CnvErrors> {
    check_t(t)?;
    let t0 = (100.0 * t).min(1.0);
    let mut d = [0.0; N_STATES];
    for (j, to) in STATES.iter().enumerate() {
        d[j] = trans_prob(t0, STATES[0], *to).ln();
    }
    Ok(d)
}

/////////////
// Viterbi //
/////////////

/// Transition entries that depend on the phase switch probability, for
/// [`viterbi_phased`].
#[derive(Clone, Copy, Debug)]
pub struct PhaseSwitch<'a> {
    /// `(from, to, same_phase)` of every same-label phased pair
    pub pairs: &'a [(usize, usize, bool)],
    /// Transition probability between copy number states
    pub t: f64,
    /// Switch probability into each position, in `[0, 1]`; entry 0 is unused
    pub p_s: &'a [f64],
}

/// Log-space Viterbi with a constant transition matrix (SPEC 5.5,
/// H/src/hmm.cpp:151-197).
///
/// The forward pass stores the argmax predecessor per step (one byte per
/// state). Ties go to the lowest index, which is the same predecessor
/// hahmmr's backtrack recomputes.
///
/// ### Params
///
/// * `log_delta` - Log initial distribution, length `M`
/// * `log_a` - Log transitions, `M x M` row-major `[from * M + to]`
/// * `log_e` - Log emissions, `n x M` row-major
/// * `m` - Number of states, `1..=256`
///
/// ### Returns
///
/// The most probable state per position, or a shape error.
pub fn viterbi(
    log_delta: &[f64],
    log_a: &[f64],
    log_e: &[f64],
    m: usize,
) -> Result<Vec<u8>, CnvErrors> {
    viterbi_core(log_delta, log_a, log_e, m, None)
}

/// Log-space Viterbi with position-dependent phase switches (SPEC 12.6,
/// H/src/hmm.cpp:151-197 with one `logPi` slice per position).
///
/// The transition into position `i` is `log_a` with the pairs of `switch`
/// set to `ln((1 - t)(1 - p_s[i]))` (same phase) or `ln((1 - t) p_s[i])`
/// (opposite phase). Only those entries are rewritten, and only when `p_s`
/// changes. Ties as [`viterbi`].
///
/// ### Params
///
/// * `log_delta` - Log initial distribution, length `M`
/// * `log_a` - Log transitions, `M x M` row-major `[from * M + to]`; the
///   entries of the switch pairs are ignored
/// * `log_e` - Log emissions, `n x M` row-major
/// * `m` - Number of states, `1..=256`
/// * `switch` - The switch pairs, `t`, and `p_s` of length `n`
///
/// ### Returns
///
/// The most probable state per position, or a shape or parameter error.
pub fn viterbi_phased(
    log_delta: &[f64],
    log_a: &[f64],
    log_e: &[f64],
    m: usize,
    switch: &PhaseSwitch,
) -> Result<Vec<u8>, CnvErrors> {
    viterbi_core(log_delta, log_a, log_e, m, Some(switch))
}

/// Shared body of [`viterbi`] and [`viterbi_phased`].
///
/// ### Params
///
/// * `log_delta` - Log initial distribution, length `M`
/// * `log_a` - Log transitions, `M x M` row-major `[from * M + to]`
/// * `log_e` - Log emissions, `n x M` row-major
/// * `m` - Number of states, `1..=256`
/// * `switch` - Phase switch entries, `None` for a constant matrix
///
/// ### Returns
///
/// The most probable state per position, or an input error.
fn viterbi_core(
    log_delta: &[f64],
    log_a: &[f64],
    log_e: &[f64],
    m: usize,
    switch: Option<&PhaseSwitch>,
) -> Result<Vec<u8>, CnvErrors> {
    if m == 0 || m > 256 {
        return Err(CnvErrors::InvalidParameter {
            name: "m",
            value: m.to_string(),
            expected: "in 1..=256",
        });
    }
    if log_delta.len() != m {
        return Err(CnvErrors::ShapeMismatch {
            what: "log_delta",
            expected: m,
            got: log_delta.len(),
        });
    }
    if log_a.len() != m * m {
        return Err(CnvErrors::ShapeMismatch {
            what: "log_a",
            expected: m * m,
            got: log_a.len(),
        });
    }
    if !log_e.len().is_multiple_of(m) {
        return Err(CnvErrors::ShapeMismatch {
            what: "log_e (multiple of m)",
            expected: m * (log_e.len() / m + 1),
            got: log_e.len(),
        });
    }
    let n = log_e.len() / m;
    if let Some(sw) = switch {
        if sw.p_s.len() != n {
            return Err(CnvErrors::ShapeMismatch {
                what: "p_s",
                expected: n,
                got: sw.p_s.len(),
            });
        }
        check_t(sw.t)?;
        for &p in sw.p_s {
            check_p(p)?;
        }
        if sw.pairs.iter().any(|&(k, j, _)| k >= m || j >= m) {
            return Err(CnvErrors::InvalidParameter {
                name: "pairs",
                value: "a state index >= m".into(),
                expected: "state indices < m",
            });
        }
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    // to-major copy so the inner max runs over a contiguous column
    let mut at = vec![0.0; m * m];
    for k in 0..m {
        for j in 0..m {
            at[j * m + k] = log_a[k * m + j];
        }
    }

    let mut nu: Vec<f64> = log_delta
        .iter()
        .zip(&log_e[..m])
        .map(|(d, e)| d + e)
        .collect();
    let mut next = vec![0.0; m];
    let mut back = vec![0u8; n * m];
    // NaN equals no p_s, so the first step always patches
    let mut cur_p = f64::NAN;
    for i in 1..n {
        if let Some(sw) = switch
            && sw.p_s[i] != cur_p
        {
            cur_p = sw.p_s[i];
            let (stay, flip) = switch_log_probs(sw.t, cur_p);
            for &(k, j, same) in sw.pairs {
                at[j * m + k] = if same { stay } else { flip };
            }
        }
        let e = &log_e[i * m..(i + 1) * m];
        let bp = &mut back[i * m..(i + 1) * m];
        for j in 0..m {
            let col = &at[j * m..(j + 1) * m];
            let mut best = nu[0] + col[0];
            let mut arg = 0;
            for k in 1..m {
                let v = nu[k] + col[k];
                if v > best {
                    best = v;
                    arg = k;
                }
            }
            next[j] = best + e[j];
            bp[j] = arg as u8;
        }
        std::mem::swap(&mut nu, &mut next);
    }

    let mut z = vec![0u8; n];
    let mut arg = 0;
    for k in 1..m {
        if nu[k] > nu[arg] {
            arg = k;
        }
    }
    z[n - 1] = arg as u8;
    for i in (0..n - 1).rev() {
        z[i] = back[(i + 1) * m + z[i + 1] as usize];
    }
    Ok(z)
}

///////////////
// Emissions //
///////////////

/// One pseudobulk as the HMM sees it (SPEC 5.4). Genes in genomic order.
#[derive(Clone, Copy, Debug)]
pub struct BulkHmmInput<'a, T: CnvFloat> {
    /// Chromosome per gene, contiguous runs
    pub chrom: &'a [u32],
    /// Pseudobulk counts per gene
    pub y: &'a [u32],
    /// Reference proportions per gene (the bulk's `lambda_bar`), all `> 0`
    pub lambda: &'a [T],
    /// Library size over all annotated genes
    pub d: f64,
    /// Baseline `mu` (SPEC 6.1)
    pub mu: f64,
    /// Baseline `sigma` (SPEC 6.1), `> 0`
    pub sigma: f64,
}

/// Log emissions for a run of genes (SPEC 5.4).
///
/// Five PLN evaluations per gene, one per distinct `phi`, scattered to the
/// 15 states.
///
/// ### Params
///
/// * `y` - Counts
/// * `lambda` - Reference proportions, same length, all `> 0`
/// * `d` - Library size
/// * `mu` - Baseline `mu`
/// * `sigma` - Baseline `sigma`
/// * `logphi_min` - `log2` fold change of a single-copy event
///
/// ### Returns
///
/// `n x N_STATES` row-major log emissions.
pub fn emission_log_probs<T: CnvFloat>(
    y: &[u32],
    lambda: &[T],
    d: f64,
    mu: f64,
    sigma: f64,
    logphi_min: f64,
) -> Vec<f64> {
    let ln_phi = state_phis(logphi_min).map(f64::ln);
    let mut out = vec![0.0; y.len() * N_STATES];
    for ((row, &yg), &lg) in out
        .as_chunks_mut::<N_STATES>()
        .0
        .iter_mut()
        .zip(y)
        .zip(lambda)
    {
        let col = pln_cols(yg, wide(lg), d, mu, sigma, &ln_phi);
        for (r, s) in row.iter_mut().zip(&STATES) {
            *r = col[s.phi_col];
        }
    }
    out
}

/// One joint pseudobulk sequence as the HMM sees it (SPEC 12.3, 12.6).
/// Positions in genomic order.
///
/// A position carries an expression observation where `y` is `Some`, and an
/// allele observation where `dp > 0`. A beta-binomial with `DP = 0` is
/// exactly 0, so `pad = dp = 0` is how a position says "no SNP".
#[derive(Clone, Copy, Debug)]
pub struct JointHmmInput<'a, T: CnvFloat> {
    /// Chromosome per position, contiguous runs
    pub chrom: &'a [u32],
    /// Pseudobulk count of the position's gene, `None` without expression
    pub y: &'a [Option<u32>],
    /// Reference proportion of the position's gene (`lambda_bar`); `> 0`
    /// where `y` is `Some`, ignored elsewhere
    pub lambda: &'a [T],
    /// Phased allele count `pAD`, `<= dp`
    pub pad: &'a [u32],
    /// Total allele count `DP`, 0 without allele data
    pub dp: &'a [u32],
    /// Phase switch probability into each position, in `[0, 1]`; the first
    /// entry of each chromosome is unused
    pub p_s: &'a [f64],
    /// Library size over all annotated genes
    pub d: f64,
    /// Baseline `mu` (SPEC 6.1)
    pub mu: f64,
    /// Baseline `sigma` (SPEC 6.1), `> 0`; ignored without expression
    pub sigma: f64,
}

/// PLN log densities of one gene at the five distinct `phi` (SPEC 5.4).
///
/// ### Params
///
/// * `y` - Count
/// * `lambda` - Reference proportion, `> 0`
/// * `d` - Library size
/// * `mu` - Baseline `mu`
/// * `sigma` - Baseline `sigma`
/// * `ln_phi` - `ln` of [`state_phis`]
///
/// ### Returns
///
/// One log density per `phi` column.
#[inline]
fn pln_cols(
    y: u32,
    lambda: f64,
    d: f64,
    mu: f64,
    sigma: f64,
    ln_phi: &[f64; N_PHI],
) -> [f64; N_PHI] {
    let base = mu + (d * lambda).ln();
    ln_phi.map(|lp| ln_pln(y, base + lp, sigma))
}

/// Log emissions for a run of positions of a joint sequence (SPEC 12.6,
/// H/R/hahmmr.R:487-521).
///
/// Per position, five PLN evaluations (with expression) and five
/// beta-binomial evaluations (with allele data), scattered to the 15 states
/// and summed. An absent observation contributes 0.
///
/// ### Params
///
/// * `seq` - The sequence
/// * `lo` - First position
/// * `hi` - One past the last position
/// * `params` - HMM parameters
///
/// ### Returns
///
/// `(hi - lo) x N_STATES` row-major log emissions.
fn joint_emission_log_probs<T: CnvFloat>(
    seq: &JointHmmInput<T>,
    lo: usize,
    hi: usize,
    params: &HmmParams,
) -> Vec<f64> {
    let ln_phi = state_phis(params.logphi_min).map(f64::ln);
    let shapes = state_alleles(params.theta_min).map(|(u, d)| (params.gamma * u, params.gamma * d));
    let mut out = vec![0.0; (hi - lo) * N_STATES];
    for (row, i) in out.as_chunks_mut::<N_STATES>().0.iter_mut().zip(lo..hi) {
        if let Some(y) = seq.y[i] {
            let col = pln_cols(y, wide(seq.lambda[i]), seq.d, seq.mu, seq.sigma, &ln_phi);
            for (r, s) in row.iter_mut().zip(&STATES) {
                *r = col[s.phi_col];
            }
        }
        if seq.dp[i] > 0 {
            let col = shapes.map(|(a, b)| ln_bbinom(seq.pad[i], seq.dp[i], a, b));
            for (r, s) in row.iter_mut().zip(&STATES) {
                *r += col[s.a_col];
            }
        }
    }
    out
}

/// Check the per-position allele inputs shared by the joint and the 5-state
/// allele HMM.
///
/// ### Params
///
/// * `n` - Number of positions
/// * `pad` - Phased allele counts
/// * `dp` - Total allele counts
/// * `p_s` - Phase switch probabilities
///
/// ### Returns
///
/// `Ok(())`, or an error on a length mismatch, `pad > dp` or a `p_s`
/// outside `[0, 1]`.
pub(crate) fn check_alleles(
    n: usize,
    pad: &[u32],
    dp: &[u32],
    p_s: &[f64],
) -> Result<(), CnvErrors> {
    for (what, got) in [("pad", pad.len()), ("dp", dp.len()), ("p_s", p_s.len())] {
        if got != n {
            return Err(CnvErrors::ShapeMismatch {
                what,
                expected: n,
                got,
            });
        }
    }
    if pad.iter().zip(dp).any(|(k, n)| k > n) {
        return Err(CnvErrors::InvalidCounts {
            what: "pAD exceeds DP",
        });
    }
    p_s.iter().try_for_each(|&p| check_p(p))
}

/// Check a joint sequence.
///
/// ### Params
///
/// * `seq` - The sequence
///
/// ### Returns
///
/// `Ok(())` or the first input error.
fn check_joint<T: CnvFloat>(seq: &JointHmmInput<T>) -> Result<(), CnvErrors> {
    let n = seq.chrom.len();
    for (what, got) in [("y", seq.y.len()), ("lambda", seq.lambda.len())] {
        if got != n {
            return Err(CnvErrors::ShapeMismatch {
                what,
                expected: n,
                got,
            });
        }
    }
    check_alleles(n, seq.pad, seq.dp, seq.p_s)?;
    if seq.y.iter().all(Option::is_none) {
        return Ok(());
    }
    if !(seq.sigma > 0.0 && seq.sigma.is_finite()) {
        return Err(CnvErrors::InvalidParameter {
            name: "sigma",
            value: seq.sigma.to_string(),
            expected: "finite and > 0",
        });
    }
    if !(seq.d > 0.0 && seq.d.is_finite()) {
        return Err(CnvErrors::InvalidParameter {
            name: "d",
            value: seq.d.to_string(),
            expected: "finite and > 0",
        });
    }
    if seq
        .y
        .iter()
        .zip(seq.lambda)
        .any(|(y, &l)| y.is_some() && (wide(l).is_nan() || wide(l) <= 0.0))
    {
        return Err(CnvErrors::InvalidParameter {
            name: "lambda",
            value: "a value <= 0".into(),
            expected: "all > 0 where y is observed",
        });
    }
    Ok(())
}

/// Decode one joint sequence: emissions and Viterbi per chromosome,
/// chromosomes in parallel (SPEC 12.6, `run_joint_hmm_s15` with
/// `bal_cnv = TRUE`).
///
/// ### Params
///
/// * `seq` - The joint sequence
/// * `params` - HMM parameters
///
/// ### Returns
///
/// State index into [`STATES`] per position, or an input error.
pub fn decode_joint<T: CnvFloat>(
    seq: &JointHmmInput<T>,
    params: &HmmParams,
) -> Result<Vec<u8>, CnvErrors> {
    check_joint(seq)?;
    params.check_allele()?;
    let log_a = log_transitions(params.t)?;
    let log_d = log_initial(params.t)?;
    let pairs = phase_pairs();
    let runs = chrom_runs(seq.chrom)?;
    let paths: Vec<Vec<u8>> = runs
        .par_iter()
        .map(|&(lo, hi)| {
            let e = joint_emission_log_probs(seq, lo, hi, params);
            let switch = PhaseSwitch {
                pairs: &pairs,
                t: params.t,
                p_s: &seq.p_s[lo..hi],
            };
            viterbi_phased(&log_d, &log_a, &e, N_STATES, &switch)
        })
        .collect::<Result<_, _>>()?;
    Ok(paths.concat())
}

/// Decode one expression-only pseudobulk (SPEC 5): [`decode_joint`] with
/// every gene observed, no allele data and `p_s = 0`.
///
/// ### Params
///
/// * `bulk` - The pseudobulk
/// * `params` - HMM parameters
///
/// ### Returns
///
/// State index into [`STATES`] per gene, or an input error.
pub fn decode_bulk<T: CnvFloat>(
    bulk: &BulkHmmInput<T>,
    params: &HmmParams,
) -> Result<Vec<u8>, CnvErrors> {
    let n = bulk.chrom.len();
    if bulk.y.len() != n {
        return Err(CnvErrors::ShapeMismatch {
            what: "y",
            expected: n,
            got: bulk.y.len(),
        });
    }
    let y: Vec<Option<u32>> = bulk.y.iter().copied().map(Some).collect();
    let zeros = vec![0u32; n];
    let p_s = vec![0.0; n];
    decode_joint(
        &JointHmmInput {
            chrom: bulk.chrom,
            y: &y,
            lambda: bulk.lambda,
            pad: &zeros,
            dp: &zeros,
            p_s: &p_s,
            d: bulk.d,
            mu: bulk.mu,
            sigma: bulk.sigma,
        },
        params,
    )
}

/// Decode several pseudobulks in parallel, see [`decode_bulk`].
///
/// ### Params
///
/// * `bulks` - The pseudobulks
/// * `params` - HMM parameters
///
/// ### Returns
///
/// One state path per bulk, or the first input error.
pub fn decode_bulks<T: CnvFloat>(
    bulks: &[BulkHmmInput<T>],
    params: &HmmParams,
) -> Result<Vec<Vec<u8>>, CnvErrors> {
    bulks.par_iter().map(|b| decode_bulk(b, params)).collect()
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
            .unwrap_or_else(|e| panic!("{name}: {e}; run reference/hmm.R"));
        s.lines()
            .skip(1)
            .map(|l| l.split('\t').map(|c| c.trim().to_string()).collect())
            .collect()
    }

    /// Parse an R number, including `-Inf`.
    fn num(s: &str) -> f64 {
        match s {
            "-Inf" => f64::NEG_INFINITY,
            "Inf" => f64::INFINITY,
            _ => s.parse().unwrap(),
        }
    }

    #[test]
    fn test_transitions_and_initial_vs_hahmmr() {
        let rows = read_tsv("hmm_trans.tsv");
        for t in [1e-5, 1e-3] {
            let a = log_transitions(t).unwrap();
            let d = log_initial(t).unwrap();
            let mut seen = 0;
            for r in rows.iter().filter(|r| num(&r[0]) == t) {
                let (from, to): (usize, usize) = (r[1].parse().unwrap(), r[2].parse().unwrap());
                for (ours, theirs) in [(a[from * N_STATES + to], num(&r[3])), (d[to], num(&r[4]))] {
                    if theirs == f64::NEG_INFINITY {
                        assert_eq!(ours, theirs, "t {t} {from}->{to}");
                    } else {
                        assert!(
                            (ours - theirs).abs() <= 1e-12,
                            "t {t} {from}->{to}: {ours} vs {theirs}"
                        );
                    }
                }
                seen += 1;
            }
            assert_eq!(seen, N_STATES * N_STATES);
        }
    }

    #[test]
    fn test_viterbi_paths_vs_hahmmr() {
        let log_a = log_transitions(1e-5).unwrap();
        let log_d = log_initial(1e-5).unwrap();
        for k in 1..=3 {
            let rows = read_tsv(&format!("hmm_viterbi_{k}.tsv"));
            let mut e = Vec::with_capacity(rows.len() * N_STATES);
            let mut z_r = Vec::with_capacity(rows.len());
            for r in &rows {
                e.extend(r[..N_STATES].iter().map(|s| num(s)));
                z_r.push(r[N_STATES].parse::<u8>().unwrap());
            }
            let z = viterbi(&log_d, &log_a, &e, N_STATES).unwrap();
            assert_eq!(z, z_r, "case {k}");
        }
    }

    #[test]
    fn test_decode_bulk_e2e_vs_hahmmr() {
        let meta = &read_tsv("hmm_e2e_meta.tsv")[0];
        let (mu, sigma, d, t, lp) = (
            num(&meta[0]),
            num(&meta[1]),
            num(&meta[2]),
            num(&meta[3]),
            num(&meta[4]),
        );
        let rows = read_tsv("hmm_e2e.tsv");
        let chrom: Vec<u32> = rows.iter().map(|r| r[0].parse().unwrap()).collect();
        let y: Vec<u32> = rows.iter().map(|r| r[1].parse().unwrap()).collect();
        let lambda: Vec<f64> = rows.iter().map(|r| num(&r[2])).collect();
        let z_r: Vec<u8> = rows.iter().map(|r| r[3].parse().unwrap()).collect();
        let bulk = BulkHmmInput {
            chrom: &chrom,
            y: &y,
            lambda: &lambda,
            d,
            mu,
            sigma,
        };
        let params = HmmParams {
            t,
            logphi_min: lp,
            ..HmmParams::default()
        };
        let z = decode_bulk(&bulk, &params).unwrap();
        assert_eq!(z, z_r);
        // f32 storage decodes the same path here
        let l32: Vec<f32> = lambda.iter().map(|&v| v as f32).collect();
        let b32 = BulkHmmInput {
            chrom: &chrom,
            y: &y,
            lambda: &l32,
            d,
            mu,
            sigma,
        };
        let many = decode_bulks(&[bulk, bulk], &params).unwrap();
        assert_eq!(many, vec![z_r.clone(), z_r.clone()]);
        assert_eq!(decode_bulk(&b32, &params).unwrap(), z_r);
    }

    #[test]
    fn test_viterbi_ties_and_edges() {
        // all-equal scores: lowest index wins at every step
        let m = 3;
        let z = viterbi(&[0.0; 3], &[0.0; 9], &[0.0; 12], m).unwrap();
        assert_eq!(z, vec![0; 4]);
        assert!(viterbi(&[0.0; 3], &[0.0; 9], &[], m).unwrap().is_empty());
        assert!(viterbi(&[0.0; 2], &[0.0; 9], &[0.0; 3], m).is_err());
        assert!(viterbi(&[0.0; 3], &[0.0; 9], &[0.0; 4], m).is_err());
    }

    #[test]
    fn test_joint_transitions_vs_hahmmr() {
        let rows = read_tsv("joint_trans.tsv");
        let mut seen = 0;
        for p in [0.0, 1e-6, 0.01, 0.3, 0.5] {
            let a = log_transitions_at(1e-5, p).unwrap();
            for r in rows.iter().filter(|r| num(&r[0]) == p) {
                let (from, to): (usize, usize) = (r[1].parse().unwrap(), r[2].parse().unwrap());
                let (ours, theirs) = (a[from * N_STATES + to], num(&r[3]));
                if theirs == f64::NEG_INFINITY {
                    assert_eq!(ours, theirs, "p {p} {from}->{to}");
                } else {
                    assert!(
                        (ours - theirs).abs() <= 1e-12,
                        "p {p} {from}->{to}: {ours} vs {theirs}"
                    );
                }
                seen += 1;
            }
        }
        assert_eq!(seen, 5 * N_STATES * N_STATES);
        assert_eq!(
            log_transitions_at(1e-5, 0.0).unwrap(),
            log_transitions(1e-5).unwrap()
        );
        assert!(log_transitions_at(1e-5, 1.5).is_err());
    }

    /// A joint fixture: inputs, HMM parameters and hahmmr's paths.
    struct JointCase {
        chrom: Vec<u32>,
        y: Vec<Option<u32>>,
        lambda: Vec<f64>,
        pad: Vec<u32>,
        dp: Vec<u32>,
        p_s: Vec<f64>,
        d: f64,
        mu: f64,
        sigma: f64,
        params: HmmParams,
        /// `z_joint`, `z_exp`, `z_allele`, `z_s5`
        z: [Vec<u8>; 4],
    }

    /// Read `joint_{name}.tsv` and its meta file; `NA` alleles become 0.
    fn read_joint(name: &str) -> JointCase {
        let m: Vec<f64> = read_tsv(&format!("joint_{name}_meta.tsv"))[0]
            .iter()
            .map(|s| num(s))
            .collect();
        let rows = read_tsv(&format!("joint_{name}.tsv"));
        let int = |s: &str| if s == "NA" { 0 } else { s.parse().unwrap() };
        let col = |k: usize| rows.iter().map(|r| r[k].parse().unwrap()).collect();
        JointCase {
            chrom: rows.iter().map(|r| r[0].parse().unwrap()).collect(),
            y: rows.iter().map(|r| r[1].parse().ok()).collect(),
            lambda: rows
                .iter()
                .map(|r| if r[2] == "NA" { f64::NAN } else { num(&r[2]) })
                .collect(),
            pad: rows.iter().map(|r| int(&r[3])).collect(),
            dp: rows.iter().map(|r| int(&r[4])).collect(),
            p_s: rows.iter().map(|r| num(&r[5])).collect(),
            mu: m[0],
            sigma: m[1],
            d: m[2],
            params: HmmParams::new(m[3], m[6], m[5], m[4]),
            z: [col(6), col(7), col(8), col(9)],
        }
    }

    #[test]
    fn test_decode_joint_vs_hahmmr() {
        for name in ["bulk", "synth"] {
            let c = read_joint(name);
            let n = c.chrom.len();
            let seq = JointHmmInput {
                chrom: &c.chrom,
                y: &c.y,
                lambda: &c.lambda,
                pad: &c.pad,
                dp: &c.dp,
                p_s: &c.p_s,
                d: c.d,
                mu: c.mu,
                sigma: c.sigma,
            };
            assert_eq!(
                decode_joint(&seq, &c.params).unwrap(),
                c.z[0],
                "{name} joint"
            );

            // exp_only: hahmmr drops the alleles and sets p_s = 0
            let zeros = vec![0u32; n];
            let p0 = vec![0.0; n];
            let exp = JointHmmInput {
                pad: &zeros,
                dp: &zeros,
                p_s: &p0,
                ..seq
            };
            assert_eq!(decode_joint(&exp, &c.params).unwrap(), c.z[1], "{name} exp");

            // no expression anywhere; sigma is then never read
            let none = vec![None; n];
            let allele = JointHmmInput {
                y: &none,
                sigma: f64::NAN,
                ..seq
            };
            assert_eq!(
                decode_joint(&allele, &c.params).unwrap(),
                c.z[2],
                "{name} allele"
            );

            // f32 storage of lambda decodes the same path here
            let l32: Vec<f32> = c.lambda.iter().map(|&v| v as f32).collect();
            let s32 = JointHmmInput {
                chrom: &c.chrom,
                y: &c.y,
                lambda: &l32,
                pad: &c.pad,
                dp: &c.dp,
                p_s: &c.p_s,
                d: c.d,
                mu: c.mu,
                sigma: c.sigma,
            };
            assert_eq!(decode_joint(&s32, &c.params).unwrap(), c.z[0], "{name} f32");
        }
    }

    #[test]
    fn test_decode_allele_s5_vs_hahmmr() {
        for name in ["bulk", "synth"] {
            let c = read_joint(name);
            let z =
                allele_s5::decode_allele_s5(&c.chrom, &c.pad, &c.dp, &c.p_s, &c.params).unwrap();
            assert_eq!(z, c.z[3], "{name}");
        }
    }

    #[test]
    fn test_viterbi_phased_p_zero_matches_viterbi() {
        let log_a = log_transitions(1e-5).unwrap();
        let log_d = log_initial(1e-5).unwrap();
        let rows = read_tsv("hmm_viterbi_3.tsv");
        let e: Vec<f64> = rows
            .iter()
            .flat_map(|r| r[..N_STATES].iter().map(|s| num(s)))
            .collect();
        let pairs = phase_pairs();
        let p_s = vec![0.0; rows.len()];
        let sw = PhaseSwitch {
            pairs: &pairs,
            t: 1e-5,
            p_s: &p_s,
        };
        assert_eq!(
            viterbi_phased(&log_d, &log_a, &e, N_STATES, &sw).unwrap(),
            viterbi(&log_d, &log_a, &e, N_STATES).unwrap()
        );
        let short = PhaseSwitch {
            p_s: &p_s[1..],
            ..sw
        };
        assert!(viterbi_phased(&log_d, &log_a, &e, N_STATES, &short).is_err());
    }

    #[test]
    fn test_joint_input_errors() {
        let chrom = [1u32, 1];
        let y = [Some(3), None];
        let lambda = [0.1f64, 0.0];
        let p_s = [0.0, 0.2];
        let ok = JointHmmInput {
            chrom: &chrom,
            y: &y,
            lambda: &lambda,
            pad: &[1, 0],
            dp: &[2, 0],
            p_s: &p_s,
            d: 1e5,
            mu: 0.0,
            sigma: 0.5,
        };
        let params = HmmParams::default();
        assert_eq!(decode_joint(&ok, &params).unwrap().len(), 2);
        let bad_pad = JointHmmInput { pad: &[3, 0], ..ok };
        assert!(decode_joint(&bad_pad, &params).is_err());
        let bad_p = JointHmmInput {
            p_s: &[0.0, 1.5],
            ..ok
        };
        assert!(decode_joint(&bad_p, &params).is_err());
        let bad_lambda = JointHmmInput {
            lambda: &[0.0, 0.0],
            ..ok
        };
        assert!(decode_joint(&bad_lambda, &params).is_err());
        let bad_theta = HmmParams {
            theta_min: 0.5,
            ..params
        };
        assert!(decode_joint(&ok, &bad_theta).is_err());
    }
}
