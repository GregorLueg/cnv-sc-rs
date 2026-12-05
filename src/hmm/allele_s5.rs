//! Five-state allele HMM of the common diploid search (SPEC 12.5 step 1,
//! `run_allele_hmm_s5`, H/R/hahmmr.R:220-275).
//!
//! States in hahmmr's order: `neu`, `theta_1_up`, `theta_1_down`,
//! `theta_2_up`, `theta_2_down`. Emissions are the beta-binomial only;
//! expression never enters. Runs on the joint sequence, where positions
//! without allele data emit 0.

use rayon::prelude::*;

use super::{HmmParams, PhaseSwitch, check_alleles, check_t, viterbi_phased};
use crate::errors::CnvErrors;
use crate::genome::chrom_runs;
use crate::model::bbinom::ln_bbinom;

/// Number of states.
pub const N_STATES_S5: usize = 5;

/// Imbalance of the `theta_2` states (H/R/hahmmr.R:257).
const THETA_2: f64 = 0.4;

/// The same-label phased pairs `(from, to, same_phase)`: the only
/// transitions that depend on `p_s` (SPEC 12.5 table).
const PAIRS_S5: [(usize, usize, bool); 8] = [
    (1, 1, true),
    (1, 2, false),
    (2, 1, false),
    (2, 2, true),
    (3, 3, true),
    (3, 4, false),
    (4, 3, false),
    (4, 4, true),
];

/// Log transitions at `p_s = 0` (SPEC 12.5 table, H/R/hahmmr.R:234-243).
/// The phased pairs are overwritten per position by [`viterbi_phased`].
///
/// ### Params
///
/// * `t` - Transition probability between states
///
/// ### Returns
///
/// `5 x 5` row-major `[from * 5 + to]`.
fn log_transitions_s5(t: f64) -> Vec<f64> {
    let (s, q, h) = (1.0 - t, t / 4.0, t / 2.0);
    #[rustfmt::skip]
    let a = [
        s, q, q, q, q,
        h, s, 0.0, q, q,
        h, 0.0, s, q, q,
        h, q, q, s, 0.0,
        h, q, q, 0.0, s,
    ];
    a.iter().map(|v| v.ln()).collect()
}

/// Beta-binomial shapes per state (H/R/hahmmr.R:256-260).
///
/// ### Params
///
/// * `theta_min` - Imbalance of the `theta_1` states
/// * `gamma` - Overdispersion
///
/// ### Returns
///
/// `(alpha, beta)` per state, written as hahmmr writes them.
fn shapes_s5(theta_min: f64, gamma: f64) -> [(f64, f64); N_STATES_S5] {
    [
        (0.5, 0.5),
        (0.5 + theta_min, 0.5 - theta_min),
        (0.5 - theta_min, 0.5 + theta_min),
        (0.5 + THETA_2, 0.5 - THETA_2),
        (0.5 - THETA_2, 0.5 + THETA_2),
    ]
    .map(|(u, d)| (gamma * u, gamma * d))
}

/// Decode the 5-state allele HMM, Viterbi per chromosome, chromosomes in
/// parallel (SPEC 12.5 step 1).
///
/// Prior uniform `1/5`. A position with `dp == 0` has no allele data and
/// emits 0.
///
/// ### Params
///
/// * `chrom` - Chromosome per position, contiguous runs
/// * `pad` - Phased allele count `pAD`, `<= dp`
/// * `dp` - Total allele count `DP`, 0 without allele data
/// * `p_s` - Phase switch probability into each position, in `[0, 1]`
/// * `params` - HMM parameters; `t`, `theta_min` and `gamma` are used
///
/// ### Returns
///
/// State index per position (0 `neu`, 1 `theta_1_up`, 2 `theta_1_down`,
/// 3 `theta_2_up`, 4 `theta_2_down`), or an input error.
pub fn decode_allele_s5(
    chrom: &[u32],
    pad: &[u32],
    dp: &[u32],
    p_s: &[f64],
    params: &HmmParams,
) -> Result<Vec<u8>, CnvErrors> {
    check_alleles(chrom.len(), pad, dp, p_s)?;
    check_t(params.t)?;
    params.check_allele()?;
    let log_a = log_transitions_s5(params.t);
    let log_d = [(1.0 / N_STATES_S5 as f64).ln(); N_STATES_S5];
    let shapes = shapes_s5(params.theta_min, params.gamma);
    let runs = chrom_runs(chrom)?;
    let paths: Vec<Vec<u8>> = runs
        .par_iter()
        .map(|&(lo, hi)| {
            let mut e = vec![0.0; (hi - lo) * N_STATES_S5];
            for (row, i) in e.as_chunks_mut::<N_STATES_S5>().0.iter_mut().zip(lo..hi) {
                if dp[i] > 0 {
                    *row = shapes.map(|(a, b)| ln_bbinom(pad[i], dp[i], a, b));
                }
            }
            let switch = PhaseSwitch {
                pairs: &PAIRS_S5,
                t: params.t,
                p_s: &p_s[lo..hi],
            };
            viterbi_phased(&log_d, &log_a, &e, N_STATES_S5, &switch)
        })
        .collect::<Result<_, _>>()?;
    Ok(paths.concat())
}
