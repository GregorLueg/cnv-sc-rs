//! Beta-binomial allele emission (SPEC 12.4).
//!
//! Written from the formula. hahmmr's version is adapted from extraDistr
//! (GPL-2), see `PROVENANCE.md`.

use crate::model::pln::ln_factorial;

/// `ln C(n, k)` from exact log-factorials.
///
/// ### Params
///
/// * `k` - Successes, `<= n`
/// * `n` - Trials
///
/// ### Returns
///
/// The log binomial coefficient.
#[inline]
pub fn ln_choose(k: u32, n: u32) -> f64 {
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// `ln B(a, b)`.
///
/// ### Params
///
/// * `a` - First shape, `> 0`
/// * `b` - Second shape, `> 0`
///
/// ### Returns
///
/// The log beta function.
#[inline]
pub fn ln_beta(a: f64, b: f64) -> f64 {
    libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b)
}

/// Log beta-binomial mass (SPEC 12.4, H/src/bbinom.cpp:61-99).
///
/// `ln C(n, k) + ln B(k + a, n - k + b) - ln B(a, b)`.
///
/// ### Params
///
/// * `k` - Successes
/// * `n` - Trials
/// * `a` - First shape, `> 0`
/// * `b` - Second shape, `> 0`
///
/// ### Returns
///
/// The log mass; `-inf` for `k > n`.
#[inline]
pub fn ln_bbinom(k: u32, n: u32, a: f64, b: f64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let (kf, nf) = (k as f64, n as f64);
    ln_choose(k, n) + ln_beta(kf + a, nf - kf + b) - ln_beta(a, b)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/fixtures");

    #[test]
    fn test_ln_bbinom_matches_hahmmr_grid() {
        let s = std::fs::read_to_string(format!("{FIXTURES}/allele_bbinom.tsv"))
            .expect("allele_bbinom.tsv; run reference/allele.R");
        let mut n_rows = 0;
        for line in s.lines().skip(1) {
            let c: Vec<&str> = line.split('\t').map(str::trim).collect();
            let (k, n): (u32, u32) = (c[0].parse().unwrap(), c[1].parse().unwrap());
            let (a, b, want): (f64, f64, f64) = (
                c[2].parse().unwrap(),
                c[3].parse().unwrap(),
                c[4].parse().unwrap(),
            );
            let got = ln_bbinom(k, n, a, b);
            assert_relative_eq!(got, want, max_relative = 1e-11, epsilon = 1e-11);
            n_rows += 1;
        }
        assert!(n_rows > 100);
    }

    #[test]
    fn test_ln_bbinom_k_above_n() {
        assert_eq!(ln_bbinom(3, 2, 10.0, 10.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_ln_bbinom_sums_to_one() {
        let total: f64 = (0..=30).map(|k| ln_bbinom(k, 30, 11.6, 8.4).exp()).sum();
        assert_relative_eq!(total, 1.0, max_relative = 1e-12);
    }
}
