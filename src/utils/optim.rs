//! Bounded 1-D maximisation: safeguarded Newton for concave objectives with
//! derivatives, Brent's method for unimodal ones without.

use crate::errors::CnvErrors;

/// Maximum of a unimodal function on `[lo, hi]` by Brent's method.
///
/// Golden-section steps safeguarded with parabolic interpolation; needs
/// function values only. The bounds themselves are never evaluated, so a
/// maximum on a bound is approached to within `tol`.
///
/// ### Params
///
/// * `f` - Objective
/// * `lo` - Lower bound
/// * `hi` - Upper bound, `> lo`
/// * `tol` - Absolute tolerance on the maximiser; a relative
///   `sqrt(f64::EPSILON)` is added, below which function values cannot
///   resolve the optimum
/// * `max_iter` - Iteration cap
/// * `what` - Name for the error message
///
/// ### Returns
///
/// `(x, f(x))` at the maximiser, or [`CnvErrors::NonConvergence`].
///
/// ### References
///
/// Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall,
/// 1973, chapter 5.
pub fn maximise_1d<F>(
    mut f: F,
    lo: f64,
    hi: f64,
    tol: f64,
    max_iter: usize,
    what: &'static str,
) -> Result<(f64, f64), CnvErrors>
where
    F: FnMut(f64) -> f64,
{
    // Minimise -f.
    let golden = 0.5 * (3.0 - 5f64.sqrt());
    let eps = f64::EPSILON.sqrt();
    let (mut a, mut b) = (lo, hi);
    let mut x = a + golden * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = -f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut d, mut e) = (0.0_f64, 0.0_f64);
    for _ in 0..max_iter {
        let m = 0.5 * (a + b);
        let tol1 = eps * x.abs() + tol / 3.0;
        let tol2 = 2.0 * tol1;
        if (x - m).abs() <= tol2 - 0.5 * (b - a) {
            return Ok((x, -fx));
        }
        let mut parabolic = false;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let e_prev = e;
            e = d;
            if p.abs() < (0.5 * q * e_prev).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = if x < m { tol1 } else { -tol1 };
                }
                parabolic = true;
            }
        }
        if !parabolic {
            e = if x < m { b - x } else { a - x };
            d = golden * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = -f(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            (v, fv) = (w, fw);
            (w, fw) = (x, fx);
            (x, fx) = (u, fu);
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, fv) = (w, fw);
                (w, fw) = (u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    Err(CnvErrors::NonConvergence {
        what,
        iterations: max_iter,
    })
}

/// Safeguarded Newton for the maximum of a concave function on `[lo, hi]`.
///
/// Works on the derivative only: `f'` is non-increasing, so every evaluation
/// shrinks a bracket around the root of `f'`. Newton steps that leave the
/// bracket fall back to bisection. An unevaluated bound is tried once before
/// bisecting towards it, so a maximum on the boundary is found in a few steps.
///
/// ### Params
///
/// * `deriv` - Returns `(f'(x), f''(x))`
/// * `lo` - Lower bound
/// * `hi` - Upper bound
/// * `start` - Starting point, clamped to `[lo, hi]`
/// * `tol` - Stop once a step or the bracket is below `tol * (1 + |x|)`
/// * `max_iter` - Iteration cap
/// * `what` - Name for the error message
///
/// ### Returns
///
/// The maximiser, or [`CnvErrors::NonConvergence`].
pub fn maximise_concave_1d<F>(
    mut deriv: F,
    lo: f64,
    hi: f64,
    start: f64,
    tol: f64,
    max_iter: usize,
    what: &'static str,
) -> Result<f64, CnvErrors>
where
    F: FnMut(f64) -> (f64, f64),
{
    let (mut a, mut b) = (lo, hi);
    let (mut lo_tried, mut hi_tried) = (false, false);
    let mut x = start.clamp(lo, hi);
    for _ in 0..max_iter {
        lo_tried |= x == lo;
        hi_tried |= x == hi;
        let (g, h) = deriv(x);
        if g == 0.0 {
            return Ok(x);
        }
        if g > 0.0 {
            if x == hi {
                return Ok(hi);
            }
            a = x;
        } else {
            if x == lo {
                return Ok(lo);
            }
            b = x;
        }
        let newton = x - g / h;
        let next = if h < 0.0 && newton > a && newton < b {
            newton
        } else if h < 0.0 && newton >= b && b == hi && !hi_tried {
            hi
        } else if h < 0.0 && newton <= a && a == lo && !lo_tried {
            lo
        } else {
            0.5 * (a + b)
        };
        let scale = tol * (1.0 + next.abs());
        if (next - x).abs() <= scale || b - a <= scale {
            return Ok(next);
        }
        x = next;
    }
    Err(CnvErrors::NonConvergence {
        what,
        iterations: max_iter,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// `f(x) = -(x - c)^2`
    fn quad(c: f64) -> impl FnMut(f64) -> (f64, f64) {
        move |x| (-2.0 * (x - c), -2.0)
    }

    #[test]
    fn test_maximise_concave_1d_interior() {
        let x = maximise_concave_1d(quad(2.5), 0.1, 10.0, 1.0, 1e-12, 50, "q").unwrap();
        assert_relative_eq!(x, 2.5, max_relative = 1e-12);
    }

    #[test]
    fn test_maximise_concave_1d_boundaries() {
        let x = maximise_concave_1d(quad(20.0), 0.1, 10.0, 1.0, 1e-12, 50, "q").unwrap();
        assert_eq!(x, 10.0);
        let x = maximise_concave_1d(quad(-3.0), 0.1, 10.0, 1.0, 1e-12, 50, "q").unwrap();
        assert_eq!(x, 0.1);
    }

    #[test]
    fn test_maximise_1d_interior_and_bound() {
        let (x, fx) = maximise_1d(
            |x| -(x - 0.3).powi(4) - (x - 0.3).powi(2),
            0.001,
            0.499,
            1e-10,
            200,
            "q",
        )
        .unwrap();
        assert_relative_eq!(x, 0.3, epsilon = 1e-6);
        assert_relative_eq!(fx, 0.0, epsilon = 1e-12);
        let (x, _) = maximise_1d(|x| -x, 0.001, 0.499, 1e-10, 200, "lin").unwrap();
        assert_relative_eq!(x, 0.001, epsilon = 1e-8);
    }

    #[test]
    fn test_maximise_concave_1d_non_quadratic() {
        // f(x) = ln x - x, max at 1
        let x = maximise_concave_1d(
            |x| (1.0 / x - 1.0, -1.0 / (x * x)),
            0.01,
            100.0,
            50.0,
            1e-12,
            100,
            "log",
        )
        .unwrap();
        assert_relative_eq!(x, 1.0, max_relative = 1e-10);
    }
}
