//! Scalar helpers: the `Real` bound and the θ-dependent coefficients shared by the rotation groups.
//!
//! Every coefficient is a ratio whose numerator and denominator both vanish at θ = 0 (for example
//! (θ − sin θ) / θ³). Closed forms lose precision near zero to cancellation, and the higher-order ones lose
//! it fast: the SGal(3) coefficients divide by θ⁶. Each coefficient is therefore evaluated from its Taylor
//! series in θ² below its own threshold and from its closed form above it. The threshold is where the closed
//! form comes within about 10 ulp of the exact value: θ = 0.5 for the low-order coefficients, 1.0 for those that
//! divide by θ⁴, and 1.5 for those that divide by θ⁵ or θ⁶. The series are long enough that their truncation
//! error at the threshold is below 1e-17 relative; below θ = 0.5, where small increments land, each uses only
//! as many terms as that bound needs there. The series coefficients were generated with exact rational
//! arithmetic by `tools/series.py`, which also measures the thresholds.

use nalgebra::{Matrix3, RealField, Vector3};

/// The scalar type of every group: `f64`, `f32`, or any other `nalgebra::RealField` that is `Copy`.
pub trait Real: RealField + Copy {}
impl<T: RealField + Copy> Real for T {}

/// Converts an `f64` constant to `T`.
#[inline]
pub fn c<T: Real>(x: f64) -> T {
    nalgebra::convert(x)
}

/// Σ xᵢ t2ⁱ by Horner's rule.
#[inline(always)]
fn horner<T: Real>(t2: T, xs: &[f64]) -> T {
    xs.iter().rev().fold(T::zero(), |acc, &x| acc * t2 + c(x))
}

/// A θ-dependent coefficient: its Taylor series in θ², the θ² below which the series is used, and how many
/// terms of the series suffice below θ² = `MIN_THETA_SQ_MAX`.
pub(crate) struct Coeff {
    pub theta_sq_max: f64,
    pub small_terms: usize,
    pub series: &'static [f64],
}

/// The smallest `theta_sq_max` of any coefficient. Below it no closed form is evaluated, and each series is
/// truncated to its `small_terms`, which is the common case of small increments.
const MIN_THETA_SQ_MAX: f64 = 0.25;

/// An angle θ, given by θ², with θ, sin θ and cos θ computed once for all the coefficients that need them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Angle<T> {
    pub t2: T,
    pub t: T,
    pub sin: T,
    pub cos: T,
}

impl<T: Real> Angle<T> {
    /// From θ². The trigonometric functions are computed only when some coefficient needs its closed form.
    #[inline]
    pub fn new(t2: T) -> Self {
        if t2 < c(MIN_THETA_SQ_MAX) {
            // Never read: every coefficient takes its series here.
            Self { t2, t: T::zero(), sin: T::zero(), cos: T::one() }
        } else {
            Self::full(t2)
        }
    }
    /// From θ², always computing θ, sin θ and cos θ.
    #[inline]
    pub fn full(t2: T) -> Self {
        let t = t2.sqrt();
        let (sin, cos) = t.sin_cos();
        Self { t2, t, sin, cos }
    }
    /// From θ itself (of either sign), always computing sin |θ| and cos θ.
    #[inline]
    pub fn from_theta(theta: T) -> Self {
        let t = theta.abs();
        let (sin, cos) = t.sin_cos();
        Self { t2: t * t, t, sin, cos }
    }
    /// The angle of a rotation vector.
    #[inline]
    pub fn of(v: &Vector3<T>) -> Self {
        Self::new(v.norm_squared())
    }
    /// Evaluates the coefficient `k`: its series for small θ, `closed(self)` otherwise.
    #[inline]
    pub fn eval(&self, k: &Coeff, closed: impl FnOnce(&Self) -> T) -> T {
        // Each branch evaluates a series of fixed length, which the compiler unrolls.
        if self.t2 < c(MIN_THETA_SQ_MAX) {
            horner(self.t2, &k.series[..k.small_terms])
        } else if self.t2 < c(k.theta_sq_max) {
            horner(self.t2, k.series)
        } else {
            closed(self)
        }
    }

    /// sin θ / θ.
    pub fn sinc(&self) -> T {
        self.eval(&SINC, |a| a.sin / a.t)
    }
    /// (1 − cos θ) / θ².
    pub fn one_minus_cos(&self) -> T {
        self.eval(&ONE_MINUS_COS, |a| (T::one() - a.cos) / a.t2)
    }
    /// (θ − sin θ) / θ³.
    pub fn theta_minus_sin(&self) -> T {
        self.eval(&THETA_MINUS_SIN, |a| (a.t - a.sin) / (a.t2 * a.t))
    }
    /// (θ cos θ − sin θ) / θ³, the derivative of sinc divided by θ.
    pub fn sinc_deriv(&self) -> T {
        self.eval(&SINC_DERIV, |a| (a.t * a.cos - a.sin) / (a.t2 * a.t))
    }
    /// 1/θ² − (1 + cos θ) / (2θ sin θ), the [θ]×² coefficient of the inverse SO(3) Jacobian.
    pub fn so3_jinv(&self) -> T {
        self.eval(&SO3_JINV, |a| T::one() / a.t2 - (T::one() + a.cos) / (c::<T>(2.0) * a.t * a.sin))
    }
}

/// sin θ / θ. Series below θ = 0.5 (8 terms, 8 below θ = 0.5).
pub(crate) const SINC: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 8,
    series: &[1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0, -1.0 / 39916800.0, 1.0 / 6227020800.0, -1.0 / 1307674368000.0],
};
/// (1 − cos θ) / θ². Series below θ = 0.5 (7 terms, 7 below θ = 0.5).
pub(crate) const ONE_MINUS_COS: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 7,
    series: &[1.0 / 2.0, -1.0 / 24.0, 1.0 / 720.0, -1.0 / 40320.0, 1.0 / 3628800.0, -1.0 / 479001600.0, 1.0 / 87178291200.0],
};
/// (θ − sin θ) / θ³. Series below θ = 0.5 (7 terms, 7 below θ = 0.5).
pub(crate) const THETA_MINUS_SIN: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 7,
    series: &[1.0 / 6.0, -1.0 / 120.0, 1.0 / 5040.0, -1.0 / 362880.0, 1.0 / 39916800.0, -1.0 / 6227020800.0, 1.0 / 1307674368000.0],
};
/// (θ cos θ − sin θ) / θ³. Series below θ = 0.5 (7 terms, 7 below θ = 0.5).
pub(crate) const SINC_DERIV: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 7,
    series: &[-1.0 / 3.0, 1.0 / 30.0, -1.0 / 840.0, 1.0 / 45360.0, -1.0 / 3991680.0, 1.0 / 518918400.0, -1.0 / 93405312000.0],
};
/// 1/θ² − (1 + cos θ) / (2 θ sin θ). Series below θ = 1.0 (11 terms, 8 below θ = 0.5).
pub(crate) const SO3_JINV: Coeff = Coeff {
    theta_sq_max: 1.0,
    small_terms: 8,
    series: &[1.0 / 12.0, 1.0 / 720.0, 1.0 / 30240.0, 1.0 / 1209600.0, 1.0 / 47900160.0, 691.0 / 1307674368000.0, 1.0 / 74724249600.0, 3.3896802963225827e-13, 8.586062056277845e-15, 2.174868698558062e-16, 5.5090028283602295e-18],
};
/// (1 − θ²/2 − cos θ) / θ⁴. Series below θ = 1.0 (9 terms, 7 below θ = 0.5).
pub(crate) const Q_C: Coeff = Coeff {
    theta_sq_max: 1.0,
    small_terms: 7,
    series: &[-1.0 / 24.0, 1.0 / 720.0, -1.0 / 40320.0, 1.0 / 3628800.0, -1.0 / 479001600.0, 1.0 / 87178291200.0, -1.0 / 20922789888000.0, 1.0 / 6402373705728000.0, -4.110317623312165e-19],
};
/// (3 sin θ − 2θ − θ cos θ) / θ⁵. Series below θ = 1.5 (10 terms, 7 below θ = 0.5).
pub(crate) const Q_D: Coeff = Coeff {
    theta_sq_max: 2.25,
    small_terms: 7,
    series: &[-1.0 / 60.0, 1.0 / 1260.0, -1.0 / 60480.0, 1.0 / 4989600.0, -1.0 / 622702080.0, 1.0 / 108972864000.0, -1.0 / 25406244864000.0, 1.0 / 7602818775552000.0, -3.523129391410427e-19, 7.736340341261368e-22],
};
/// (θ² + 2 cos θ − 2) / (2θ⁴). Series below θ = 1.0 (9 terms, 7 below θ = 0.5).
pub(crate) const COS_SERIES_4: Coeff = Coeff {
    theta_sq_max: 1.0,
    small_terms: 7,
    series: &[1.0 / 24.0, -1.0 / 720.0, 1.0 / 40320.0, -1.0 / 3628800.0, 1.0 / 479001600.0, -1.0 / 87178291200.0, 1.0 / 20922789888000.0, -1.0 / 6402373705728000.0, 4.110317623312165e-19],
};
/// (sin θ − θ cos θ) / θ³. Series below θ = 0.5 (7 terms, 7 below θ = 0.5).
pub(crate) const SIN_MINUS_THETA_COS: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 7,
    series: &[1.0 / 3.0, -1.0 / 30.0, 1.0 / 840.0, -1.0 / 45360.0, 1.0 / 3991680.0, -1.0 / 518918400.0, 1.0 / 93405312000.0],
};
/// (θ² + 2(1 − θ sin θ − cos θ)) / (2θ⁴). Series below θ = 1.0 (9 terms, 7 below θ = 0.5).
pub(crate) const GAL_B1: Coeff = Coeff {
    theta_sq_max: 1.0,
    small_terms: 7,
    series: &[1.0 / 8.0, -1.0 / 144.0, 1.0 / 5760.0, -1.0 / 403200.0, 1.0 / 43545600.0, -1.0 / 6706022400.0, 1.0 / 1394852659200.0, -1.0 / 376610217984000.0, 7.809603484293113e-18],
};
/// (2 − θ sin θ − 2 cos θ) / θ⁴. Series below θ = 1.0 (9 terms, 7 below θ = 0.5).
pub(crate) const GAL_A2: Coeff = Coeff {
    theta_sq_max: 1.0,
    small_terms: 7,
    series: &[1.0 / 12.0, -1.0 / 180.0, 1.0 / 6720.0, -1.0 / 453600.0, 1.0 / 47900160.0, -1.0 / 7264857600.0, 1.0 / 1494484992000.0, -1.0 / 400148356608000.0, 7.398571721961897e-18],
};
/// (θ³ + 6θ + 6θ cos θ − 12 sin θ) / (6θ⁵). Series below θ = 1.5 (10 terms, 7 below θ = 0.5).
pub(crate) const GAL_B2: Coeff = Coeff {
    theta_sq_max: 2.25,
    small_terms: 7,
    series: &[1.0 / 40.0, -1.0 / 1008.0, 1.0 / 51840.0, -1.0 / 4435200.0, 1.0 / 566092800.0, -1.0 / 100590336000.0, 1.0 / 23712495206400.0, -1.0 / 7155594141696000.0, 3.7188588020443397e-19, -8.123157358324437e-22],
};
/// (12 sin θ − θ³ − 3θ² sin θ − 12θ cos θ) / (6θ⁵). Series below θ = 1.5 (10 terms, 7 below θ = 0.5).
pub(crate) const GAL_C: Coeff = Coeff {
    theta_sq_max: 2.25,
    small_terms: 7,
    series: &[1.0 / 60.0, -1.0 / 560.0, 1.0 / 18144.0, -1.0 / 1140480.0, 1.0 / 115315200.0, -1.0 / 16982784000.0, 1.0 / 3420071424000.0, -1.0 / 901074817843200.0, 3.3273999807765145e-18, -8.08447565661813e-21],
};
/// (4 + θ²(1 + cos θ) − 4(θ sin θ + cos θ)) / (2θ⁶). Series below θ = 1.5 (10 terms, 7 below θ = 0.5).
pub(crate) const GAL_D: Coeff = Coeff {
    theta_sq_max: 2.25,
    small_terms: 7,
    series: &[1.0 / 144.0, -1.0 / 2880.0, 1.0 / 134400.0, -1.0 / 10886400.0, 1.0 / 1341204480.0, -1.0 / 232475443200.0, 1.0 / 53801459712000.0, -6.24768278743449e-17, 1.6814935731731584e-19, -3.7069964135210724e-22],
};
/// (θ³ + 6(sin θ − θ)) / (6θ⁵). Series below θ = 1.5 (9 terms, 7 below θ = 0.5).
pub(crate) const GAL_F: Coeff = Coeff {
    theta_sq_max: 2.25,
    small_terms: 7,
    series: &[1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0, -1.0 / 39916800.0, 1.0 / 6227020800.0, -1.0 / 1307674368000.0, 1.0 / 355687428096000.0, -8.22063524662433e-18, 1.9572941063391263e-20],
};
/// (cos θ − θ / sin θ) / sin² θ. Series below θ = 0.5 (12 terms, 12 below θ = 0.5).
pub(crate) const LOG_K: Coeff = Coeff {
    theta_sq_max: 0.25,
    small_terms: 12,
    series: &[-2.0 / 3.0, -1.0 / 5.0, -17.0 / 420.0, -29.0 / 4200.0, -1181.0 / 1108800.0, -1393481.0 / 9081072000.0, -763967.0 / 36324288000.0, -133541.0 / 48117888000.0, -3.5547438979914857e-07, -4.4455088383492994e-08, -5.451608923746391e-09, -6.577162419890202e-10],
};

/// The skew-symmetric matrix \[v\]× with \[v\]× w = v × w.
#[inline]
pub fn skew<T: Real>(v: &Vector3<T>) -> Matrix3<T> {
    let z = T::zero();
    Matrix3::new(z, -v.z, v.y, v.z, z, -v.x, -v.y, v.x, z)
}

/// The SO(3) left Jacobian Jl(θ) = I + (1 − cos θ)/θ² \[θ\]× + (θ − sin θ)/θ³ \[θ\]×², with `a` the angle of `w`.
pub(crate) fn so3_ljac_with<T: Real>(w: &Vector3<T>, a: &Angle<T>) -> Matrix3<T> {
    let k = skew(w);
    Matrix3::identity() + k * a.one_minus_cos() + k * k * a.theta_minus_sin()
}

/// The SO(3) left Jacobian Jl(θ).
pub(crate) fn so3_ljac<T: Real>(w: &Vector3<T>) -> Matrix3<T> {
    so3_ljac_with(w, &Angle::of(w))
}

/// The inverse SO(3) left Jacobian Jl⁻¹(θ) = I − ½\[θ\]× + (1/θ² − (1 + cos θ)/(2θ sin θ)) \[θ\]×².
pub(crate) fn so3_ljac_inv_with<T: Real>(w: &Vector3<T>, a: &Angle<T>) -> Matrix3<T> {
    let k = skew(w);
    Matrix3::identity() - k * c::<T>(0.5) + k * k * a.so3_jinv()
}

/// The inverse SO(3) left Jacobian Jl⁻¹(θ).
pub(crate) fn so3_ljac_inv<T: Real>(w: &Vector3<T>) -> Matrix3<T> {
    so3_ljac_inv_with(w, &Angle::of(w))
}

/// Barfoot's Q(ρ, θ): the upper-right block of the SE(3) left Jacobian with tangent [ρ; θ]; `a` is the angle
/// of θ.
pub(crate) fn se3_q_with<T: Real>(rho: &Vector3<T>, theta: &Vector3<T>, a: &Angle<T>) -> Matrix3<T> {
    let b = a.theta_minus_sin();
    let cc = a.eval(&Q_C, |a| (T::one() - a.t2 * c::<T>(0.5) - a.cos) / (a.t2 * a.t2));
    let d = a.eval(&Q_D, |a| (c::<T>(3.0) * a.sin - c::<T>(2.0) * a.t - a.t * a.cos) / (a.t2 * a.t2 * a.t));
    let v = skew(rho);
    let w = skew(theta);
    let vw = v * w;
    let wv = w * v;
    let wvw = wv * w;
    let vww = vw * w;
    let wwv = w * wv;
    v * c::<T>(0.5) + (wv + vw + wvw) * b - (vww + wwv - wvw * c::<T>(3.0)) * cc - wvw * w * d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every coefficient, by name, with its closed form.
    fn all<T: Real>() -> [(&'static str, &'static Coeff, fn(&Angle<T>) -> T); 15] {
        [
            ("SINC", &SINC, |a| a.sin / a.t),
            ("ONE_MINUS_COS", &ONE_MINUS_COS, |a| (T::one() - a.cos) / a.t2),
            ("THETA_MINUS_SIN", &THETA_MINUS_SIN, |a| (a.t - a.sin) / (a.t2 * a.t)),
            ("SINC_DERIV", &SINC_DERIV, |a| (a.t * a.cos - a.sin) / (a.t2 * a.t)),
            ("SO3_JINV", &SO3_JINV, |a| T::one() / a.t2 - (T::one() + a.cos) / (c::<T>(2.0) * a.t * a.sin)),
            ("Q_C", &Q_C, |a| (T::one() - a.t2 * c::<T>(0.5) - a.cos) / (a.t2 * a.t2)),
            ("Q_D", &Q_D, |a| (c::<T>(3.0) * a.sin - c::<T>(2.0) * a.t - a.t * a.cos) / (a.t2 * a.t2 * a.t)),
            ("COS_SERIES_4", &COS_SERIES_4, |a| (a.t2 + c::<T>(2.0) * a.cos - c::<T>(2.0)) / (c::<T>(2.0) * a.t2 * a.t2)),
            ("SIN_MINUS_THETA_COS", &SIN_MINUS_THETA_COS, |a| (a.sin - a.t * a.cos) / (a.t2 * a.t)),
            ("GAL_B1", &GAL_B1, |a| {
                (a.t2 + c::<T>(2.0) * (T::one() - a.t * a.sin - a.cos)) / (c::<T>(2.0) * a.t2 * a.t2)
            }),
            ("GAL_A2", &GAL_A2, |a| (c::<T>(2.0) - a.t * a.sin - c::<T>(2.0) * a.cos) / (a.t2 * a.t2)),
            ("GAL_B2", &GAL_B2, |a| {
                (a.t2 * a.t + c::<T>(6.0) * a.t + c::<T>(6.0) * a.t * a.cos - c::<T>(12.0) * a.sin)
                    / (c::<T>(6.0) * a.t2 * a.t2 * a.t)
            }),
            ("GAL_C", &GAL_C, |a| {
                (c::<T>(12.0) * a.sin - a.t2 * a.t - c::<T>(3.0) * a.t2 * a.sin - c::<T>(12.0) * a.t * a.cos)
                    / (c::<T>(6.0) * a.t2 * a.t2 * a.t)
            }),
            ("GAL_D", &GAL_D, |a| {
                (c::<T>(4.0) + a.t2 * (T::one() + a.cos) - c::<T>(4.0) * (a.t * a.sin + a.cos))
                    / (c::<T>(2.0) * a.t2 * a.t2 * a.t2)
            }),
            ("GAL_F", &GAL_F, |a| (a.t2 * a.t + c::<T>(6.0) * (a.sin - a.t)) / (c::<T>(6.0) * a.t2 * a.t2 * a.t)),
        ]
    }

    /// At its threshold, a coefficient's series and closed form agree to a few ulp: the switch is continuous
    /// and happens where the closed form is already accurate.
    #[test]
    fn series_and_closed_form_agree_at_the_switch() {
        for (name, k, closed) in all::<f64>() {
            let a = Angle::full(k.theta_sq_max);
            let s = k.series.iter().rev().fold(0.0, |acc, &x| acc * a.t2 + x);
            let f = closed(&a);
            let rel = ((s - f) / s).abs();
            assert!(rel < 4e-15, "{name}: series {s:e} vs closed {f:e} at the switch, relative {rel:e}");
        }
    }

    /// Just below θ = 0.5, each series truncated to its `small_terms` matches the full series.
    #[test]
    fn truncated_series_are_exact_for_small_angles() {
        for (name, k, _) in all::<f64>() {
            let t2 = MIN_THETA_SQ_MAX * (1.0 - 1e-12);
            let full = k.series.iter().rev().fold(0.0, |acc, &x| acc * t2 + x);
            let short = Angle::<f64>::new(t2).eval(k, |_| unreachable!());
            let rel = ((full - short) / full).abs();
            assert!(rel < 2e-16, "{name}: truncated series off by {rel:e}");
        }
        let full = LOG_K.series.iter().rev().fold(0.0, |acc, &x| acc * 0.2 + x);
        let short = Angle::<f64>::new(0.2).eval(&LOG_K, |_| unreachable!());
        assert!(((full - short) / full).abs() < 2e-16);
    }

    /// In f32, every coefficient stays within a few f32 ulp of its f64 value, on both sides of the switch.
    #[test]
    fn f32_matches_f64() {
        for ((name, k, closed64), (_, _, closed32)) in all::<f64>().into_iter().zip(all::<f32>()) {
            for i in 0..=300 {
                let t = 0.01 * i as f64;
                let v64 = Angle::<f64>::new(t * t).eval(k, closed64);
                let v32 = Angle::<f32>::new((t * t) as f32).eval(k, closed32) as f64;
                let rel = ((v32 - v64) / v64).abs();
                assert!(rel < 5e-6, "{name} at θ = {t}: f32 {v32:e} vs f64 {v64:e}, relative {rel:e}");
            }
        }
    }
}
