//! Scalar helpers: the `Real` bound and the θ-dependent coefficients shared by the rotation groups.
//!
//! Every coefficient is a ratio whose numerator and denominator both vanish at θ = 0 (for example
//! (θ − sin θ) / θ³). Closed forms lose precision near zero to cancellation, and the higher-order ones lose
//! it fast: the SGal(3) coefficients divide by θ⁶. Below θ = 0.5 every coefficient is evaluated from its
//! Taylor series in θ² (8 terms, truncation error below 1e-21), and above it from the closed form. The series
//! coefficients were generated with SymPy.

use nalgebra::{Matrix3, RealField, Vector3};

/// The scalar type of every group: `f64`, `f32`, or any other `nalgebra::RealField` that is `Copy`.
pub trait Real: RealField + Copy {}
impl<T: RealField + Copy> Real for T {}

/// Converts an `f64` constant to `T`.
#[inline]
pub fn c<T: Real>(x: f64) -> T {
    nalgebra::convert(x)
}

/// θ² below which the coefficients come from their Taylor series.
const SERIES_THETA_SQ: f64 = 0.25;

/// Evaluates `closed(θ, θ²)` for large angles and the series in θ² for small ones.
#[inline]
pub(crate) fn coeff<T: Real>(theta_sq: T, series: &[f64; 8], closed: impl FnOnce(T, T) -> T) -> T {
    if theta_sq < c(SERIES_THETA_SQ) {
        let mut acc = T::zero();
        for &k in series.iter().rev() {
            acc = acc * theta_sq + c(k);
        }
        acc
    } else {
        closed(theta_sq.sqrt(), theta_sq)
    }
}

/// Taylor coefficients in θ² of sin θ / θ.
pub(crate) const SINC: [f64; 8] = [1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0, -1.0 / 39916800.0, 1.0 / 6227020800.0, -1.0 / 1307674368000.0];
/// Taylor coefficients in θ² of (1 − cos θ) / θ².
pub(crate) const ONE_MINUS_COS: [f64; 8] = [1.0 / 2.0, -1.0 / 24.0, 1.0 / 720.0, -1.0 / 40320.0, 1.0 / 3628800.0, -1.0 / 479001600.0, 1.0 / 87178291200.0, -1.0 / 20922789888000.0];
/// Taylor coefficients in θ² of (θ − sin θ) / θ³.
pub(crate) const THETA_MINUS_SIN: [f64; 8] = [1.0 / 6.0, -1.0 / 120.0, 1.0 / 5040.0, -1.0 / 362880.0, 1.0 / 39916800.0, -1.0 / 6227020800.0, 1.0 / 1307674368000.0, -1.0 / 355687428096000.0];
/// Taylor coefficients in θ² of 1/θ² − (1 + cos θ) / (2 θ sin θ).
pub(crate) const SO3_JINV: [f64; 8] = [1.0 / 12.0, 1.0 / 720.0, 1.0 / 30240.0, 1.0 / 1209600.0, 1.0 / 47900160.0, 691.0 / 1307674368000.0, 1.0 / 74724249600.0, 3617.0 / 10670622842880000.0];
/// Taylor coefficients in θ² of (1 − θ²/2 − cos θ) / θ⁴.
pub(crate) const Q_C: [f64; 8] = [-1.0 / 24.0, 1.0 / 720.0, -1.0 / 40320.0, 1.0 / 3628800.0, -1.0 / 479001600.0, 1.0 / 87178291200.0, -1.0 / 20922789888000.0, 1.0 / 6402373705728000.0];
/// Taylor coefficients in θ² of (3 sin θ − 2θ − θ cos θ) / θ⁵.
pub(crate) const Q_D: [f64; 8] = [-1.0 / 60.0, 1.0 / 1260.0, -1.0 / 60480.0, 1.0 / 4989600.0, -1.0 / 622702080.0, 1.0 / 108972864000.0, -1.0 / 25406244864000.0, 1.0 / 7602818775552000.0];
/// Taylor coefficients in θ² of (θ² + 2 cos θ − 2) / (2θ⁴).
pub(crate) const COS_SERIES_4: [f64; 8] = [1.0 / 24.0, -1.0 / 720.0, 1.0 / 40320.0, -1.0 / 3628800.0, 1.0 / 479001600.0, -1.0 / 87178291200.0, 1.0 / 20922789888000.0, -1.0 / 6402373705728000.0];
/// Taylor coefficients in θ² of (sin θ − θ cos θ) / θ³.
pub(crate) const SIN_MINUS_THETA_COS: [f64; 8] = [1.0 / 3.0, -1.0 / 30.0, 1.0 / 840.0, -1.0 / 45360.0, 1.0 / 3991680.0, -1.0 / 518918400.0, 1.0 / 93405312000.0, -1.0 / 22230464256000.0];
/// Taylor coefficients in θ² of (θ² + 2(1 − θ sin θ − cos θ)) / (2θ⁴).
pub(crate) const GAL_B1: [f64; 8] = [1.0 / 8.0, -1.0 / 144.0, 1.0 / 5760.0, -1.0 / 403200.0, 1.0 / 43545600.0, -1.0 / 6706022400.0, 1.0 / 1394852659200.0, -1.0 / 376610217984000.0];
/// Taylor coefficients in θ² of (2 − θ sin θ − 2 cos θ) / θ⁴.
pub(crate) const GAL_A2: [f64; 8] = [1.0 / 12.0, -1.0 / 180.0, 1.0 / 6720.0, -1.0 / 453600.0, 1.0 / 47900160.0, -1.0 / 7264857600.0, 1.0 / 1494484992000.0, -1.0 / 400148356608000.0];
/// Taylor coefficients in θ² of (θ³ + 6θ + 6θ cos θ − 12 sin θ) / (6θ⁵).
pub(crate) const GAL_B2: [f64; 8] = [1.0 / 40.0, -1.0 / 1008.0, 1.0 / 51840.0, -1.0 / 4435200.0, 1.0 / 566092800.0, -1.0 / 100590336000.0, 1.0 / 23712495206400.0, -1.0 / 7155594141696000.0];
/// Taylor coefficients in θ² of (12 sin θ − θ³ − 3θ² sin θ − 12θ cos θ) / (6θ⁵).
pub(crate) const GAL_C: [f64; 8] = [1.0 / 60.0, -1.0 / 560.0, 1.0 / 18144.0, -1.0 / 1140480.0, 1.0 / 115315200.0, -1.0 / 16982784000.0, 1.0 / 3420071424000.0, -1.0 / 901074817843200.0];
/// Taylor coefficients in θ² of (4 + θ²(1 + cos θ) − 4(θ sin θ + cos θ)) / (2θ⁶).
pub(crate) const GAL_D: [f64; 8] = [1.0 / 144.0, -1.0 / 2880.0, 1.0 / 134400.0, -1.0 / 10886400.0, 1.0 / 1341204480.0, -1.0 / 232475443200.0, 1.0 / 53801459712000.0, -1.0 / 16005934264320000.0];
/// Taylor coefficients in θ² of (θ³ + 6(sin θ − θ)) / (6θ⁵).
pub(crate) const GAL_F: [f64; 8] = [1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362880.0, -1.0 / 39916800.0, 1.0 / 6227020800.0, -1.0 / 1307674368000.0, 1.0 / 355687428096000.0, -1.0 / 121645100408832000.0];
/// Taylor coefficients in θ² of (θ cos θ − sin θ) / θ³.
pub(crate) const SINC_DERIV: [f64; 8] = [-1.0 / 3.0, 1.0 / 30.0, -1.0 / 840.0, 1.0 / 45360.0, -1.0 / 3991680.0, 1.0 / 518918400.0, -1.0 / 93405312000.0, 1.0 / 22230464256000.0];

/// sin θ / θ.
pub(crate) fn sinc<T: Real>(theta_sq: T) -> T {
    coeff(theta_sq, &SINC, |t, _| t.sin() / t)
}
/// (1 − cos θ) / θ².
pub(crate) fn one_minus_cos<T: Real>(theta_sq: T) -> T {
    coeff(theta_sq, &ONE_MINUS_COS, |t, t2| (T::one() - t.cos()) / t2)
}
/// (θ − sin θ) / θ³.
pub(crate) fn theta_minus_sin<T: Real>(theta_sq: T) -> T {
    coeff(theta_sq, &THETA_MINUS_SIN, |t, t2| (t - t.sin()) / (t2 * t))
}
/// (θ cos θ − sin θ) / θ³, the derivative of sinc divided by θ.
pub(crate) fn sinc_deriv<T: Real>(theta_sq: T) -> T {
    coeff(theta_sq, &SINC_DERIV, |t, t2| (t * t.cos() - t.sin()) / (t2 * t))
}

/// The skew-symmetric matrix \[v\]× with \[v\]× w = v × w.
#[inline]
pub fn skew<T: Real>(v: &Vector3<T>) -> Matrix3<T> {
    let z = T::zero();
    Matrix3::new(z, -v.z, v.y, v.z, z, -v.x, -v.y, v.x, z)
}

/// The SO(3) left Jacobian Jl(θ) = I + (1 − cos θ)/θ² \[θ\]× + (θ − sin θ)/θ³ \[θ\]×².
pub(crate) fn so3_ljac<T: Real>(w: &Vector3<T>) -> Matrix3<T> {
    let t2 = w.norm_squared();
    let k = skew(w);
    Matrix3::identity() + k * one_minus_cos(t2) + k * k * theta_minus_sin(t2)
}

/// The inverse SO(3) left Jacobian Jl⁻¹(θ) = I − ½\[θ\]× + (1/θ² − (1 + cos θ)/(2θ sin θ)) \[θ\]×².
pub(crate) fn so3_ljac_inv<T: Real>(w: &Vector3<T>) -> Matrix3<T> {
    let t2 = w.norm_squared();
    let k = skew(w);
    let b = coeff(t2, &SO3_JINV, |t, t2| T::one() / t2 - (T::one() + t.cos()) / (c::<T>(2.0) * t * t.sin()));
    Matrix3::identity() - k * c::<T>(0.5) + k * k * b
}

/// Barfoot's Q(ρ, θ): the upper-right block of the SE(3) left Jacobian with tangent [ρ; θ].
pub(crate) fn se3_q<T: Real>(rho: &Vector3<T>, theta: &Vector3<T>) -> Matrix3<T> {
    let t2 = theta.norm_squared();
    let b = theta_minus_sin(t2);
    let cc = coeff(t2, &Q_C, |t, t2| (T::one() - t2 * c::<T>(0.5) - t.cos()) / (t2 * t2));
    let d = coeff(t2, &Q_D, |t, t2| (c::<T>(3.0) * t.sin() - c::<T>(2.0) * t - t * t.cos()) / (t2 * t2 * t));
    let v = skew(rho);
    let w = skew(theta);
    let vw = v * w;
    let wv = w * v;
    let wvw = wv * w;
    let vww = vw * w;
    let wwv = w * wv;
    v * c::<T>(0.5) + (wv + vw + wvw) * b - (vww + wwv - wvw * c::<T>(3.0)) * cc - wvw * w * d
}
