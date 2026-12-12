//! Sim(3): 3D similarity transforms (rotation, translation and positive scale). Tangent = [ρ; θ; σ] (7 DOF),
//! with scale s = e^σ.
//!
//! Exp and Log are closed forms: t = W(θ, σ) ρ with W = ∫₀¹ e^{σu} Exp(uθ) du = a I + b \[θ\]× + c \[θ\]×², whose
//! coefficients are functions of both σ and θ. The Jacobians are φ(±ad_τ), evaluated by scaling and
//! squaring (the private `linalg` module).

use crate::linalg::phi;
use crate::scalar::{c, skew, Angle, Real};
use crate::se3::SE3;
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, Matrix4, SMatrix, Similarity3, Translation3, Vector3};
use simba::scalar::SupersetOf;

/// A similarity transform p ↦ s R p + t, with s > 0. The matrix form is [[sR, t], [0, 1]].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Sim3<T: Real> {
    t: Vector3<T>,
    so3: SO3<T>,
    s: T,
}

impl<T: Real> Sim3<T> {
    /// From a translation, a rotation and a scale, which must be positive.
    pub fn new(t: Vector3<T>, so3: SO3<T>, scale: T) -> Self {
        debug_assert!(scale > T::zero(), "Sim3 scale must be positive");
        Self { t, so3, s: scale }
    }
    pub fn translation(&self) -> &Vector3<T> {
        &self.t
    }
    pub fn so3(&self) -> &SO3<T> {
        &self.so3
    }
    pub fn rotation(&self) -> Matrix3<T> {
        self.so3.rotation()
    }
    pub fn scale(&self) -> T {
        self.s
    }
    /// The same transform with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> Sim3<U> {
        Sim3 { t: self.t.map(nalgebra::convert), so3: self.so3.cast(), s: nalgebra::convert(self.s) }
    }
}

/// Number of terms of the series of a, b and c, used for σ² + θ² < 1.
const W_TERMS: usize = 24;

/// The coefficients (a, b, c) of W(θ, σ) = a I + b \[θ\]× + c \[θ\]×², given θ² and σ.
///
/// With z = σ + iθ and φ(z) = (e^z − 1)/z: a = φ(σ), b = Im φ(z)/θ and c = (φ(σ) − Re φ(z))/θ².
///
/// For |z| < 1 they are summed from the series of φ, with zᵏ = pₖ + iθ qₖ and rₖ = (σᵏ − pₖ)/θ²: b = Σ qₖ/(k+1)!
/// and c = Σ rₖ/(k+1)!, where p, q and r follow polynomial recurrences with no division by θ. Elsewhere they
/// are the closed forms b = (σ e^σ sinc θ + 1 − e^σ cos θ)/|z|² and c = (σ e^σ (1 − cos θ)/θ² + φ(σ) − e^σ sinc θ)/|z|²,
/// in which the factors that vanish with θ are taken from [`Angle`]'s series.
pub(crate) fn w_coeffs<T: Real>(t2: T, sigma: T) -> (T, T, T) {
    let r2 = sigma * sigma + t2;
    if r2 < T::one() {
        w_coeffs_series(t2, sigma)
    } else {
        w_coeffs_closed(t2, sigma)
    }
}

fn w_coeffs_series<T: Real>(t2: T, sigma: T) -> (T, T, T) {
    let (mut sk, mut p, mut q, mut r) = (T::one(), T::one(), T::zero(), T::zero());
    let (mut a, mut b, mut cc) = (T::zero(), T::zero(), T::zero());
    let mut f = 1.0;
    for k in 0..W_TERMS {
        f /= (k + 1) as f64;
        let fk = c::<T>(f);
        a += sk * fk;
        b += q * fk;
        cc += r * fk;
        // z^{k+1} = z zᵏ.
        let (pn, qn) = (sigma * p - t2 * q, p + sigma * q);
        r = sigma * r + q;
        sk *= sigma;
        p = pn;
        q = qn;
    }
    (a, b, cc)
}

fn w_coeffs_closed<T: Real>(t2: T, sigma: T) -> (T, T, T) {
    let r2 = sigma * sigma + t2;
    let ang = Angle::full(t2);
    let (sinc, omc) = (ang.sinc(), ang.one_minus_cos());
    let e = sigma.exp();
    let a = phi_scalar(sigma);
    let b = (sigma * e * sinc + T::one() - e * ang.cos) / r2;
    let cc = (sigma * e * omc + a - e * sinc) / r2;
    (a, b, cc)
}

/// (e^σ − 1)/σ.
pub(crate) fn phi_scalar<T: Real>(sigma: T) -> T {
    if sigma.abs() < c(1e-5) {
        T::one() + sigma * (c::<T>(0.5) + sigma / c(6.0))
    } else {
        sigma.exp_m1() / sigma
    }
}

/// W(θ, σ) = ∫₀¹ e^{σu} Exp(uθ) du.
fn w_matrix<T: Real>(theta: &Vector3<T>, sigma: T) -> Matrix3<T> {
    let (a, b, cc) = w_coeffs(theta.norm_squared(), sigma);
    let k = skew(theta);
    Matrix3::identity() * a + k * b + k * k * cc
}

/// W(θ, σ)⁻¹ = α I + β \[θ\]× + γ \[θ\]×², from \[θ\]×³ = −θ² \[θ\]×. The determinant D = (a − θ²c)² + θ²b² is |φ(σ + iθ)|²,
/// positive for θ < 2π.
fn w_inv<T: Real>(theta: &Vector3<T>, sigma: T) -> Matrix3<T> {
    let t2 = theta.norm_squared();
    let (a, b, cc) = w_coeffs(t2, sigma);
    let ap = a - t2 * cc;
    let d = ap * ap + t2 * b * b;
    let alpha = T::one() / a;
    let beta = -b / d;
    let gamma = alpha * (b * b - cc * ap) / d;
    let k = skew(theta);
    Matrix3::identity() * alpha + k * beta + k * k * gamma
}

#[inline]
fn split<T: Real>(tau: &Tangent<T, 7>) -> (Vector3<T>, Vector3<T>, T) {
    (tau.fixed_rows::<3>(0).into(), tau.fixed_rows::<3>(3).into(), tau[6])
}

impl<T: Real> LieGroup<7, 3> for Sim3<T> {
    type Matrix = Matrix4<T>;

    fn identity() -> Self {
        Self { t: Vector3::zeros(), so3: SO3::identity(), s: T::one() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        let si = T::one() / self.s;
        Self { t: -inv.act(&self.t) * si, so3: inv, s: si }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { t: self.so3.act(&o.t) * self.s + self.t, so3: self.so3.compose(&o.so3), s: self.s * o.s }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.so3.act(p) * self.s + self.t
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 7>, Matrix3<T>) {
        let sr = self.rotation() * self.s;
        let mut j = SMatrix::<T, 3, 7>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&sr);
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-sr * skew(p)));
        j.fixed_view_mut::<3, 1>(0, 6).copy_from(&(sr * p));
        (sr * p + self.t, j, sr)
    }
    fn exp(tau: &Tangent<T, 7>) -> Self {
        let (rho, theta, sigma) = split(tau);
        Self { t: w_matrix(&theta, sigma) * rho, so3: SO3::exp(&theta), s: sigma.exp() }
    }
    fn log(&self) -> Tangent<T, 7> {
        let theta = self.so3.log();
        let sigma = self.s.ln();
        let rho = w_inv(&theta, sigma) * self.t;
        let mut out = Tangent::<T, 7>::zeros();
        out.fixed_rows_mut::<3>(0).copy_from(&rho);
        out.fixed_rows_mut::<3>(3).copy_from(&theta);
        out[6] = sigma;
        out
    }
    fn adj(&self) -> Jacobian<T, 7> {
        let r = self.rotation();
        let mut m = Jacobian::<T, 7>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(r * self.s));
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&self.t) * r));
        m.fixed_view_mut::<3, 1>(0, 6).copy_from(&-self.t);
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        m[(6, 6)] = T::one();
        m
    }
    fn rjac(tau: &Tangent<T, 7>) -> Jacobian<T, 7> {
        phi(&-Self::small_adj(tau))
    }
    fn ljac(tau: &Tangent<T, 7>) -> Jacobian<T, 7> {
        phi(&Self::small_adj(tau))
    }
    fn small_adj(tau: &Tangent<T, 7>) -> Jacobian<T, 7> {
        let (rho, theta, sigma) = split(tau);
        let w = skew(&theta);
        let mut m = Jacobian::<T, 7>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(w + Matrix3::identity() * sigma));
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&skew(&rho));
        m.fixed_view_mut::<3, 1>(0, 6).copy_from(&-rho);
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&w);
        m
    }
    fn hat(tau: &Tangent<T, 7>) -> Matrix4<T> {
        let (rho, theta, sigma) = split(tau);
        let mut m = Matrix4::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(skew(&theta) + Matrix3::identity() * sigma));
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&rho);
        m
    }
    fn vee(m: &Matrix4<T>) -> Tangent<T, 7> {
        let half = c::<T>(0.5);
        let sigma = (m[(0, 0)] + m[(1, 1)] + m[(2, 2)]) / c(3.0);
        Tangent::<T, 7>::from_column_slice(&[
            m[(0, 3)],
            m[(1, 3)],
            m[(2, 3)],
            (m[(2, 1)] - m[(1, 2)]) * half,
            (m[(0, 2)] - m[(2, 0)]) * half,
            (m[(1, 0)] - m[(0, 1)]) * half,
            sigma,
        ])
    }
    fn to_matrix(&self) -> Matrix4<T> {
        let mut m = Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&(self.rotation() * self.s));
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.t);
        m
    }
    fn normalize(&mut self) {
        self.so3.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self {
            t: crate::random::uniform_vector(rng),
            so3: SO3::random(rng),
            s: crate::random::uniform_vector::<T, R, 1>(rng)[0].exp(),
        }
    }
}

impl_group_ops!(Sim3, 7, 3);

impl<T: Real> From<SE3<T>> for Sim3<T> {
    /// The rigid motion with unit scale.
    fn from(x: SE3<T>) -> Self {
        Self { t: *x.translation(), so3: *x.so3(), s: T::one() }
    }
}
impl<T: Real> From<Similarity3<T>> for Sim3<T> {
    fn from(x: Similarity3<T>) -> Self {
        Self { t: x.isometry.translation.vector, so3: SO3::from_quaternion(x.isometry.rotation), s: x.scaling() }
    }
}
impl<T: Real> From<Sim3<T>> for Similarity3<T> {
    fn from(x: Sim3<T>) -> Self {
        Similarity3::from_parts(Translation3::from(x.t), *x.so3.quaternion(), x.s)
    }
}

impl<T: Real> core::fmt::Display for Sim3<T> {
    /// `Sim3 { t: [x, y, z], q: [w, x, y, z], s: s }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Sim3 { t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(", q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", s: ")?;
        core::fmt::Display::fmt(&self.s, f)?;
        f.write_str(" }")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On the circle σ² + θ² = 1 where the coefficients switch, the series and the closed forms agree.
    #[test]
    fn w_series_and_closed_form_agree_at_the_switch() {
        for i in 0..=64 {
            let phi = core::f64::consts::PI * (i as f64 / 64.0 - 0.5) * 2.0;
            let (sigma, t) = (phi.cos(), phi.sin().abs());
            let s = w_coeffs_series(t * t, sigma);
            let f = w_coeffs_closed(t * t, sigma);
            for (x, y, n) in [(s.0, f.0, "a"), (s.1, f.1, "b"), (s.2, f.2, "c")] {
                assert!(((x - y) / x).abs() < 1e-14, "{n} at σ = {sigma}, θ = {t}: {x:e} vs {y:e}");
            }
        }
    }

    /// W against direct quadrature of ∫₀¹ e^{σu} Exp(uθ) du.
    #[test]
    fn w_matches_quadrature() {
        for (theta, sigma) in [
            (Vector3::new(0.1, -0.2, 0.05), 0.02),
            (Vector3::new(1.0, 0.5, -0.3), -0.8),
            (Vector3::new(0.0, 0.0, 1e-7), 2.0),
            (Vector3::new(2.0, 1.0, 0.5), 1e-9),
        ] {
            let n = 2000;
            let mut q = Matrix3::zeros();
            for i in 0..=n {
                let u = i as f64 / n as f64;
                let w = if i == 0 || i == n { 1.0 } else if i % 2 == 1 { 4.0 } else { 2.0 };
                q += SO3::exp(&(theta * u)).rotation() * ((sigma * u).exp() * w / (3.0 * n as f64));
            }
            assert!((w_matrix(&theta, sigma) - q).abs().max() < 1e-12);
            assert!((w_inv(&theta, sigma) * w_matrix(&theta, sigma) - Matrix3::identity()).abs().max() < 1e-14);
        }
    }
}
