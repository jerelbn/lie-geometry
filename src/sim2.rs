//! Sim(2): planar similarity transforms (rotation, translation and positive scale). Tangent = [ρx, ρy, θ, σ]
//! (4 DOF), with scale s = e^σ; the first three match SE(2).
//!
//! Identify R² with ℂ, so that rotation by θ and scaling by e^σ are multiplication by e^z with z = σ + iθ.
//! Exp is then a closed form, t = φ(z) ρ with φ(z) = (e^z − 1)/z, the complex number
//! A + iB = (a − θ²c) + iθb in the coefficients of Sim(3)'s W(θ, σ). Log divides by it.
//!
//! The Jacobians are closed forms too. ad_τ = [[z, B], [0, 0]] with B = [−Jρ, −ρ] (J the rotation by 90°), so
//! Jl = φ(ad_τ) = [[φ(z), ψ(z) B], [0, I]] with ψ(z) = (φ(z) − 1)/z = Σ zᵏ/(k+2)!, and
//! Jl⁻¹ = [[φ(z)⁻¹, −φ(z)⁻¹ ψ(z) B], [0, I]]; Jr(τ) = Jl(−τ). ψ is summed from its series for |z| < 1, where its
//! closed form cancels (`tools/series.py --check` measures the switch).

use crate::scalar::{c, Real};
use crate::se2::SE2;
use crate::sim3::w_coeffs;
use crate::so2::SO2;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix2, Matrix3, SMatrix, Similarity2, Translation2, UnitComplex, Vector2};
use simba::scalar::SupersetOf;

/// A planar similarity transform p ↦ s R p + t, with s > 0. The matrix form is [[sR, t], [0, 1]].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Sim2<T: Real> {
    t: Vector2<T>,
    so2: SO2<T>,
    s: T,
}

impl<T: Real> Sim2<T> {
    /// From a translation, a rotation and a scale, which must be positive.
    pub fn new(t: Vector2<T>, so2: SO2<T>, scale: T) -> Self {
        debug_assert!(scale > T::zero(), "Sim2 scale must be positive");
        Self { t, so2, s: scale }
    }
    pub fn translation(&self) -> &Vector2<T> {
        &self.t
    }
    pub fn so2(&self) -> &SO2<T> {
        &self.so2
    }
    pub fn rotation(&self) -> Matrix2<T> {
        self.so2.rotation()
    }
    pub fn angle(&self) -> T {
        self.so2.angle()
    }
    pub fn scale(&self) -> T {
        self.s
    }
    /// The same transform with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> Sim2<U> {
        Sim2 { t: self.t.map(nalgebra::convert), so2: self.so2.cast(), s: nalgebra::convert(self.s) }
    }
}

/// φ(σ + iθ) = A + iB.
fn phi_complex<T: Real>(theta: T, sigma: T) -> (T, T) {
    let t2 = theta * theta;
    let (a, b, cc) = w_coeffs(t2, sigma);
    (a - t2 * cc, theta * b)
}

/// Number of terms of the series of ψ, used for |z| < 1.
const PSI_TERMS: usize = 24;

/// ψ(σ + iθ) = (φ(z) − 1)/z.
fn psi_complex<T: Real>(theta: T, sigma: T) -> (T, T) {
    if sigma * sigma + theta * theta < T::one() {
        // Σ zᵏ/(k+2)! by Horner's rule in ℂ.
        let mut f = [0.0; PSI_TERMS];
        let mut x = 0.5;
        for (k, fk) in f.iter_mut().enumerate() {
            *fk = x;
            x /= (k + 3) as f64;
        }
        f.iter().rev().fold((T::zero(), T::zero()), |(ar, ai), &fk| (ar * sigma - ai * theta + c(fk), ar * theta + ai * sigma))
    } else {
        let (a, b) = phi_complex(theta, sigma);
        let (nr, ni) = (a - T::one(), b);
        let d = sigma * sigma + theta * theta;
        ((nr * sigma + ni * theta) / d, (ni * sigma - nr * theta) / d)
    }
}

/// The 2 × 2 matrix of multiplication by A + iB.
fn cmat<T: Real>((a, b): (T, T)) -> Matrix2<T> {
    Matrix2::new(a, -b, b, a)
}

/// Jl(τ), or Jl(τ)⁻¹ with `inv`.
fn ljac_impl<T: Real>(tau: &Tangent<T, 4>, inv: bool) -> Jacobian<T, 4> {
    let rho = Vector2::new(tau[0], tau[1]);
    let (theta, sigma) = (tau[2], tau[3]);
    let (pa, pb) = phi_complex(theta, sigma);
    let p = if inv {
        let n = pa * pa + pb * pb;
        cmat((pa / n, -pb / n))
    } else {
        cmat((pa, pb))
    };
    let pb_ = cmat(psi_complex(theta, sigma)) * Matrix2::from_columns(&[-perp(&rho), -rho]);
    let mut m = Jacobian::<T, 4>::identity();
    m.fixed_view_mut::<2, 2>(0, 0).copy_from(&p);
    m.fixed_view_mut::<2, 2>(0, 2).copy_from(&(if inv { -(p * pb_) } else { pb_ }));
    m
}

/// Multiplication by the complex number A + iB.
fn cmul<T: Real>((a, b): (T, T), v: &Vector2<T>) -> Vector2<T> {
    Vector2::new(a * v.x - b * v.y, b * v.x + a * v.y)
}

/// J v, with J the rotation by 90°.
fn perp<T: Real>(v: &Vector2<T>) -> Vector2<T> {
    Vector2::new(-v.y, v.x)
}

impl<T: Real> LieGroup<4, 2> for Sim2<T> {
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { t: Vector2::zeros(), so2: SO2::identity(), s: T::one() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so2.inverse();
        let si = T::one() / self.s;
        Self { t: -inv.act(&self.t) * si, so2: inv, s: si }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { t: self.so2.act(&o.t) * self.s + self.t, so2: self.so2.compose(&o.so2), s: self.s * o.s }
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        self.so2.act(p) * self.s + self.t
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 4>, Matrix2<T>) {
        let sr = self.rotation() * self.s;
        let mut j = SMatrix::<T, 2, 4>::zeros();
        j.fixed_view_mut::<2, 2>(0, 0).copy_from(&sr);
        j.set_column(2, &(sr * perp(p)));
        j.set_column(3, &(sr * p));
        (sr * p + self.t, j, sr)
    }
    fn exp(tau: &Tangent<T, 4>) -> Self {
        let rho = Vector2::new(tau[0], tau[1]);
        Self { t: cmul(phi_complex(tau[2], tau[3]), &rho), so2: SO2::exp(&Tangent::<T, 1>::new(tau[2])), s: tau[3].exp() }
    }
    fn log(&self) -> Tangent<T, 4> {
        let theta = self.so2.angle();
        let sigma = self.s.ln();
        let (a, b) = phi_complex(theta, sigma);
        let n = a * a + b * b;
        let rho = cmul((a / n, -b / n), &self.t);
        Tangent::<T, 4>::new(rho.x, rho.y, theta, sigma)
    }
    fn adj(&self) -> Jacobian<T, 4> {
        let mut m = Jacobian::<T, 4>::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&(self.rotation() * self.s));
        m.fixed_view_mut::<2, 1>(0, 2).copy_from(&-perp(&self.t));
        m.fixed_view_mut::<2, 1>(0, 3).copy_from(&-self.t);
        m
    }
    fn rjac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(&-tau, false)
    }
    fn ljac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(tau, false)
    }
    fn rjac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(&-tau, true)
    }
    fn ljac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(tau, true)
    }
    fn small_adj(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        let rho = Vector2::new(tau[0], tau[1]);
        let (theta, sigma) = (tau[2], tau[3]);
        let mut m = Jacobian::<T, 4>::zeros();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&Matrix2::new(sigma, -theta, theta, sigma));
        m.fixed_view_mut::<2, 1>(0, 2).copy_from(&-perp(&rho));
        m.fixed_view_mut::<2, 1>(0, 3).copy_from(&-rho);
        m
    }
    fn hat(tau: &Tangent<T, 4>) -> Matrix3<T> {
        let (theta, sigma) = (tau[2], tau[3]);
        Matrix3::new(sigma, -theta, tau[0], theta, sigma, tau[1], T::zero(), T::zero(), T::zero())
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 4> {
        let half = c::<T>(0.5);
        Tangent::<T, 4>::new(m[(0, 2)], m[(1, 2)], (m[(1, 0)] - m[(0, 1)]) * half, (m[(0, 0)] + m[(1, 1)]) * half)
    }
    fn to_matrix(&self) -> Matrix3<T> {
        let mut m = Matrix3::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&(self.rotation() * self.s));
        m.fixed_view_mut::<2, 1>(0, 2).copy_from(&self.t);
        m
    }
    fn normalize(&mut self) {
        self.so2.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self {
            t: crate::random::uniform_vector(rng),
            so2: SO2::random(rng),
            s: crate::random::uniform_vector::<T, R, 1>(rng)[0].exp(),
        }
    }
}

impl_group_ops!(Sim2, 4, 2);

impl<T: Real> From<SE2<T>> for Sim2<T> {
    /// The rigid motion with unit scale.
    fn from(x: SE2<T>) -> Self {
        Self { t: *x.translation(), so2: *x.so2(), s: T::one() }
    }
}
impl<T: Real> From<Similarity2<T>> for Sim2<T> {
    fn from(x: Similarity2<T>) -> Self {
        let r = x.isometry.rotation;
        Self { t: x.isometry.translation.vector, so2: SO2::from_cos_sin(r.re, r.im), s: x.scaling() }
    }
}
impl<T: Real> From<Sim2<T>> for Similarity2<T> {
    fn from(x: Sim2<T>) -> Self {
        let r = UnitComplex::from_cos_sin_unchecked(x.so2.cos(), x.so2.sin());
        Similarity2::from_parts(Translation2::from(x.t), r, x.s)
    }
}

impl<T: Real> core::fmt::Display for Sim2<T> {
    /// `Sim2 { t: [x, y], θ: θ, s: s }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Sim2 { t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(", θ: ")?;
        core::fmt::Display::fmt(&self.so2.angle(), f)?;
        f.write_str(", s: ")?;
        core::fmt::Display::fmt(&self.s, f)?;
        f.write_str(" }")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closed-form Jacobian agrees with φ(ad_τ) by scaling and squaring, on both sides of ψ's switch.
    #[test]
    fn ljac_matches_matrix_function() {
        for r in [1e-6, 0.3, 0.999, 1.001, 2.5] {
            for k in 0..8 {
                let ph = core::f64::consts::PI * (k as f64 / 4.0 - 1.0);
                let tau = Tangent::<f64, 4>::new(0.7, -0.4, r * ph.sin(), r * ph.cos());
                let num = crate::linalg::phi(&Sim2::small_adj(&tau));
                assert!((Sim2::ljac(&tau) - num).abs().max() < 1e-14, "Jl at |z| = {r}");
                assert!((Sim2::ljac_inv(&tau) * num - Jacobian::identity()).abs().max() < 1e-14);
            }
        }
    }
}
