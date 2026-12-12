//! The camera intrinsics group (called IN in MSCEqF): the matrices K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] with
//! fx, fy > 0. Tangent = [ρx, ρy, σx, σy] (4 DOF), with fx = e^σx and fy = e^σy.
//!
//! Each axis is a copy of the affine group of the line, x ↦ a x + b, so the group is the product of two of them
//! and every operation is a closed form. On one axis with tangent (ρ, σ):
//!
//! * Exp(ρ, σ) = (e^σ, φ(σ) ρ) with φ(σ) = (e^σ − 1)/σ.
//! * Ad = [[a, −b], [0, 1]] and ad = [[σ, −ρ], [0, 0]].
//! * Jl = φ(ad) = [[φ(σ), −ρ ψ(σ)], [0, 1]] with ψ(σ) = (e^σ − 1 − σ)/σ², and Jr(τ) = Jl(−τ).
//!
//! φ and ψ are summed from their series for |σ| < 1, where their closed forms cancel.
//!
//! The group acts on normalized image coordinates, giving pixels: (x, y) ↦ (fx x + cx, fy y + cy). Skew is not
//! modelled; MSCEqF leaves it out too.

use crate::scalar::{c, Real};
use crate::sim3::phi_scalar;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix2, Matrix3, SMatrix, Vector2};
use simba::scalar::SupersetOf;

/// Pinhole intrinsics fx, fy, cx, cy, as the matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Intrinsics<T: Real> {
    f: Vector2<T>,
    c: Vector2<T>,
}

impl<T: Real> Intrinsics<T> {
    /// From the focal lengths, which must be positive, and the principal point.
    pub fn new(fx: T, fy: T, cx: T, cy: T) -> Self {
        debug_assert!(fx > T::zero() && fy > T::zero(), "focal lengths must be positive");
        Self { f: Vector2::new(fx, fy), c: Vector2::new(cx, cy) }
    }
    pub fn fx(&self) -> T {
        self.f.x
    }
    pub fn fy(&self) -> T {
        self.f.y
    }
    pub fn cx(&self) -> T {
        self.c.x
    }
    pub fn cy(&self) -> T {
        self.c.y
    }
    /// The calibration matrix K.
    pub fn matrix(&self) -> Matrix3<T> {
        self.to_matrix()
    }
    /// The same intrinsics with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> Intrinsics<U> {
        Intrinsics { f: self.f.map(nalgebra::convert), c: self.c.map(nalgebra::convert) }
    }
}

/// ψ(σ) = (e^σ − 1 − σ)/σ² = Σ σᵏ/(k+2)!.
fn psi<T: Real>(sigma: T) -> T {
    if sigma.abs() < T::one() {
        let mut f = [0.0; 20];
        let mut x = 0.5;
        for (k, fk) in f.iter_mut().enumerate() {
            *fk = x;
            x /= (k + 3) as f64;
        }
        f.iter().rev().fold(T::zero(), |acc, &x| acc * sigma + c(x))
    } else {
        (sigma.exp_m1() - sigma) / (sigma * sigma)
    }
}

/// The 4 × 4 matrix with the per-axis 2 × 2 block `axis(i)` acting on (ρᵢ, σᵢ), i = x, y.
fn per_axis<T: Real>(axis: impl Fn(usize) -> Matrix2<T>) -> Jacobian<T, 4> {
    let mut m = Jacobian::<T, 4>::zeros();
    for i in 0..2 {
        let b = axis(i);
        m[(i, i)] = b[(0, 0)];
        m[(i, 2 + i)] = b[(0, 1)];
        m[(2 + i, i)] = b[(1, 0)];
        m[(2 + i, 2 + i)] = b[(1, 1)];
    }
    m
}

fn ljac_impl<T: Real>(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
    per_axis(|i| {
        let (rho, sigma) = (tau[i], tau[2 + i]);
        Matrix2::new(phi_scalar(sigma), -rho * psi(sigma), T::zero(), T::one())
    })
}

fn ljac_inv_impl<T: Real>(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
    per_axis(|i| {
        let (rho, sigma) = (tau[i], tau[2 + i]);
        let p = phi_scalar(sigma);
        Matrix2::new(T::one() / p, rho * psi(sigma) / p, T::zero(), T::one())
    })
}

impl<T: Real> LieGroup<4, 2> for Intrinsics<T> {
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { f: Vector2::repeat(T::one()), c: Vector2::zeros() }
    }
    fn inverse(&self) -> Self {
        let fi = self.f.map(|x| T::one() / x);
        Self { f: fi, c: -self.c.component_mul(&fi) }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { f: self.f.component_mul(&o.f), c: self.f.component_mul(&o.c) + self.c }
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        self.f.component_mul(p) + self.c
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 4>, Matrix2<T>) {
        let mut j = SMatrix::<T, 2, 4>::zeros();
        for i in 0..2 {
            j[(i, i)] = self.f[i];
            j[(i, 2 + i)] = self.f[i] * p[i];
        }
        (self.act(p), j, Matrix2::from_diagonal(&self.f))
    }
    fn exp(tau: &Tangent<T, 4>) -> Self {
        Self {
            f: Vector2::new(tau[2].exp(), tau[3].exp()),
            c: Vector2::new(phi_scalar(tau[2]) * tau[0], phi_scalar(tau[3]) * tau[1]),
        }
    }
    fn log(&self) -> Tangent<T, 4> {
        let s = self.f.map(|x| x.ln());
        Tangent::<T, 4>::new(self.c.x / phi_scalar(s.x), self.c.y / phi_scalar(s.y), s.x, s.y)
    }
    fn adj(&self) -> Jacobian<T, 4> {
        per_axis(|i| Matrix2::new(self.f[i], -self.c[i], T::zero(), T::one()))
    }
    fn rjac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(&-tau)
    }
    fn ljac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_impl(tau)
    }
    fn rjac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_inv_impl(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        ljac_inv_impl(tau)
    }
    fn small_adj(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        per_axis(|i| Matrix2::new(tau[2 + i], -tau[i], T::zero(), T::zero()))
    }
    fn hat(tau: &Tangent<T, 4>) -> Matrix3<T> {
        let z = T::zero();
        Matrix3::new(tau[2], z, tau[0], z, tau[3], tau[1], z, z, z)
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 4> {
        Tangent::<T, 4>::new(m[(0, 2)], m[(1, 2)], m[(0, 0)], m[(1, 1)])
    }
    fn to_matrix(&self) -> Matrix3<T> {
        let (z, o) = (T::zero(), T::one());
        Matrix3::new(self.f.x, z, self.c.x, z, self.f.y, self.c.y, z, z, o)
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let s: Vector2<T> = crate::random::uniform_vector(rng);
        Self { f: s.map(|x| x.exp()), c: crate::random::uniform_vector(rng) }
    }
}

impl_group_ops!(Intrinsics, 4, 2);

impl<T: Real> core::fmt::Display for Intrinsics<T> {
    /// `Intrinsics { f: [fx, fy], c: [cx, cy] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Intrinsics { f: ")?;
        crate::fmt::list(f, self.f.as_slice())?;
        f.write_str(", c: ")?;
        crate::fmt::list(f, self.c.as_slice())?;
        f.write_str(" }")
    }
}
