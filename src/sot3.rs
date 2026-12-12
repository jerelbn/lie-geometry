//! SOT(3) = SO(3) × R⁺: scaled rotations. Tangent = [θ; σ] (4 DOF), with scale s = e^σ.
//!
//! The group is a direct product, so every block is SO(3)'s or the identity. It acts by p ↦ s R p, which is why
//! it is a type of its own and not a bundle: equivariant visual odometry uses it for bearing-and-depth
//! landmarks (van Goor and Mahony).

use crate::scalar::{c, skew, so3_ljac, so3_ljac_inv, Real};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, SMatrix, Vector3};
use simba::scalar::SupersetOf;

/// A rotation and a positive scale, p ↦ s R p. The matrix form is sR.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SOT3<T: Real> {
    so3: SO3<T>,
    s: T,
}

impl<T: Real> SOT3<T> {
    /// From a rotation and a scale, which must be positive.
    pub fn new(so3: SO3<T>, scale: T) -> Self {
        debug_assert!(scale > T::zero(), "SOT3 scale must be positive");
        Self { so3, s: scale }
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
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SOT3<U> {
        SOT3 { so3: self.so3.cast(), s: nalgebra::convert(self.s) }
    }
}

/// blockdiag(m, d).
fn diag<T: Real>(m: &Matrix3<T>, d: T) -> Jacobian<T, 4> {
    let mut out = Jacobian::<T, 4>::zeros();
    out.fixed_view_mut::<3, 3>(0, 0).copy_from(m);
    out[(3, 3)] = d;
    out
}

fn theta<T: Real>(tau: &Tangent<T, 4>) -> Vector3<T> {
    tau.fixed_rows::<3>(0).into()
}

impl<T: Real> LieGroup<4, 3> for SOT3<T> {
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { so3: SO3::identity(), s: T::one() }
    }
    fn inverse(&self) -> Self {
        Self { so3: self.so3.inverse(), s: T::one() / self.s }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { so3: self.so3.compose(&o.so3), s: self.s * o.s }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.so3.act(p) * self.s
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 4>, Matrix3<T>) {
        let sr = self.rotation() * self.s;
        let mut j = SMatrix::<T, 3, 4>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-sr * skew(p)));
        j.set_column(3, &(sr * p));
        (sr * p, j, sr)
    }
    fn exp(tau: &Tangent<T, 4>) -> Self {
        Self { so3: SO3::exp(&theta(tau)), s: tau[3].exp() }
    }
    fn log(&self) -> Tangent<T, 4> {
        let th = self.so3.log();
        Tangent::<T, 4>::new(th.x, th.y, th.z, self.s.ln())
    }
    fn adj(&self) -> Jacobian<T, 4> {
        diag(&self.rotation(), T::one())
    }
    fn rjac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        diag(&so3_ljac(&-theta(tau)), T::one())
    }
    fn ljac(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        diag(&so3_ljac(&theta(tau)), T::one())
    }
    fn rjac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        diag(&so3_ljac_inv(&-theta(tau)), T::one())
    }
    fn ljac_inv(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        diag(&so3_ljac_inv(&theta(tau)), T::one())
    }
    fn small_adj(tau: &Tangent<T, 4>) -> Jacobian<T, 4> {
        diag(&skew(&theta(tau)), T::zero())
    }
    fn hat(tau: &Tangent<T, 4>) -> Matrix3<T> {
        skew(&theta(tau)) + Matrix3::identity() * tau[3]
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 4> {
        let half = c::<T>(0.5);
        Tangent::<T, 4>::new(
            (m[(2, 1)] - m[(1, 2)]) * half,
            (m[(0, 2)] - m[(2, 0)]) * half,
            (m[(1, 0)] - m[(0, 1)]) * half,
            (m[(0, 0)] + m[(1, 1)] + m[(2, 2)]) / c(3.0),
        )
    }
    fn to_matrix(&self) -> Matrix3<T> {
        self.rotation() * self.s
    }
    fn normalize(&mut self) {
        self.so3.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self { so3: SO3::random(rng), s: crate::random::uniform_vector::<T, R, 1>(rng)[0].exp() }
    }
}

impl_group_ops!(SOT3, 4, 3);

impl<T: Real> core::fmt::Display for SOT3<T> {
    /// `SOT3 { q: [w, x, y, z], s: s }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SOT3 { q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", s: ")?;
        core::fmt::Display::fmt(&self.s, f)?;
        f.write_str(" }")
    }
}
