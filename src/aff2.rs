//! Aff(2): orientation-preserving affine maps of the plane, p ↦ A p + t with det A > 0. Tangent =
//! [ρx, ρy, θ, σ, a, h] (6 DOF); the first three match SE(2) and the first four Sim(2):
//!
//! ```text
//!        ⎡ σ + a   h − θ   ρx ⎤
//! τ^  =  ⎢ h + θ   σ − a   ρy ⎥
//!        ⎣   0       0      0 ⎦
//! ```
//!
//! θ is rotation, σ isotropic scale, a stretch and h shear. The basis is orthogonal in the Frobenius inner
//! product. Used for affine image alignment (KLT-style trackers).
//!
//! As for SL(3), Exp is the matrix exponential and Log the principal matrix logarithm, and the Jacobians are
//! φ(±ad_τ), all by scaling and squaring. Log exists only when A has no eigenvalue on the negative real axis, and
//! is NaN otherwise.

use crate::linalg::{basis_act_jac, basis_adj, basis_small_adj, exp_phi, logm, phi};
use crate::scalar::{c, Real};
use crate::se2::SE2;
use crate::sim2::Sim2;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix2, Matrix3, SMatrix, Vector2, Vector3};
use simba::scalar::SupersetOf;

/// An affine map p ↦ A p + t with det A > 0. The matrix form is [[A, t], [0, 1]].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Aff2<T: Real> {
    a: Matrix2<T>,
    t: Vector2<T>,
}

impl<T: Real> Aff2<T> {
    /// From the linear part and the translation. `None` unless det A is positive and finite.
    pub fn new(a: Matrix2<T>, t: Vector2<T>) -> Option<Self> {
        let d = a.determinant();
        (d > T::zero() && d.is_finite()).then_some(Self { a, t })
    }
    /// The linear part A.
    pub fn linear(&self) -> &Matrix2<T> {
        &self.a
    }
    pub fn translation(&self) -> &Vector2<T> {
        &self.t
    }
    /// The same map with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> Aff2<U> {
        Aff2 { a: self.a.map(nalgebra::convert), t: self.t.map(nalgebra::convert) }
    }
    fn from_matrix(m: &Matrix3<T>) -> Self {
        Self { a: m.fixed_view::<2, 2>(0, 0).into_owned(), t: m.fixed_view::<2, 1>(0, 2).into_owned() }
    }
}

fn hat6<T: Real>(t: &Tangent<T, 6>) -> Matrix3<T> {
    let z = T::zero();
    Matrix3::new(t[3] + t[4], t[5] - t[2], t[0], t[5] + t[2], t[3] - t[4], t[1], z, z, z)
}

/// The coordinates of the projection of `m` onto the Lie algebra (exact when its last row is zero).
fn vee6<T: Real>(m: &Matrix3<T>) -> Tangent<T, 6> {
    let half = c::<T>(0.5);
    Tangent::<T, 6>::from_column_slice(&[
        m[(0, 2)],
        m[(1, 2)],
        (m[(1, 0)] - m[(0, 1)]) * half,
        (m[(0, 0)] + m[(1, 1)]) * half,
        (m[(0, 0)] - m[(1, 1)]) * half,
        (m[(1, 0)] + m[(0, 1)]) * half,
    ])
}

impl<T: Real> LieGroup<6, 2> for Aff2<T> {
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { a: Matrix2::identity(), t: Vector2::zeros() }
    }
    fn inverse(&self) -> Self {
        let ai = self.a.try_inverse().expect("Aff2 linear part is singular");
        Self { a: ai, t: -(ai * self.t) }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { a: self.a * o.a, t: self.a * o.t + self.t }
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        self.a * p + self.t
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 6>, Matrix2<T>) {
        let j = basis_act_jac(&self.to_matrix(), &Vector3::new(p.x, p.y, T::one()), hat6);
        (self.act(p), j.fixed_view::<2, 6>(0, 0).into_owned(), self.a)
    }
    fn exp(tau: &Tangent<T, 6>) -> Self {
        Self::from_matrix(&exp_phi(&hat6(tau)).0)
    }
    fn log(&self) -> Tangent<T, 6> {
        vee6(&logm(&self.to_matrix()))
    }
    fn adj(&self) -> Jacobian<T, 6> {
        basis_adj(&self.to_matrix(), &self.inverse().to_matrix(), hat6, vee6)
    }
    fn rjac(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        phi(&-Self::small_adj(tau))
    }
    fn ljac(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        phi(&Self::small_adj(tau))
    }
    fn small_adj(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        basis_small_adj(tau, hat6, vee6)
    }
    fn hat(tau: &Tangent<T, 6>) -> Matrix3<T> {
        hat6(tau)
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 6> {
        vee6(m)
    }
    fn to_matrix(&self) -> Matrix3<T> {
        let mut m = Matrix3::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&self.a);
        m.fixed_view_mut::<2, 1>(0, 2).copy_from(&self.t);
        m
    }
}

impl_group_ops!(Aff2, 6, 2);

impl<T: Real> From<SE2<T>> for Aff2<T> {
    fn from(x: SE2<T>) -> Self {
        Self { a: x.rotation(), t: *x.translation() }
    }
}
impl<T: Real> From<Sim2<T>> for Aff2<T> {
    fn from(x: Sim2<T>) -> Self {
        Self { a: x.rotation() * x.scale(), t: *x.translation() }
    }
}

impl<T: Real> core::fmt::Display for Aff2<T> {
    /// `Aff2 { A: [[a, b], [c, d]], t: [x, y] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Aff2 { A: [")?;
        crate::fmt::list(f, &[self.a[(0, 0)], self.a[(0, 1)]])?;
        f.write_str(", ")?;
        crate::fmt::list(f, &[self.a[(1, 0)], self.a[(1, 1)]])?;
        f.write_str("], t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(" }")
    }
}
