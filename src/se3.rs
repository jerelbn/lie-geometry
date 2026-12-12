//! SE(3): 3D rigid motions. Tangent = [ρ; θ] (translation part first).

use simba::scalar::SupersetOf;
use crate::scalar::{se3_q_with, skew, so3_ljac, so3_ljac_inv, so3_ljac_inv_with, so3_ljac_with, Angle, Real};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Isometry3, Matrix3, Matrix4, SMatrix, Translation3, Vector3};

/// A rigid motion: rotation then translation (p ↦ R p + t).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct SE3<T: Real> {
    t: Vector3<T>,
    so3: SO3<T>,
}

impl<T: Real> SE3<T> {
    pub fn new(t: Vector3<T>, so3: SO3<T>) -> Self {
        Self { t, so3 }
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
    /// The same motion with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SE3<U> {
        SE3 { t: self.t.map(nalgebra::convert), so3: self.so3.cast() }
    }
}

/// Splits a 6-vector into its (first, second) 3-vectors.
#[inline]
pub(crate) fn split6<T: Real>(tau: &Tangent<T, 6>) -> (Vector3<T>, Vector3<T>) {
    (tau.fixed_rows::<3>(0).into(), tau.fixed_rows::<3>(3).into())
}

impl<T: Real> LieGroup<6, 3> for SE3<T> {
    type Matrix = Matrix4<T>;

    fn identity() -> Self {
        Self { t: Vector3::zeros(), so3: SO3::identity() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        Self { t: -inv.act(&self.t), so3: inv }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { t: self.so3.act(&o.t) + self.t, so3: self.so3.compose(&o.so3) }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.so3.act(p) + self.t
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 6>, Matrix3<T>) {
        let r = self.rotation();
        let mut j = SMatrix::<T, 3, 6>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-r * skew(p)));
        (r * p + self.t, j, r)
    }
    fn exp(tau: &Tangent<T, 6>) -> Self {
        let (rho, theta) = split6(tau);
        Self { t: so3_ljac(&theta) * rho, so3: SO3::exp(&theta) }
    }
    fn log(&self) -> Tangent<T, 6> {
        let theta = self.so3.log();
        let rho = so3_ljac_inv(&theta) * self.t;
        let mut out = Tangent::<T, 6>::zeros();
        out.fixed_rows_mut::<3>(0).copy_from(&rho);
        out.fixed_rows_mut::<3>(3).copy_from(&theta);
        out
    }
    fn adj(&self) -> Jacobian<T, 6> {
        let r = self.rotation();
        let mut m = Jacobian::<T, 6>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&self.t) * r));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        m
    }
    fn rjac(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        Self::ljac(&-tau)
    }
    fn ljac(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        let (rho, theta) = split6(tau);
        let a = Angle::of(&theta);
        let j = so3_ljac_with(&theta, &a);
        let mut m = Jacobian::<T, 6>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&j);
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&se3_q_with(&rho, &theta, &a));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&j);
        m
    }
    fn rjac_inv(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        Self::ljac_inv(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        let (rho, theta) = split6(tau);
        let a = Angle::of(&theta);
        let ji = so3_ljac_inv_with(&theta, &a);
        let mut m = Jacobian::<T, 6>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&ji);
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-ji * se3_q_with(&rho, &theta, &a) * ji));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&ji);
        m
    }
    fn small_adj(tau: &Tangent<T, 6>) -> Jacobian<T, 6> {
        let (rho, theta) = split6(tau);
        let w = skew(&theta);
        let mut m = Jacobian::<T, 6>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&w);
        m.fixed_view_mut::<3, 3>(0, 3).copy_from(&skew(&rho));
        m.fixed_view_mut::<3, 3>(3, 3).copy_from(&w);
        m
    }
    fn hat(tau: &Tangent<T, 6>) -> Matrix4<T> {
        let (rho, theta) = split6(tau);
        let mut m = Matrix4::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&skew(&theta));
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&rho);
        m
    }
    fn vee(m: &Matrix4<T>) -> Tangent<T, 6> {
        Tangent::<T, 6>::new(m[(0, 3)], m[(1, 3)], m[(2, 3)], m[(2, 1)], m[(0, 2)], m[(1, 0)])
    }
    fn to_matrix(&self) -> Matrix4<T> {
        let mut m = Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.rotation());
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.t);
        m
    }
    fn normalize(&mut self) {
        self.so3.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self { t: crate::random::uniform_vector(rng), so3: SO3::random(rng) }
    }
}

impl_group_ops!(SE3, 6, 3);

impl<T: Real> From<Isometry3<T>> for SE3<T> {
    fn from(x: Isometry3<T>) -> Self {
        Self { t: x.translation.vector, so3: SO3::from_quaternion(x.rotation) }
    }
}
impl<T: Real> From<SE3<T>> for Isometry3<T> {
    fn from(x: SE3<T>) -> Self {
        Isometry3::from_parts(Translation3::from(x.t), *x.so3.quaternion())
    }
}

impl<T: Real> core::fmt::Display for SE3<T> {
    /// `SE3 { t: [x, y, z], q: [w, x, y, z] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SE3 { t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(", q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(" }")
    }
}
