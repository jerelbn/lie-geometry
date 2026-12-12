//! SO(3): 3D rotations, stored as a unit quaternion. Tangent = [θx, θy, θz] (rotation vector).

use crate::scalar::{c, sinc, skew, so3_ljac, so3_ljac_inv, Real};
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector3};

/// A 3D rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SO3<T: Real> {
    q: UnitQuaternion<T>,
}

impl<T: Real> SO3<T> {
    pub fn from_quaternion(q: UnitQuaternion<T>) -> Self {
        Self { q }
    }
    /// From an arbitrary rotation matrix (re-orthonormalized through the quaternion).
    pub fn from_rotation_matrix(r: &Matrix3<T>) -> Self {
        Self { q: UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r)) }
    }
    pub fn from_rpy(roll: T, pitch: T, yaw: T) -> Self {
        Self { q: UnitQuaternion::from_euler_angles(roll, pitch, yaw) }
    }
    pub fn quaternion(&self) -> &UnitQuaternion<T> {
        &self.q
    }
    pub fn rotation(&self) -> Matrix3<T> {
        *self.q.to_rotation_matrix().matrix()
    }
    /// Log as an angle and unit axis.
    pub fn angle(&self) -> T {
        self.log().norm()
    }
}

impl<T: Real> LieGroup<3, 3> for SO3<T> {
    type Scalar = T;
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { q: UnitQuaternion::identity() }
    }
    fn inverse(&self) -> Self {
        Self { q: self.q.inverse() }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { q: self.q * o.q }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.q * p
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, Matrix3<T>, Matrix3<T>) {
        let r = self.rotation();
        (r * p, -r * skew(p), r)
    }
    fn exp(tau: &Tangent<T, 3>) -> Self {
        let half_sq = tau.norm_squared() * c::<T>(0.25);
        let w = half_sq.sqrt().cos();
        let v = tau * (c::<T>(0.5) * sinc(half_sq));
        Self { q: UnitQuaternion::new_normalize(Quaternion::new(w, v.x, v.y, v.z)) }
    }
    fn log(&self) -> Tangent<T, 3> {
        let q = self.q.quaternion();
        // q and −q are the same rotation: take w ≥ 0 so that θ ∈ [0, π].
        let (w, v) = if q.w < T::zero() { (-q.w, -q.imag()) } else { (q.w, q.imag()) };
        let n = v.norm();
        // 2 atan2(n, w) / n has no cancellation; only n = 0 needs its limit 2 / w.
        let k = if n < T::default_epsilon() { c::<T>(2.0) / w } else { c::<T>(2.0) * n.atan2(w) / n };
        v * k
    }
    fn adj(&self) -> Jacobian<T, 3> {
        self.rotation()
    }
    fn rjac(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        so3_ljac(&-tau)
    }
    fn ljac(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        so3_ljac(tau)
    }
    fn rjac_inv(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        so3_ljac_inv(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        so3_ljac_inv(tau)
    }
    fn small_adj(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        skew(tau)
    }
    fn hat(tau: &Tangent<T, 3>) -> Matrix3<T> {
        skew(tau)
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 3> {
        Vector3::new(m[(2, 1)], m[(0, 2)], m[(1, 0)])
    }
    fn to_matrix(&self) -> Matrix3<T> {
        self.rotation()
    }
    fn normalize(&mut self) {
        self.q.renormalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self { q: crate::random::uniform_quaternion(rng) }
    }
}

impl_group_ops!(SO3, 3, 3);
