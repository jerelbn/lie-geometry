//! SO(3): 3D rotations, stored as a unit quaternion. Tangent = [θx, θy, θz] (rotation vector).

use simba::scalar::SupersetOf;
use crate::scalar::{c, skew, so3_ljac, so3_ljac_inv, Angle, Real};
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, Quaternion, Rotation3, UnitQuaternion, Vector3};

/// A 3D rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SO3<T: Real> {
    q: UnitQuaternion<T>,
}

impl<T: Real> SO3<T> {
    pub fn from_quaternion(q: UnitQuaternion<T>) -> Self {
        Self { q }
    }
    /// From a 3 × 3 matrix that is close to a rotation, such as one that has accumulated rounding error. The
    /// rotation part is extracted by the iterative method of Müller et al. (nalgebra's `Rotation3::from_matrix`),
    /// so the result is a proper rotation even when `r` is not orthonormal.
    pub fn from_rotation_matrix(r: &Matrix3<T>) -> Self {
        Self { q: UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix(r)) }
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
    /// The rotation angle θ = ‖Log(R)‖ ∈ [0, π].
    pub fn angle(&self) -> T {
        let q = self.q.quaternion();
        c::<T>(2.0) * q.imag().norm().atan2(q.w.abs())
    }
    /// The same rotation with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SO3<U> {
        let q = self.q.quaternion();
        let cv = nalgebra::convert::<T, U>;
        SO3 { q: UnitQuaternion::new_normalize(Quaternion::new(cv(q.w), cv(q.i), cv(q.j), cv(q.k))) }
    }
}

impl<T: Real> LieGroup<3, 3> for SO3<T> {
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
        // q = (cos(θ/2), sin(θ/2) θ̂) is unit by construction, up to rounding.
        let half = Angle::full(tau.norm_squared() * c::<T>(0.25));
        let v = tau * (c::<T>(0.5) * half.sinc());
        Self { q: UnitQuaternion::new_unchecked(Quaternion::new(half.cos, v.x, v.y, v.z)) }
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

impl<T: Real> From<UnitQuaternion<T>> for SO3<T> {
    fn from(q: UnitQuaternion<T>) -> Self {
        Self { q }
    }
}
impl<T: Real> From<SO3<T>> for UnitQuaternion<T> {
    fn from(x: SO3<T>) -> Self {
        x.q
    }
}
impl<T: Real> From<Rotation3<T>> for SO3<T> {
    fn from(r: Rotation3<T>) -> Self {
        Self { q: UnitQuaternion::from_rotation_matrix(&r) }
    }
}
impl<T: Real> From<SO3<T>> for Rotation3<T> {
    fn from(x: SO3<T>) -> Self {
        x.q.to_rotation_matrix()
    }
}

impl<T: Real> core::fmt::Display for SO3<T> {
    /// `SO3 { q: [w, x, y, z] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SO3 { q: ")?;
        crate::fmt::quat(f, &self.q)?;
        f.write_str(" }")
    }
}
