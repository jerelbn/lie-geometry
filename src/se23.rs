//! SE₂(3): extended poses (rotation, position, velocity), the group of the invariant EKF and of IMU
//! preintegration. Tangent = [ρ; θ; ν].

use simba::scalar::SupersetOf;
use crate::scalar::{se3_q_with, skew, so3_ljac, so3_ljac_inv, so3_ljac_inv_with, so3_ljac_with, Angle, Real};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, SMatrix, Vector3};

/// An extended pose: orientation, position `t` and velocity `v`. Acts on points as p ↦ R p + t.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct SE23<T: Real> {
    t: Vector3<T>,
    so3: SO3<T>,
    v: Vector3<T>,
}

impl<T: Real> SE23<T> {
    pub fn new(t: Vector3<T>, so3: SO3<T>, v: Vector3<T>) -> Self {
        Self { t, so3, v }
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
    pub fn velocity(&self) -> &Vector3<T> {
        &self.v
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SE23<U> {
        SE23 { t: self.t.map(nalgebra::convert), so3: self.so3.cast(), v: self.v.map(nalgebra::convert) }
    }
}

#[inline]
fn split9<T: Real>(tau: &Tangent<T, 9>) -> (Vector3<T>, Vector3<T>, Vector3<T>) {
    (tau.fixed_rows::<3>(0).into(), tau.fixed_rows::<3>(3).into(), tau.fixed_rows::<3>(6).into())
}

#[inline]
fn set3<T: Real, const N: usize>(m: &mut SMatrix<T, N, N>, i: usize, j: usize, b: &Matrix3<T>) {
    m.fixed_view_mut::<3, 3>(3 * i, 3 * j).copy_from(b);
}

impl<T: Real> LieGroup<9, 3> for SE23<T> {
    /// The 5 × 5 matrix [[R, t, v], [0, 1, 0], [0, 0, 1]].
    type Matrix = SMatrix<T, 5, 5>;

    fn identity() -> Self {
        Self { t: Vector3::zeros(), so3: SO3::identity(), v: Vector3::zeros() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        Self { t: -inv.act(&self.t), so3: inv, v: -inv.act(&self.v) }
    }
    fn compose(&self, o: &Self) -> Self {
        Self {
            t: self.so3.act(&o.t) + self.t,
            so3: self.so3.compose(&o.so3),
            v: self.so3.act(&o.v) + self.v,
        }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.so3.act(p) + self.t
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 9>, Matrix3<T>) {
        let r = self.rotation();
        let mut j = SMatrix::<T, 3, 9>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-r * skew(p)));
        (r * p + self.t, j, r)
    }
    fn exp(tau: &Tangent<T, 9>) -> Self {
        let (rho, theta, nu) = split9(tau);
        let jl = so3_ljac(&theta);
        Self { t: jl * rho, so3: SO3::exp(&theta), v: jl * nu }
    }
    fn log(&self) -> Tangent<T, 9> {
        let theta = self.so3.log();
        let ji = so3_ljac_inv(&theta);
        let mut out = Tangent::<T, 9>::zeros();
        out.fixed_rows_mut::<3>(0).copy_from(&(ji * self.t));
        out.fixed_rows_mut::<3>(3).copy_from(&theta);
        out.fixed_rows_mut::<3>(6).copy_from(&(ji * self.v));
        out
    }
    fn adj(&self) -> Jacobian<T, 9> {
        let r = self.rotation();
        let mut m = Jacobian::<T, 9>::zeros();
        set3(&mut m, 0, 0, &r);
        set3(&mut m, 0, 1, &(skew(&self.t) * r));
        set3(&mut m, 1, 1, &r);
        set3(&mut m, 2, 1, &(skew(&self.v) * r));
        set3(&mut m, 2, 2, &r);
        m
    }
    fn rjac(tau: &Tangent<T, 9>) -> Jacobian<T, 9> {
        Self::ljac(&-tau)
    }
    fn ljac(tau: &Tangent<T, 9>) -> Jacobian<T, 9> {
        let (rho, theta, nu) = split9(tau);
        let a = Angle::of(&theta);
        let j = so3_ljac_with(&theta, &a);
        let mut m = Jacobian::<T, 9>::zeros();
        set3(&mut m, 0, 0, &j);
        set3(&mut m, 0, 1, &se3_q_with(&rho, &theta, &a));
        set3(&mut m, 1, 1, &j);
        set3(&mut m, 2, 1, &se3_q_with(&nu, &theta, &a));
        set3(&mut m, 2, 2, &j);
        m
    }
    fn rjac_inv(tau: &Tangent<T, 9>) -> Jacobian<T, 9> {
        Self::ljac_inv(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, 9>) -> Jacobian<T, 9> {
        let (rho, theta, nu) = split9(tau);
        let a = Angle::of(&theta);
        let ji = so3_ljac_inv_with(&theta, &a);
        let mut m = Jacobian::<T, 9>::zeros();
        set3(&mut m, 0, 0, &ji);
        set3(&mut m, 0, 1, &(-ji * se3_q_with(&rho, &theta, &a) * ji));
        set3(&mut m, 1, 1, &ji);
        set3(&mut m, 2, 1, &(-ji * se3_q_with(&nu, &theta, &a) * ji));
        set3(&mut m, 2, 2, &ji);
        m
    }
    fn small_adj(tau: &Tangent<T, 9>) -> Jacobian<T, 9> {
        let (rho, theta, nu) = split9(tau);
        let w = skew(&theta);
        let mut m = Jacobian::<T, 9>::zeros();
        set3(&mut m, 0, 0, &w);
        set3(&mut m, 0, 1, &skew(&rho));
        set3(&mut m, 1, 1, &w);
        set3(&mut m, 2, 1, &skew(&nu));
        set3(&mut m, 2, 2, &w);
        m
    }
    fn hat(tau: &Tangent<T, 9>) -> SMatrix<T, 5, 5> {
        let (rho, theta, nu) = split9(tau);
        let mut m = SMatrix::<T, 5, 5>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&skew(&theta));
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&rho);
        m.fixed_view_mut::<3, 1>(0, 4).copy_from(&nu);
        m
    }
    fn vee(m: &SMatrix<T, 5, 5>) -> Tangent<T, 9> {
        Tangent::<T, 9>::from_column_slice(&[
            m[(0, 3)], m[(1, 3)], m[(2, 3)],
            m[(2, 1)], m[(0, 2)], m[(1, 0)],
            m[(0, 4)], m[(1, 4)], m[(2, 4)],
        ])
    }
    fn to_matrix(&self) -> SMatrix<T, 5, 5> {
        let mut m = SMatrix::<T, 5, 5>::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.rotation());
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.t);
        m.fixed_view_mut::<3, 1>(0, 4).copy_from(&self.v);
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
            v: crate::random::uniform_vector(rng),
        }
    }
}

impl_group_ops!(SE23, 9, 3);

impl<T: Real> core::fmt::Display for SE23<T> {
    /// `SE23 { t: [x, y, z], q: [w, x, y, z], v: [x, y, z] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SE23 { t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(", q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", v: ")?;
        crate::fmt::list(f, self.v.as_slice())?;
        f.write_str(" }")
    }
}
