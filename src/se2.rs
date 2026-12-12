//! SE(2): planar rigid motions. Tangent = [ρx, ρy, θ].

use crate::scalar::{one_minus_cos, sinc, theta_minus_sin, Real};
use crate::so2::SO2;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix2, Matrix3, SMatrix, Vector2, Vector3};

/// A planar rigid motion: rotation `so2` then translation `t` (p ↦ R p + t).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SE2<T: Real> {
    t: Vector2<T>,
    so2: SO2<T>,
}

impl<T: Real> SE2<T> {
    pub fn new(t: Vector2<T>, so2: SO2<T>) -> Self {
        Self { t, so2 }
    }
    pub fn from_xytheta(x: T, y: T, theta: T) -> Self {
        Self { t: Vector2::new(x, y), so2: SO2::from_angle(theta) }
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

    /// V(θ) = [[A, −B], [B, A]] with A = sin θ/θ, B = (1 − cos θ)/θ: t = V(θ) ρ.
    fn v_coeffs(theta: T) -> (T, T) {
        let t2 = theta * theta;
        (sinc(t2), theta * one_minus_cos(t2))
    }
}

impl<T: Real> LieGroup<3, 2> for SE2<T> {
    type Scalar = T;
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { t: Vector2::zeros(), so2: SO2::identity() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so2.inverse();
        Self { t: -(inv.rotation() * self.t), so2: inv }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { t: self.rotation() * o.t + self.t, so2: self.so2.compose(&o.so2) }
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        self.rotation() * p + self.t
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 3>, Matrix2<T>) {
        let r = self.rotation();
        let mut j = SMatrix::<T, 2, 3>::zeros();
        j.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);
        j.fixed_view_mut::<2, 1>(0, 2).copy_from(&(r * Vector2::new(-p.y, p.x)));
        (r * p + self.t, j, r)
    }
    fn exp(tau: &Tangent<T, 3>) -> Self {
        let (a, b) = Self::v_coeffs(tau[2]);
        Self {
            t: Vector2::new(a * tau[0] - b * tau[1], b * tau[0] + a * tau[1]),
            so2: SO2::from_angle(tau[2]),
        }
    }
    fn log(&self) -> Tangent<T, 3> {
        let theta = self.angle();
        let (a, b) = Self::v_coeffs(theta);
        let d = a * a + b * b;
        Vector3::new((a * self.t.x + b * self.t.y) / d, (-b * self.t.x + a * self.t.y) / d, theta)
    }
    fn adj(&self) -> Jacobian<T, 3> {
        let r = self.rotation();
        let mut m = Matrix3::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);
        m[(0, 2)] = self.t.y;
        m[(1, 2)] = -self.t.x;
        m
    }
    fn rjac(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        let (x, y, th) = (tau[0], tau[1], tau[2]);
        let t2 = th * th;
        let (a, b) = Self::v_coeffs(th);
        let (omc, tms) = (one_minus_cos(t2), th * theta_minus_sin(t2));
        Matrix3::new(
            a, b, x * tms - y * omc,
            -b, a, x * omc + y * tms,
            T::zero(), T::zero(), T::one(),
        )
    }
    fn rjac_inv(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        // Jr = [[M, m], [0, 1]] ⇒ Jr⁻¹ = [[M⁻¹, −M⁻¹ m], [0, 1]], with M = [[a, b], [−b, a]].
        let j = Self::rjac(tau);
        let (a, b) = (j[(0, 0)], j[(0, 1)]);
        let d = a * a + b * b;
        let mi = Matrix2::new(a / d, -b / d, b / d, a / d);
        let m = Vector2::new(j[(0, 2)], j[(1, 2)]);
        let mut out = Matrix3::identity();
        out.fixed_view_mut::<2, 2>(0, 0).copy_from(&mi);
        out.fixed_view_mut::<2, 1>(0, 2).copy_from(&-(mi * m));
        out
    }
    fn small_adj(tau: &Tangent<T, 3>) -> Jacobian<T, 3> {
        let z = T::zero();
        Matrix3::new(z, -tau[2], tau[1], tau[2], z, -tau[0], z, z, z)
    }
    fn hat(tau: &Tangent<T, 3>) -> Matrix3<T> {
        let z = T::zero();
        Matrix3::new(z, -tau[2], tau[0], tau[2], z, tau[1], z, z, z)
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 3> {
        Vector3::new(m[(0, 2)], m[(1, 2)], m[(1, 0)])
    }
    fn to_matrix(&self) -> Matrix3<T> {
        let mut m = Matrix3::identity();
        m.fixed_view_mut::<2, 2>(0, 0).copy_from(&self.rotation());
        m.fixed_view_mut::<2, 1>(0, 2).copy_from(&self.t);
        m
    }
    fn normalize(&mut self) {
        self.so2.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self { t: crate::random::uniform_vector(rng), so2: SO2::random(rng) }
    }
}

impl_group_ops!(SE2, 3, 2);
