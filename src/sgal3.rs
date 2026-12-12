//! SGal(3): the special Galilean group (rotation, velocity, position, time), after Kelly, "All about the
//! Galilean group SGal(3)" (2024) and manif. Tangent = [ρ; ν; θ; s] (10 DOF), as in manif.
//!
//! The left Jacobian follows manif's closed form, with every coefficient switched to its Taylor series below
//! θ = 0.5. (manif's small-angle constants for three of them, 1/24, 1/10 and 1/240, are not the limits of the
//! closed forms, 1/40, 1/60 and 1/144; manif only uses them below θ ≈ 5e-6, where they multiply terms of order
//! θ², so the effect there is negligible.)

use crate::scalar::{
    coeff, se3_q, skew, so3_ljac, so3_ljac_inv, theta_minus_sin, Real, c, COS_SERIES_4, GAL_A2, GAL_B1,
    GAL_B2, GAL_C, GAL_D, GAL_F, SIN_MINUS_THETA_COS,
};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, SMatrix, Vector3};

/// A Galilean transformation: rotation, boost velocity `v`, translation `t` and time shift `s`.
/// The matrix form is [[R, v, t], [0, 1, s], [0, 0, 1]].
///
/// [`act`](LieGroup::act) follows manif: p ↦ R p + t, the image of the event (p, 0) with its time dropped.
/// That is not a group action ((XY)·p ≠ X·(Y·p) when the time shift is non-zero); use
/// [`act_event`](Self::act_event) for the action on space-time events.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SGal3<T: Real> {
    t: Vector3<T>,
    so3: SO3<T>,
    v: Vector3<T>,
    s: T,
}

impl<T: Real> SGal3<T> {
    pub fn new(t: Vector3<T>, so3: SO3<T>, v: Vector3<T>, s: T) -> Self {
        Self { t, so3, v, s }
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
    pub fn time(&self) -> T {
        self.s
    }
    /// The action on a space-time event: (p, τ) ↦ (R p + v τ + t, τ + s).
    pub fn act_event(&self, p: &Vector3<T>, tau: T) -> (Vector3<T>, T) {
        (self.so3.act(p) + self.v * tau + self.t, tau + self.s)
    }
}

/// E(θ) = ½I + (θ − sin θ)/θ³ \[θ\]× + (θ² + 2cos θ − 2)/(2θ⁴) \[θ\]×², with t = Jl ρ + s E ν.
fn e_matrix<T: Real>(theta: &Vector3<T>) -> Matrix3<T> {
    let t2 = theta.norm_squared();
    let w = skew(theta);
    let b = coeff(t2, &COS_SERIES_4, |t, t2| (t2 + c::<T>(2.0) * t.cos() - c::<T>(2.0)) / (c::<T>(2.0) * t2 * t2));
    Matrix3::identity() * c::<T>(0.5) + w * theta_minus_sin(t2) + w * w * b
}

struct Parts<T: Real> {
    rho: Vector3<T>,
    nu: Vector3<T>,
    theta: Vector3<T>,
    s: T,
}

#[inline]
fn split<T: Real>(tau: &Tangent<T, 10>) -> Parts<T> {
    Parts {
        rho: tau.fixed_rows::<3>(0).into(),
        nu: tau.fixed_rows::<3>(3).into(),
        theta: tau.fixed_rows::<3>(6).into(),
        s: tau[9],
    }
}

#[inline]
fn join<T: Real>(rho: &Vector3<T>, nu: &Vector3<T>, theta: &Vector3<T>, s: T) -> Tangent<T, 10> {
    let mut out = Tangent::<T, 10>::zeros();
    out.fixed_rows_mut::<3>(0).copy_from(rho);
    out.fixed_rows_mut::<3>(3).copy_from(nu);
    out.fixed_rows_mut::<3>(6).copy_from(theta);
    out[9] = s;
    out
}

#[inline]
fn set3<T: Real>(m: &mut Jacobian<T, 10>, i: usize, j: usize, b: &Matrix3<T>) {
    m.fixed_view_mut::<3, 3>(3 * i, 3 * j).copy_from(b);
}

/// The off-diagonal blocks of Jl(τ): Jl = [[J, X01, X02, x03], [0, J, X12, 0], [0, 0, J, 0], [0, 0, 0, 1]].
fn ljac_blocks<T: Real>(tau: &Tangent<T, 10>) -> (Matrix3<T>, Matrix3<T>, Matrix3<T>, Matrix3<T>, Vector3<T>) {
    let Parts { rho, nu, theta, s } = split(tau);
    let t2 = theta.norm_squared();
    let w = skew(&theta);
    let ww = w * w;
    let v = skew(&nu);
    let two = c::<T>(2.0);
    let six = c::<T>(6.0);
    let half_i = Matrix3::identity() * c::<T>(0.5);

    let ca1 = coeff(t2, &SIN_MINUS_THETA_COS, |t, t2| (t.sin() - t * t.cos()) / (t2 * t));
    let cb1 = coeff(t2, &GAL_B1, |t, t2| (t2 + two * (T::one() - t * t.sin() - t.cos())) / (two * t2 * t2));
    let ca2 = coeff(t2, &GAL_A2, |t, t2| (two - t * t.sin() - two * t.cos()) / (t2 * t2));
    let cb2 = coeff(t2, &GAL_B2, |t, t2| {
        (t2 * t + six * t + six * t * t.cos() - c::<T>(12.0) * t.sin()) / (six * t2 * t2 * t)
    });
    let cc = coeff(t2, &GAL_C, |t, t2| {
        (c::<T>(12.0) * t.sin() - t2 * t - c::<T>(3.0) * t2 * t.sin() - c::<T>(12.0) * t * t.cos()) / (six * t2 * t2 * t)
    });
    let cd = coeff(t2, &GAL_D, |t, t2| {
        (c::<T>(4.0) + t2 * (T::one() + t.cos()) - c::<T>(4.0) * (t * t.sin() + t.cos())) / (two * t2 * t2 * t2)
    });
    let ce = coeff(t2, &COS_SERIES_4, |t, t2| (t2 + two * (t.cos() - T::one())) / (two * t2 * t2));
    let cf = coeff(t2, &GAL_F, |t, t2| (t2 * t + six * (t.sin() - t)) / (six * t2 * t2 * t));

    let j = so3_ljac(&theta);
    let x03 = e_matrix(&theta) * nu;
    let x01 = (half_i + w * ca1 + ww * cb1) * -s;
    let x12 = se3_q(&nu, &theta);
    let x02 = se3_q(&rho, &theta)
        - (v * (s / six)
            + (w * ca2 + ww * cb2) * (v * s)
            + w * v * (w * s) * cc
            + ww * v * (w * s) * cd
            + v * s * (w * ce + ww * cf));
    (j, x01, x02, x12, x03)
}

fn ljac_impl<T: Real>(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
    let (j, x01, x02, x12, x03) = ljac_blocks(tau);
    let mut m = Jacobian::<T, 10>::zeros();
    set3(&mut m, 0, 0, &j);
    set3(&mut m, 1, 1, &j);
    set3(&mut m, 2, 2, &j);
    set3(&mut m, 0, 1, &x01);
    set3(&mut m, 0, 2, &x02);
    set3(&mut m, 1, 2, &x12);
    m.fixed_view_mut::<3, 1>(0, 9).copy_from(&x03);
    m[(9, 9)] = T::one();
    m
}

/// Block back-substitution of the block upper-triangular Jl.
fn ljac_inv_impl<T: Real>(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
    let (_, x01, x02, x12, x03) = ljac_blocks(tau);
    let ji = so3_ljac_inv(&tau.fixed_rows::<3>(6).into());
    let mut m = Jacobian::<T, 10>::zeros();
    set3(&mut m, 0, 0, &ji);
    set3(&mut m, 1, 1, &ji);
    set3(&mut m, 2, 2, &ji);
    set3(&mut m, 0, 1, &(-ji * x01 * ji));
    set3(&mut m, 1, 2, &(-ji * x12 * ji));
    set3(&mut m, 0, 2, &(ji * (x01 * ji * x12 - x02) * ji));
    m.fixed_view_mut::<3, 1>(0, 9).copy_from(&(-ji * x03));
    m[(9, 9)] = T::one();
    m
}

impl<T: Real> LieGroup<10, 3> for SGal3<T> {
    type Scalar = T;
    type Matrix = SMatrix<T, 5, 5>;

    fn identity() -> Self {
        Self { t: Vector3::zeros(), so3: SO3::identity(), v: Vector3::zeros(), s: T::zero() }
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        Self { t: -inv.act(&(self.t - self.v * self.s)), so3: inv, v: -inv.act(&self.v), s: -self.s }
    }
    fn compose(&self, o: &Self) -> Self {
        Self {
            t: self.so3.act(&o.t) + self.v * o.s + self.t,
            so3: self.so3.compose(&o.so3),
            v: self.so3.act(&o.v) + self.v,
            s: self.s + o.s,
        }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.so3.act(p) + self.t
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 10>, Matrix3<T>) {
        let r = self.rotation();
        let mut j = SMatrix::<T, 3, 10>::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        j.fixed_view_mut::<3, 3>(0, 6).copy_from(&(-r * skew(p)));
        j.fixed_view_mut::<3, 1>(0, 9).copy_from(&self.v);
        (r * p + self.t, j, r)
    }
    fn exp(tau: &Tangent<T, 10>) -> Self {
        let Parts { rho, nu, theta, s } = split(tau);
        let jl = so3_ljac(&theta);
        Self { t: jl * rho + e_matrix(&theta) * (nu * s), so3: SO3::exp(&theta), v: jl * nu, s }
    }
    fn log(&self) -> Tangent<T, 10> {
        let theta = self.so3.log();
        let ji = so3_ljac_inv(&theta);
        let nu = ji * self.v;
        let rho = ji * (self.t - e_matrix(&theta) * (nu * self.s));
        join(&rho, &nu, &theta, self.s)
    }
    fn adj(&self) -> Jacobian<T, 10> {
        let r = self.rotation();
        let mut m = Jacobian::<T, 10>::zeros();
        set3(&mut m, 0, 0, &r);
        set3(&mut m, 0, 1, &(r * -self.s));
        set3(&mut m, 0, 2, &(skew(&(self.t - self.v * self.s)) * r));
        m.fixed_view_mut::<3, 1>(0, 9).copy_from(&self.v);
        set3(&mut m, 1, 1, &r);
        set3(&mut m, 1, 2, &(skew(&self.v) * r));
        set3(&mut m, 2, 2, &r);
        m[(9, 9)] = T::one();
        m
    }
    fn rjac(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
        ljac_impl(&-tau)
    }
    fn ljac(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
        ljac_impl(tau)
    }
    fn rjac_inv(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
        ljac_inv_impl(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
        ljac_inv_impl(tau)
    }
    fn small_adj(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
        let Parts { rho, nu, theta, s } = split(tau);
        let w = skew(&theta);
        let mut m = Jacobian::<T, 10>::zeros();
        set3(&mut m, 0, 0, &w);
        set3(&mut m, 0, 1, &(Matrix3::identity() * -s));
        set3(&mut m, 0, 2, &skew(&rho));
        m.fixed_view_mut::<3, 1>(0, 9).copy_from(&nu);
        set3(&mut m, 1, 1, &w);
        set3(&mut m, 1, 2, &skew(&nu));
        set3(&mut m, 2, 2, &w);
        m
    }
    fn hat(tau: &Tangent<T, 10>) -> SMatrix<T, 5, 5> {
        let Parts { rho, nu, theta, s } = split(tau);
        let mut m = SMatrix::<T, 5, 5>::zeros();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&skew(&theta));
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&nu);
        m.fixed_view_mut::<3, 1>(0, 4).copy_from(&rho);
        m[(3, 4)] = s;
        m
    }
    fn vee(m: &SMatrix<T, 5, 5>) -> Tangent<T, 10> {
        join(
            &Vector3::new(m[(0, 4)], m[(1, 4)], m[(2, 4)]),
            &Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]),
            &Vector3::new(m[(2, 1)], m[(0, 2)], m[(1, 0)]),
            m[(3, 4)],
        )
    }
    fn to_matrix(&self) -> SMatrix<T, 5, 5> {
        let mut m = SMatrix::<T, 5, 5>::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.rotation());
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&self.v);
        m.fixed_view_mut::<3, 1>(0, 4).copy_from(&self.t);
        m[(3, 4)] = self.s;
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
            s: crate::random::uniform_vector::<T, R, 1>(rng)[0],
        }
    }
}

impl_group_ops!(SGal3, 10, 3);
