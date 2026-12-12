//! SGal(3): the special Galilean group (rotation, velocity, position, time), after Kelly, "All about the
//! Galilean group SGal(3)" (2024). Tangent = [ρ; ν; θ; s] (10 DOF).
//!
//! The left Jacobian is Kelly's closed form, with every coefficient switched to its Taylor series for small θ
//! (see [`scalar`](crate::scalar)).

use simba::scalar::SupersetOf;
use crate::scalar::{
    c, se3_q_with, skew, so3_ljac_inv_with, so3_ljac_with, Angle, Real, COS_SERIES_4, GAL_A2, GAL_B1, GAL_B2,
    GAL_C, GAL_D, GAL_F, SIN_MINUS_THETA_COS,
};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix3, SMatrix, Vector3};

/// A Galilean transformation: rotation, boost velocity `v`, translation `t` and time shift `s`.
/// The matrix form is [[R, v, t], [0, 1, s], [0, 0, 1]].
///
/// [`act`](LieGroup::act) is p ↦ R p + t, the image of the event (p, 0) with its time dropped.
/// That is not a group action ((XY)·p ≠ X·(Y·p) when the time shift is non-zero); use
/// [`act_event`](Self::act_event) for the action on space-time events.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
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
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SGal3<U> {
        SGal3 {
            t: self.t.map(nalgebra::convert),
            so3: self.so3.cast(),
            v: self.v.map(nalgebra::convert),
            s: nalgebra::convert(self.s),
        }
    }
    /// The action on a space-time event: (p, τ) ↦ (R p + v τ + t, τ + s).
    pub fn act_event(&self, p: &Vector3<T>, tau: T) -> (Vector3<T>, T) {
        (self.so3.act(p) + self.v * tau + self.t, tau + self.s)
    }
}

/// E(θ) = ½I + (θ − sin θ)/θ³ \[θ\]× + (θ² + 2cos θ − 2)/(2θ⁴) \[θ\]×², with t = Jl ρ + s E ν.
fn e_matrix<T: Real>(theta: &Vector3<T>, a: &Angle<T>) -> Matrix3<T> {
    let w = skew(theta);
    Matrix3::identity() * c::<T>(0.5) + w * a.theta_minus_sin() + w * w * cos_series_4(a)
}

/// (θ² + 2 cos θ − 2) / (2θ⁴).
fn cos_series_4<T: Real>(a: &Angle<T>) -> T {
    a.eval(&COS_SERIES_4, |a| (a.t2 + c::<T>(2.0) * (a.cos - T::one())) / (c::<T>(2.0) * a.t2 * a.t2))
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

/// The off-diagonal blocks of Jl(τ): Jl = [[J, X01, X02, x03], [0, J, X12, 0], [0, 0, J, 0], [0, 0, 0, 1]],
/// with `a` the angle of θ.
fn ljac_blocks<T: Real>(tau: &Tangent<T, 10>, a: &Angle<T>) -> (Matrix3<T>, Matrix3<T>, Matrix3<T>, Vector3<T>) {
    let Parts { rho, nu, theta, s } = split(tau);
    let w = skew(&theta);
    let ww = w * w;
    let v = skew(&nu);
    let two = c::<T>(2.0);
    let six = c::<T>(6.0);
    let half_i = Matrix3::identity() * c::<T>(0.5);

    let ca1 = a.eval(&SIN_MINUS_THETA_COS, |a| (a.sin - a.t * a.cos) / (a.t2 * a.t));
    let cb1 = a.eval(&GAL_B1, |a| (a.t2 + two * (T::one() - a.t * a.sin - a.cos)) / (two * a.t2 * a.t2));
    let ca2 = a.eval(&GAL_A2, |a| (two - a.t * a.sin - two * a.cos) / (a.t2 * a.t2));
    let cb2 = a.eval(&GAL_B2, |a| {
        (a.t2 * a.t + six * a.t + six * a.t * a.cos - c::<T>(12.0) * a.sin) / (six * a.t2 * a.t2 * a.t)
    });
    let cc = a.eval(&GAL_C, |a| {
        (c::<T>(12.0) * a.sin - a.t2 * a.t - c::<T>(3.0) * a.t2 * a.sin - c::<T>(12.0) * a.t * a.cos)
            / (six * a.t2 * a.t2 * a.t)
    });
    let cd = a.eval(&GAL_D, |a| {
        (c::<T>(4.0) + a.t2 * (T::one() + a.cos) - c::<T>(4.0) * (a.t * a.sin + a.cos)) / (two * a.t2 * a.t2 * a.t2)
    });
    let ce = cos_series_4(a);
    let cf = a.eval(&GAL_F, |a| (a.t2 * a.t + six * (a.sin - a.t)) / (six * a.t2 * a.t2 * a.t));

    let x03 = e_matrix(&theta, a) * nu;
    let x01 = (half_i + w * ca1 + ww * cb1) * -s;
    let x12 = se3_q_with(&nu, &theta, a);
    let x02 = se3_q_with(&rho, &theta, a)
        - (v * (s / six)
            + (w * ca2 + ww * cb2) * (v * s)
            + w * v * (w * s) * cc
            + ww * v * (w * s) * cd
            + v * s * (w * ce + ww * cf));
    (x01, x02, x12, x03)
}

/// The angle of the rotation part of an SGal(3) tangent.
fn angle<T: Real>(tau: &Tangent<T, 10>) -> (Vector3<T>, Angle<T>) {
    let theta: Vector3<T> = tau.fixed_rows::<3>(6).into();
    let a = Angle::of(&theta);
    (theta, a)
}

fn ljac_impl<T: Real>(tau: &Tangent<T, 10>) -> Jacobian<T, 10> {
    let (theta, a) = angle(tau);
    let j = so3_ljac_with(&theta, &a);
    let (x01, x02, x12, x03) = ljac_blocks(tau, &a);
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
    let (theta, a) = angle(tau);
    let (x01, x02, x12, x03) = ljac_blocks(tau, &a);
    let ji = so3_ljac_inv_with(&theta, &a);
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
        let a = Angle::of(&theta);
        let jl = so3_ljac_with(&theta, &a);
        Self { t: jl * rho + e_matrix(&theta, &a) * (nu * s), so3: SO3::exp(&theta), v: jl * nu, s }
    }
    fn log(&self) -> Tangent<T, 10> {
        let theta = self.so3.log();
        let a = Angle::of(&theta);
        let ji = so3_ljac_inv_with(&theta, &a);
        let nu = ji * self.v;
        let rho = ji * (self.t - e_matrix(&theta, &a) * (nu * self.s));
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

impl<T: Real> core::fmt::Display for SGal3<T> {
    /// `SGal3 { t: [x, y, z], q: [w, x, y, z], v: [x, y, z], s: s }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SGal3 { t: ")?;
        crate::fmt::list(f, self.t.as_slice())?;
        f.write_str(", q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", v: ")?;
        crate::fmt::list(f, self.v.as_slice())?;
        f.write_str(", s: ")?;
        core::fmt::Display::fmt(&self.s, f)?;
        f.write_str(" }")
    }
}
