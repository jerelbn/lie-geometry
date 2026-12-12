//! SO(2): planar rotations, stored as a unit complex number. Tangent = [θ].

use simba::scalar::SupersetOf;
use crate::scalar::Real;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Complex, Matrix1, Matrix2, Rotation2, SMatrix, UnitComplex, Vector1, Vector2};

/// A planar rotation, cos θ + i sin θ.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SO2<T: Real> {
    re: T,
    im: T,
}

impl<T: Real> SO2<T> {
    pub fn from_angle(theta: T) -> Self {
        Self { re: theta.cos(), im: theta.sin() }
    }
    /// From cos θ and sin θ; normalizes.
    pub fn from_cos_sin(re: T, im: T) -> Self {
        let n = (re * re + im * im).sqrt();
        Self { re: re / n, im: im / n }
    }
    pub fn angle(&self) -> T {
        self.im.atan2(self.re)
    }
    pub fn cos(&self) -> T {
        self.re
    }
    pub fn sin(&self) -> T {
        self.im
    }
    pub fn rotation(&self) -> Matrix2<T> {
        Matrix2::new(self.re, -self.im, self.im, self.re)
    }
    /// The same rotation with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SO2<U> {
        SO2::from_cos_sin(nalgebra::convert(self.re), nalgebra::convert(self.im))
    }
}

impl<T: Real> LieGroup<1, 2> for SO2<T> {
    type Matrix = Matrix2<T>;

    fn identity() -> Self {
        Self { re: T::one(), im: T::zero() }
    }
    fn inverse(&self) -> Self {
        Self { re: self.re, im: -self.im }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        self.rotation() * p
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 1>, Matrix2<T>) {
        let r = self.rotation();
        (r * p, r * Vector2::new(-p.y, p.x), r)
    }
    fn exp(tau: &Tangent<T, 1>) -> Self {
        Self::from_angle(tau[0])
    }
    fn log(&self) -> Tangent<T, 1> {
        Vector1::new(self.angle())
    }
    fn adj(&self) -> Jacobian<T, 1> {
        Matrix1::identity()
    }
    fn rjac(_: &Tangent<T, 1>) -> Jacobian<T, 1> {
        Matrix1::identity()
    }
    fn rjac_inv(_: &Tangent<T, 1>) -> Jacobian<T, 1> {
        Matrix1::identity()
    }
    fn small_adj(_: &Tangent<T, 1>) -> Jacobian<T, 1> {
        Matrix1::zeros()
    }
    fn hat(tau: &Tangent<T, 1>) -> Matrix2<T> {
        Matrix2::new(T::zero(), -tau[0], tau[0], T::zero())
    }
    fn vee(m: &Matrix2<T>) -> Tangent<T, 1> {
        Vector1::new(m[(1, 0)])
    }
    fn to_matrix(&self) -> Matrix2<T> {
        self.rotation()
    }
    fn normalize(&mut self) {
        *self = Self::from_cos_sin(self.re, self.im);
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self::from_angle(crate::random::uniform_angle(rng))
    }
}

impl_group_ops!(SO2, 1, 2);

impl<T: Real> From<UnitComplex<T>> for SO2<T> {
    fn from(z: UnitComplex<T>) -> Self {
        Self { re: z.re, im: z.im }
    }
}
impl<T: Real> From<SO2<T>> for UnitComplex<T> {
    fn from(x: SO2<T>) -> Self {
        UnitComplex::new_unchecked(Complex::new(x.re, x.im))
    }
}
impl<T: Real> From<Rotation2<T>> for SO2<T> {
    fn from(r: Rotation2<T>) -> Self {
        Self::from_cos_sin(r[(0, 0)], r[(1, 0)])
    }
}
impl<T: Real> From<SO2<T>> for Rotation2<T> {
    fn from(x: SO2<T>) -> Self {
        Rotation2::from_matrix_unchecked(x.rotation())
    }
}

impl<T: Real> core::fmt::Display for SO2<T> {
    /// `SO2 { θ: θ }`, with θ ∈ (−π, π].
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SO2 { θ: ")?;
        core::fmt::Display::fmt(&self.angle(), f)?;
        f.write_str(" }")
    }
}
