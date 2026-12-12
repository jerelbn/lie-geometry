//! Rⁿ: the translation group. Tangent = the vector itself.

use simba::scalar::SupersetOf;
use crate::scalar::Real;
use crate::traits::{Jacobian, LieGroup, Manifold, Tangent};
use nalgebra::{DMatrix, SMatrix, SVector};

/// An element of the additive group Rⁿ.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct Rn<T: Real, const N: usize>(pub SVector<T, N>);

pub type R1<T> = Rn<T, 1>;
pub type R2<T> = Rn<T, 2>;
pub type R3<T> = Rn<T, 3>;
pub type R4<T> = Rn<T, 4>;
pub type R5<T> = Rn<T, 5>;
pub type R6<T> = Rn<T, 6>;
pub type R7<T> = Rn<T, 7>;
pub type R8<T> = Rn<T, 8>;
pub type R9<T> = Rn<T, 9>;

impl<T: Real, const N: usize> Rn<T, N> {
    pub fn new(v: SVector<T, N>) -> Self {
        Self(v)
    }
    pub fn vector(&self) -> &SVector<T, N> {
        &self.0
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> Rn<U, N> {
        Rn(self.0.map(nalgebra::convert))
    }
}

impl<T: Real, const N: usize> LieGroup<N, N> for Rn<T, N> {
    /// The (N+1) × (N+1) homogeneous matrix. Dynamic, because N + 1 cannot be a stable const generic.
    type Matrix = DMatrix<T>;

    fn identity() -> Self {
        Self(SVector::zeros())
    }
    fn inverse(&self) -> Self {
        Self(-self.0)
    }
    fn compose(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }
    fn act(&self, p: &SVector<T, N>) -> SVector<T, N> {
        self.0 + p
    }
    fn act_jac(&self, p: &SVector<T, N>) -> (SVector<T, N>, SMatrix<T, N, N>, SMatrix<T, N, N>) {
        (self.act(p), SMatrix::identity(), SMatrix::identity())
    }
    fn exp(tau: &Tangent<T, N>) -> Self {
        Self(*tau)
    }
    fn log(&self) -> Tangent<T, N> {
        self.0
    }
    fn adj(&self) -> Jacobian<T, N> {
        Jacobian::identity()
    }
    fn rjac(_: &Tangent<T, N>) -> Jacobian<T, N> {
        Jacobian::identity()
    }
    fn rjac_inv(_: &Tangent<T, N>) -> Jacobian<T, N> {
        Jacobian::identity()
    }
    fn small_adj(_: &Tangent<T, N>) -> Jacobian<T, N> {
        Jacobian::zeros()
    }
    fn hat(tau: &Tangent<T, N>) -> DMatrix<T> {
        let mut m = DMatrix::zeros(N + 1, N + 1);
        m.view_mut((0, N), (N, 1)).copy_from(tau);
        m
    }
    fn vee(m: &DMatrix<T>) -> Tangent<T, N> {
        SVector::from_fn(|i, _| m[(i, N)])
    }
    fn to_matrix(&self) -> DMatrix<T> {
        let mut m = DMatrix::identity(N + 1, N + 1);
        m.view_mut((0, N), (N, 1)).copy_from(&self.0);
        m
    }
}

impl<T: Real, const N: usize> Manifold<N> for Rn<T, N> {
    type Scalar = T;
    fn plus(&self, delta: &Tangent<T, N>) -> Self {
        Self(self.0 + delta)
    }
    fn minus(&self, other: &Self) -> Tangent<T, N> {
        self.0 - other.0
    }
    fn plus_jac(&self, delta: &Tangent<T, N>) -> (Self, Jacobian<T, N>, Jacobian<T, N>) {
        (self.plus(delta), Jacobian::identity(), Jacobian::identity())
    }
    fn minus_jac(&self, other: &Self) -> (Tangent<T, N>, Jacobian<T, N>, Jacobian<T, N>) {
        (self.minus(other), Jacobian::identity(), -Jacobian::<T, N>::identity())
    }
}

impl<T: Real, const N: usize> core::ops::Mul for Rn<T, N> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.compose(&rhs)
    }
}
impl<T: Real, const N: usize> core::ops::Mul<SVector<T, N>> for Rn<T, N> {
    type Output = SVector<T, N>;
    /// The action of a translation on a point, p ↦ p + t.
    fn mul(self, p: SVector<T, N>) -> SVector<T, N> {
        self.act(&p)
    }
}
impl<T: Real, const N: usize> core::ops::Add<SVector<T, N>> for Rn<T, N> {
    type Output = Self;
    fn add(self, tau: SVector<T, N>) -> Self {
        Self(self.0 + tau)
    }
}
impl<T: Real, const N: usize> core::ops::Sub for Rn<T, N> {
    type Output = SVector<T, N>;
    fn sub(self, rhs: Self) -> SVector<T, N> {
        self.0 - rhs.0
    }
}

impl<T: Real, const N: usize> Default for Rn<T, N> {
    /// The identity (zero).
    fn default() -> Self {
        Self(SVector::zeros())
    }
}

impl<T: Real, const N: usize> approx::AbsDiffEq for Rn<T, N> {
    type Epsilon = T;
    fn default_epsilon() -> T {
        <T as approx::AbsDiffEq>::default_epsilon()
    }
    fn abs_diff_eq(&self, other: &Self, epsilon: T) -> bool {
        (self.0 - other.0).norm() <= epsilon
    }
}

impl<T: Real, const N: usize> core::fmt::Display for Rn<T, N> {
    /// `Rn [x, y, …]`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Rn ")?;
        crate::fmt::list(f, self.0.as_slice())
    }
}
