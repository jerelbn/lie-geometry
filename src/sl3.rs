//! SL(3): 3 × 3 real matrices with unit determinant, the group of planar homographies. Tangent = 8 DOF in the
//! basis below.
//!
//! The Lie algebra 𝔰𝔩(3) is the traceless 3 × 3 matrices. With τ = [τ₀ … τ₇],
//!
//! ```text
//!        ⎡ τ₃ + τ₄   τ₅ − τ₂   τ₀  ⎤
//! τ^  =  ⎢ τ₅ + τ₂   τ₃ − τ₄   τ₁  ⎥
//!        ⎣   τ₆        τ₇     −2τ₃ ⎦
//! ```
//!
//! τ₀, τ₁ are translation, τ₂ rotation, τ₃ isotropic scale, τ₄ stretch and τ₅ shear, which together generate
//! the affine homographies; τ₆, τ₇ are the projective part. The basis is orthogonal in the Frobenius inner
//! product but not normalized.
//!
//! SL(3) has no closed-form exponential. Exp is the matrix exponential and Log the principal matrix logarithm
//! (see the `linalg` module). Exp is not surjective: Log exists only for elements with no eigenvalue on
//! the negative real axis, and returns NaN for the others. The Jacobians are φ(±ad_τ).

use crate::linalg::{exp_phi, logm, phi};
use crate::scalar::{c, Real};
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{Matrix2, Matrix3, SMatrix, Vector2, Vector3};
use simba::scalar::SupersetOf;

/// An element of SL(3), stored as its matrix H with det H = 1.
///
/// [`act`](LieGroup::act) is the linear action p ↦ H p on R³. For planar homographies, use
/// [`transform_point`](Self::transform_point), the projective action on image points.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SL3<T: Real> {
    h: Matrix3<T>,
}

impl<T: Real> SL3<T> {
    /// From any invertible matrix, scaled by det(M)^(−1/3) to unit determinant. A homography is defined up to
    /// scale, so this keeps the homography that M represents. `None` if M is singular or not finite.
    pub fn from_matrix(m: &Matrix3<T>) -> Option<Self> {
        let d = m.determinant();
        if d == T::zero() || !d.is_finite() {
            return None;
        }
        Some(Self { h: m / d.cbrt() })
    }
    /// From a matrix that already has unit determinant.
    pub fn from_matrix_unchecked(h: Matrix3<T>) -> Self {
        Self { h }
    }
    pub fn matrix(&self) -> &Matrix3<T> {
        &self.h
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SL3<U> {
        let mut h = SL3 { h: self.h.map(nalgebra::convert) };
        h.normalize();
        h
    }
    /// The homography on image points: p ↦ π(H [p; 1]), with π(x, y, w) = (x/w, y/w).
    pub fn transform_point(&self, p: &Vector2<T>) -> Vector2<T> {
        let q = self.h * Vector3::new(p.x, p.y, T::one());
        Vector2::new(q.x / q.z, q.y / q.z)
    }
    /// The homography on an image point, and its Jacobians with respect to a right perturbation of the
    /// element and to the point.
    pub fn transform_point_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, 8>, Matrix2<T>) {
        let ph = Vector3::new(p.x, p.y, T::one());
        let q = self.h * ph;
        let iw = T::one() / q.z;
        let dpi = SMatrix::<T, 2, 3>::new(iw, T::zero(), -q.x * iw * iw, T::zero(), iw, -q.y * iw * iw);
        let dh = dpi * self.h;
        let mut jx = SMatrix::<T, 2, 8>::zeros();
        for i in 0..8 {
            jx.set_column(i, &(dh * (generator_matrix::<T>(i) * ph)));
        }
        (Vector2::new(q.x * iw, q.y * iw), jx, dh.fixed_view::<2, 2>(0, 0).into_owned())
    }
}

/// The i-th basis matrix Bᵢ = (eᵢ)^.
fn generator_matrix<T: Real>(i: usize) -> Matrix3<T> {
    let mut e = Tangent::<T, 8>::zeros();
    e[i] = T::one();
    hat8(&e)
}

fn hat8<T: Real>(t: &Tangent<T, 8>) -> Matrix3<T> {
    Matrix3::new(
        t[3] + t[4],
        t[5] - t[2],
        t[0],
        t[5] + t[2],
        t[3] - t[4],
        t[1],
        t[6],
        t[7],
        -(t[3] + t[3]),
    )
}

/// The coordinates of the projection of `m` onto 𝔰𝔩(3) (exact for a traceless `m`).
fn vee8<T: Real>(m: &Matrix3<T>) -> Tangent<T, 8> {
    let half = c::<T>(0.5);
    Tangent::<T, 8>::from_column_slice(&[
        m[(0, 2)],
        m[(1, 2)],
        (m[(1, 0)] - m[(0, 1)]) * half,
        (m[(0, 0)] + m[(1, 1)] - m[(2, 2)] * c(2.0)) / c(6.0),
        (m[(0, 0)] - m[(1, 1)]) * half,
        (m[(1, 0)] + m[(0, 1)]) * half,
        m[(2, 0)],
        m[(2, 1)],
    ])
}

impl<T: Real> LieGroup<8, 3> for SL3<T> {
    type Matrix = Matrix3<T>;

    fn identity() -> Self {
        Self { h: Matrix3::identity() }
    }
    fn inverse(&self) -> Self {
        Self { h: self.h.try_inverse().expect("SL3 matrix is singular") }
    }
    fn compose(&self, o: &Self) -> Self {
        Self { h: self.h * o.h }
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        self.h * p
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, 8>, Matrix3<T>) {
        let mut j = SMatrix::<T, 3, 8>::zeros();
        for i in 0..8 {
            j.set_column(i, &(self.h * (generator_matrix::<T>(i) * p)));
        }
        (self.h * p, j, self.h)
    }
    fn exp(tau: &Tangent<T, 8>) -> Self {
        Self { h: exp_phi(&hat8(tau)).0 }
    }
    fn log(&self) -> Tangent<T, 8> {
        vee8(&logm(&self.h))
    }
    /// Column i is (H Bᵢ H⁻¹)∨.
    fn adj(&self) -> Jacobian<T, 8> {
        let hi = self.inverse().h;
        let mut m = Jacobian::<T, 8>::zeros();
        for i in 0..8 {
            m.set_column(i, &vee8(&(self.h * generator_matrix::<T>(i) * hi)));
        }
        m
    }
    fn rjac(tau: &Tangent<T, 8>) -> Jacobian<T, 8> {
        phi(&-Self::small_adj(tau))
    }
    fn ljac(tau: &Tangent<T, 8>) -> Jacobian<T, 8> {
        phi(&Self::small_adj(tau))
    }
    /// Column i is [τ^, Bᵢ]∨.
    fn small_adj(tau: &Tangent<T, 8>) -> Jacobian<T, 8> {
        let a = hat8(tau);
        let mut m = Jacobian::<T, 8>::zeros();
        for i in 0..8 {
            let b = generator_matrix::<T>(i);
            m.set_column(i, &vee8(&(a * b - b * a)));
        }
        m
    }
    fn hat(tau: &Tangent<T, 8>) -> Matrix3<T> {
        hat8(tau)
    }
    fn vee(m: &Matrix3<T>) -> Tangent<T, 8> {
        vee8(m)
    }
    fn to_matrix(&self) -> Matrix3<T> {
        self.h
    }
    /// Rescales H to unit determinant.
    fn normalize(&mut self) {
        let d = self.h.determinant();
        self.h /= d.cbrt();
    }
}

impl_group_ops!(SL3, 8, 3);

impl<T: Real> core::fmt::Display for SL3<T> {
    /// `SL3 [[a, b, c], [d, e, f], [g, h, i]]`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SL3 [")?;
        for i in 0..3 {
            if i > 0 {
                f.write_str(", ")?;
            }
            let row = [self.h[(i, 0)], self.h[(i, 1)], self.h[(i, 2)]];
            crate::fmt::list(f, &row)?;
        }
        f.write_str("]")
    }
}
