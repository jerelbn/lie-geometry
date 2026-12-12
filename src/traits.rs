//! The two core traits.
//!
//! * [`Manifold`]: anything with a DOF-dimensional retraction ⊕ and its inverse ⊖, with Jacobians. Every
//!   group implements it, and so does the non-group [`S2`](crate::S2).
//! * [`LieGroup`]: a matrix Lie group: `inverse`, `compose`, `act`, `exp`/`log`,
//!   `adj`, the right and left `plus`/`minus`, `between`, and the right and left Jacobians.
//!
//! Tangent vectors are plain `nalgebra::SVector<T, DOF>`, so they flow straight into solvers and generated
//! code. Each group documents its tangent layout (for example SE(3) is [ρ; θ], translation part first).
//!
//! Jacobians follow Solà et al., "A micro Lie theory for state estimation in robotics" (2018):
//! they are taken with respect to *right* (local) perturbations, X ⊕ δ = X·Exp(δ), on both the input and
//! the output. The `*_jac` methods return the result first and then one Jacobian per argument, in argument
//! order.

use crate::scalar::Real;
use core::fmt::Debug;
use nalgebra::{DMatrix, SMatrix, SVector};

/// A DOF-dimensional tangent vector.
pub type Tangent<T, const DOF: usize> = SVector<T, DOF>;
/// A DOF × DOF Jacobian between tangent spaces.
pub type Jacobian<T, const DOF: usize> = SMatrix<T, DOF, DOF>;

/// A matrix that converts to and from a dense `DMatrix`, so that generic code (the
/// [`TangentGroup`](crate::TangentGroup)) can assemble block matrices from any group's matrix representation.
pub trait DenseMatrix<T: Real>: Sized {
    fn to_dmatrix(&self) -> DMatrix<T>;
    /// From a matrix of the same shape.
    fn from_dmatrix(m: &DMatrix<T>) -> Self;
}

impl<T: Real, const R: usize, const C: usize> DenseMatrix<T> for SMatrix<T, R, C> {
    fn to_dmatrix(&self) -> DMatrix<T> {
        DMatrix::from_fn(R, C, |i, j| self[(i, j)])
    }
    fn from_dmatrix(m: &DMatrix<T>) -> Self {
        SMatrix::from_fn(|i, j| m[(i, j)])
    }
}

impl<T: Real> DenseMatrix<T> for DMatrix<T> {
    fn to_dmatrix(&self) -> DMatrix<T> {
        self.clone()
    }
    fn from_dmatrix(m: &DMatrix<T>) -> Self {
        m.clone()
    }
}

/// Conversion to another scalar type, such as `f32` from `f64`, for generic code. Every type implements it by
/// forwarding to its inherent `cast::<U>()`.
pub trait CastScalar<U: Real> {
    /// The same type with scalar `U`.
    type Output;
    fn cast_scalar(&self) -> Self::Output;
}

/// A smooth manifold with a retraction: `x.plus(δ)` and `y.minus(x)` with `x.plus(y.minus(x)) == y`.
pub trait Manifold<const DOF: usize>: Clone + Debug {
    type Scalar: Real;

    /// x ⊕ δ.
    fn plus(&self, delta: &Tangent<Self::Scalar, DOF>) -> Self;
    /// self ⊖ other: the δ with other ⊕ δ = self.
    fn minus(&self, other: &Self) -> Tangent<Self::Scalar, DOF>;
    /// x ⊕ δ, d(x ⊕ δ)/dx, d(x ⊕ δ)/dδ.
    fn plus_jac(
        &self,
        delta: &Tangent<Self::Scalar, DOF>,
    ) -> (Self, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>);
    /// self ⊖ other, d/dself, d/dother.
    fn minus_jac(
        &self,
        other: &Self,
    ) -> (Tangent<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>);

    /// Whether `self ⊖ other` is shorter than `tol`.
    fn is_approx(&self, other: &Self, tol: Self::Scalar) -> bool {
        self.minus(other).norm() < tol
    }
}

/// A Lie group with DOF degrees of freedom that acts on DIM-dimensional points.
///
/// Every Lie group is a [`Manifold`] whose ⊕ and ⊖ are the right plus and minus, and takes its `Scalar` from
/// it, so generic code can write `G::Scalar` with both traits in scope.
pub trait LieGroup<const DOF: usize, const DIM: usize>: Manifold<DOF> + Copy {
    /// The square matrix representation of the group and of its Lie algebra.
    type Matrix: Clone + Debug + DenseMatrix<Self::Scalar>;

    // ---- Required ----------------------------------------------------------------------------------

    fn identity() -> Self;
    fn inverse(&self) -> Self;
    /// self · other.
    fn compose(&self, other: &Self) -> Self;
    /// The action of the group on a point.
    fn act(&self, p: &SVector<Self::Scalar, DIM>) -> SVector<Self::Scalar, DIM>;
    /// self · p, d(self · p)/dself, d(self · p)/dp.
    fn act_jac(
        &self,
        p: &SVector<Self::Scalar, DIM>,
    ) -> (SVector<Self::Scalar, DIM>, SMatrix<Self::Scalar, DIM, DOF>, SMatrix<Self::Scalar, DIM, DIM>);
    /// Exp: tangent → group.
    fn exp(tau: &Tangent<Self::Scalar, DOF>) -> Self;
    /// Log: group → tangent.
    fn log(&self) -> Tangent<Self::Scalar, DOF>;
    /// The adjoint matrix Ad_X, with Exp(Ad_X τ) = X · Exp(τ) · X⁻¹.
    fn adj(&self) -> Jacobian<Self::Scalar, DOF>;
    /// The right Jacobian Jr(τ), with Exp(τ + δ) ≈ Exp(τ) · Exp(Jr(τ) δ).
    fn rjac(tau: &Tangent<Self::Scalar, DOF>) -> Jacobian<Self::Scalar, DOF>;
    /// The small adjoint ad_τ, the matrix of the Lie bracket [τ, ·].
    fn small_adj(tau: &Tangent<Self::Scalar, DOF>) -> Jacobian<Self::Scalar, DOF>;
    /// The Lie algebra element τ^ (DOF vector → matrix).
    fn hat(tau: &Tangent<Self::Scalar, DOF>) -> Self::Matrix;
    /// The inverse of [`hat`](Self::hat).
    fn vee(m: &Self::Matrix) -> Tangent<Self::Scalar, DOF>;
    /// The matrix representation of the element.
    fn to_matrix(&self) -> Self::Matrix;

    // ---- Provided: Jacobians -----------------------------------------------------------------------

    /// The left Jacobian Jl(τ) = Jr(−τ), with Exp(τ + δ) ≈ Exp(Jl(τ) δ) · Exp(τ).
    fn ljac(tau: &Tangent<Self::Scalar, DOF>) -> Jacobian<Self::Scalar, DOF> {
        Self::rjac(&-tau)
    }
    /// Jr(τ)⁻¹. Groups override this with a closed form; the default inverts Jr numerically.
    fn rjac_inv(tau: &Tangent<Self::Scalar, DOF>) -> Jacobian<Self::Scalar, DOF> {
        Self::rjac(tau).try_inverse().expect("singular right Jacobian")
    }
    /// Jl(τ)⁻¹ = Jr(−τ)⁻¹.
    fn ljac_inv(tau: &Tangent<Self::Scalar, DOF>) -> Jacobian<Self::Scalar, DOF> {
        Self::rjac_inv(&-tau)
    }

    // ---- Provided: operations with Jacobians -------------------------------------------------------

    /// X⁻¹ and dX⁻¹/dX = −Ad_X.
    fn inverse_jac(&self) -> (Self, Jacobian<Self::Scalar, DOF>) {
        (self.inverse(), -self.adj())
    }
    /// X·Y, d(XY)/dX = Ad_Y⁻¹, d(XY)/dY = I.
    fn compose_jac(&self, other: &Self) -> (Self, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        (self.compose(other), other.inverse().adj(), Jacobian::identity())
    }
    /// Exp(τ) and dExp(τ)/dτ = Jr(τ).
    fn exp_jac(tau: &Tangent<Self::Scalar, DOF>) -> (Self, Jacobian<Self::Scalar, DOF>) {
        (Self::exp(tau), Self::rjac(tau))
    }
    /// Log(X) and dLog(X)/dX = Jr(τ)⁻¹.
    fn log_jac(&self) -> (Tangent<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        let tau = self.log();
        let j = Self::rjac_inv(&tau);
        (tau, j)
    }
    /// Right plus X ⊕ τ = X · Exp(τ).
    fn rplus(&self, tau: &Tangent<Self::Scalar, DOF>) -> Self {
        self.compose(&Self::exp(tau))
    }
    /// X ⊕ τ, d/dX = Ad_{Exp(τ)}⁻¹, d/dτ = Jr(τ).
    fn rplus_jac(&self, tau: &Tangent<Self::Scalar, DOF>) -> (Self, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        let e = Self::exp(tau);
        (self.compose(&e), e.inverse().adj(), Self::rjac(tau))
    }
    /// Left plus τ ⊕ X = Exp(τ) · X.
    fn lplus(&self, tau: &Tangent<Self::Scalar, DOF>) -> Self {
        Self::exp(tau).compose(self)
    }
    /// τ ⊕ X, d/dX = I, d/dτ = Ad_X⁻¹ Jr(τ).
    fn lplus_jac(&self, tau: &Tangent<Self::Scalar, DOF>) -> (Self, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        (self.lplus(tau), Jacobian::identity(), self.inverse().adj() * Self::rjac(tau))
    }
    /// Right minus Y ⊖ X = Log(X⁻¹ · Y), with `self` = Y.
    fn rminus(&self, other: &Self) -> Tangent<Self::Scalar, DOF> {
        other.inverse().compose(self).log()
    }
    /// Y ⊖ X, d/dY = Jr⁻¹(τ), d/dX = −Jl⁻¹(τ).
    ///
    /// Jl⁻¹(τ) is computed as Jr⁻¹(τ) Ad_{Exp(τ)}⁻¹ with Exp(τ) = X⁻¹Y, which needs no second Jacobian.
    fn rminus_jac(&self, other: &Self) -> (Tangent<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        let d = other.inverse().compose(self);
        let tau = d.log();
        let jr_inv = Self::rjac_inv(&tau);
        let jl_inv = jr_inv * d.inverse().adj();
        (tau, jr_inv, -jl_inv)
    }
    /// Left minus Y ⊖ X = Log(Y · X⁻¹), with `self` = Y.
    fn lminus(&self, other: &Self) -> Tangent<Self::Scalar, DOF> {
        self.compose(&other.inverse()).log()
    }
    /// Log(Y X⁻¹), d/dY = Jr⁻¹(τ) Ad_X, d/dX = −Jr⁻¹(τ) Ad_X.
    fn lminus_jac(&self, other: &Self) -> (Tangent<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        let tau = self.lminus(other);
        let j = Self::rjac_inv(&tau) * other.adj();
        (tau, j, -j)
    }
    /// X⁻¹ · Y, with `self` = X.
    fn between(&self, other: &Self) -> Self {
        self.inverse().compose(other)
    }
    /// X⁻¹Y, d/dX = −Ad_{Y⁻¹X}, d/dY = I.
    fn between_jac(&self, other: &Self) -> (Self, Jacobian<Self::Scalar, DOF>, Jacobian<Self::Scalar, DOF>) {
        let d = self.between(other);
        (d, -d.inverse().adj(), Jacobian::identity())
    }

    // ---- Provided: tangent-space helpers ----------------------------------------------------------

    /// The Lie bracket [a, b] = ad_a b.
    fn bracket(a: &Tangent<Self::Scalar, DOF>, b: &Tangent<Self::Scalar, DOF>) -> Tangent<Self::Scalar, DOF> {
        Self::small_adj(a) * b
    }
    /// The i-th generator Eᵢ = (eᵢ)^.
    fn generator(i: usize) -> Self::Matrix {
        let mut e = Tangent::<Self::Scalar, DOF>::zeros();
        e[i] = crate::scalar::c(1.0);
        Self::hat(&e)
    }
    /// Geodesic interpolation X · Exp(t · (Y ⊖ X)), t ∈ [0, 1].
    fn interpolate(&self, other: &Self, t: Self::Scalar) -> Self {
        self.rplus(&(other.rminus(self) * t))
    }
    /// Re-projects the stored representation onto the group (unit quaternions, unit complex numbers).
    fn normalize(&mut self) {}

    /// A random element. The default is Exp of a tangent with coefficients uniform in [−1, 1]; the
    /// rotation groups override it to sample rotations uniformly.
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self::exp(&crate::random::uniform_vector(rng))
    }
}

/// Implements [`Manifold`] for a group as its right plus and minus, plus the `Mul` (compose and act),
/// `Add` (right plus) and `Sub` (right minus) operators, `Default` (the identity) and `approx::AbsDiffEq`.
///
/// `impl_group_ops!(SE3, 6, 3)` covers a type `SE3<T>`; a type with const parameters is written
/// `impl_group_ops!([const K: usize, const DOF: usize] SEK3<T, K, DOF>, DOF, 3)`.
macro_rules! impl_group_ops {
    ($ty:ident, $dof:expr, $dim:expr) => {
        $crate::traits::impl_group_ops!([] $ty<T>, $dof, $dim);
    };
    ([$($g:tt)*] $ty:ident<T $(, $p:ident)*>, $dof:expr, $dim:expr) => {
        $crate::traits::impl_manifold_extras!([$($g)*] $ty<T $(, $p)*>, $dof);
        impl<T: $crate::Real, $($g)*> Default for $ty<T $(, $p)*> {
            /// The identity.
            fn default() -> Self {
                $crate::LieGroup::identity()
            }
        }
        impl<T: $crate::Real, $($g)*> $crate::Manifold<{ $dof }> for $ty<T $(, $p)*> {
            type Scalar = T;
            fn plus(&self, delta: &$crate::Tangent<T, { $dof }>) -> Self {
                $crate::LieGroup::rplus(self, delta)
            }
            fn minus(&self, other: &Self) -> $crate::Tangent<T, { $dof }> {
                $crate::LieGroup::rminus(self, other)
            }
            fn plus_jac(
                &self,
                delta: &$crate::Tangent<T, { $dof }>,
            ) -> (Self, $crate::Jacobian<T, { $dof }>, $crate::Jacobian<T, { $dof }>) {
                $crate::LieGroup::rplus_jac(self, delta)
            }
            fn minus_jac(
                &self,
                other: &Self,
            ) -> ($crate::Tangent<T, { $dof }>, $crate::Jacobian<T, { $dof }>, $crate::Jacobian<T, { $dof }>) {
                $crate::LieGroup::rminus_jac(self, other)
            }
        }
        impl<T: $crate::Real, $($g)*> core::ops::Mul for $ty<T $(, $p)*> {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                $crate::LieGroup::compose(&self, &rhs)
            }
        }
        impl<T: $crate::Real, $($g)*> core::ops::Mul<nalgebra::SVector<T, { $dim }>> for $ty<T $(, $p)*> {
            type Output = nalgebra::SVector<T, { $dim }>;
            fn mul(self, p: nalgebra::SVector<T, { $dim }>) -> Self::Output {
                $crate::LieGroup::act(&self, &p)
            }
        }
        impl<T: $crate::Real, $($g)*> core::ops::Add<nalgebra::SVector<T, { $dof }>> for $ty<T $(, $p)*> {
            type Output = Self;
            fn add(self, tau: nalgebra::SVector<T, { $dof }>) -> Self {
                $crate::LieGroup::rplus(&self, &tau)
            }
        }
        impl<T: $crate::Real, $($g)*> core::ops::Sub for $ty<T $(, $p)*> {
            type Output = nalgebra::SVector<T, { $dof }>;
            fn sub(self, rhs: Self) -> Self::Output {
                $crate::LieGroup::rminus(&self, &rhs)
            }
        }
    };
}
pub(crate) use impl_group_ops;

/// Implements `approx::AbsDiffEq` for a manifold: two points are equal within ε when ‖a ⊖ b‖ ≤ ε. Unlike a
/// comparison of the stored coefficients, this treats q and −q as the same rotation.
macro_rules! impl_manifold_extras {
    ($ty:ident, $dof:expr) => {
        $crate::traits::impl_manifold_extras!([] $ty<T>, $dof);
    };
    ([$($g:tt)*] $ty:ident<T $(, $p:ident)*>, $dof:expr) => {
        impl<T: $crate::Real, $($g)*> approx::AbsDiffEq for $ty<T $(, $p)*> {
            type Epsilon = T;
            fn default_epsilon() -> T {
                <T as approx::AbsDiffEq>::default_epsilon()
            }
            fn abs_diff_eq(&self, other: &Self, epsilon: T) -> bool {
                $crate::Manifold::<{ $dof }>::minus(self, other).norm() <= epsilon
            }
        }
    };
}
pub(crate) use impl_manifold_extras;
