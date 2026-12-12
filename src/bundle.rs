//! Bundles: products of groups (manif's `Bundle`), declared with the [`bundle!`](macro@crate::bundle) macro.
//!
//! A bundle's tangent is the concatenation of its members' tangents, and its Jacobians are block-diagonal.
//! It acts on the concatenation of its members' points.

/// Declares a struct that is the product of several Lie groups, and implements [`LieGroup`](crate::LieGroup)
/// and [`Manifold`](crate::Manifold) for it.
///
/// Give each member's type with its DOF and DIM:
///
/// ```
/// use lie_geometry::{bundle, LieGroup, Manifold, SE3, Rn};
/// bundle! {
///     /// A pose and a velocity.
///     pub struct PoseVel<T> {
///         pose: SE3<T> [6, 3],
///         vel: Rn<T, 3> [3, 3],
///     }
/// }
/// let x = PoseVel::<f64>::identity();
/// let y = x.plus(&nalgebra::SVector::<f64, 9>::repeat(0.1));
/// assert!((y.minus(&x) - nalgebra::SVector::<f64, 9>::repeat(0.1)).norm() < 1e-12);
/// ```
///
/// The bundle's matrix representation is block-diagonal and dynamic (`DMatrix`).
#[macro_export]
macro_rules! bundle {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<T> {
            $( $field:ident : $ty:ty [ $dof:literal , $dim:literal ] ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        $vis struct $name<T: $crate::Real> {
            $( pub $field: $ty, )+
        }

        impl<T: $crate::Real> $crate::LieGroup<{ 0 $(+ $dof)+ }, { 0 $(+ $dim)+ }> for $name<T> {
            type Scalar = T;
            type Matrix = nalgebra::DMatrix<T>;

            fn identity() -> Self {
                Self { $( $field: <$ty as $crate::LieGroup<$dof, $dim>>::identity(), )+ }
            }
            fn inverse(&self) -> Self {
                Self { $( $field: $crate::LieGroup::<$dof, $dim>::inverse(&self.$field), )+ }
            }
            fn compose(&self, o: &Self) -> Self {
                Self { $( $field: $crate::LieGroup::<$dof, $dim>::compose(&self.$field, &o.$field), )+ }
            }
            fn act(&self, p: &nalgebra::SVector<T, { 0 $(+ $dim)+ }>) -> nalgebra::SVector<T, { 0 $(+ $dim)+ }> {
                let mut out = nalgebra::SVector::<T, { 0 $(+ $dim)+ }>::zeros();
                let mut i = 0usize;
                $(
                    let pi: nalgebra::SVector<T, $dim> = p.fixed_rows::<$dim>(i).into();
                    out.fixed_rows_mut::<$dim>(i).copy_from(&$crate::LieGroup::<$dof, $dim>::act(&self.$field, &pi));
                    i += $dim;
                )+
                let _ = i;
                out
            }
            fn act_jac(
                &self,
                p: &nalgebra::SVector<T, { 0 $(+ $dim)+ }>,
            ) -> (
                nalgebra::SVector<T, { 0 $(+ $dim)+ }>,
                nalgebra::SMatrix<T, { 0 $(+ $dim)+ }, { 0 $(+ $dof)+ }>,
                nalgebra::SMatrix<T, { 0 $(+ $dim)+ }, { 0 $(+ $dim)+ }>,
            ) {
                let mut out = nalgebra::SVector::<T, { 0 $(+ $dim)+ }>::zeros();
                let mut jx = nalgebra::SMatrix::<T, { 0 $(+ $dim)+ }, { 0 $(+ $dof)+ }>::zeros();
                let mut jp = nalgebra::SMatrix::<T, { 0 $(+ $dim)+ }, { 0 $(+ $dim)+ }>::zeros();
                let (mut i, mut k) = (0usize, 0usize);
                $(
                    let pi: nalgebra::SVector<T, $dim> = p.fixed_rows::<$dim>(i).into();
                    let (o, a, b) = $crate::LieGroup::<$dof, $dim>::act_jac(&self.$field, &pi);
                    out.fixed_rows_mut::<$dim>(i).copy_from(&o);
                    jx.fixed_view_mut::<$dim, $dof>(i, k).copy_from(&a);
                    jp.fixed_view_mut::<$dim, $dim>(i, i).copy_from(&b);
                    i += $dim;
                    k += $dof;
                )+
                let _ = (i, k);
                (out, jx, jp)
            }
            fn exp(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> Self {
                let mut k = 0usize;
                $(
                    let $field = <$ty as $crate::LieGroup<$dof, $dim>>::exp(&tau.fixed_rows::<$dof>(k).into());
                    k += $dof;
                )+
                let _ = k;
                Self { $( $field, )+ }
            }
            fn log(&self) -> $crate::Tangent<T, { 0 $(+ $dof)+ }> {
                let mut out = $crate::Tangent::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut k = 0usize;
                $(
                    out.fixed_rows_mut::<$dof>(k).copy_from(&$crate::LieGroup::<$dof, $dim>::log(&self.$field));
                    k += $dof;
                )+
                let _ = k;
                out
            }
            fn adj(&self) -> $crate::Jacobian<T, { 0 $(+ $dof)+ }> {
                let mut m = $crate::Jacobian::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut k = 0usize;
                $(
                    m.fixed_view_mut::<$dof, $dof>(k, k).copy_from(&$crate::LieGroup::<$dof, $dim>::adj(&self.$field));
                    k += $dof;
                )+
                let _ = k;
                m
            }
            fn rjac(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> $crate::Jacobian<T, { 0 $(+ $dof)+ }> {
                $crate::bundle!(@blockdiag T, tau, rjac, $( $ty [$dof, $dim] ),+)
            }
            fn rjac_inv(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> $crate::Jacobian<T, { 0 $(+ $dof)+ }> {
                $crate::bundle!(@blockdiag T, tau, rjac_inv, $( $ty [$dof, $dim] ),+)
            }
            fn small_adj(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> $crate::Jacobian<T, { 0 $(+ $dof)+ }> {
                $crate::bundle!(@blockdiag T, tau, small_adj, $( $ty [$dof, $dim] ),+)
            }
            fn hat(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> nalgebra::DMatrix<T> {
                let mut parts = Vec::new();
                let mut k = 0usize;
                $(
                    parts.push($crate::bundle::to_dmatrix(&<$ty as $crate::LieGroup<$dof, $dim>>::hat(
                        &tau.fixed_rows::<$dof>(k).into())));
                    k += $dof;
                )+
                let _ = k;
                $crate::bundle::block_diag(&parts)
            }
            fn vee(m: &nalgebra::DMatrix<T>) -> $crate::Tangent<T, { 0 $(+ $dof)+ }> {
                let mut out = $crate::Tangent::<T, { 0 $(+ $dof)+ }>::zeros();
                let (mut r, mut k) = (0usize, 0usize);
                $(
                    let id = <$ty as $crate::LieGroup<$dof, $dim>>::identity();
                    let mut blk = $crate::LieGroup::<$dof, $dim>::to_matrix(&id);
                    let s = $crate::bundle::to_dmatrix(&blk).nrows();
                    $crate::bundle::from_dmatrix(&mut blk, &m.view((r, r), (s, s)).into_owned());
                    out.fixed_rows_mut::<$dof>(k).copy_from(&<$ty as $crate::LieGroup<$dof, $dim>>::vee(&blk));
                    r += s;
                    k += $dof;
                )+
                let _ = (r, k);
                out
            }
            fn to_matrix(&self) -> nalgebra::DMatrix<T> {
                $crate::bundle::block_diag(&[
                    $( $crate::bundle::to_dmatrix(&$crate::LieGroup::<$dof, $dim>::to_matrix(&self.$field)), )+
                ])
            }
            fn normalize(&mut self) {
                $( $crate::LieGroup::<$dof, $dim>::normalize(&mut self.$field); )+
            }
        }

        impl<T: $crate::Real> $crate::Manifold<{ 0 $(+ $dof)+ }> for $name<T> {
            type Scalar = T;
            fn plus(&self, d: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> Self {
                $crate::LieGroup::rplus(self, d)
            }
            fn minus(&self, o: &Self) -> $crate::Tangent<T, { 0 $(+ $dof)+ }> {
                $crate::LieGroup::rminus(self, o)
            }
            fn plus_jac(&self, d: &$crate::Tangent<T, { 0 $(+ $dof)+ }>)
                -> (Self, $crate::Jacobian<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>) {
                $crate::LieGroup::rplus_jac(self, d)
            }
            fn minus_jac(&self, o: &Self)
                -> ($crate::Tangent<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>) {
                $crate::LieGroup::rminus_jac(self, o)
            }
        }
    };

    (@blockdiag $t:ident, $tau:ident, $f:ident, $( $ty:ty [ $dof:literal, $dim:literal ] ),+) => {{
        let mut m = $crate::Jacobian::<$t, { 0 $(+ $dof)+ }>::zeros();
        let mut k = 0usize;
        $(
            m.fixed_view_mut::<$dof, $dof>(k, k)
                .copy_from(&<$ty as $crate::LieGroup<$dof, $dim>>::$f(&$tau.fixed_rows::<$dof>(k).into()));
            k += $dof;
        )+
        let _ = k;
        m
    }};
}

use nalgebra::{DMatrix, Dim, Matrix, RawStorage, RawStorageMut};

/// Copies any nalgebra matrix into a `DMatrix` (used by [`bundle!`](macro@crate::bundle)).
#[doc(hidden)]
pub fn to_dmatrix<T: crate::Real, R: Dim, C: Dim, S: RawStorage<T, R, C>>(m: &Matrix<T, R, C, S>) -> DMatrix<T> {
    DMatrix::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

/// Copies a `DMatrix` into a matrix of the same shape (used by [`bundle!`](macro@crate::bundle)).
#[doc(hidden)]
pub fn from_dmatrix<T: crate::Real, R: Dim, C: Dim, S: RawStorageMut<T, R, C>>(dst: &mut Matrix<T, R, C, S>, src: &DMatrix<T>) {
    for i in 0..dst.nrows() {
        for j in 0..dst.ncols() {
            dst[(i, j)] = src[(i, j)];
        }
    }
}

/// The block-diagonal matrix of `blocks` (used by [`bundle!`](macro@crate::bundle)).
#[doc(hidden)]
pub fn block_diag<T: crate::Real>(blocks: &[DMatrix<T>]) -> DMatrix<T> {
    let n: usize = blocks.iter().map(|b| b.nrows()).sum();
    let mut m = DMatrix::zeros(n, n);
    let mut r = 0;
    for b in blocks {
        m.view_mut((r, r), (b.nrows(), b.ncols())).copy_from(b);
        r += b.nrows();
    }
    m
}
