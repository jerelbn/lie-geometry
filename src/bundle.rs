//! Bundles: products of groups, declared with the [`bundle!`](macro@crate::bundle) macro.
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
/// let d = lie_geometry::Tangent::<f64, 9>::repeat(0.1);
/// let y = x.plus(&d);
/// assert!((y.minus(&x) - d).norm() < 1e-12);
/// ```
///
/// The generated code reaches nalgebra, approx and rand through this crate, so the calling crate does not need
/// to depend on them. The bundle's matrix representation is block-diagonal and dynamic (`DMatrix`). With the `rand` feature,
/// `random` samples each member with its own sampler (uniform rotations, for example). The macro also
/// implements `Default` (the identity) and `approx::AbsDiffEq`. Attributes on the struct, such as
/// `#[derive(serde::Serialize)]`, are passed through.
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
            type Matrix = $crate::__nalgebra::DMatrix<T>;

            fn identity() -> Self {
                Self { $( $field: <$ty as $crate::LieGroup<$dof, $dim>>::identity(), )+ }
            }
            fn inverse(&self) -> Self {
                Self { $( $field: $crate::LieGroup::<$dof, $dim>::inverse(&self.$field), )+ }
            }
            fn compose(&self, o: &Self) -> Self {
                Self { $( $field: $crate::LieGroup::<$dof, $dim>::compose(&self.$field, &o.$field), )+ }
            }
            fn act(&self, p: &$crate::__nalgebra::SVector<T, { 0 $(+ $dim)+ }>) -> $crate::__nalgebra::SVector<T, { 0 $(+ $dim)+ }> {
                let mut out = $crate::__nalgebra::SVector::<T, { 0 $(+ $dim)+ }>::zeros();
                let mut i = 0usize;
                $(
                    let pi: $crate::__nalgebra::SVector<T, $dim> = p.fixed_rows::<$dim>(i).into();
                    out.fixed_rows_mut::<$dim>(i).copy_from(&$crate::LieGroup::<$dof, $dim>::act(&self.$field, &pi));
                    i += $dim;
                )+
                let _ = i;
                out
            }
            fn act_jac(
                &self,
                p: &$crate::__nalgebra::SVector<T, { 0 $(+ $dim)+ }>,
            ) -> (
                $crate::__nalgebra::SVector<T, { 0 $(+ $dim)+ }>,
                $crate::__nalgebra::SMatrix<T, { 0 $(+ $dim)+ }, { 0 $(+ $dof)+ }>,
                $crate::__nalgebra::SMatrix<T, { 0 $(+ $dim)+ }, { 0 $(+ $dim)+ }>,
            ) {
                let mut out = $crate::__nalgebra::SVector::<T, { 0 $(+ $dim)+ }>::zeros();
                let mut jx = $crate::__nalgebra::SMatrix::<T, { 0 $(+ $dim)+ }, { 0 $(+ $dof)+ }>::zeros();
                let mut jp = $crate::__nalgebra::SMatrix::<T, { 0 $(+ $dim)+ }, { 0 $(+ $dim)+ }>::zeros();
                let (mut i, mut k) = (0usize, 0usize);
                $(
                    let pi: $crate::__nalgebra::SVector<T, $dim> = p.fixed_rows::<$dim>(i).into();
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
            fn hat(tau: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> $crate::__nalgebra::DMatrix<T> {
                let mut k = 0usize;
                let parts = [$(
                    {
                        let h = <$ty as $crate::LieGroup<$dof, $dim>>::hat(&tau.fixed_rows::<$dof>(k).into());
                        k += $dof;
                        $crate::bundle::to_dmatrix(&h)
                    },
                )+];
                let _ = k;
                $crate::bundle::block_diag(&parts)
            }
            fn vee(m: &$crate::__nalgebra::DMatrix<T>) -> $crate::Tangent<T, { 0 $(+ $dof)+ }> {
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
            fn to_matrix(&self) -> $crate::__nalgebra::DMatrix<T> {
                $crate::bundle::block_diag(&[
                    $( $crate::bundle::to_dmatrix(&$crate::LieGroup::<$dof, $dim>::to_matrix(&self.$field)), )+
                ])
            }
            fn normalize(&mut self) {
                $( $crate::LieGroup::<$dof, $dim>::normalize(&mut self.$field); )+
            }
            $crate::__bundle_random!($( $field : $ty [$dof, $dim] ),+);
        }

        impl<T: $crate::Real> Default for $name<T> {
            /// The identity.
            fn default() -> Self {
                $crate::LieGroup::identity()
            }
        }

        impl<T: $crate::Real> $crate::__approx::AbsDiffEq for $name<T> {
            type Epsilon = T;
            fn default_epsilon() -> T {
                <T as $crate::__approx::AbsDiffEq>::default_epsilon()
            }
            fn abs_diff_eq(&self, other: &Self, epsilon: T) -> bool {
                $crate::Manifold::<{ 0 $(+ $dof)+ }>::minus(self, other).norm() <= epsilon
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

/// Declares a struct that is the product of several manifolds, such as [`S2`](crate::S2) next to groups, and
/// implements [`Manifold`](crate::Manifold) for it.
///
/// Use it when a member is not a Lie group, so that [`bundle!`](macro@crate::bundle) does not apply: for example
/// a LiDAR-inertial state that keeps gravity as a direction on S². ⊕ and ⊖ act member by member, the tangent
/// is the concatenation of the members' tangents, and the Jacobians are block-diagonal. Give each member's type
/// with its DOF:
///
/// ```
/// use lie_geometry::{manifold_bundle, Manifold, Rn, SE3, S2};
/// manifold_bundle! {
///     /// Pose, velocity and gravity direction.
///     pub struct State<T> {
///         pose: SE3<T> [6],
///         vel: Rn<T, 3> [3],
///         gravity: S2<T> [2],
///     }
/// }
/// let x = State { pose: SE3::<f64>::default(), vel: Rn::default(), gravity: S2::new(nalgebra::Vector3::z()) };
/// let d = lie_geometry::Tangent::<f64, 11>::repeat(0.1);
/// assert!((x.plus(&d).minus(&x) - d).norm() < 1e-12);
/// ```
///
/// The macro also implements `approx::AbsDiffEq`; attributes on the struct are passed through.
#[macro_export]
macro_rules! manifold_bundle {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<T> {
            $( $field:ident : $ty:ty [ $dof:literal ] ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        $vis struct $name<T: $crate::Real> {
            $( pub $field: $ty, )+
        }

        impl<T: $crate::Real> $crate::Manifold<{ 0 $(+ $dof)+ }> for $name<T> {
            type Scalar = T;
            fn plus(&self, d: &$crate::Tangent<T, { 0 $(+ $dof)+ }>) -> Self {
                let mut k = 0usize;
                $(
                    let $field = $crate::Manifold::<$dof>::plus(&self.$field, &d.fixed_rows::<$dof>(k).into());
                    k += $dof;
                )+
                let _ = k;
                Self { $( $field, )+ }
            }
            fn minus(&self, o: &Self) -> $crate::Tangent<T, { 0 $(+ $dof)+ }> {
                let mut out = $crate::Tangent::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut k = 0usize;
                $(
                    out.fixed_rows_mut::<$dof>(k).copy_from(&$crate::Manifold::<$dof>::minus(&self.$field, &o.$field));
                    k += $dof;
                )+
                let _ = k;
                out
            }
            fn plus_jac(&self, d: &$crate::Tangent<T, { 0 $(+ $dof)+ }>)
                -> (Self, $crate::Jacobian<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>) {
                let mut jx = $crate::Jacobian::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut jd = $crate::Jacobian::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut k = 0usize;
                $(
                    let ($field, a, b) =
                        $crate::Manifold::<$dof>::plus_jac(&self.$field, &d.fixed_rows::<$dof>(k).into());
                    jx.fixed_view_mut::<$dof, $dof>(k, k).copy_from(&a);
                    jd.fixed_view_mut::<$dof, $dof>(k, k).copy_from(&b);
                    k += $dof;
                )+
                let _ = k;
                (Self { $( $field, )+ }, jx, jd)
            }
            fn minus_jac(&self, o: &Self)
                -> ($crate::Tangent<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>, $crate::Jacobian<T, { 0 $(+ $dof)+ }>) {
                let mut out = $crate::Tangent::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut ja = $crate::Jacobian::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut jb = $crate::Jacobian::<T, { 0 $(+ $dof)+ }>::zeros();
                let mut k = 0usize;
                $(
                    let (v, a, b) = $crate::Manifold::<$dof>::minus_jac(&self.$field, &o.$field);
                    out.fixed_rows_mut::<$dof>(k).copy_from(&v);
                    ja.fixed_view_mut::<$dof, $dof>(k, k).copy_from(&a);
                    jb.fixed_view_mut::<$dof, $dof>(k, k).copy_from(&b);
                    k += $dof;
                )+
                let _ = k;
                (out, ja, jb)
            }
        }

        impl<T: $crate::Real> $crate::__approx::AbsDiffEq for $name<T> {
            type Epsilon = T;
            fn default_epsilon() -> T {
                <T as $crate::__approx::AbsDiffEq>::default_epsilon()
            }
            fn abs_diff_eq(&self, other: &Self, epsilon: T) -> bool {
                $crate::Manifold::<{ 0 $(+ $dof)+ }>::minus(self, other).norm() <= epsilon
            }
        }
    };
}

/// `random` for a bundle: each member samples itself (used by [`bundle!`](macro@crate::bundle)).
#[cfg(feature = "rand")]
#[doc(hidden)]
#[macro_export]
macro_rules! __bundle_random {
    ($( $field:ident : $ty:ty [ $dof:literal, $dim:literal ] ),+) => {
        fn random<R: $crate::__rand::Rng + ?Sized>(rng: &mut R) -> Self {
            Self { $( $field: <$ty as $crate::LieGroup<$dof, $dim>>::random(rng), )+ }
        }
    };
}

/// Without the `rand` feature there is no `random` to implement.
#[cfg(not(feature = "rand"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __bundle_random {
    ($($t:tt)*) => {};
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
