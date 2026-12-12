//! [`CastScalar`] for every type, so that generic code (the [`TangentGroup`]) can change scalar types. Each type
//! also has an inherent `cast::<U>()`, which these forward to.

use crate::traits::{CastScalar, Manifold};
use crate::*;
use simba::scalar::SupersetOf;

macro_rules! impl_cast {
    ($($ty:ident),+) => {$(
        impl<T: Real, U: Real + SupersetOf<T>> CastScalar<U> for $ty<T> {
            type Output = $ty<U>;
            fn cast_scalar(&self) -> $ty<U> {
                self.cast()
            }
        }
    )+};
}

impl_cast!(SO2, SE2, SO3, SE3, SE23, SGal3, Sim2, Sim3, SL3, SOT3, Intrinsics, Aff2, S2);

impl<T: Real, U: Real + SupersetOf<T>, const N: usize> CastScalar<U> for Rn<T, N> {
    type Output = Rn<U, N>;
    fn cast_scalar(&self) -> Rn<U, N> {
        self.cast()
    }
}

impl<T: Real, U: Real + SupersetOf<T>, const K: usize, const DOF: usize> CastScalar<U> for SEK3<T, K, DOF> {
    type Output = SEK3<U, K, DOF>;
    fn cast_scalar(&self) -> SEK3<U, K, DOF> {
        self.cast()
    }
}

impl<T: Real, U: Real + SupersetOf<T>, const K: usize, const L: usize, const DOF: usize> CastScalar<U>
    for TwoFrame<T, K, L, DOF>
{
    type Output = TwoFrame<U, K, L, DOF>;
    fn cast_scalar(&self) -> TwoFrame<U, K, L, DOF> {
        self.cast()
    }
}

impl<T: Real, U: Real + SupersetOf<T>, const K: usize, const L: usize, const DOF: usize> CastScalar<U>
    for TwoFrame2<T, K, L, DOF>
{
    type Output = TwoFrame2<U, K, L, DOF>;
    fn cast_scalar(&self) -> TwoFrame2<U, K, L, DOF> {
        self.cast()
    }
}

impl<G, U, const N: usize, const D: usize, const M: usize> CastScalar<U> for TangentGroup<G, N, D, M>
where
    G: Manifold<N> + CastScalar<U>,
    G::Output: Manifold<N, Scalar = U>,
    U: Real + SupersetOf<G::Scalar>,
{
    type Output = TangentGroup<G::Output, N, D, M>;
    fn cast_scalar(&self) -> Self::Output {
        self.cast()
    }
}
