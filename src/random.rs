//! Random sampling helpers (feature `rand`).

use crate::scalar::{c, Real};
use nalgebra::{SVector, UnitQuaternion, Quaternion};
use rand::RngExt;

/// A vector with coefficients uniform in [−1, 1].
pub fn uniform_vector<T: Real, R: rand::Rng + ?Sized, const N: usize>(rng: &mut R) -> SVector<T, N> {
    SVector::from_fn(|_, _| c(rng.random_range(-1.0..1.0)))
}

/// A uniformly distributed rotation (Shoemake's method).
pub fn uniform_quaternion<T: Real, R: rand::Rng + ?Sized>(rng: &mut R) -> UnitQuaternion<T> {
    let (u1, u2, u3): (T, T, T) = (c(rng.random()), c(rng.random()), c(rng.random()));
    let (a, b) = ((T::one() - u1).sqrt(), u1.sqrt());
    let (s2, c2) = (T::two_pi() * u2).sin_cos();
    let (s3, c3) = (T::two_pi() * u3).sin_cos();
    UnitQuaternion::new_normalize(Quaternion::new(b * c3, a * s2, a * c2, b * s3))
}

/// An angle uniform in [−π, π).
pub fn uniform_angle<T: Real, R: rand::Rng + ?Sized>(rng: &mut R) -> T {
    c(rng.random_range(-core::f64::consts::PI..core::f64::consts::PI))
}
