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
    let (u1, u2, u3): (f64, f64, f64) = (rng.random(), rng.random(), rng.random());
    let tau = core::f64::consts::TAU;
    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
    let q = Quaternion::new(
        c(b * (tau * u3).cos()),
        c(a * (tau * u2).sin()),
        c(a * (tau * u2).cos()),
        c(b * (tau * u3).sin()),
    );
    UnitQuaternion::new_normalize(q)
}

/// An angle uniform in [−π, π).
pub fn uniform_angle<T: Real, R: rand::Rng + ?Sized>(rng: &mut R) -> T {
    c(rng.random_range(-core::f64::consts::PI..core::f64::consts::PI))
}
