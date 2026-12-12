//! Lie groups and manifolds for state estimation, in pure Rust, modeled on
//! [manif](https://github.com/artivis/manif).
//!
//! | Type | Group | DOF | Acts on | Tangent layout |
//! | --- | --- | --- | --- | --- |
//! | [`Rn<T, N>`] | Rⁿ | N | Rⁿ | vector |
//! | [`SO2`] | SO(2) | 1 | R² | θ |
//! | [`SE2`] | SE(2) | 3 | R² | [ρx, ρy, θ] |
//! | [`SO3`] | SO(3) | 3 | R³ | θ (rotation vector) |
//! | [`SE3`] | SE(3) | 6 | R³ | [ρ; θ] |
//! | [`SE23`] | SE₂(3) | 9 | R³ | [ρ; θ; ν] |
//! | [`SGal3`] | SGal(3) | 10 | R³ | [ρ; ν; θ; s] |
//! | [`bundle!`](macro@bundle) | products | Σ | stacked | stacked |
//! | [`S2`] | S² (manifold, not a group) | 2 | — | B(p)ᵀ log |
//!
//! ```
//! use lie_geometry::{LieGroup, Manifold, SE3};
//! use nalgebra::{SVector, Vector3};
//!
//! let x = SE3::<f64>::exp(&SVector::from([0.1, 0.2, 0.3, 0.01, -0.02, 0.5]));
//! let (y, j_x, j_tau) = x.rplus_jac(&SVector::from([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]));
//! let p = y * Vector3::new(1.0, 0.0, 0.0);
//! assert!((y.minus(&x) - SVector::from([0.0, 0.0, 0.1, 0.0, 0.0, 0.0])).norm() < 1e-12);
//! # let _ = (j_x, j_tau, p);
//! ```
//!
//! See [`traits`] for the conventions.

#![allow(clippy::type_complexity)] // (result, J, J) tuples are the API convention

pub mod algorithms;
pub mod bundle;
#[cfg(feature = "rand")]
pub mod random;
mod rn;
mod s2;
pub mod scalar;
mod se2;
mod se23;
mod se3;
mod sgal3;
mod so2;
mod so3;
pub mod traits;

pub use rn::{Rn, R1, R2, R3, R4, R5, R6, R7, R8, R9};
pub use s2::S2;
pub use scalar::{skew, Real};
pub use se2::SE2;
pub use se23::SE23;
pub use se3::SE3;
pub use sgal3::SGal3;
pub use so2::SO2;
pub use so3::SO3;
pub use traits::{Jacobian, LieGroup, Manifold, Tangent};

/// `use lie_geometry::prelude::*;` brings in the traits and every type.
pub mod prelude {
    pub use crate::{bundle, LieGroup, Manifold, Rn, SE2, SE23, SE3, SGal3, SO2, SO3, S2, Jacobian, Tangent};
}
