//! Lie groups and manifolds for state estimation, in pure Rust, following Solà et al., "[A micro Lie theory
//! for state estimation in robotics](https://arxiv.org/abs/1812.01537)" (2018).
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
//! | [`Sim3`] | Sim(3) | 7 | R³ | [ρ; θ; σ], scale e^σ |
//! | [`SL3`] | SL(3), homographies | 8 | R³ (and image points) | see [`SL3`] |
//! | [`TangentGroup`] | G ⋉ 𝔤 ([`TSO3`], [`TSE3`], [`TSE23`], [`TSGal3`]) | 2 DOF(G) | as G | [ξ; β] |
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

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::type_complexity)] // (result, J, J) tuples are the API convention

extern crate alloc;

pub mod algorithms;
pub mod bundle;
#[cfg(feature = "rand")]
pub mod random;
mod fmt;
mod linalg;
mod rn;
mod s2;
pub mod scalar;
mod se2;
mod se23;
mod se3;
#[cfg(feature = "serde")]
mod serde_impl;
mod sgal3;
mod sim3;
mod sl3;
mod so2;
mod so3;
mod tangent_group;
pub mod traits;

pub use rn::{Rn, R1, R2, R3, R4, R5, R6, R7, R8, R9};
pub use s2::S2;
pub use scalar::{skew, Real};
pub use se2::SE2;
pub use se23::SE23;
pub use se3::SE3;
pub use sgal3::SGal3;
pub use sim3::Sim3;
pub use sl3::SL3;
pub use so2::SO2;
pub use so3::SO3;
pub use tangent_group::{TangentGroup, TSE23, TSE3, TSGal3, TSO3};
pub use traits::{DenseMatrix, Jacobian, LieGroup, Manifold, Tangent};

// Paths used by the `bundle!` macro in the caller's crate.
#[doc(hidden)]
pub use approx as __approx;
#[doc(hidden)]
pub use nalgebra as __nalgebra;
#[cfg(feature = "rand")]
#[doc(hidden)]
pub use rand as __rand;

/// `use lie_geometry::prelude::*;` brings in the traits and every type.
pub mod prelude {
    pub use crate::{
        bundle, Jacobian, LieGroup, Manifold, Rn, SGal3, Sim3, Tangent, TangentGroup, S2, SE2, SE23, SE3, SL3, SO2,
        SO3, TSE23, TSE3, TSGal3, TSO3,
    };
}
