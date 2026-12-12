# lie-geometry

Lie groups and manifolds for state estimation, in pure Rust on [nalgebra](https://nalgebra.rs). The
conventions follow Solà et al., "[A micro Lie theory for state estimation in
robotics](https://arxiv.org/abs/1812.01537)".

| Type | Group | DOF | Acts on | Tangent layout |
| --- | --- | --- | --- | --- |
| `Rn<T, N>` | Rⁿ | N | Rⁿ | vector |
| `SO2<T>` | SO(2) | 1 | R² | θ |
| `SE2<T>` | SE(2) | 3 | R² | [ρx, ρy, θ] |
| `SO3<T>` | SO(3) | 3 | R³ | θ (rotation vector) |
| `SE3<T>` | SE(3) | 6 | R³ | [ρ; θ] |
| `SE23<T>` | SE₂(3), extended pose | 9 | R³ | [ρ; θ; ν] |
| `SGal3<T>` | SGal(3), Galilean | 10 | R³ (and events) | [ρ; ν; θ; s] |
| `Sim3<T>` | Sim(3), similarity | 7 | R³ | [ρ; θ; σ], scale e^σ |
| `SL3<T>` | SL(3), homographies | 8 | R³ (and image points) | affine then projective, see below |
| `SEK3<T, K, 3 + 3K>` | SE_k(3) | 3 + 3K | R³ | [θ; ρ₁; …; ρ_K] |
| `TwoFrame<T, K, L, 3 + 3(K + L)>` | two-frame group | 3 + 3(K + L) | R³ | [θ; ρ for each x; ρ for each y] |
| `TwoFrame2<T, K, L, 1 + 2(K + L)>` | planar two-frame group (`SEK2` = SE_k(2)) | 1 + 2(K + L) | R² | [θ; ρ for each x; ρ for each y] |
| `Sim2<T>` | Sim(2) | 4 | R² | [ρx, ρy, θ, σ] |
| `SOT3<T>` | SO(3) × R⁺, scaled rotation | 4 | R³ | [θ; σ] |
| `Intrinsics<T>` | camera intrinsics (IN) | 4 | R² (normalized → pixels) | [ρx, ρy, σx, σy] |
| `Aff2<T>` | Aff⁺(2), planar affine | 6 | R² | [ρx, ρy, θ, σ, stretch, shear] |
| `TangentGroup<G, N, D, 2N>` | G ⋉ 𝔤, tangent group | 2N | as G | [ξ; β] |
| `bundle!` | products of groups | Σ | stacked | stacked |
| `manifold_bundle!` | products of manifolds, S² included | Σ | — | stacked |
| `S2<T>` | S², unit vectors | 2 | — | B(p)ᵀ log_p |

S² is not a Lie group (no continuous group product exists on the sphere), so it implements `Manifold`
(⊕, ⊖ and their Jacobians) but not `LieGroup`. Its retraction is the sphere's exponential map in a local tangent
basis, as in GTSAM's `Unit3`.

## Use

```rust
use lie_geometry::prelude::*;
use nalgebra::{SVector, Vector3};

let x = SE3::<f64>::exp(&SVector::from([0.1, 0.2, 0.3, 0.01, -0.02, 0.5]));
let tau = SVector::from([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]);

let y = x + tau;                               // right plus, X · Exp(τ)
let (y, j_y_x, j_y_tau) = x.rplus_jac(&tau);   // with both Jacobians
let p = y * Vector3::new(1.0, 0.0, 0.0);       // action on a point
let (d, j_d_y, j_d_x) = y.rminus_jac(&x);      // Log(X⁻¹ Y) and its Jacobians
```

Every group has `identity`, `inverse`, `compose`, `act`, `exp`, `log`, `adj`, `rplus`/`lplus`, `rminus`/`lminus`,
`between`, `interpolate`, `hat`/`vee`, `to_matrix`, `small_adj`/`bracket`, the right and left Jacobians and their
inverses (`rjac`, `ljac`, `rjac_inv`, `ljac_inv`), and a `*_jac` variant of each operation that returns the result
followed by one Jacobian per argument. The operators are `*` (compose, act), `+` (right plus) and `-` (right minus).

Every type also has:

- `Default` (the identity).
- `Display`, which honors precision, as in `{:.3}`.
- `cast::<U>()` to another scalar type, and the `CastScalar` trait for generic code (it is how
  `TangentGroup::cast` reaches G).
- `approx::AbsDiffEq`, with a ≈ b when ‖a ⊖ b‖ ≤ ε, so q and −q compare equal.
- Conversions to and from nalgebra: `UnitQuaternion` and `Rotation3` for `SO3`, `UnitComplex` and `Rotation2` for
  `SO2`, `Isometry3` for `SE3`, `Isometry2` for `SE2`.

`algorithms` has the bi-invariant mean, slerp and the cumulative cubic B-spline. `cubic_bspline_jac` also returns
the spline's body-frame velocity and acceleration, and the Jacobians of the value, velocity and acceleration
with respect to the four control points.

Products of groups (the macro needs no nalgebra dependency in the calling crate):

```rust
use lie_geometry::{bundle, Rn, SE3};

bundle! {
    /// Pose, velocity and IMU biases.
    pub struct ImuState<T> {
        pose: SE3<T> [6, 3],
        vel: Rn<T, 3> [3, 3],
        bias: Rn<T, 6> [6, 6],
    }
}
```

The tangent group pairs any group G with an element of its own Lie algebra, with the product
(X₁, b₁)(X₂, b₂) = (X₁X₂, b₁ + Ad_{X₁} b₂). It is the symmetry used by equivariant filters for inertial navigation
with IMU biases (Fornasier et al.), where the bias transforms by the adjoint instead of sitting in a separate Rⁿ block.
`TSO3`, `TSE3`, `TSE23` (SE₂(3) ⋉ 𝔰𝔢₂(3), 18 DOF) and `TSGal3` (SGal(3) ⋉ 𝔤𝔞𝔩(3), 20 DOF) name the common cases. For
any other group, write the DOF twice, as in `TangentGroup<SE2<f64>, 3, 2, 6>`, because stable Rust cannot compute 2N
in a type:

```rust
use lie_geometry::prelude::*;
use nalgebra::SVector;

let x = TSE23::<f64>::new(SE23::identity(), SVector::from([0.01; 9]));   // pose and bias
let y = x + SVector::<f64, 18>::repeat(0.1);
let (d, j_d_y, j_d_x) = y.rminus_jac(&x);
```

`SEK3` is SO(3) acting on K vectors that all rotate with it. Use it for InEKF SLAM with landmarks, or for
contact points on legged robots. SE(3) and SE₂(3) are K = 1 and K = 2 with a different tangent order. `TwoFrame`
(Barrau and Bonnabel, IEEE TAC 2022, Eq. 10) adds L vectors in the body frame, such as IMU biases, which the right factor rotates:
(R₁, x, y)(R₂, x′, y′) = (R₁R₂, x + R₁x′, R₂ᵀy + y′). It is isomorphic to SE_{K+L}(3) through y ↦ Ry, so the
two share Exp, Log and the Jacobians; it differs in the stored state and the error that state induces. Both take
their DOF as an extra parameter, as the tangent group does. `TwoFrame2` is the planar version over SO(2), and
`SEK2<T, K, 1 + 2K>` is its case with no body-frame vectors, SE_k(2).

`manifold_bundle!` is `bundle!` for members that are only manifolds, such as a gravity direction on S² next to a pose:

```rust
use lie_geometry::{manifold_bundle, Rn, SE3, S2};

manifold_bundle! {
    pub struct LioState<T> {
        pose: SE3<T> [6],
        vel: Rn<T, 3> [3],
        gravity: S2<T> [2],
    }
}
```

## Conventions

- **Tangents are plain `SVector<T, DOF>`**, with the translation part first for SE(3).
- **Jacobians are right Jacobians.** Inputs and outputs are perturbed on the right, X ⊕ δ = X · Exp(δ).
- **Generic scalar.** Everything is generic over `T: nalgebra::RealField + Copy`, so `f32`, `f64`, and dual
  numbers work.
- **Accurate near zero.** Every θ-dependent coefficient, such as (θ − sin θ)/θ³, is evaluated from its Taylor
  series in θ² for small θ and from its closed form above a threshold. Closed forms on their own lose precision
  to cancellation near zero, badly so for the SGal(3) Jacobian, which divides by θ⁶. The threshold is set for
  each coefficient where its closed form comes within about 10 ulp of the exact value: θ = 0.5 for the
  low-order coefficients, 1.0 for those that divide by θ⁴, and 1.5 for those that divide by θ⁵ or θ⁶. This keeps
  `f32` accurate too. [`tools/series.py`](tools/series.py) generates the series with exact rational arithmetic
  and, with `--check`, measures the closed forms' errors.

Notes:

- Exp and Log of Sim(3) are closed forms. Their coefficients depend on both σ and θ. They are summed from a
  series for σ² + θ² < 1 and taken from closed forms elsewhere.
- Sim(2)'s Exp and Log use the same coefficients: in complex form t = φ(σ + iθ) ρ. Its Jacobians are closed forms
  too, Jl = [[φ(z), ψ(z) B], [0, I]] with ψ(z) = (φ(z) − 1)/z summed from its series for |z| < 1. The intrinsics
  group is two copies of the affine group of the line, with closed forms throughout. SOT(3)'s blocks are SO(3)'s,
  and `TwoFrame2`'s are SE(2)'s.
- `series.py --check` also measures these switches. At |z| = 1 the worst closed-form errors are 2.1e-15 for
  Sim(3)'s c coefficient, the limiting one, and 6.5e-16 for Sim(2)'s ψ(z).
- Sim(3)'s Jacobians, SL(3)'s and Aff(2)'s Exp, Log and Jacobians, and the off-diagonal block of the tangent group's Jacobian
  have no practical closed form. They are evaluated as the matrix functions φ(±ad_τ), with φ(A) = (e^A − I)/A, by
  scaling and squaring. Near zero this evaluates the Taylor series directly, so it is accurate there too. The
  tangent group's diagonal blocks are G's own closed forms.
- SL(3)'s tangent is hat(τ) = [[τ₃ + τ₄, τ₅ − τ₂, τ₀], [τ₅ + τ₂, τ₃ − τ₄, τ₁], [τ₆, τ₇, −2τ₃]]. τ₀, τ₁ are translation,
  τ₂ rotation, τ₃ scale, τ₄ stretch, τ₅ shear and τ₆, τ₇ the projective part. `act` is the linear action on R³;
  `transform_point` and `transform_point_jac` are the homography on image points. Exp is not surjective onto
  SL(3): Log is NaN for elements with eigenvalues on the negative real axis. `SL3::from_matrix` rescales any
  invertible matrix to unit determinant.
- Aff(2)'s tangent is hat(τ) = [[σ + a, h − θ, ρx], [h + θ, σ − a, ρy], [0, 0, 0]], so SE(2) and Sim(2) tangents
  are its first three and four coordinates. Like SL(3), its Log is NaN when A has an eigenvalue on the negative
  real axis.
- The intrinsics group acts on normalized image coordinates: (x, y) ↦ (fx x + cx, fy y + cy). It has no skew.
- The tangent group's `act` is G's action through X. Its matrix form is block-diagonal: G's matrix next to
  [[Ad_X, b], [0, 1]].

- SGal(3)'s `act` on a 3D point is p ↦ R p + t, with time dropped. It is not a group action. Use
  `act_event` for the action on (p, t) events.
- `Rn`, bundles, `SEK3`, `TwoFrame`, `TwoFrame2` and the tangent group use a dynamic `DMatrix` for their matrix form, because N + 1 is not a
  stable const generic.

## Tests

`cargo test` checks each group as follows:

- Every Jacobian of every operation against central finite differences, at tangent magnitudes from 1e-9 to 2.9
  rad, which covers both sides of every series/closed-form switch.
- Each coefficient's series against its closed form at the switch, and in `f32` against `f64`. For Sim(3)
  this covers the whole circle σ² + θ² = 1, plus W against quadrature; Sim(2)'s closed-form Jacobians are
  checked against φ(ad_τ) on both sides of their switch.
- The matrix functions e^A, φ(A), Dφ(A)[B] and log against their definitions.
- The group axioms.
- `Exp = expm(hat)`, `Ad = X hat X⁻¹` and `ad = [hat, hat]` on the matrix representation.
- `Jl = Ad Jr` and round trips.

It also checks logs near θ = π, S² near its basis switch, B-spline derivatives and Jacobians and the bi-invariant
mean on every group, `f32` against `f64` for the groups computed by scaling and squaring, conversions, casts and,
with `--features serde`, serialization.

## Features

- `std` (default): the standard library. Without it the crate is `no_std` but still needs `alloc` (for the
  dynamic matrices of `Rn` and bundles). Enable `libm` for the floating-point functions.
- `rand` (default): `LieGroup::random` and the helpers in `lie_geometry::random`.
- `serde`: `Serialize` and `Deserialize`. Deserializing `SO2`, `SO3` and `S2` normalizes the stored value and
  rejects zero. `SL3` is rescaled to unit determinant and a singular matrix is rejected. A scale (`Sim3`, `Sim2`,
  `SOT3`) or focal length (`Intrinsics`) that is not positive is rejected, as is an `Aff2` with det A ≤ 0.

## License

MIT. See [LICENSE](LICENSE).
