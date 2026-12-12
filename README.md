# lie-geometry

Lie groups and manifolds for state estimation, in pure Rust on [nalgebra](https://nalgebra.org). The API and
conventions follow [manif](https://github.com/artivis/manif) and Solà et al., "[A micro Lie theory for state
estimation in robotics](https://arxiv.org/abs/1812.01537)".

| Type | Group | DOF | Acts on | Tangent layout |
| --- | --- | --- | --- | --- |
| `Rn<T, N>` | Rⁿ | N | Rⁿ | vector |
| `SO2<T>` | SO(2) | 1 | R² | θ |
| `SE2<T>` | SE(2) | 3 | R² | [ρx, ρy, θ] |
| `SO3<T>` | SO(3) | 3 | R³ | θ (rotation vector) |
| `SE3<T>` | SE(3) | 6 | R³ | [ρ; θ] |
| `SE23<T>` | SE₂(3), extended pose | 9 | R³ | [ρ; θ; ν] |
| `SGal3<T>` | SGal(3), Galilean | 10 | R³ (and events) | [ρ; ν; θ; s] |
| `bundle!` | products of the above | Σ | stacked | stacked |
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

Products of groups:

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

## Conventions

- **Tangents are plain `SVector<T, DOF>`**, laid out as in manif (translation part first for SE(3)).
- **Jacobians are right Jacobians.** Inputs and outputs are perturbed on the right, X ⊕ δ = X · Exp(δ).
- **Generic scalar.** Everything is generic over `T: nalgebra::RealField + Copy`, so `f32`, `f64`, and dual
  numbers work.
- **Accurate near zero.** Every θ-dependent coefficient, such as (θ − sin θ)/θ³, is evaluated from an
  8-term Taylor series in θ² below θ = 0.5 and from its closed form above that. Closed forms on their own lose
  precision to cancellation near zero, badly so for the SGal(3) Jacobian, which divides by θ⁶. The series
  coefficients were generated with SymPy.

Differences from manif:

- SGal(3)'s `act` on a 3D point matches manif (p ↦ R p + t, time dropped), but it is not a group action. Use
  `act_event` for the action on (p, t) events.
- The small-angle constants of three SGal(3) Jacobian coefficients are the true limits of the closed forms (1/40,
  1/60, 1/144). manif uses 1/24, 1/10 and 1/240, but only for θ below about 5e-6, where they hardly matter.
- `Rn` and bundles use a dynamic `DMatrix` for their matrix form, because N + 1 is not a stable const generic.

## Tests

`cargo test` checks each group as follows:

- Every Jacobian of every operation against central finite differences, at tangent magnitudes from 1e-9 to 2.9
  rad, which covers both sides of the series/closed-form switch.
- The group axioms.
- `Exp = expm(hat)`, `Ad = X hat X⁻¹` and `ad = [hat, hat]` on the matrix representation.
- `Jl = Ad Jr` and round trips.

## Features

- `rand` (default): `LieGroup::random` and the helpers in `lie_geometry::random`.

## License

MIT. See [LICENSE](LICENSE).
