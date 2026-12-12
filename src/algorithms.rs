//! Algorithms on groups: averaging and smooth interpolation (manif's `algorithms`).

use crate::scalar::c;
use crate::traits::{LieGroup, Tangent};

/// The bi-invariant mean of `points` by fixed-point iteration: X ← X · Exp(mean(Xᵢ ⊖ X)).
/// Returns `None` for an empty slice.
pub fn average_biinvariant<G, const DOF: usize, const DIM: usize>(
    points: &[G],
    tol: G::Scalar,
    max_iterations: usize,
) -> Option<G>
where
    G: LieGroup<DOF, DIM>,
{
    let mut mean = *points.first()?;
    let n: G::Scalar = c(points.len() as f64);
    for _ in 0..max_iterations {
        let mut step = Tangent::<G::Scalar, DOF>::zeros();
        for p in points {
            step += p.rminus(&mean);
        }
        step /= n;
        mean = mean.rplus(&step);
        if step.norm() < tol {
            break;
        }
    }
    Some(mean)
}

/// Geodesic interpolation (slerp) between `a` and `b`, t ∈ [0, 1].
pub fn slerp<G: LieGroup<DOF, DIM>, const DOF: usize, const DIM: usize>(a: &G, b: &G, t: G::Scalar) -> G {
    a.interpolate(b, t)
}

/// A point on the cumulative cubic B-spline through four control points, u ∈ [0, 1] between `p1` and `p2`
/// (Sommer et al., "Efficient derivative computation for cumulative B-splines on Lie groups", 2020).
pub fn cubic_bspline<G: LieGroup<DOF, DIM>, const DOF: usize, const DIM: usize>(
    p0: &G,
    p1: &G,
    p2: &G,
    p3: &G,
    u: G::Scalar,
) -> G {
    let (u2, u3) = (u * u, u * u * u);
    let six: G::Scalar = c(6.0);
    let b1 = (c::<G::Scalar>(5.0) + c::<G::Scalar>(3.0) * u - c::<G::Scalar>(3.0) * u2 + u3) / six;
    let b2 = (c::<G::Scalar>(1.0) + c::<G::Scalar>(3.0) * u + c::<G::Scalar>(3.0) * u2 - c::<G::Scalar>(2.0) * u3) / six;
    let b3 = u3 / six;
    p0.rplus(&(p1.rminus(p0) * b1))
        .rplus(&(p2.rminus(p1) * b2))
        .rplus(&(p3.rminus(p2) * b3))
}
