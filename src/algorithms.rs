//! Algorithms on groups: averaging and smooth interpolation.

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

/// The cumulative basis B̃₁, B̃₂, B̃₃ of the uniform cubic B-spline at u, and their first and second derivatives.
fn cubic_basis<T: crate::Real>(u: T) -> ([T; 3], [T; 3], [T; 3]) {
    let (u2, u3) = (u * u, u * u * u);
    let k = |x: f64| c::<T>(x);
    let six = k(6.0);
    let b = [(k(5.0) + k(3.0) * u - k(3.0) * u2 + u3) / six, (k(1.0) + k(3.0) * u + k(3.0) * u2 - k(2.0) * u3) / six, u3 / six];
    let db = [(k(3.0) - k(6.0) * u + k(3.0) * u2) / six, (k(3.0) + k(6.0) * u - k(6.0) * u2) / six, u2 * k(0.5)];
    let ddb = [u - T::one(), T::one() - k(2.0) * u, u];
    (b, db, ddb)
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
    let (b, _, _) = cubic_basis(u);
    p0.rplus(&(p1.rminus(p0) * b[0])).rplus(&(p2.rminus(p1) * b[1])).rplus(&(p3.rminus(p2) * b[2]))
}

/// A cubic B-spline point with its derivatives, from [`cubic_bspline_jac`].
#[derive(Clone, Debug)]
pub struct SplinePoint<G, T, const DOF: usize> {
    /// X(u).
    pub value: G,
    /// The body-frame velocity ω = (X⁻¹ dX/du)∨. Divide by the knot spacing Δt for d/dt.
    pub velocity: crate::Tangent<T, DOF>,
    /// dω/du. Divide by Δt² for d/dt.
    pub acceleration: crate::Tangent<T, DOF>,
    /// dX/dPᵢ for the four control points, with right perturbations on both sides.
    pub jacobians: [crate::Jacobian<T, DOF>; 4],
    /// dω/dPᵢ for the four control points (right perturbations of Pᵢ).
    pub velocity_jacobians: [crate::Jacobian<T, DOF>; 4],
    /// d(dω/du)/dPᵢ for the four control points (right perturbations of Pᵢ).
    pub acceleration_jacobians: [crate::Jacobian<T, DOF>; 4],
}

/// [`cubic_bspline`] with the body-frame velocity and acceleration with respect to u, and the Jacobians of the
/// value, the velocity and the acceleration with respect to the four control points (after Sommer et al. 2020).
///
/// With Aⱼ = Exp(bⱼ dⱼ), dⱼ = Pⱼ ⊖ Pⱼ₋₁ and bⱼ = B̃ⱼ(u), the spline is X = P₀ A₁ A₂ A₃, and
///
/// * ωⱼ = Ad_{Aⱼ⁻¹} ωⱼ₋₁ + bⱼ′ dⱼ,
/// * ω̇ⱼ = Ad_{Aⱼ⁻¹} ω̇ⱼ₋₁ + bⱼ″ dⱼ + [ωⱼ, bⱼ′ dⱼ].
///
/// Their derivatives with respect to dⱼ use d(Ad_{Aⱼ⁻¹} v)/ddⱼ = bⱼ Ad_{Aⱼ⁻¹} ad_v Jl(bⱼ dⱼ), and are then
/// chained through dⱼ's Jacobians with respect to Pⱼ₋₁ and Pⱼ.
pub fn cubic_bspline_jac<G: LieGroup<DOF, DIM>, const DOF: usize, const DIM: usize>(
    p0: &G,
    p1: &G,
    p2: &G,
    p3: &G,
    u: G::Scalar,
) -> SplinePoint<G, G::Scalar, DOF> {
    use crate::Jacobian;
    type J<T, const N: usize> = Jacobian<T, N>;
    let (b, db, ddb) = cubic_basis(u);
    let p = [p0, p1, p2, p3];
    let zero = J::<G::Scalar, DOF>::zeros();
    let eye = J::<G::Scalar, DOF>::identity();

    let mut value = *p0;
    let mut w = Tangent::<G::Scalar, DOF>::zeros();
    let mut dw = Tangent::<G::Scalar, DOF>::zeros();
    // Derivatives of the running ω and ω̇ with respect to d₁, d₂, d₃.
    let mut jw = [zero; 3];
    let mut jdw = [zero; 3];
    // d(dⱼ)/dPⱼ₋₁, d(dⱼ)/dPⱼ; d(Aⱼ)/d(dⱼ); Aⱼ.
    let mut dd = [(zero, zero); 3];
    let mut ja = [zero; 3];
    let mut a = [G::identity(); 3];
    for j in 0..3 {
        let (d, j_d_next, j_d_prev) = p[j + 1].rminus_jac(p[j]);
        let (aj, jr) = G::exp_jac(&(d * b[j]));
        let ad_inv = aj.inverse().adj();
        let jl = aj.adj() * jr; // Jl(x) = Ad_{Exp x} Jr(x)
        let (w_prev, dw_prev) = (w, dw);
        let v = d * db[j];
        w = ad_inv * w_prev + v;
        dw = ad_inv * dw_prev + d * ddb[j] + G::bracket(&w, &v);

        // ω̇ⱼ depends on ωⱼ through [ωⱼ, v] = −ad_v ωⱼ, and on dⱼ directly through bⱼ′ ad_{ωⱼ}.
        let ad_v = G::small_adj(&v);
        for k in 0..j {
            jw[k] = ad_inv * jw[k];
            jdw[k] = ad_inv * jdw[k] - ad_v * jw[k];
        }
        jw[j] = ad_inv * G::small_adj(&w_prev) * jl * b[j] + eye * db[j];
        jdw[j] = ad_inv * G::small_adj(&dw_prev) * jl * b[j] + eye * ddb[j] + G::small_adj(&w) * db[j]
            - ad_v * jw[j];

        value = value.compose(&aj);
        dd[j] = (j_d_prev, j_d_next);
        ja[j] = jr * b[j];
        a[j] = aj;
    }
    // X = P₀ A₁ A₂ A₃: dX/dP₀ = Ad_{(A₁A₂A₃)⁻¹} directly, and dX/dAⱼ = Ad_{(Aⱼ₊₁⋯A₃)⁻¹}.
    let mut tail = G::identity();
    let mut j_x_a = [eye; 3];
    for j in (0..3).rev() {
        j_x_a[j] = tail.inverse().adj();
        tail = a[j].compose(&tail);
    }
    let mut jacobians = [zero; 4];
    let mut velocity_jacobians = [zero; 4];
    let mut acceleration_jacobians = [zero; 4];
    jacobians[0] = tail.inverse().adj();
    for j in 0..3 {
        let x_d = j_x_a[j] * ja[j];
        for (out, through_d) in [(&mut jacobians, x_d), (&mut velocity_jacobians, jw[j]), (&mut acceleration_jacobians, jdw[j])] {
            out[j] += through_d * dd[j].0;
            out[j + 1] += through_d * dd[j].1;
        }
    }
    SplinePoint { value, velocity: w, acceleration: dw, jacobians, velocity_jacobians, acceleration_jacobians }
}
