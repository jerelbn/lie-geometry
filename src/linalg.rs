//! Dense matrix functions for what has no practical closed form: SL(3)'s exponential and logarithm, and the
//! Jacobians of Sim(3), SL(3) and the tangent group.
//!
//! * [`exp_phi`]: e^A and φ(A) = Σ Aᵏ/(k+1)! = (e^A − I)/A, by scaling and squaring. A group's left Jacobian is
//!   φ(ad_τ) and its right Jacobian φ(−ad_τ).
//! * [`phi_dual`]: φ(A) and its directional derivative Dφ(A)\[B\], by running the same algorithm on the dual
//!   matrix A + εB (ε² = 0).
//! * [`logm`]: the principal logarithm, by inverse scaling and squaring.
//!
//! A is scaled by 2⁻ˢ until ‖A‖∞ ≤ ½, where 17 Taylor terms leave a truncation error below 1e-19, and the
//! result is brought back with e^{2M} = (e^M)² and φ(2M) = ½ φ(M)(e^M + I). Near zero no scaling happens and
//! the Taylor series is evaluated directly, so there is no cancellation for small arguments.

use crate::scalar::{c, Real};
use nalgebra::{SMatrix, SVector};

type Sq<T, const N: usize> = SMatrix<T, N, N>;

/// The ∞-norm below which the Taylor series is evaluated.
const SCALE_TO: f64 = 0.5;
/// Number of Taylor terms of φ, k = 0..TERMS.
const TERMS: usize = 17;

/// 1/(k+1)! for k = 0..TERMS.
fn phi_coeffs() -> [f64; TERMS] {
    let mut out = [0.0; TERMS];
    let mut f = 1.0;
    for (k, o) in out.iter_mut().enumerate() {
        f /= (k + 1) as f64;
        *o = f;
    }
    out
}

/// The maximum absolute row sum.
pub(crate) fn inf_norm<T: Real, const R: usize, const C: usize>(a: &SMatrix<T, R, C>) -> T {
    let mut m = T::zero();
    for i in 0..R {
        let mut s = T::zero();
        for j in 0..C {
            s += a[(i, j)].abs();
        }
        m = m.max(s);
    }
    m
}

/// The number of halvings s that bring `norm` to at most `SCALE_TO`, and 2⁻ˢ.
fn scaling<T: Real>(norm: T) -> (usize, T) {
    let (mut s, mut f, mut n) = (0, T::one(), norm);
    while n > c(SCALE_TO) && s < 64 {
        n *= c(0.5);
        f *= c(0.5);
        s += 1;
    }
    (s, f)
}

/// (e^A, φ(A)).
pub(crate) fn exp_phi<T: Real, const N: usize>(a: &Sq<T, N>) -> (Sq<T, N>, Sq<T, N>) {
    let (s, f) = scaling(inf_norm(a));
    let m = a * f;
    let id = Sq::<T, N>::identity();
    let k = phi_coeffs();
    let mut phi = id * c::<T>(k[TERMS - 1]);
    for &ck in k[..TERMS - 1].iter().rev() {
        phi = id * c::<T>(ck) + m * phi;
    }
    let mut e = id + m * phi;
    for _ in 0..s {
        phi = phi * (e + id) * c::<T>(0.5);
        e = e * e;
    }
    (e, phi)
}

/// φ(A) = (e^A − I)/A.
pub(crate) fn phi<T: Real, const N: usize>(a: &Sq<T, N>) -> Sq<T, N> {
    exp_phi(a).1
}

/// (φ(A), Dφ(A)\[B\]), with Dφ(A)\[B\] = d/dε φ(A + εB) at ε = 0.
pub(crate) fn phi_dual<T: Real, const N: usize>(a: &Sq<T, N>, b: &Sq<T, N>) -> (Sq<T, N>, Sq<T, N>) {
    // The dual matrix P + εQ; (P₁ + εQ₁)(P₂ + εQ₂) = P₁P₂ + ε(P₁Q₂ + Q₁P₂).
    let (s, f) = scaling(inf_norm(a));
    let (ma, mb) = (a * f, b * f);
    let id = Sq::<T, N>::identity();
    let k = phi_coeffs();
    let (mut pa, mut pb) = (id * c::<T>(k[TERMS - 1]), Sq::<T, N>::zeros());
    for &ck in k[..TERMS - 1].iter().rev() {
        let next_b = ma * pb + mb * pa;
        pa = id * c::<T>(ck) + ma * pa;
        pb = next_b;
    }
    let (mut ea, mut eb) = (id + ma * pa, ma * pb + mb * pa);
    for _ in 0..s {
        let e1 = ea + id;
        let next_pb = (pa * eb + pb * e1) * c::<T>(0.5);
        pa = pa * e1 * c::<T>(0.5);
        pb = next_pb;
        let next_eb = ea * eb + eb * ea;
        ea = ea * ea;
        eb = next_eb;
    }
    (pa, pb)
}

fn nan_matrix<T: Real, const N: usize>() -> Sq<T, N> {
    Sq::from_element(T::zero() / T::zero())
}

/// The principal square root, by the Denman–Beavers iteration. NaN if it does not exist.
fn sqrtm<T: Real, const N: usize>(a: &Sq<T, N>) -> Sq<T, N> {
    let (mut y, mut z) = (*a, Sq::<T, N>::identity());
    let tol = T::default_epsilon() * c(64.0);
    for _ in 0..100 {
        let (Some(yi), Some(zi)) = (y.try_inverse(), z.try_inverse()) else {
            return nan_matrix();
        };
        let yn = (y + zi) * c::<T>(0.5);
        z = (z + yi) * c::<T>(0.5);
        let done = inf_norm(&(yn - y)) <= tol * inf_norm(&yn);
        y = yn;
        if done {
            return y;
        }
    }
    nan_matrix()
}

/// The principal logarithm of a matrix with no eigenvalue on the closed negative real axis; NaN otherwise.
///
/// Square roots are taken until ‖X − I‖∞ ≤ ¼, and then log X = 2 atanh Z with Z = (X − I)(X + I)⁻¹, whose
/// odd series converges fast because ‖Z‖ ≲ 1/7.
pub(crate) fn logm<T: Real, const N: usize>(x: &Sq<T, N>) -> Sq<T, N> {
    let id = Sq::<T, N>::identity();
    let (mut y, mut k, mut scale) = (*x, 0, T::one());
    while inf_norm(&(y - id)) > c(0.25) && k < 64 {
        y = sqrtm(&y);
        k += 1;
        scale *= c(2.0);
    }
    let Some(inv) = (y + id).try_inverse() else {
        return nan_matrix();
    };
    let z = (y - id) * inv;
    let z2 = z * z;
    // 2 Σ z^{2j+1}/(2j+1), j = 0..=J: ‖z‖^{2J+1}/(2J+1) < 1e-19 for J = 11.
    const J: usize = 11;
    let mut s = id * c::<T>(1.0 / (2 * J + 1) as f64);
    for j in (0..J).rev() {
        s = id * c::<T>(1.0 / (2 * j + 1) as f64) + z2 * s;
    }
    z * s * (scale * c(2.0))
}

/// The i-th unit vector.
pub(crate) fn unit<T: Real, const N: usize>(i: usize) -> SVector<T, N> {
    let mut e = SVector::<T, N>::zeros();
    e[i] = T::one();
    e
}

/// For a matrix group given by `hat` and `vee`: Ad_X, whose column i is (X Eᵢ X⁻¹)∨.
pub(crate) fn basis_adj<T: Real, const DOF: usize, const S: usize>(
    x: &Sq<T, S>,
    x_inv: &Sq<T, S>,
    hat: impl Fn(&SVector<T, DOF>) -> Sq<T, S>,
    vee: impl Fn(&Sq<T, S>) -> SVector<T, DOF>,
) -> Sq<T, DOF> {
    let mut m = Sq::<T, DOF>::zeros();
    for i in 0..DOF {
        m.set_column(i, &vee(&(x * hat(&unit::<T, DOF>(i)) * x_inv)));
    }
    m
}

/// For a matrix group given by `hat` and `vee`: ad_τ, whose column i is [τ^, Eᵢ]∨.
pub(crate) fn basis_small_adj<T: Real, const DOF: usize, const S: usize>(
    tau: &SVector<T, DOF>,
    hat: impl Fn(&SVector<T, DOF>) -> Sq<T, S>,
    vee: impl Fn(&Sq<T, S>) -> SVector<T, DOF>,
) -> Sq<T, DOF> {
    let a = hat(tau);
    let mut m = Sq::<T, DOF>::zeros();
    for i in 0..DOF {
        let b = hat(&unit::<T, DOF>(i));
        m.set_column(i, &vee(&(a * b - b * a)));
    }
    m
}

/// For a matrix group given by `hat`: the derivative of X · Exp(δ) · h with respect to δ at δ = 0, whose
/// column i is X Eᵢ h. With h = [p; 1] this is the Jacobian of the action on homogeneous points.
pub(crate) fn basis_act_jac<T: Real, const DOF: usize, const S: usize>(
    x: &Sq<T, S>,
    h: &SVector<T, S>,
    hat: impl Fn(&SVector<T, DOF>) -> Sq<T, S>,
) -> SMatrix<T, S, DOF> {
    let mut j = SMatrix::<T, S, DOF>::zeros();
    for i in 0..DOF {
        j.set_column(i, &(x * (hat(&unit::<T, DOF>(i)) * h)));
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    fn sample(scale: f64) -> Matrix3<f64> {
        Matrix3::new(0.3, -1.1, 0.4, 0.9, -0.2, 0.7, -0.5, 0.6, 0.1) * scale
    }

    /// φ against its definition (e^A − I) A⁻¹, and e^A against the series of nalgebra.
    #[test]
    fn exp_phi_matches_definition() {
        for scale in [1e-8, 0.1, 0.4, 1.0, 3.0] {
            let a = sample(scale);
            let (e, p) = exp_phi(&a);
            assert!((e - a.exp()).abs().max() < 1e-13 * e.abs().max(), "exp at {scale}");
            assert!((a * p - (e - Matrix3::identity())).abs().max() < 1e-13 * e.abs().max(), "phi at {scale}");
        }
    }

    #[test]
    fn phi_dual_matches_finite_difference() {
        let b = Matrix3::new(0.2, 0.1, -0.3, 0.0, 0.5, 0.2, -0.1, 0.3, 0.4);
        for scale in [1e-8, 0.4, 2.0] {
            let a = sample(scale);
            let (p, dp) = phi_dual(&a, &b);
            assert!((p - phi(&a)).abs().max() < 1e-15);
            let h = 1e-6;
            let num = (phi(&(a + b * h)) - phi(&(a - b * h))) / (2.0 * h);
            assert!((dp - num).abs().max() < 1e-8, "Dφ at {scale}");
        }
    }

    #[test]
    fn logm_inverts_exp() {
        for scale in [1e-9, 0.1, 1.0, 2.5] {
            let a = sample(scale);
            let l = logm(&a.exp());
            assert!((l - a).abs().max() < 1e-12, "log(exp) at {scale}: {}", (l - a).abs().max());
        }
        assert!(logm(&Matrix3::from_diagonal(&nalgebra::Vector3::new(-2.0f64, -0.5, 1.0)))[(0, 0)].is_nan());
    }
}
