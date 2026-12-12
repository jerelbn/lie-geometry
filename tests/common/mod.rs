//! Shared numerical-differentiation helpers.
#![allow(dead_code)]

use lie_geometry::{LieGroup, Manifold};
use nalgebra::{SMatrix, SVector};
use rand::SeedableRng;

pub type Rng = rand::rngs::StdRng;
pub fn rng() -> Rng {
    Rng::seed_from_u64(7)
}

pub const H: f64 = 1e-6;

/// d f(x ⊕ δ) ⊖ f(x) / dδ for f: M → N (central differences).
pub fn num_jac_mm<X, Y, const NX: usize, const NY: usize>(x: &X, f: impl Fn(&X) -> Y) -> SMatrix<f64, NY, NX>
where
    X: Manifold<NX, Scalar = f64>,
    Y: Manifold<NY, Scalar = f64>,
{
    let y0 = f(x);
    SMatrix::from_fn(|r, col| {
        let mut d = SVector::<f64, NX>::zeros();
        d[col] = H;
        let yp = f(&x.plus(&d)).minus(&y0);
        let ym = f(&x.plus(&-d)).minus(&y0);
        (yp[r] - ym[r]) / (2.0 * H)
    })
}

/// d f(x ⊕ δ) / dδ for f: M → Rᵐ.
pub fn num_jac_mv<X, const NX: usize, const NY: usize>(x: &X, f: impl Fn(&X) -> SVector<f64, NY>) -> SMatrix<f64, NY, NX>
where
    X: Manifold<NX, Scalar = f64>,
{
    SMatrix::from_fn(|r, col| {
        let mut d = SVector::<f64, NX>::zeros();
        d[col] = H;
        (f(&x.plus(&d))[r] - f(&x.plus(&-d))[r]) / (2.0 * H)
    })
}

/// d f(v + δ) ⊖ f(v) / dδ for f: Rⁿ → M.
pub fn num_jac_vm<Y, const NX: usize, const NY: usize>(v: &SVector<f64, NX>, f: impl Fn(&SVector<f64, NX>) -> Y) -> SMatrix<f64, NY, NX>
where
    Y: Manifold<NY, Scalar = f64>,
{
    let y0 = f(v);
    SMatrix::from_fn(|r, col| {
        let mut d = SVector::<f64, NX>::zeros();
        d[col] = H;
        ((f(&(v + d)).minus(&y0))[r] - (f(&(v - d)).minus(&y0))[r]) / (2.0 * H)
    })
}

/// d f(v + δ) / dδ for f: Rⁿ → Rᵐ.
pub fn num_jac_vv<const NX: usize, const NY: usize>(v: &SVector<f64, NX>, f: impl Fn(&SVector<f64, NX>) -> SVector<f64, NY>) -> SMatrix<f64, NY, NX> {
    SMatrix::from_fn(|r, col| {
        let mut d = SVector::<f64, NX>::zeros();
        d[col] = H;
        (f(&(v + d))[r] - f(&(v - d))[r]) / (2.0 * H)
    })
}

#[track_caller]
pub fn assert_close<const R: usize, const C: usize>(a: &SMatrix<f64, R, C>, b: &SMatrix<f64, R, C>, tol: f64, what: &str) {
    let err = (a - b).abs().max();
    assert!(err < tol, "{what}: max error {err:e}\nanalytic {a:.6}numeric {b:.6}");
}

/// Tangent vectors of several magnitudes: deep in the series branch, on both sides of each series/closed-form
/// switch (θ = 0.5, 1.0 and 1.5), and in the closed form.
pub fn tangents<const N: usize>(rng: &mut Rng) -> Vec<SVector<f64, N>> {
    let mut out = vec![SVector::zeros()];
    for scale in [1e-9, 1e-5, 1e-2, 0.3, 0.49, 0.51, 0.99, 1.01, 1.49, 1.51, 2.0, 2.9] {
        for _ in 0..3 {
            let v: SVector<f64, N> = lie_geometry::random::uniform_vector(rng);
            out.push(v.normalize() * scale);
        }
    }
    out
}

/// Runs every generic property and Jacobian check for group G.
pub fn check_group<G, const N: usize, const D: usize>()
where
    G: LieGroup<N, D, Scalar = f64> + Manifold<N, Scalar = f64>,
{
    check_group_with::<G, N, D>(true)
}

/// As [`check_group`]; `act_is_action` = false skips (XY)p = X(Yp) (SGal(3)'s point action drops time).
pub fn check_group_with<G, const N: usize, const D: usize>(act_is_action: bool)
where
    G: LieGroup<N, D, Scalar = f64> + Manifold<N, Scalar = f64>,
{
    let mut rng = rng();
    let taus = tangents::<N>(&mut rng);
    let id = G::identity();

    for tau in &taus {
        // exp ∘ log = id on the tangent (angles below π).
        let x = G::exp(tau);
        assert_close(&x.log(), tau, 1e-9, "log(exp(τ))");
        // Jr against the derivative of exp; inverses; Jl = Jr(−τ).
        let jr = G::rjac(tau);
        assert_close(&jr, &num_jac_vm(tau, |v| G::exp(v)), 1e-6, "rjac");
        assert_close(&(G::rjac_inv(tau) * jr), &SMatrix::identity(), 1e-8, "rjac_inv");
        let jl = G::ljac(tau);
        assert_close(&jl, &G::rjac(&-tau), 1e-12, "ljac");
        assert_close(&(G::ljac_inv(tau) * jl), &SMatrix::identity(), 1e-8, "ljac_inv");
        // Jl = Ad_{Exp τ} Jr.
        assert_close(&jl, &(x.adj() * jr), 1e-9, "Jl = Ad Jr");
        // Exp(τ) = Exp(Ad_{Exp τ} τ): the adjoint fixes τ.
        assert_close(&(x.adj() * tau), tau, 1e-9, "Ad_{Exp τ} τ = τ");
        // ad_τ τ = 0.
        assert_close(&(G::small_adj(tau) * tau), &SVector::zeros(), 1e-12, "ad_τ τ");
        // hat / vee.
        assert_close(&G::vee(&G::hat(tau)), tau, 1e-15, "vee(hat(τ))");
    }

    for _ in 0..20 {
        let x = G::random(&mut rng);
        let y = G::random(&mut rng);
        let tau: SVector<f64, N> = lie_geometry::random::uniform_vector(&mut rng);
        let p: SVector<f64, D> = lie_geometry::random::uniform_vector(&mut rng);

        // Group axioms.
        assert!(x.compose(&x.inverse()).is_approx(&id, 1e-9), "X X⁻¹ = I");
        assert!(x.compose(&id).is_approx(&x, 1e-12), "X I = X");
        assert!(G::exp(&x.log()).is_approx(&x, 1e-9), "exp(log(X))");
        // Action is a homomorphism.
        if act_is_action {
            assert_close(&x.compose(&y).act(&p), &x.act(&y.act(&p)), 1e-9, "(XY)p = X(Yp)");
        }
        // Adjoint: Exp(Ad_X τ) = X Exp(τ) X⁻¹.
        let lhs = G::exp(&(x.adj() * tau));
        let rhs = x.compose(&G::exp(&tau)).compose(&x.inverse());
        assert!(lhs.is_approx(&rhs, 1e-9), "adjoint");
        assert_close(&(x.adj() * x.inverse().adj()), &SMatrix::identity(), 1e-9, "Ad_X Ad_X⁻¹");
        // plus / minus.
        assert!(x.rplus(&y.rminus(&x)).is_approx(&y, 1e-9), "X ⊕ (Y ⊖ X)");
        assert!(x.lplus(&y.lminus(&x)).is_approx(&y, 1e-9), "(Y ⊖ₗ X) ⊕ₗ X");
        assert!(x.between(&y).is_approx(&x.inverse().compose(&y), 1e-12), "between");
        assert!(x.interpolate(&y, 0.0).is_approx(&x, 1e-9) && x.interpolate(&y, 1.0).is_approx(&y, 1e-9), "interpolate");

        // Jacobians of every operation against finite differences.
        let (_, j) = x.inverse_jac();
        assert_close(&j, &num_jac_mm(&x, |a: &G| a.inverse()), 1e-6, "inverse_jac");

        let (_, ja, jb) = x.compose_jac(&y);
        assert_close(&ja, &num_jac_mm(&x, |a: &G| a.compose(&y)), 1e-6, "compose_jac a");
        assert_close(&jb, &num_jac_mm(&y, |b: &G| x.compose(b)), 1e-6, "compose_jac b");

        let (_, ja, jb) = x.between_jac(&y);
        assert_close(&ja, &num_jac_mm(&x, |a: &G| a.between(&y)), 1e-6, "between_jac a");
        assert_close(&jb, &num_jac_mm(&y, |b: &G| x.between(b)), 1e-6, "between_jac b");

        let (_, j) = x.log_jac();
        assert_close(&j, &num_jac_mv(&x, |a: &G| a.log()), 1e-6, "log_jac");

        let (_, j) = G::exp_jac(&tau);
        assert_close(&j, &num_jac_vm(&tau, |v| G::exp(v)), 1e-6, "exp_jac");

        let (_, jx, jt) = x.rplus_jac(&tau);
        assert_close(&jx, &num_jac_mm(&x, |a: &G| a.rplus(&tau)), 1e-6, "rplus_jac X");
        assert_close(&jt, &num_jac_vm(&tau, |v| x.rplus(v)), 1e-6, "rplus_jac τ");

        let (_, jx, jt) = x.lplus_jac(&tau);
        assert_close(&jx, &num_jac_mm(&x, |a: &G| a.lplus(&tau)), 1e-6, "lplus_jac X");
        assert_close(&jt, &num_jac_vm(&tau, |v| x.lplus(v)), 1e-6, "lplus_jac τ");

        let (_, ja, jb) = y.rminus_jac(&x);
        assert_close(&ja, &num_jac_mv(&y, |a: &G| a.rminus(&x)), 1e-6, "rminus_jac Y");
        assert_close(&jb, &num_jac_mv(&x, |b: &G| y.rminus(b)), 1e-6, "rminus_jac X");

        let (_, ja, jb) = y.lminus_jac(&x);
        assert_close(&ja, &num_jac_mv(&y, |a: &G| a.lminus(&x)), 1e-6, "lminus_jac Y");
        assert_close(&jb, &num_jac_mv(&x, |b: &G| y.lminus(b)), 1e-6, "lminus_jac X");

        let (_, jx, jp) = x.act_jac(&p);
        assert_close(&jx, &num_jac_mv(&x, |a: &G| a.act(&p)), 1e-6, "act_jac X");
        assert_close(&jp, &num_jac_vv(&p, |q| x.act(q)), 1e-6, "act_jac p");
    }
}
