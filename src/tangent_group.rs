//! The tangent group G ⋉ 𝔤: any Lie group G paired with an element of its own Lie algebra, with the product
//!
//! (X₁, b₁) · (X₂, b₂) = (X₁X₂, b₁ + Ad_{X₁} b₂).
//!
//! This is the symmetry group of the equivariant filters for inertial navigation with IMU biases (Fornasier et
//! al., "Equivariant Filter Design for Inertial Navigation Systems with Input Measurement Biases", ICRA 2022, and
//! "Equivariant Symmetries for Inertial Navigation Systems"): the bias lives in 𝔤 and transforms by the adjoint
//! instead of sitting in a separate Rⁿ block. The aliases [`TSO3`], [`TSE3`], [`TSE23`] and [`TSGal3`] name the
//! common cases.
//!
//! The tangent is [ξ; β] (2N DOF), with ξ ∈ 𝔤 for X and β ∈ 𝔤 for b. Everything is assembled from G's own
//! operations:
//!
//! * Exp(ξ, β) = (Exp ξ, Jl(ξ) β), since ∫₀¹ Ad_{Exp(uξ)} du = Jl(ξ); Log(X, b) = (Log X, Jl(ξ)⁻¹ b).
//! * Ad_{(X, b)} = [[Ad_X, 0], [ad_b Ad_X, Ad_X]] and ad_{(ξ, β)} = [[ad_ξ, 0], [ad_β, ad_ξ]].
//! * Jr(ξ, β) = [[Jr(ξ), 0], [C, Jr(ξ)]], with C = d/dε Jr(ξ + εβ) at ε = 0, the derivative of G's right Jacobian
//!   along β. The diagonal blocks are G's closed forms; C is computed as Dφ(−ad_ξ)\[−ad_β\] (see
//!   the `linalg` module). The inverse is [[Jr⁻¹, 0], [−Jr⁻¹ C Jr⁻¹, Jr⁻¹]].
//! * [`act`](LieGroup::act) is G's action through X; b does not move points.
//! * The matrix representation is block-diagonal: G's own matrix next to the (N+1) × (N+1) matrix
//!   [[Ad_X, b], [0, 1]], which together are faithful even when Ad_X is not.

use crate::linalg::phi_dual;
use crate::scalar::c;
use crate::traits::{CastScalar, DenseMatrix, Jacobian, LieGroup, Manifold, Tangent};
use crate::Real;
use simba::scalar::SupersetOf;
use crate::{SE23, SE3, SGal3, SO3};
use nalgebra::{DMatrix, SMatrix, SVector};

/// An element (X, b) of G ⋉ 𝔤, for a group G with N DOF that acts on D-dimensional points. M must be 2N: it is
/// the tangent group's DOF, which stable Rust cannot compute from N in a type.
///
/// ```
/// use lie_geometry::prelude::*;
/// use nalgebra::SVector;
///
/// let x = TSE23::<f64>::new(SE23::identity(), SVector::from([0.01; 9])); // pose and bias
/// let y = x + SVector::<f64, 18>::repeat(0.1);
/// let (d, j_d_y, j_d_x) = y.rminus_jac(&x);
/// assert!((d - SVector::<f64, 18>::repeat(0.1)).norm() < 1e-12);
/// # let _ = (j_d_y, j_d_x);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "G: serde::Serialize, G::Scalar: serde::Serialize",
        deserialize = "G: serde::Deserialize<'de>, G::Scalar: serde::Deserialize<'de>"
    ))
)]
pub struct TangentGroup<G: Manifold<N>, const N: usize, const D: usize, const M: usize> {
    x: G,
    b: SVector<G::Scalar, N>,
}

/// SO(3) ⋉ 𝔰𝔬(3) (6 DOF): an attitude and a gyroscope bias.
pub type TSO3<T> = TangentGroup<SO3<T>, 3, 3, 6>;
/// SE(3) ⋉ 𝔰𝔢(3) (12 DOF).
pub type TSE3<T> = TangentGroup<SE3<T>, 6, 3, 12>;
/// SE₂(3) ⋉ 𝔰𝔢₂(3) (18 DOF): extended pose and IMU biases, the symmetry of Fornasier et al. (ICRA 2022).
pub type TSE23<T> = TangentGroup<SE23<T>, 9, 3, 18>;
/// SGal(3) ⋉ 𝔤𝔞𝔩(3) (20 DOF). Its `act` drops time, as [`SGal3`]'s does, so it is not a group action.
pub type TSGal3<T> = TangentGroup<SGal3<T>, 10, 3, 20>;

impl<G: Manifold<N>, const N: usize, const D: usize, const M: usize> TangentGroup<G, N, D, M> {
    const DOF_IS_2N: () = assert!(M == 2 * N, "TangentGroup<G, N, D, M> needs M = 2N");

    pub fn new(x: G, b: SVector<G::Scalar, N>) -> Self {
        let () = Self::DOF_IS_2N;
        Self { x, b }
    }
    /// The group part X.
    pub fn group(&self) -> &G {
        &self.x
    }
    /// The Lie algebra part b, as a tangent vector of G.
    pub fn algebra(&self) -> &SVector<G::Scalar, N> {
        &self.b
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U>(&self) -> TangentGroup<G::Output, N, D, M>
    where
        G: CastScalar<U>,
        G::Output: Manifold<N, Scalar = U>,
        U: Real + SupersetOf<G::Scalar>,
    {
        TangentGroup { x: self.x.cast_scalar(), b: self.b.map(nalgebra::convert) }
    }

    fn split(tau: &Tangent<G::Scalar, M>) -> (Tangent<G::Scalar, N>, Tangent<G::Scalar, N>) {
        let () = Self::DOF_IS_2N;
        (tau.fixed_rows::<N>(0).into(), tau.fixed_rows::<N>(N).into())
    }

    fn join(xi: &Tangent<G::Scalar, N>, beta: &Tangent<G::Scalar, N>) -> Tangent<G::Scalar, M> {
        let () = Self::DOF_IS_2N;
        let mut out = Tangent::<G::Scalar, M>::zeros();
        out.fixed_rows_mut::<N>(0).copy_from(xi);
        out.fixed_rows_mut::<N>(N).copy_from(beta);
        out
    }

    /// [[a, 0], [c, a]].
    fn lower(a: &Jacobian<G::Scalar, N>, c: &Jacobian<G::Scalar, N>) -> Jacobian<G::Scalar, M> {
        let mut m = Jacobian::<G::Scalar, M>::zeros();
        m.fixed_view_mut::<N, N>(0, 0).copy_from(a);
        m.fixed_view_mut::<N, N>(N, 0).copy_from(c);
        m.fixed_view_mut::<N, N>(N, N).copy_from(a);
        m
    }

    /// blockdiag(g, [[a, v], [0, corner]]).
    fn block_matrix(
        g: DMatrix<G::Scalar>,
        a: &Jacobian<G::Scalar, N>,
        v: &Tangent<G::Scalar, N>,
        corner: G::Scalar,
    ) -> DMatrix<G::Scalar> {
        let k = g.nrows();
        let mut m = DMatrix::zeros(k + N + 1, k + N + 1);
        m.view_mut((0, 0), (k, k)).copy_from(&g);
        m.view_mut((k, k), (N, N)).copy_from(a);
        m.view_mut((k, k + N), (N, 1)).copy_from(v);
        m[(k + N, k + N)] = corner;
        m
    }
}

impl<G, const N: usize, const D: usize, const M: usize> TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    /// C = d/dε J(ξ + εβ) at ε = 0, for J = φ(sign · ad).
    fn jac_derivative(xi: &Tangent<G::Scalar, N>, beta: &Tangent<G::Scalar, N>, sign: G::Scalar) -> Jacobian<G::Scalar, N> {
        phi_dual(&(G::small_adj(xi) * sign), &(G::small_adj(beta) * sign)).1
    }
}

impl<G, const N: usize, const D: usize, const M: usize> LieGroup<M, D> for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Matrix = DMatrix<G::Scalar>;

    fn identity() -> Self {
        Self::new(G::identity(), SVector::zeros())
    }
    fn inverse(&self) -> Self {
        let xi = self.x.inverse();
        Self::new(xi, -(xi.adj() * self.b))
    }
    fn compose(&self, o: &Self) -> Self {
        Self::new(self.x.compose(&o.x), self.b + self.x.adj() * o.b)
    }
    fn act(&self, p: &SVector<G::Scalar, D>) -> SVector<G::Scalar, D> {
        self.x.act(p)
    }
    fn act_jac(
        &self,
        p: &SVector<G::Scalar, D>,
    ) -> (SVector<G::Scalar, D>, SMatrix<G::Scalar, D, M>, SMatrix<G::Scalar, D, D>) {
        let (o, jx, jp) = self.x.act_jac(p);
        let mut j = SMatrix::<G::Scalar, D, M>::zeros();
        j.fixed_view_mut::<D, N>(0, 0).copy_from(&jx);
        (o, j, jp)
    }
    fn exp(tau: &Tangent<G::Scalar, M>) -> Self {
        let (xi, beta) = Self::split(tau);
        Self::new(G::exp(&xi), G::ljac(&xi) * beta)
    }
    fn log(&self) -> Tangent<G::Scalar, M> {
        let xi = self.x.log();
        Self::join(&xi, &(G::ljac_inv(&xi) * self.b))
    }
    fn adj(&self) -> Jacobian<G::Scalar, M> {
        let a = self.x.adj();
        Self::lower(&a, &(G::small_adj(&self.b) * a))
    }
    fn rjac(tau: &Tangent<G::Scalar, M>) -> Jacobian<G::Scalar, M> {
        let (xi, beta) = Self::split(tau);
        Self::lower(&G::rjac(&xi), &Self::jac_derivative(&xi, &beta, -c::<G::Scalar>(1.0)))
    }
    fn ljac(tau: &Tangent<G::Scalar, M>) -> Jacobian<G::Scalar, M> {
        let (xi, beta) = Self::split(tau);
        Self::lower(&G::ljac(&xi), &Self::jac_derivative(&xi, &beta, c::<G::Scalar>(1.0)))
    }
    fn rjac_inv(tau: &Tangent<G::Scalar, M>) -> Jacobian<G::Scalar, M> {
        let (xi, beta) = Self::split(tau);
        let ji = G::rjac_inv(&xi);
        let c = Self::jac_derivative(&xi, &beta, -c::<G::Scalar>(1.0));
        Self::lower(&ji, &(-ji * c * ji))
    }
    fn ljac_inv(tau: &Tangent<G::Scalar, M>) -> Jacobian<G::Scalar, M> {
        let (xi, beta) = Self::split(tau);
        let ji = G::ljac_inv(&xi);
        let c = Self::jac_derivative(&xi, &beta, c::<G::Scalar>(1.0));
        Self::lower(&ji, &(-ji * c * ji))
    }
    fn small_adj(tau: &Tangent<G::Scalar, M>) -> Jacobian<G::Scalar, M> {
        let (xi, beta) = Self::split(tau);
        Self::lower(&G::small_adj(&xi), &G::small_adj(&beta))
    }
    fn hat(tau: &Tangent<G::Scalar, M>) -> DMatrix<G::Scalar> {
        let (xi, beta) = Self::split(tau);
        Self::block_matrix(G::hat(&xi).to_dmatrix(), &G::small_adj(&xi), &beta, c::<G::Scalar>(0.0))
    }
    fn vee(m: &DMatrix<G::Scalar>) -> Tangent<G::Scalar, M> {
        let k = m.nrows() - N - 1;
        let xi = G::vee(&G::Matrix::from_dmatrix(&m.view((0, 0), (k, k)).into_owned()));
        let beta: Tangent<G::Scalar, N> = SVector::from_fn(|i, _| m[(k + i, k + N)]);
        Self::join(&xi, &beta)
    }
    fn to_matrix(&self) -> DMatrix<G::Scalar> {
        Self::block_matrix(self.x.to_matrix().to_dmatrix(), &self.x.adj(), &self.b, c::<G::Scalar>(1.0))
    }
    fn normalize(&mut self) {
        self.x.normalize();
    }
    /// G's own sampler for X, and b uniform in [−1, 1]ᴺ.
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        Self::new(G::random(rng), crate::random::uniform_vector(rng))
    }
}

impl<G, const N: usize, const D: usize, const M: usize> Manifold<M> for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Scalar = G::Scalar;
    fn plus(&self, delta: &Tangent<G::Scalar, M>) -> Self {
        self.rplus(delta)
    }
    fn minus(&self, other: &Self) -> Tangent<G::Scalar, M> {
        self.rminus(other)
    }
    fn plus_jac(&self, delta: &Tangent<G::Scalar, M>) -> (Self, Jacobian<G::Scalar, M>, Jacobian<G::Scalar, M>) {
        self.rplus_jac(delta)
    }
    fn minus_jac(&self, other: &Self) -> (Tangent<G::Scalar, M>, Jacobian<G::Scalar, M>, Jacobian<G::Scalar, M>) {
        self.rminus_jac(other)
    }
}

impl<G, const N: usize, const D: usize, const M: usize> Default for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    /// The identity.
    fn default() -> Self {
        Self::identity()
    }
}

impl<G, const N: usize, const D: usize, const M: usize> approx::AbsDiffEq for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D> + PartialEq,
{
    type Epsilon = G::Scalar;
    fn default_epsilon() -> G::Scalar {
        <G::Scalar as approx::AbsDiffEq>::default_epsilon()
    }
    fn abs_diff_eq(&self, other: &Self, epsilon: G::Scalar) -> bool {
        self.minus(other).norm() <= epsilon
    }
}

impl<G, const N: usize, const D: usize, const M: usize> core::ops::Mul for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.compose(&rhs)
    }
}

impl<G, const N: usize, const D: usize, const M: usize> core::ops::Mul<SVector<G::Scalar, D>> for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Output = SVector<G::Scalar, D>;
    fn mul(self, p: SVector<G::Scalar, D>) -> Self::Output {
        self.act(&p)
    }
}

impl<G, const N: usize, const D: usize, const M: usize> core::ops::Add<SVector<G::Scalar, M>> for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Output = Self;
    fn add(self, tau: SVector<G::Scalar, M>) -> Self {
        self.rplus(&tau)
    }
}

impl<G, const N: usize, const D: usize, const M: usize> core::ops::Sub for TangentGroup<G, N, D, M>
where
    G: LieGroup<N, D>,
{
    type Output = SVector<G::Scalar, M>;
    fn sub(self, rhs: Self) -> Self::Output {
        self.rminus(&rhs)
    }
}

impl<G, const N: usize, const D: usize, const M: usize> core::fmt::Display for TangentGroup<G, N, D, M>
where
    G: Manifold<N> + core::fmt::Display,
{
    /// `TangentGroup { x: <X>, b: [..] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("TangentGroup { x: ")?;
        core::fmt::Display::fmt(&self.x, f)?;
        f.write_str(", b: ")?;
        crate::fmt::list(f, self.b.as_slice())?;
        f.write_str(" }")
    }
}
