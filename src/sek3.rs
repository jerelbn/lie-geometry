//! SE_k(3) and the two-frame groups: SO(3) acting on k vectors of R³.
//!
//! Both types run on one engine for the semidirect product SO(3) ⋉ (R³)ⁿ, with the tangent laid out
//! [θ; ρ₁; …; ρₙ] (3 + 3n DOF). Every block is a closed form from SO(3):
//!
//! * Exp(θ, ρᵢ) = (Exp θ, Jl(θ) ρᵢ), and Log inverts it with Jl(θ)⁻¹.
//! * Ad = [[R, 0], [\[vᵢ\]× R, R]] and ad = [[\[θ\]×, 0], [\[ρᵢ\]×, \[θ\]×]], with one row of blocks per vector.
//! * Jl = [[Jl(θ), 0], [Q(ρᵢ, θ), Jl(θ)]], with Q Barfoot's block from the SE(3) Jacobian, and
//!   Jl⁻¹ = [[Jl⁻¹, 0], [−Jl⁻¹ Q Jl⁻¹, Jl⁻¹]]. Jr(τ) = Jl(−τ).
//!
//! Stable Rust cannot compute 3 + 3k in a type, so both types also take their DOF as a parameter, checked at
//! compile time.

use crate::scalar::{se3_q_with, skew, so3_ljac_inv_with, so3_ljac_with, Angle, Real};
use crate::so3::SO3;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{DMatrix, Matrix3, SMatrix, Vector3};
use simba::scalar::SupersetOf;

// ---- The engine: SO(3) ⋉ (R³)ⁿ with n = (DOF − 3)/3 ---------------------------------------------------------

fn count<const DOF: usize>() -> usize {
    (DOF - 3) / 3
}

fn theta<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>) -> Vector3<T> {
    tau.fixed_rows::<3>(0).into()
}

fn rho<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>, i: usize) -> Vector3<T> {
    tau.fixed_rows::<3>(3 + 3 * i).into()
}

fn set<T: Real, const DOF: usize>(m: &mut Jacobian<T, DOF>, i: usize, j: usize, b: &Matrix3<T>) {
    m.fixed_view_mut::<3, 3>(3 * i, 3 * j).copy_from(b);
}

/// The tangent [θ; ρ₁; …; ρₙ].
fn join<T: Real, const DOF: usize>(theta: &Vector3<T>, rho: impl Fn(usize) -> Vector3<T>) -> Tangent<T, DOF> {
    let mut out = Tangent::<T, DOF>::zeros();
    out.fixed_rows_mut::<3>(0).copy_from(theta);
    for i in 0..count::<DOF>() {
        out.fixed_rows_mut::<3>(3 + 3 * i).copy_from(&rho(i));
    }
    out
}

/// [[d, 0], [oᵢ, d]] with `d` on every diagonal block and `off(i)` in the first column.
fn lower<T: Real, const DOF: usize>(d: &Matrix3<T>, off: impl Fn(usize) -> Matrix3<T>) -> Jacobian<T, DOF> {
    let mut m = Jacobian::<T, DOF>::zeros();
    set(&mut m, 0, 0, d);
    for i in 0..count::<DOF>() {
        set(&mut m, 1 + i, 0, &off(i));
        set(&mut m, 1 + i, 1 + i, d);
    }
    m
}

fn adj<T: Real, const DOF: usize>(r: &Matrix3<T>, v: impl Fn(usize) -> Vector3<T>) -> Jacobian<T, DOF> {
    lower(r, |i| skew(&v(i)) * r)
}

fn small_adj<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
    lower(&skew(&theta(tau)), |i| skew(&rho(tau, i)))
}

fn ljac<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
    let th = theta(tau);
    let a = Angle::of(&th);
    lower(&so3_ljac_with(&th, &a), |i| se3_q_with(&rho(tau, i), &th, &a))
}

fn ljac_inv<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
    let th = theta(tau);
    let a = Angle::of(&th);
    let ji = so3_ljac_inv_with(&th, &a);
    lower(&ji, |i| -ji * se3_q_with(&rho(tau, i), &th, &a) * ji)
}

/// The (3 + n) × (3 + n) matrix [[R, v₁ … vₙ], [0, corner · I]].
fn matrix<T: Real, const DOF: usize>(r: &Matrix3<T>, v: impl Fn(usize) -> Vector3<T>, corner: T) -> DMatrix<T> {
    let n = count::<DOF>();
    let mut m = DMatrix::zeros(3 + n, 3 + n);
    m.view_mut((0, 0), (3, 3)).copy_from(r);
    for i in 0..n {
        m.view_mut((0, 3 + i), (3, 1)).copy_from(&v(i));
        m[(3 + i, 3 + i)] = corner;
    }
    m
}

fn hat<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>) -> DMatrix<T> {
    matrix::<T, DOF>(&skew(&theta(tau)), |i| rho(tau, i), T::zero())
}

fn vee<T: Real, const DOF: usize>(m: &DMatrix<T>) -> Tangent<T, DOF> {
    join(&Vector3::new(m[(2, 1)], m[(0, 2)], m[(1, 0)]), |i| Vector3::new(m[(0, 3 + i)], m[(1, 3 + i)], m[(2, 3 + i)]))
}

/// The action p ↦ R p + v₀ (or R p with no vectors) and its Jacobians.
fn act_jac<T: Real, const DOF: usize>(
    r: &Matrix3<T>,
    v0: Option<Vector3<T>>,
    p: &Vector3<T>,
) -> (Vector3<T>, SMatrix<T, 3, DOF>, Matrix3<T>) {
    let mut j = SMatrix::<T, 3, DOF>::zeros();
    j.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-r * skew(p)));
    let mut out = r * p;
    if let Some(v0) = v0 {
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(r);
        out += v0;
    }
    (out, j, *r)
}

fn write_vectors<T: Real, const K: usize>(f: &mut core::fmt::Formatter<'_>, v: &SMatrix<T, 3, K>) -> core::fmt::Result {
    f.write_str("[")?;
    for i in 0..K {
        if i > 0 {
            f.write_str(", ")?;
        }
        crate::fmt::list(f, &[v[(0, i)], v[(1, i)], v[(2, i)]])?;
    }
    f.write_str("]")
}

// ---- SE_k(3) --------------------------------------------------------------------------------------------------

/// SE_k(3): a rotation R and k vectors vᵢ that all rotate with it, (R₁, vᵢ)(R₂, wᵢ) = (R₁R₂, vᵢ + R₁wᵢ).
/// DOF must be 3 + 3K. Tangent = [θ; ρ₁; …; ρₖ].
///
/// SE(3) is k = 1 and SE₂(3) is k = 2, up to tangent layout. Larger k carries landmarks (InEKF SLAM) or contact
/// points (legged robots) in the state. [`act`](LieGroup::act) is p ↦ R p + v₁, treating the first vector as the
/// position.
///
/// ```
/// use lie_geometry::{LieGroup, SEK3};
/// // Rotation, position, velocity and two landmarks.
/// type State = SEK3<f64, 4, 15>;
/// let x = State::exp(&nalgebra::SVector::<f64, 15>::repeat(0.1));
/// assert!((x.log() - nalgebra::SVector::<f64, 15>::repeat(0.1)).norm() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct SEK3<T: Real, const K: usize, const DOF: usize> {
    so3: SO3<T>,
    v: SMatrix<T, 3, K>,
}

impl<T: Real, const K: usize, const DOF: usize> SEK3<T, K, DOF> {
    const DOF_OK: () = assert!(DOF == 3 + 3 * K, "SEK3<T, K, DOF> needs DOF = 3 + 3K");

    /// From a rotation and the k vectors as the columns of a 3 × k matrix.
    pub fn new(so3: SO3<T>, vectors: SMatrix<T, 3, K>) -> Self {
        let () = Self::DOF_OK;
        Self { so3, v: vectors }
    }
    pub fn so3(&self) -> &SO3<T> {
        &self.so3
    }
    pub fn rotation(&self) -> Matrix3<T> {
        self.so3.rotation()
    }
    /// The vectors, one per column.
    pub fn vectors(&self) -> &SMatrix<T, 3, K> {
        &self.v
    }
    /// The i-th vector.
    pub fn vector(&self, i: usize) -> Vector3<T> {
        self.v.column(i).into()
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> SEK3<U, K, DOF> {
        SEK3 { so3: self.so3.cast(), v: self.v.map(nalgebra::convert) }
    }
}

impl<T: Real, const K: usize, const DOF: usize> LieGroup<DOF, 3> for SEK3<T, K, DOF> {
    /// The (3 + k) × (3 + k) matrix [[R, v₁ … vₖ], [0, I]].
    type Matrix = DMatrix<T>;

    fn identity() -> Self {
        Self::new(SO3::identity(), SMatrix::zeros())
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        Self::new(inv, -(inv.rotation() * self.v))
    }
    fn compose(&self, o: &Self) -> Self {
        Self::new(self.so3.compose(&o.so3), self.v + self.rotation() * o.v)
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        let q = self.so3.act(p);
        if K > 0 { q + self.vector(0) } else { q }
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, DOF>, Matrix3<T>) {
        act_jac(&self.rotation(), (K > 0).then(|| self.vector(0)), p)
    }
    fn exp(tau: &Tangent<T, DOF>) -> Self {
        let () = Self::DOF_OK;
        let th = theta(tau);
        let j = so3_ljac_with(&th, &Angle::of(&th));
        Self::new(SO3::exp(&th), SMatrix::from_fn(|r, i| (j * rho(tau, i))[r]))
    }
    fn log(&self) -> Tangent<T, DOF> {
        let th = self.so3.log();
        let ji = so3_ljac_inv_with(&th, &Angle::of(&th));
        join(&th, |i| ji * self.vector(i))
    }
    fn adj(&self) -> Jacobian<T, DOF> {
        adj(&self.rotation(), |i| self.vector(i))
    }
    fn rjac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac(&-tau)
    }
    fn ljac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac(tau)
    }
    fn rjac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_inv(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_inv(tau)
    }
    fn small_adj(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        small_adj(tau)
    }
    fn hat(tau: &Tangent<T, DOF>) -> DMatrix<T> {
        hat(tau)
    }
    fn vee(m: &DMatrix<T>) -> Tangent<T, DOF> {
        vee(m)
    }
    fn to_matrix(&self) -> DMatrix<T> {
        matrix::<T, DOF>(&self.rotation(), |i| self.vector(i), T::one())
    }
    fn normalize(&mut self) {
        self.so3.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let so3 = SO3::random(rng);
        Self::new(so3, SMatrix::from_fn(|_, _| crate::random::uniform_vector::<T, R, 1>(rng)[0]))
    }
}

impl_group_ops!([const K: usize, const DOF: usize] SEK3<T, K, DOF>, DOF, 3);

impl<T: Real, const K: usize, const DOF: usize> core::fmt::Display for SEK3<T, K, DOF> {
    /// `SEK3 { q: [w, x, y, z], v: [[x, y, z], …] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SEK3 { q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", v: ")?;
        write_vectors(f, &self.v)?;
        f.write_str(" }")
    }
}

// ---- Two-frame groups -----------------------------------------------------------------------------------------

/// The two-frame group SO(3)₊K,L of Barrau and Bonnabel ("The Geometry of Navigation Problems", IEEE Transactions
/// on Automatic Control, 2022, doi:10.1109/TAC.2022.3144328): a rotation R, K vectors xᵢ in the world frame and L
/// vectors yⱼ in the body frame, with the product of their Definition 9, Eq. (10),
///
/// (R₁, xᵢ, yⱼ) · (R₂, x′ᵢ, y′ⱼ) = (R₁R₂, xᵢ + R₁ x′ᵢ, R₂ᵀ yⱼ + y′ⱼ),
///
/// and the inverse (Rᵀ, −Rᵀ xᵢ, −R yⱼ) of their Eq. (11). DOF must be 3 + 3(K + L). Tangent = [θ; ρ for each x;
/// ρ for each y], the layout of their Proposition 9, whose Exp (Eq. 54) is xᵢ = Jl(θ) ρᵢ and yⱼ = Jl(−θ) ρⱼ.
/// With L = 0 it is SE_k(3), as the paper notes.
///
/// World-frame vectors (position, velocity) compose as in SE_k(3); body-frame vectors (IMU biases) are rotated
/// by the *right* factor. The map (R, x, y) ↦ (R, x, R y) is an isomorphism onto SE_{K+L}(3) whose derivative at
/// the identity is the identity (this library's observation, checked by its tests), so the adjoint and the
/// Jacobians are those of [`SEK3`] on the vectors (xᵢ, R yⱼ); what differs is the stored state and the error it
/// induces: a right perturbation moves a body-frame vector in the body frame. [`act`](LieGroup::act) is
/// p ↦ R p + x₁.
///
/// ```
/// use lie_geometry::{LieGroup, TwoFrame};
/// // Rotation, velocity and position in the world frame; gyro and accelerometer biases in the body frame.
/// type Nav = TwoFrame<f64, 2, 2, 15>;
/// let x = Nav::exp(&nalgebra::SVector::<f64, 15>::repeat(0.1));
/// assert!(x.compose(&x.inverse()).log().norm() < 1e-12);
/// // The biases are stored in the body frame.
/// let b = x.body().column(0);
/// # let _ = b;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct TwoFrame<T: Real, const K: usize, const L: usize, const DOF: usize> {
    so3: SO3<T>,
    x: SMatrix<T, 3, K>,
    y: SMatrix<T, 3, L>,
}

impl<T: Real, const K: usize, const L: usize, const DOF: usize> TwoFrame<T, K, L, DOF> {
    const DOF_OK: () = assert!(DOF == 3 + 3 * (K + L), "TwoFrame<T, K, L, DOF> needs DOF = 3 + 3(K + L)");

    /// From a rotation, the world-frame vectors and the body-frame vectors, one per column.
    pub fn new(so3: SO3<T>, world: SMatrix<T, 3, K>, body: SMatrix<T, 3, L>) -> Self {
        let () = Self::DOF_OK;
        Self { so3, x: world, y: body }
    }
    pub fn so3(&self) -> &SO3<T> {
        &self.so3
    }
    pub fn rotation(&self) -> Matrix3<T> {
        self.so3.rotation()
    }
    /// The world-frame vectors, one per column.
    pub fn world(&self) -> &SMatrix<T, 3, K> {
        &self.x
    }
    /// The body-frame vectors, one per column.
    pub fn body(&self) -> &SMatrix<T, 3, L> {
        &self.y
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> TwoFrame<U, K, L, DOF> {
        TwoFrame { so3: self.so3.cast(), x: self.x.map(nalgebra::convert), y: self.y.map(nalgebra::convert) }
    }
    /// The i-th vector of the SE_{K+L}(3) image: xᵢ, then R yⱼ.
    fn image(&self, r: &Matrix3<T>, i: usize) -> Vector3<T> {
        if i < K { self.x.column(i).into() } else { r * self.y.column(i - K) }
    }
}

impl<T: Real, const K: usize, const L: usize, const DOF: usize> LieGroup<DOF, 3> for TwoFrame<T, K, L, DOF> {
    /// The matrix of the SE_{K+L}(3) image, [[R, x₁ … x_K, R y₁ … R y_L], [0, I]].
    type Matrix = DMatrix<T>;

    fn identity() -> Self {
        Self::new(SO3::identity(), SMatrix::zeros(), SMatrix::zeros())
    }
    fn inverse(&self) -> Self {
        let inv = self.so3.inverse();
        Self::new(inv, -(inv.rotation() * self.x), -(self.rotation() * self.y))
    }
    fn compose(&self, o: &Self) -> Self {
        Self::new(self.so3.compose(&o.so3), self.x + self.rotation() * o.x, o.rotation().transpose() * self.y + o.y)
    }
    fn act(&self, p: &Vector3<T>) -> Vector3<T> {
        let q = self.so3.act(p);
        if K > 0 { q + Vector3::from(self.x.column(0)) } else { q }
    }
    fn act_jac(&self, p: &Vector3<T>) -> (Vector3<T>, SMatrix<T, 3, DOF>, Matrix3<T>) {
        act_jac(&self.rotation(), (K > 0).then(|| self.x.column(0).into()), p)
    }
    fn exp(tau: &Tangent<T, DOF>) -> Self {
        let () = Self::DOF_OK;
        let th = theta(tau);
        let j = so3_ljac_with(&th, &Angle::of(&th));
        let so3 = SO3::exp(&th);
        let rt_j = so3.rotation().transpose() * j;
        Self::new(
            so3,
            SMatrix::from_fn(|r, i| (j * rho(tau, i))[r]),
            SMatrix::from_fn(|r, i| (rt_j * rho(tau, K + i))[r]),
        )
    }
    fn log(&self) -> Tangent<T, DOF> {
        let th = self.so3.log();
        let ji = so3_ljac_inv_with(&th, &Angle::of(&th));
        let r = self.rotation();
        join(&th, |i| ji * self.image(&r, i))
    }
    fn adj(&self) -> Jacobian<T, DOF> {
        let r = self.rotation();
        adj(&r, |i| self.image(&r, i))
    }
    fn rjac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac(&-tau)
    }
    fn ljac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac(tau)
    }
    fn rjac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_inv(&-tau)
    }
    fn ljac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_inv(tau)
    }
    fn small_adj(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        small_adj(tau)
    }
    fn hat(tau: &Tangent<T, DOF>) -> DMatrix<T> {
        hat(tau)
    }
    fn vee(m: &DMatrix<T>) -> Tangent<T, DOF> {
        vee(m)
    }
    fn to_matrix(&self) -> DMatrix<T> {
        let r = self.rotation();
        matrix::<T, DOF>(&r, |i| self.image(&r, i), T::one())
    }
    fn normalize(&mut self) {
        self.so3.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let so3 = SO3::random(rng);
        let mut u = || crate::random::uniform_vector::<T, R, 1>(rng)[0];
        let x = SMatrix::from_fn(|_, _| u());
        let y = SMatrix::from_fn(|_, _| u());
        Self::new(so3, x, y)
    }
}

impl_group_ops!([const K: usize, const L: usize, const DOF: usize] TwoFrame<T, K, L, DOF>, DOF, 3);

impl<T: Real, const K: usize, const L: usize, const DOF: usize> core::fmt::Display for TwoFrame<T, K, L, DOF> {
    /// `TwoFrame { q: [w, x, y, z], world: [[x, y, z], …], body: [[x, y, z], …] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("TwoFrame { q: ")?;
        crate::fmt::quat(f, self.so3.quaternion())?;
        f.write_str(", world: ")?;
        write_vectors(f, &self.x)?;
        f.write_str(", body: ")?;
        write_vectors(f, &self.y)?;
        f.write_str(" }")
    }
}
