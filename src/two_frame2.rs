//! The planar two-frame group and SE_k(2); see [`TwoFrame2`].

use crate::scalar::{Angle, Real};
use crate::se2::SE2;
use crate::so2::SO2;
use crate::traits::{impl_group_ops, Jacobian, LieGroup, Tangent};
use nalgebra::{DMatrix, Matrix2, Matrix3, SMatrix, Vector2, Vector3};
use simba::scalar::SupersetOf;

/// The planar two-frame group SO(2)₊K,L of Barrau and Bonnabel ("The Geometry of Navigation Problems", IEEE
/// Transactions on Automatic Control, 2022): a heading R ∈ SO(2), K vectors xᵢ of R² in the world frame and L
/// vectors yⱼ in the body frame, with the product of their Eq. (10),
///
/// (R₁, xᵢ, yⱼ) · (R₂, x′ᵢ, y′ⱼ) = (R₁R₂, xᵢ + R₁ x′ᵢ, R₂ᵀ yⱼ + y′ⱼ).
///
/// Tangent = [θ; ρ for each x; ρ for each y] (1 + 2(K + L) DOF), and by their Proposition 9 Exp is
/// xᵢ = ν₂(θ) ρᵢ and yⱼ = ν₂(−θ) ρⱼ, with ν₂(θ) = (sin θ/θ) I + ((1 − cos θ)/θ) J the SO(2) left Jacobian
/// acting on R². With L = 0 this is SE_k(2) ([`SEK2`]), and with K = 1, L = 0 it is SE(2) with the tangent
/// reordered to [θ; ρ].
///
/// As in 3D, (R, x, y) ↦ (R, x, R y) is an isomorphism onto SE_{K+L}(2) whose derivative at the identity is the
/// identity (this library's observation, checked by its tests), so every Jacobian is assembled from SE(2)'s closed forms, one vector at a time: on the vectors
/// (xᵢ, R yⱼ), Ad = [[1, 0], [−J vᵢ, R]], ad = [[0, 0], [−J ρᵢ, θJ]] and Jl = [[1, 0], [qᵢ, ν₂(θ)]], with qᵢ the
/// θ-column of SE(2)'s left Jacobian at [ρᵢ; θ].
///
/// ```
/// use lie_geometry::{LieGroup, TwoFrame2};
/// // Heading, position and velocity in the world frame; an odometry bias in the body frame.
/// type Planar = TwoFrame2<f64, 2, 1, 7>;
/// let x = Planar::exp(&nalgebra::SVector::<f64, 7>::repeat(0.1));
/// assert!((x.log() - nalgebra::SVector::<f64, 7>::repeat(0.1)).norm() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(deserialize = "T: Real + serde::Deserialize<'de>")))]
pub struct TwoFrame2<T: Real, const K: usize, const L: usize, const DOF: usize> {
    so2: SO2<T>,
    x: SMatrix<T, 2, K>,
    y: SMatrix<T, 2, L>,
}

/// SE_k(2): a heading and k co-rotating vectors of R², the planar two-frame group with no body-frame vectors.
/// DOF must be 1 + 2K.
pub type SEK2<T, const K: usize, const DOF: usize> = TwoFrame2<T, K, 0, DOF>;

impl<T: Real, const K: usize, const L: usize, const DOF: usize> TwoFrame2<T, K, L, DOF> {
    const DOF_OK: () = assert!(DOF == 1 + 2 * (K + L), "TwoFrame2<T, K, L, DOF> needs DOF = 1 + 2(K + L)");

    /// From a heading, the world-frame vectors and the body-frame vectors, one per column.
    pub fn new(so2: SO2<T>, world: SMatrix<T, 2, K>, body: SMatrix<T, 2, L>) -> Self {
        let () = Self::DOF_OK;
        Self { so2, x: world, y: body }
    }
    pub fn so2(&self) -> &SO2<T> {
        &self.so2
    }
    pub fn rotation(&self) -> Matrix2<T> {
        self.so2.rotation()
    }
    pub fn angle(&self) -> T {
        self.so2.angle()
    }
    /// The world-frame vectors, one per column.
    pub fn world(&self) -> &SMatrix<T, 2, K> {
        &self.x
    }
    /// The body-frame vectors, one per column.
    pub fn body(&self) -> &SMatrix<T, 2, L> {
        &self.y
    }
    /// The same element with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> TwoFrame2<U, K, L, DOF> {
        TwoFrame2 { so2: self.so2.cast(), x: self.x.map(nalgebra::convert), y: self.y.map(nalgebra::convert) }
    }
    /// The i-th vector of the SE_{K+L}(2) image: xᵢ, then R yⱼ.
    fn image(&self, r: &Matrix2<T>, i: usize) -> Vector2<T> {
        if i < K { self.x.column(i).into() } else { r * self.y.column(i - K) }
    }
}

const fn count<const DOF: usize>() -> usize {
    (DOF - 1) / 2
}

fn rho<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>, i: usize) -> Vector2<T> {
    tau.fixed_rows::<2>(1 + 2 * i).into()
}

/// −J v = (v_y, −v_x).
fn minus_perp<T: Real>(v: &Vector2<T>) -> Vector2<T> {
    Vector2::new(v.y, -v.x)
}

/// ν₂(θ) = (sin θ/θ) I + ((1 − cos θ)/θ) J.
fn nu<T: Real>(theta: T) -> Matrix2<T> {
    let a = Angle::new(theta * theta);
    let (s, c) = (a.sinc(), theta * a.one_minus_cos());
    Matrix2::new(s, -c, c, s)
}

/// [[d₀₀, 0], [colᵢ, d]] with `col(i)` the first-column block and `d` every diagonal 2 × 2 block.
fn lower<T: Real, const DOF: usize>(d00: T, d: &Matrix2<T>, col: impl Fn(usize) -> Vector2<T>) -> Jacobian<T, DOF> {
    let mut m = Jacobian::<T, DOF>::zeros();
    m[(0, 0)] = d00;
    for i in 0..count::<DOF>() {
        m.fixed_view_mut::<2, 1>(1 + 2 * i, 0).copy_from(&col(i));
        m.fixed_view_mut::<2, 2>(1 + 2 * i, 1 + 2 * i).copy_from(d);
    }
    m
}

/// SE(2)'s left Jacobian, or its inverse, at [ρᵢ; θ].
fn se2_block<T: Real>(rho: &Vector2<T>, theta: T, inv: bool) -> Matrix3<T> {
    let t = Vector3::new(rho.x, rho.y, theta);
    if inv { SE2::ljac_inv(&t) } else { SE2::ljac(&t) }
}

fn ljac_impl<T: Real, const DOF: usize>(tau: &Tangent<T, DOF>, inv: bool) -> Jacobian<T, DOF> {
    let theta = tau[0];
    let d = se2_block(&Vector2::zeros(), theta, inv).fixed_view::<2, 2>(0, 0).into_owned();
    lower(T::one(), &d, |i| se2_block(&rho(tau, i), theta, inv).fixed_view::<2, 1>(0, 2).into_owned())
}

fn matrix<T: Real, const DOF: usize>(r: &Matrix2<T>, v: impl Fn(usize) -> Vector2<T>, corner: T) -> DMatrix<T> {
    let n = count::<DOF>();
    let mut m = DMatrix::zeros(2 + n, 2 + n);
    m.view_mut((0, 0), (2, 2)).copy_from(r);
    for i in 0..n {
        m.view_mut((0, 2 + i), (2, 1)).copy_from(&v(i));
        m[(2 + i, 2 + i)] = corner;
    }
    m
}

impl<T: Real, const K: usize, const L: usize, const DOF: usize> LieGroup<DOF, 2> for TwoFrame2<T, K, L, DOF> {
    /// The matrix of the SE_{K+L}(2) image, [[R, x₁ … x_K, R y₁ … R y_L], [0, I]].
    type Matrix = DMatrix<T>;

    fn identity() -> Self {
        Self::new(SO2::identity(), SMatrix::zeros(), SMatrix::zeros())
    }
    fn inverse(&self) -> Self {
        let inv = self.so2.inverse();
        Self::new(inv, -(inv.rotation() * self.x), -(self.rotation() * self.y))
    }
    fn compose(&self, o: &Self) -> Self {
        Self::new(self.so2.compose(&o.so2), self.x + self.rotation() * o.x, o.rotation().transpose() * self.y + o.y)
    }
    fn act(&self, p: &Vector2<T>) -> Vector2<T> {
        let q = self.so2.act(p);
        if K > 0 { q + Vector2::from(self.x.column(0)) } else { q }
    }
    fn act_jac(&self, p: &Vector2<T>) -> (Vector2<T>, SMatrix<T, 2, DOF>, Matrix2<T>) {
        let r = self.rotation();
        let mut j = SMatrix::<T, 2, DOF>::zeros();
        j.set_column(0, &(r * Vector2::new(-p.y, p.x)));
        if K > 0 {
            j.fixed_view_mut::<2, 2>(0, 1).copy_from(&r);
        }
        (self.act(p), j, r)
    }
    fn exp(tau: &Tangent<T, DOF>) -> Self {
        let () = Self::DOF_OK;
        let so2 = SO2::exp(&Tangent::<T, 1>::new(tau[0]));
        let (n, nb) = (nu(tau[0]), nu(-tau[0]));
        Self::new(so2, SMatrix::from_fn(|r, i| (n * rho(tau, i))[r]), SMatrix::from_fn(|r, i| (nb * rho(tau, K + i))[r]))
    }
    fn log(&self) -> Tangent<T, DOF> {
        let theta = self.so2.angle();
        let r = self.rotation();
        let ni = nu(theta).try_inverse().expect("ν₂ is invertible for |θ| < 2π");
        let mut out = Tangent::<T, DOF>::zeros();
        out[0] = theta;
        for i in 0..K + L {
            out.fixed_rows_mut::<2>(1 + 2 * i).copy_from(&(ni * self.image(&r, i)));
        }
        out
    }
    fn adj(&self) -> Jacobian<T, DOF> {
        let r = self.rotation();
        lower(T::one(), &r, |i| minus_perp(&self.image(&r, i)))
    }
    fn rjac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_impl(&-tau, false)
    }
    fn ljac(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_impl(tau, false)
    }
    fn rjac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_impl(&-tau, true)
    }
    fn ljac_inv(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        ljac_impl(tau, true)
    }
    fn small_adj(tau: &Tangent<T, DOF>) -> Jacobian<T, DOF> {
        let theta = tau[0];
        lower(T::zero(), &Matrix2::new(T::zero(), -theta, theta, T::zero()), |i| minus_perp(&rho(tau, i)))
    }
    fn hat(tau: &Tangent<T, DOF>) -> DMatrix<T> {
        let theta = tau[0];
        matrix::<T, DOF>(&Matrix2::new(T::zero(), -theta, theta, T::zero()), |i| rho(tau, i), T::zero())
    }
    fn vee(m: &DMatrix<T>) -> Tangent<T, DOF> {
        let mut out = Tangent::<T, DOF>::zeros();
        out[0] = m[(1, 0)];
        for i in 0..count::<DOF>() {
            out[1 + 2 * i] = m[(0, 2 + i)];
            out[2 + 2 * i] = m[(1, 2 + i)];
        }
        out
    }
    fn to_matrix(&self) -> DMatrix<T> {
        let r = self.rotation();
        matrix::<T, DOF>(&r, |i| self.image(&r, i), T::one())
    }
    fn normalize(&mut self) {
        self.so2.normalize();
    }
    #[cfg(feature = "rand")]
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let so2 = SO2::random(rng);
        let mut u = || crate::random::uniform_vector::<T, R, 1>(rng)[0];
        let x = SMatrix::from_fn(|_, _| u());
        let y = SMatrix::from_fn(|_, _| u());
        Self::new(so2, x, y)
    }
}

impl_group_ops!([const K: usize, const L: usize, const DOF: usize] TwoFrame2<T, K, L, DOF>, DOF, 2);

impl<T: Real, const K: usize, const L: usize, const DOF: usize> core::fmt::Display for TwoFrame2<T, K, L, DOF> {
    /// `TwoFrame2 { θ: θ, world: [[x, y], …], body: [[x, y], …] }`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let cols = |f: &mut core::fmt::Formatter<'_>, n: usize, col: &dyn Fn(usize) -> [T; 2]| {
            f.write_str("[")?;
            for i in 0..n {
                if i > 0 {
                    f.write_str(", ")?;
                }
                crate::fmt::list(f, &col(i))?;
            }
            f.write_str("]")
        };
        f.write_str("TwoFrame2 { θ: ")?;
        core::fmt::Display::fmt(&self.so2.angle(), f)?;
        f.write_str(", world: ")?;
        cols(f, K, &|i| [self.x[(0, i)], self.x[(1, i)]])?;
        f.write_str(", body: ")?;
        cols(f, L, &|i| [self.y[(0, i)], self.y[(1, i)]])?;
        f.write_str(" }")
    }
}
