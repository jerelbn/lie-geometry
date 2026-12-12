//! S²: unit vectors (directions, bearing vectors, gravity), as a 2-DOF manifold.
//!
//! S² is not a Lie group: there is no continuous group product on the sphere (the hairy-ball theorem), so it
//! implements [`Manifold`] but not [`LieGroup`]. Its retraction is the exponential map of the sphere in a local
//! tangent basis B(p) = [b₁ b₂] (3 × 2, orthonormal, ⊥ p), the construction of GTSAM's `Unit3`:
//!
//! * p ⊕ δ = cos‖δ‖ p + sin‖δ‖ / ‖δ‖ · B(p) δ (a geodesic step),
//! * q ⊖ p = B(p)ᵀ log_p(q), with log_p(q) = θ (q − (p·q) p) / ‖q − (p·q) p‖ and θ the angle between them.
//!
//! B(p) uses the coordinate axis n on which p has the smallest component: b₁ = (p × n)/‖p × n‖, b₂ = p × b₁. It is
//! smooth away from the points where the choice of n switches, and the Jacobians below are exact there.
//! `q ⊖ p` is undefined for antipodal q = −p.

use simba::scalar::SupersetOf;
use crate::scalar::{skew, Angle, Real, LOG_K};
use crate::so3::SO3;
use crate::traits::{impl_manifold_extras, Jacobian, LieGroup, Manifold, Tangent};
use nalgebra::{Matrix3, SMatrix, Vector2, Vector3};

/// A unit vector in R³.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct S2<T: Real> {
    p: Vector3<T>,
}

impl<T: Real> S2<T> {
    /// From any non-zero vector; normalizes.
    pub fn new(v: Vector3<T>) -> Self {
        Self { p: v.normalize() }
    }
    pub fn vector(&self) -> &Vector3<T> {
        &self.p
    }
    /// The same direction with another scalar type, such as `f32` from `f64`.
    pub fn cast<U: Real + SupersetOf<T>>(&self) -> S2<U> {
        S2::new(self.p.map(nalgebra::convert))
    }
    /// The tangent basis B(p) (3 × 2).
    pub fn basis(&self) -> SMatrix<T, 3, 2> {
        let (b1, b2, _, _) = self.basis_with_derivatives();
        SMatrix::<T, 3, 2>::from_columns(&[b1, b2])
    }
    /// The angle between two unit vectors, robust near 0 and π.
    pub fn angle_to(&self, other: &Self) -> T {
        self.p.cross(&other.p).norm().atan2(self.p.dot(&other.p))
    }
    /// The rotated direction R p.
    pub fn rotate(&self, r: &SO3<T>) -> Self {
        Self { p: r.act(&self.p) }
    }
    /// The direction R p and its Jacobians with respect to R (right perturbation, 2 × 3) and to p (2 × 2).
    pub fn rotate_jac(&self, r: &SO3<T>) -> (Self, SMatrix<T, 2, 3>, Jacobian<T, 2>) {
        let (q, j_r, j_p) = r.act_jac(&self.p);
        let out = Self { p: q };
        let bq = out.basis().transpose();
        (out, bq * j_r, bq * j_p * self.basis())
    }
    #[cfg(feature = "rand")]
    pub fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        loop {
            let v: Vector3<T> = crate::random::uniform_vector(rng);
            let n2 = v.norm_squared();
            if n2 > crate::scalar::c(1e-4) && n2 <= T::one() {
                return Self::new(v);
            }
        }
    }

    /// b₁, b₂, db₁/dp, db₂/dp (derivatives of the unconstrained construction, 3 × 3).
    fn basis_with_derivatives(&self) -> (Vector3<T>, Vector3<T>, Matrix3<T>, Matrix3<T>) {
        let p = &self.p;
        let a = p.map(|x| x.abs());
        let n = if a.x <= a.y && a.x <= a.z {
            Vector3::x()
        } else if a.y <= a.z {
            Vector3::y()
        } else {
            Vector3::z()
        };
        let m = p.cross(&n);
        let mn = m.norm();
        let b1 = m / mn;
        let b2 = p.cross(&b1);
        let db1 = (Matrix3::identity() - b1 * b1.transpose()) * (-skew(&n)) / mn;
        let db2 = -skew(&b1) + skew(p) * db1;
        (b1, b2, db1, db2)
    }

    /// log_p(q) ∈ R³ (tangent at p) and the pieces its Jacobians need: (θ/s, k, c, r) with r = q − c p.
    fn log_parts(p: &Vector3<T>, q: &Vector3<T>) -> (Vector3<T>, T, T, T, Vector3<T>) {
        let cos = p.dot(q);
        let sin = p.cross(q).norm();
        let theta = sin.atan2(cos);
        // The angle's sin and cos are those of the two vectors, which are sin θ and cos θ for unit vectors.
        let a = Angle { t2: theta * theta, t: theta, sin, cos };
        let theta_over_s = T::one() / a.sinc();
        let k = a.eval(&LOG_K, |a| (a.cos - theta_over_s) / (a.sin * a.sin));
        let r = q - p * cos;
        (r * theta_over_s, theta_over_s, k, cos, r)
    }
}

impl<T: Real> Manifold<2> for S2<T> {
    type Scalar = T;

    fn plus(&self, delta: &Tangent<T, 2>) -> Self {
        let w = self.basis() * delta;
        let a = Angle::full(delta.norm_squared());
        Self::new(self.p * a.cos + w * a.sinc())
    }
    fn minus(&self, other: &Self) -> Tangent<T, 2> {
        let (l, ..) = Self::log_parts(&other.p, &self.p);
        other.basis().transpose() * l
    }
    fn plus_jac(&self, delta: &Tangent<T, 2>) -> (Self, Jacobian<T, 2>, Jacobian<T, 2>) {
        let (b1, b2, db1, db2) = self.basis_with_derivatives();
        let bp = SMatrix::<T, 3, 2>::from_columns(&[b1, b2]);
        let w = bp * delta;
        let a = Angle::full(delta.norm_squared());
        let (cos_a, sc) = (a.cos, a.sinc());
        let q = Self::new(self.p * cos_a + w * sc);
        let bq = q.basis().transpose();
        let dq_dw = Matrix3::identity() * sc - self.p * w.transpose() * sc + w * w.transpose() * a.sinc_deriv();
        let dq_dp = Matrix3::identity() * cos_a + (db1 * delta[0] + db2 * delta[1]) * sc;
        (q, bq * dq_dp * bp, bq * dq_dw * bp)
    }
    fn minus_jac(&self, other: &Self) -> (Tangent<T, 2>, Jacobian<T, 2>, Jacobian<T, 2>) {
        let (q, p) = (&self.p, &other.p);
        let (b1, b2, db1, db2) = other.basis_with_derivatives();
        let bp = SMatrix::<T, 3, 2>::from_columns(&[b1, b2]);
        let bq = self.basis();
        let (l, ts, k, cos, r) = Self::log_parts(p, q);
        let i = Matrix3::<T>::identity();
        let rr = r * r.transpose();
        let dl_dq = (i - p * p.transpose()) * ts + rr * k - r * p.transpose();
        let dl_dp = -(i * cos + p * q.transpose()) * ts - rr * (k * cos) - r * q.transpose();
        // τ = Bᵀ(p) l: the basis also moves with p.
        let mut dtau_dp = bp.transpose() * dl_dp;
        let (g1, g2) = (l.transpose() * db1, l.transpose() * db2);
        let mut row0 = dtau_dp.row_mut(0);
        row0 += g1;
        let mut row1 = dtau_dp.row_mut(1);
        row1 += g2;
        let tau = Vector2::new(b1.dot(&l), b2.dot(&l));
        (tau, bp.transpose() * dl_dq * bq, dtau_dp * bp)
    }
}

impl_manifold_extras!(S2, 2);

impl<T: Real> core::fmt::Display for S2<T> {
    /// `S2 [x, y, z]`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("S2 ")?;
        crate::fmt::list(f, self.p.as_slice())
    }
}
