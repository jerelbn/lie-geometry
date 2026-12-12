//! Conversions, casts, formatting, equality, angles near π, S² near its basis switch, f32 Jacobians, B-spline
//! derivatives and serde.

mod common;

use approx::AbsDiffEq;
use common::{assert_close, num_jac_mm, num_jac_mv, rng};
use lie_geometry::algorithms::{cubic_bspline, cubic_bspline_jac};
use lie_geometry::prelude::*;
use nalgebra::{Isometry2, Isometry3, Matrix3, Rotation3, SVector, UnitComplex, UnitQuaternion, Vector2, Vector3};
use std::f64::consts::PI;

#[test]
fn log_near_pi() {
    let mut r = rng();
    for angle in [PI - 1e-9, PI - 1e-6, PI - 1e-3] {
        for _ in 0..5 {
            let rho: Vector3<f64> = lie_geometry::random::uniform_vector(&mut r);
            let axis = lie_geometry::random::uniform_vector::<f64, _, 3>(&mut r).normalize() * angle;
            let tau = SVector::<f64, 6>::from_iterator(rho.iter().chain(axis.iter()).copied());
            let x = SE3::<f64>::exp(&tau);
            assert!(SE3::exp(&x.log()).is_approx(&x, 1e-8), "SE3 exp(log) at θ = {angle}");
            assert!((x.so3().angle() - angle).abs() < 1e-7, "SO3 angle at θ = {angle}");

            let tau2 = SVector::<f64, 3>::new(rho.x, rho.y, angle);
            let y = SE2::<f64>::exp(&tau2);
            assert!(SE2::exp(&y.log()).is_approx(&y, 1e-8), "SE2 exp(log) at θ = {angle}");
            assert_close(&y.log(), &tau2, 1e-6, "SE2 log(exp) near π");
        }
    }
}

#[test]
fn so3_angle_matches_log() {
    let mut r = rng();
    for _ in 0..50 {
        let x = SO3::<f64>::random(&mut r);
        assert!((x.angle() - x.log().norm()).abs() < 1e-12);
        // The double cover: −q is the same rotation.
        let neg = SO3::from_quaternion(UnitQuaternion::new_unchecked(-x.quaternion().into_inner()));
        assert!((neg.angle() - x.angle()).abs() < 1e-12);
        assert!(neg.abs_diff_eq(&x, 1e-12), "q and −q are approximately equal");
    }
}

#[test]
fn from_rotation_matrix_projects() {
    let mut r = rng();
    for _ in 0..10 {
        let x = SO3::<f64>::random(&mut r);
        let noise = Matrix3::from_fn(|i, j| 1e-4 * ((i * 3 + j) as f64 - 4.0));
        let y = SO3::from_rotation_matrix(&(x.rotation() + noise));
        let ry = y.rotation();
        assert!((ry.transpose() * ry - Matrix3::identity()).abs().max() < 1e-12, "orthonormal");
        assert!(y.is_approx(&x, 1e-3), "close to the original");
        // An exact rotation is reproduced.
        assert!(SO3::from_rotation_matrix(&x.rotation()).is_approx(&x, 1e-12));
    }
}

#[test]
fn nalgebra_conversions() {
    let mut r = rng();
    let x = SE3::<f64>::random(&mut r);
    let iso: Isometry3<f64> = x.into();
    let p = Vector3::new(0.3, -1.0, 2.0);
    assert_close(&(iso * nalgebra::Point3::from(p)).coords, &x.act(&p), 1e-12, "Isometry3 action");
    assert!(SE3::from(iso).is_approx(&x, 1e-12));

    let y = SE2::<f64>::random(&mut r);
    let iso: Isometry2<f64> = y.into();
    let q = Vector2::new(0.5, -0.25);
    assert_close(&(iso * nalgebra::Point2::from(q)).coords, &y.act(&q), 1e-12, "Isometry2 action");
    assert!(SE2::from(iso).is_approx(&y, 1e-12));

    let z = *y.so2();
    let uc: UnitComplex<f64> = z.into();
    assert!((uc.angle() - z.angle()).abs() < 1e-12);
    assert!(SO2::from(nalgebra::Rotation2::from(z)).is_approx(&z, 1e-12));

    let w = *x.so3();
    let rot: Rotation3<f64> = w.into();
    assert_close(rot.matrix(), &w.rotation(), 1e-15, "Rotation3");
    assert!(SO3::from(rot).is_approx(&w, 1e-12));
    let uq: UnitQuaternion<f64> = w.into();
    assert_eq!(SO3::from(uq), w);
}

#[test]
fn casts() {
    let mut r = rng();
    let x = SGal3::<f64>::random(&mut r);
    let back = x.cast::<f32>().cast::<f64>();
    assert!(back.is_approx(&x, 1e-6));
    assert!(SE3::<f64>::random(&mut r).cast::<f32>().log().norm().is_finite());
    let s = S2::<f64>::random(&mut r);
    assert!(s.cast::<f32>().cast::<f64>().is_approx(&s, 1e-6));
    let v = Rn::<f64, 3>::random(&mut r);
    assert!(v.cast::<f32>().cast::<f64>().is_approx(&v, 1e-6));
    let e = SE23::<f64>::random(&mut r);
    assert!(e.cast::<f32>().cast::<f64>().is_approx(&e, 1e-6));
    let g = SE2::<f64>::random(&mut r);
    assert!(g.cast::<f32>().cast::<f64>().is_approx(&g, 1e-6));
}

#[test]
fn display_honors_precision() {
    let x = SE3::new(Vector3::new(1.0, 2.0, 3.0), SO3::identity());
    assert_eq!(format!("{x:.1}"), "SE3 { t: [1.0, 2.0, 3.0], q: [1.0, 0.0, 0.0, 0.0] }");
    assert_eq!(format!("{:.2}", SO2::from_angle(0.5)), "SO2 { θ: 0.50 }");
    assert_eq!(format!("{:.1}", SE2::from_xytheta(1.0, -1.0, 0.0)), "SE2 { t: [1.0, -1.0], θ: 0.0 }");
    assert_eq!(format!("{}", Rn::<f64, 2>::new(Vector2::new(1.0, 2.0))), "Rn [1, 2]");
    assert_eq!(format!("{:.1}", S2::new(Vector3::<f64>::z())), "S2 [0.0, 0.0, 1.0]");
    assert!(format!("{:.1}", SE23::<f64>::identity()).starts_with("SE23 { t: [0.0, 0.0, 0.0]"));
    assert!(format!("{:.1}", SGal3::<f64>::identity()).ends_with("s: 0.0 }"));
}

#[test]
fn default_is_identity_and_rn_acts() {
    assert_eq!(SE3::<f64>::default(), SE3::identity());
    assert_eq!(SGal3::<f64>::default(), SGal3::identity());
    assert_eq!(Rn::<f64, 4>::default(), Rn::identity());
    let t = Rn::<f64, 2>::new(Vector2::new(1.0, 2.0));
    assert_eq!(t * Vector2::new(0.5, 0.5), Vector2::new(1.5, 2.5));
}

bundle! {
    /// A bundle for the extra checks.
    pub struct Pair<T> {
        rot: SO3<T> [3, 3],
        pos: Rn<T, 3> [3, 3],
    }
}

#[test]
fn bundle_extras() {
    assert_eq!(Pair::<f64>::default(), Pair::identity());
    let mut r = rng();
    let x = Pair::<f64>::random(&mut r);
    // Members are sampled by their own samplers: SO(3) is uniform, so rotations beyond the
    // tangent-ball default (‖τ‖ ≤ √3) occur.
    let big = (0..200).map(|_| Pair::<f64>::random(&mut r).rot.angle()).fold(0.0, f64::max);
    assert!(big > 3.0_f64.sqrt(), "largest angle {big}");
    let y = x.plus(&SVector::<f64, 6>::repeat(1e-9));
    assert!(x.abs_diff_eq(&y, 1e-8) && !x.abs_diff_eq(&y, 1e-10));
    assert!(Pair::<f64>::hat(&SVector::repeat(0.1)).nrows() == 3 + 4);
}

/// Near the point where B(p) switches its reference axis, the S² Jacobians are still exact on either side.
#[test]
fn s2_near_basis_switch() {
    for eps in [1e-4, -1e-4] {
        let p = S2::new(Vector3::new(0.3, 0.3 + eps, 0.9));
        let q = S2::new(Vector3::new(-0.2, 0.5, 0.8));
        let d = Vector2::new(0.2, -0.1);
        let (_, jp, _) = p.plus_jac(&d);
        assert_close(&jp, &num_jac_mm(&p, |a: &S2<f64>| a.plus(&d)), 1e-6, "plus_jac p near switch");
        let (_, _, jp) = q.minus_jac(&p);
        assert_close(&jp, &num_jac_mv(&p, |b: &S2<f64>| q.minus(b)), 1e-6, "minus_jac p near switch");
        assert!(p.plus(&q.minus(&p)).is_approx(&q, 1e-12));
    }
}

/// In f32, the Jacobians of the higher-order groups stay close to their f64 values on both sides of every
/// series/closed-form switch.
#[test]
fn f32_jacobians() {
    let mut r = rng();
    for scale in [0.3, 0.49, 0.51, 0.99, 1.01, 1.49, 1.51, 2.5] {
        for _ in 0..5 {
            let tau = lie_geometry::random::uniform_vector::<f64, _, 10>(&mut r).normalize() * scale;
            let tau32 = tau.map(|x| x as f32);
            let (j64, j32) = (SGal3::<f64>::rjac(&tau), SGal3::<f32>::rjac(&tau32).map(f64::from));
            assert!((j64 - j32).abs().max() < 2e-6, "SGal3 rjac f32 at ‖τ‖ = {scale}");
            let (j64, j32) = (SGal3::<f64>::rjac_inv(&tau), SGal3::<f32>::rjac_inv(&tau32).map(f64::from));
            assert!((j64 - j32).abs().max() < 2e-5, "SGal3 rjac_inv f32 at ‖τ‖ = {scale}");

            let t6 = tau.fixed_rows::<6>(0).into_owned();
            let x = SE3::<f64>::exp(&t6);
            let (_, jx, jt) = x.rplus_jac(&t6);
            let (_, jx32, jt32) = x.cast::<f32>().rplus_jac(&t6.map(|v| v as f32));
            assert!((jx - jx32.map(f64::from)).abs().max() < 2e-5, "SE3 rplus_jac X in f32");
            assert!((jt - jt32.map(f64::from)).abs().max() < 2e-5, "SE3 rplus_jac τ in f32");
        }
    }
}

/// The spline's velocity, acceleration and control-point Jacobians against finite differences.
fn check_spline<G, const N: usize, const D: usize>()
where
    G: LieGroup<N, D, Scalar = f64>,
{
    let mut r = rng();
    for _ in 0..5 {
        let p: [G; 4] = core::array::from_fn(|_| G::random(&mut r));
        // Keep the segments short enough that every dⱼ is well inside Log's domain.
        let p = [p[0], p[0].rplus(&(p[1].rminus(&p[0]) * 0.5)), p[0].rplus(&(p[2].rminus(&p[0]) * 0.5)), p[3]];
        let p = [p[0], p[1], p[2], p[2].rplus(&(p[3].rminus(&p[2]) * 0.5))];
        for u in [0.0, 0.3, 0.8, 1.0] {
            let s = cubic_bspline_jac(&p[0], &p[1], &p[2], &p[3], u);
            assert!(s.value.is_approx(&cubic_bspline(&p[0], &p[1], &p[2], &p[3], u), 1e-12));

            let h = 1e-5;
            let at = |v: f64| cubic_bspline(&p[0], &p[1], &p[2], &p[3], v);
            let vel = (at(u + h).rminus(&s.value) - at(u - h).rminus(&s.value)) / (2.0 * h);
            assert_close(&s.velocity, &vel, 1e-6, "spline velocity");
            let w = |v: f64| cubic_bspline_jac(&p[0], &p[1], &p[2], &p[3], v).velocity;
            assert_close(&s.acceleration, &((w(u + h) - w(u - h)) / (2.0 * h)), 1e-6, "spline acceleration");

            for k in 0..4 {
                let num = num_jac_mm(&p[k], |pk: &G| {
                    let mut q = p;
                    q[k] = *pk;
                    cubic_bspline(&q[0], &q[1], &q[2], &q[3], u)
                });
                assert_close(&s.jacobians[k], &num, 1e-6, "spline control-point Jacobian");
                let perturbed = |pk: &G| {
                    let mut q = p;
                    q[k] = *pk;
                    cubic_bspline_jac(&q[0], &q[1], &q[2], &q[3], u)
                };
                let num = num_jac_mv(&p[k], |pk: &G| perturbed(pk).velocity);
                assert_close(&s.velocity_jacobians[k], &num, 1e-6, "spline velocity Jacobian");
                let num = num_jac_mv(&p[k], |pk: &G| perturbed(pk).acceleration);
                assert_close(&s.acceleration_jacobians[k], &num, 1e-6, "spline acceleration Jacobian");
            }
        }
    }
}

#[test]
fn spline_derivatives() {
    check_spline::<SO3<f64>, 3, 3>();
    check_spline::<SE3<f64>, 6, 3>();
    check_spline::<SE2<f64>, 3, 2>();
    check_spline::<SGal3<f64>, 10, 3>();
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip() {
    let mut r = rng();
    let x = SGal3::<f64>::random(&mut r);
    let json = serde_json::to_string(&x).unwrap();
    assert_eq!(serde_json::from_str::<SGal3<f64>>(&json).unwrap(), x);
    // Non-unit stored values are normalized; zero ones are rejected.
    let q: SO3<f64> = serde_json::from_str(r#"{"q":[0.0,0.0,0.0,2.0]}"#).unwrap();
    assert!((q.quaternion().norm() - 1.0).abs() < 1e-15);
    let z: SO2<f64> = serde_json::from_str(r#"{"re":3.0,"im":4.0}"#).unwrap();
    assert!((z.cos() - 0.6).abs() < 1e-15);
    let s: S2<f64> = serde_json::from_str(r#"{"p":[0.0,0.0,5.0]}"#).unwrap();
    assert_eq!(s.vector(), &Vector3::z());
    assert!(serde_json::from_str::<SO3<f64>>(r#"{"q":[0.0,0.0,0.0,0.0]}"#).is_err());
    assert!(serde_json::from_str::<S2<f64>>(r#"{"p":[0.0,0.0,0.0]}"#).is_err());
}
