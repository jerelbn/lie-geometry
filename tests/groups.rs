mod common;

use common::{assert_close, check_group, check_group_with, rng};
use lie_geometry::prelude::*;
use nalgebra::{DMatrix, Matrix2, Matrix3, Matrix4, SMatrix, SVector, Vector3};

#[test]
fn rn() {
    check_group::<Rn<f64, 1>, 1, 1>();
    check_group::<Rn<f64, 3>, 3, 3>();
    check_group::<Rn<f64, 7>, 7, 7>();
}
#[test]
fn so2() {
    check_group::<SO2<f64>, 1, 2>();
}
#[test]
fn se2() {
    check_group::<SE2<f64>, 3, 2>();
}
#[test]
fn so3() {
    check_group::<SO3<f64>, 3, 3>();
}
#[test]
fn se3() {
    check_group::<SE3<f64>, 6, 3>();
}
#[test]
fn se23() {
    check_group::<SE23<f64>, 9, 3>();
}
#[test]
fn sgal3() {
    check_group_with::<SGal3<f64>, 10, 3>(false);
    // The event action is a true group action.
    let mut r = rng();
    for _ in 0..10 {
        let (x, y) = (SGal3::<f64>::random(&mut r), SGal3::<f64>::random(&mut r));
        let (p, t) = (Vector3::new(0.1, -0.7, 1.3), 0.4);
        let (a, ta) = x.compose(&y).act_event(&p, t);
        let (b0, tb0) = y.act_event(&p, t);
        let (b, tb) = x.act_event(&b0, tb0);
        assert_close(&a, &b, 1e-12, "event action");
        assert!((ta - tb).abs() < 1e-12);
    }
}

#[test]
fn sim3() {
    check_group::<Sim3<f64>, 7, 3>();
}
#[test]
fn sl3() {
    check_group::<SL3<f64>, 8, 3>();
}
#[test]
fn tangent_groups() {
    check_group::<TSO3<f64>, 6, 3>();
    check_group::<TSE3<f64>, 12, 3>();
    check_group::<TSE23<f64>, 18, 3>();
    check_group_with::<TSGal3<f64>, 20, 3>(false);
    check_group::<TangentGroup<SE2<f64>, 3, 2, 6>, 6, 2>();
    check_group::<TangentGroup<Rn<f64, 2>, 2, 2, 4>, 4, 2>();
}

bundle! {
    /// A test bundle of three different groups.
    pub struct Mixed<T> {
        pose: SE3<T> [6, 3],
        heading: SO2<T> [1, 2],
        bias: Rn<T, 3> [3, 3],
    }
}

#[test]
fn bundle() {
    check_group::<Mixed<f64>, 10, 8>();
    // Members stay independent.
    let mut r = rng();
    let x = Mixed { pose: SE3::random(&mut r), heading: SO2::random(&mut r), bias: Rn::random(&mut r) };
    let d = x.log();
    assert_close(&d.fixed_rows::<6>(0).into_owned(), &x.pose.log(), 1e-15, "bundle log pose");
    assert_close(&d.fixed_rows::<1>(6).into_owned(), &x.heading.log(), 1e-15, "bundle log so2");
    let m = x.to_matrix();
    assert_eq!(m.shape(), (4 + 2 + 4, 4 + 2 + 4));
}

/// Matrix identities that need the concrete matrix type: X Y as matrices, Exp = expm(hat), ad = [hat, hat].
macro_rules! matrix_checks {
    ($name:ident, $g:ty, $n:literal, $d:literal) => {
        #[test]
        fn $name() {
            let mut r = rng();
            for _ in 0..10 {
                let x = <$g>::random(&mut r);
                let y = <$g>::random(&mut r);
                let a: SVector<f64, $n> = lie_geometry::random::uniform_vector(&mut r);
                let b: SVector<f64, $n> = lie_geometry::random::uniform_vector(&mut r);
                let to_d = |m: &<$g as LieGroup<$n, $d>>::Matrix| lie_geometry::bundle::to_dmatrix(m);
                let xy = to_d(&x.to_matrix()) * to_d(&y.to_matrix());
                assert!((xy - to_d(&x.compose(&y).to_matrix())).abs().max() < 1e-12, "matrix product");
                let ex = to_d(&<$g>::hat(&a)).exp();
                assert!((ex - to_d(&<$g>::exp(&a).to_matrix())).abs().max() < 1e-9, "Exp = expm(hat)");
                let (ha, hb) = (to_d(&<$g>::hat(&a)), to_d(&<$g>::hat(&b)));
                let br = &ha * &hb - &hb * &ha;
                let mut brm = <$g>::hat(&a);
                lie_geometry::bundle::from_dmatrix(&mut brm, &br);
                assert_close(&<$g>::bracket(&a, &b), &<$g>::vee(&brm), 1e-12, "ad = [hat, hat]");
                let xi = to_d(&x.inverse().to_matrix());
                let conj = to_d(&x.to_matrix()) * to_d(&<$g>::hat(&a)) * xi;
                let mut cm = <$g>::hat(&a);
                lie_geometry::bundle::from_dmatrix(&mut cm, &conj);
                assert_close(&(x.adj() * a), &<$g>::vee(&cm), 1e-12, "Ad = X hat X⁻¹");
            }
            let _: DMatrix<f64> = DMatrix::zeros(1, 1);
        }
    };
}
matrix_checks!(so2_matrix, SO2<f64>, 1, 2);
matrix_checks!(se2_matrix, SE2<f64>, 3, 2);
matrix_checks!(so3_matrix, SO3<f64>, 3, 3);
matrix_checks!(se3_matrix, SE3<f64>, 6, 3);
matrix_checks!(se23_matrix, SE23<f64>, 9, 3);
matrix_checks!(sgal3_matrix, SGal3<f64>, 10, 3);
matrix_checks!(rn_matrix, Rn<f64, 4>, 4, 4);
matrix_checks!(sim3_matrix, Sim3<f64>, 7, 3);
matrix_checks!(sl3_matrix, SL3<f64>, 8, 3);
matrix_checks!(tse23_matrix, TSE23<f64>, 18, 3);
matrix_checks!(tsgal3_matrix, TSGal3<f64>, 20, 3);
matrix_checks!(tso3_matrix, TSO3<f64>, 6, 3);

#[test]
fn act_matches_matrix() {
    let mut r = rng();
    let p = Vector3::new(0.3, -1.2, 2.0);
    let x = SE3::<f64>::random(&mut r);
    let h = x.to_matrix() * p.push(1.0);
    assert_close(&x.act(&p), &h.fixed_rows::<3>(0).into_owned(), 1e-12, "SE3 act");
    let x = SE23::<f64>::random(&mut r);
    let h = x.to_matrix() * SVector::<f64, 5>::new(p.x, p.y, p.z, 1.0, 0.0);
    assert_close(&x.act(&p), &h.fixed_rows::<3>(0).into_owned(), 1e-12, "SE23 act");
    let x = SGal3::<f64>::random(&mut r);
    let h = x.to_matrix() * SVector::<f64, 5>::new(p.x, p.y, p.z, 0.0, 1.0);
    assert_close(&x.act(&p), &h.fixed_rows::<3>(0).into_owned(), 1e-12, "SGal3 act");
    let x = SE2::<f64>::random(&mut r);
    let q = nalgebra::Vector2::new(0.5, 2.0);
    let h = x.to_matrix() * q.push(1.0);
    assert_close(&x.act(&q), &h.fixed_rows::<2>(0).into_owned(), 1e-12, "SE2 act");
    let _ = (Matrix2::<f64>::zeros(), Matrix3::<f64>::zeros(), Matrix4::<f64>::zeros(), SMatrix::<f64, 1, 1>::zeros());
}

#[test]
fn so3_log_near_pi_and_double_cover() {
    let axis = Vector3::new(1.0, 2.0, -0.5).normalize();
    for angle in [std::f64::consts::PI - 1e-9, std::f64::consts::PI - 1e-4, 3.0] {
        let x = SO3::<f64>::exp(&(axis * angle));
        assert!((x.log().norm() - angle).abs() < 1e-7, "angle {angle}");
        let neg = SO3::from_quaternion(nalgebra::UnitQuaternion::new_unchecked(-x.quaternion().into_inner()));
        assert!(neg.is_approx(&x, 1e-9));
    }
}

#[test]
fn se3_small_angle_precision() {
    // Near θ = 0 the closed forms cancel; the series must keep full precision.
    let tau = SVector::<f64, 6>::new(1.0, -2.0, 0.5, 1e-7, 2e-7, -1e-7);
    let x = SE3::<f64>::exp(&tau);
    assert_close(&x.log(), &tau, 1e-15, "small-angle log(exp)");
}

#[test]
fn f32_works() {
    let x = SE3::<f32>::exp(&SVector::<f32, 6>::new(0.1, 0.2, 0.3, 0.4, 0.5, 0.6));
    let y = x.compose(&x.inverse());
    assert!(y.log().norm() < 1e-5);
}

#[test]
fn average_and_spline() {
    use lie_geometry::algorithms::{average_biinvariant, cubic_bspline};
    let mut r = rng();
    let c = SE3::<f64>::random(&mut r);
    let d = SVector::<f64, 6>::new(0.1, 0.0, 0.2, 0.05, -0.1, 0.02);
    let pts = [c.rplus(&d), c.rplus(&-d)];
    let mean = average_biinvariant(&pts, 1e-12, 50).unwrap();
    assert!(mean.is_approx(&c, 1e-9));
    // A spline through identical control points is constant.
    let s = cubic_bspline(&c, &c, &c, &c, 0.4);
    assert!(s.is_approx(&c, 1e-12));
}
