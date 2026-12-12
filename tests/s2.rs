mod common;

use common::{assert_close, num_jac_mm, num_jac_vm, rng};
use lie_geometry::prelude::*;
use nalgebra::{SVector, Vector2, Vector3};

#[test]
fn plus_minus_roundtrip_and_jacobians() {
    let mut r = rng();
    for _ in 0..50 {
        let p = S2::<f64>::random(&mut r);
        let q = S2::<f64>::random(&mut r);
        if p.angle_to(&q) > 3.0 {
            continue; // log is singular at the antipode
        }
        let d = q.minus(&p);
        assert!((p.plus(&d).vector() - q.vector()).norm() < 1e-9, "p ⊕ (q ⊖ p) = q");
        assert!((d.norm() - p.angle_to(&q)).abs() < 1e-9, "|q ⊖ p| is the angle");
        assert!(p.minus(&p).norm() < 1e-15);

        let delta: SVector<f64, 2> = lie_geometry::random::uniform_vector(&mut r);
        let (_, jp, jd) = p.plus_jac(&delta);
        assert_close(&jp, &num_jac_mm(&p, |a: &S2<f64>| a.plus(&delta)), 1e-6, "plus_jac p");
        assert_close(&jd, &num_jac_vm(&delta, |v| p.plus(v)), 1e-6, "plus_jac δ");

        let (_, jq, jp) = q.minus_jac(&p);
        let nq = common::num_jac_mv(&q, |a: &S2<f64>| a.minus(&p));
        let np = common::num_jac_mv(&p, |b: &S2<f64>| q.minus(b));
        assert_close(&jq, &nq, 1e-6, "minus_jac q");
        assert_close(&jp, &np, 1e-6, "minus_jac p");
    }
}

#[test]
fn small_steps_and_coincident_points() {
    let p = S2::new(Vector3::new(0.2, -0.4, 0.9));
    for s in [1e-12, 1e-6, 1e-3, 0.4, 0.6] {
        let d = Vector2::new(s, -0.5 * s);
        let q = p.plus(&d);
        assert_close(&q.minus(&p), &d, 1e-12_f64.max(s * 1e-10), "small-step roundtrip");
        let (_, jq, jp) = q.minus_jac(&p);
        assert_close(&jq, &common::num_jac_mv(&q, |a: &S2<f64>| a.minus(&p)), 1e-6, "minus_jac q small");
        assert_close(&jp, &common::num_jac_mv(&p, |b: &S2<f64>| q.minus(b)), 1e-6, "minus_jac p small");
    }
}

#[test]
fn rotation() {
    let mut r = rng();
    let p = S2::<f64>::random(&mut r);
    let rot = SO3::<f64>::random(&mut r);
    let (q, jr, jp) = p.rotate_jac(&rot);
    assert!((q.vector() - rot.act(p.vector())).norm() < 1e-12);
    assert_close(&jr, &common::num_jac_mm(&rot, |a: &SO3<f64>| p.rotate(a)), 1e-6, "rotate_jac R");
    assert_close(&jp, &common::num_jac_mm(&p, |a: &S2<f64>| a.rotate(&rot)), 1e-6, "rotate_jac p");
}
