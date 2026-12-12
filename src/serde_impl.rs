//! `Deserialize` for the types whose stored form must be normalized or checked (feature `serde`).
//!
//! SO(2), SO(3) and S² store a unit complex number, a unit quaternion and a unit vector. Deserializing them
//! re-normalizes the stored value, and rejects a zero or non-finite one, so that bad input cannot produce an
//! element off the group or the sphere. SL(3) is rescaled to unit determinant and rejects a singular matrix;
//! Sim(3), Sim(2) and SOT(3) reject a scale, and the intrinsics a focal length, that is not positive and
//! finite; Aff(2) rejects a linear part whose determinant is not positive. Every other type derives `Deserialize` and goes
//! through these.

use crate::{Aff2, Intrinsics, Real, S2, SL3, SO2, SO3, SOT3, Sim2, Sim3};
use nalgebra::{Matrix2, Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};
use serde::de::{Deserialize, Deserializer, Error};

fn check<T: Real, E: Error>(norm_sq: T, what: &str) -> Result<(), E> {
    if norm_sq > T::zero() && norm_sq.is_finite() {
        Ok(())
    } else {
        Err(E::custom(format_args!("{what} must be non-zero and finite")))
    }
}

fn positive<T: Real, E: Error>(x: T, what: &str) -> Result<(), E> {
    if x > T::zero() && x.is_finite() {
        Ok(())
    } else {
        Err(E::custom(format_args!("{what} must be positive and finite")))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for SO2<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "SO2")]
        struct Raw<T> {
            re: T,
            im: T,
        }
        let r = Raw::<T>::deserialize(d)?;
        check(r.re * r.re + r.im * r.im, "SO2 (re, im)")?;
        Ok(SO2::from_cos_sin(r.re, r.im))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for SO3<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "SO3", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            q: Quaternion<T>,
        }
        let r = Raw::<T>::deserialize(d)?;
        check(r.q.norm_squared(), "SO3 quaternion")?;
        Ok(SO3::from_quaternion(UnitQuaternion::new_normalize(r.q)))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for S2<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "S2", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            p: Vector3<T>,
        }
        let r = Raw::<T>::deserialize(d)?;
        check(r.p.norm_squared(), "S2 vector")?;
        Ok(S2::new(r.p))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for Sim3<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Sim3", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            t: Vector3<T>,
            so3: SO3<T>,
            s: T,
        }
        let r = Raw::<T>::deserialize(d)?;
        positive(r.s, "Sim3 scale")?;
        Ok(Sim3::new(r.t, r.so3, r.s))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for SL3<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "SL3", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            h: Matrix3<T>,
        }
        let r = Raw::<T>::deserialize(d)?;
        SL3::from_matrix(&r.h).ok_or_else(|| D::Error::custom("SL3 matrix must be invertible and finite"))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for Sim2<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Sim2", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            t: Vector2<T>,
            so2: SO2<T>,
            s: T,
        }
        let r = Raw::<T>::deserialize(d)?;
        positive(r.s, "Sim2 scale")?;
        Ok(Sim2::new(r.t, r.so2, r.s))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for SOT3<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "SOT3", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            so3: SO3<T>,
            s: T,
        }
        let r = Raw::<T>::deserialize(d)?;
        positive(r.s, "SOT3 scale")?;
        Ok(SOT3::new(r.so3, r.s))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for Intrinsics<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Intrinsics", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            f: Vector2<T>,
            c: Vector2<T>,
        }
        let r = Raw::<T>::deserialize(d)?;
        positive(r.f.x, "focal length fx")?;
        positive(r.f.y, "focal length fy")?;
        Ok(Intrinsics::new(r.f.x, r.f.y, r.c.x, r.c.y))
    }
}

impl<'de, T: Real + Deserialize<'de>> Deserialize<'de> for Aff2<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Aff2", bound = "T: Real + Deserialize<'de>")]
        struct Raw<T: Real> {
            a: Matrix2<T>,
            t: Vector2<T>,
        }
        let r = Raw::<T>::deserialize(d)?;
        Aff2::new(r.a, r.t).ok_or_else(|| D::Error::custom("Aff2 linear part must have positive determinant"))
    }
}
