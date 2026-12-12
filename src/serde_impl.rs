//! `Deserialize` for the types whose stored form must be normalized (feature `serde`).
//!
//! SO(2), SO(3) and S² store a unit complex number, a unit quaternion and a unit vector. Deserializing them
//! re-normalizes the stored value, and rejects a zero or non-finite one, so that bad input cannot produce an
//! element off the group or the sphere. Every other type derives `Deserialize` and goes through these.

use crate::{Real, S2, SO2, SO3};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use serde::de::{Deserialize, Deserializer, Error};

fn check<T: Real, E: Error>(norm_sq: T, what: &str) -> Result<(), E> {
    if norm_sq > T::zero() && norm_sq.is_finite() {
        Ok(())
    } else {
        Err(E::custom(format_args!("{what} must be non-zero and finite")))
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
