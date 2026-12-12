//! `Display` helpers that honor the caller's precision and width, as in `{:.3}`.

use core::fmt::{Display, Formatter, Result};

/// Writes `[a, b, c]`, formatting each element with the caller's options.
pub(crate) fn list<T: Display>(f: &mut Formatter<'_>, xs: &[T]) -> Result {
    f.write_str("[")?;
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        x.fmt(f)?;
    }
    f.write_str("]")
}

/// Writes the quaternion (w, x, y, z) of a rotation.
pub(crate) fn quat<T: crate::Real>(f: &mut Formatter<'_>, q: &nalgebra::UnitQuaternion<T>) -> Result {
    list(f, &[q.w, q.i, q.j, q.k])
}
