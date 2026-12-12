#!/usr/bin/env python3
"""Generates the Taylor-series constants in src/scalar.rs and checks where each closed form becomes accurate.

Every θ-dependent coefficient is an even function of θ. This script expands each one as a power series in θ
with exact rational arithmetic, chooses the number of terms so that the series' truncation error at the
coefficient's threshold is below 1e-17 relative, and prints the Rust constants. It also records how many of
those terms suffice below θ = 0.5, where every coefficient takes its series and most need fewer terms. With --check it instead prints
the worst relative error of each f64 closed form at and above a few candidate thresholds, which is how the
thresholds were chosen: each is where the closed form comes within about 10 ulp of the exact value.

With --check it also measures the coefficients of Sim(3), Sim(2) and the intrinsics group, which depend on two
variables or have odd powers, and whose series the Rust code sums at run time (see `check_two_variable`).

Usage: python3 tools/series.py [--check]
"""

import math
import sys
from fractions import Fraction as F

D = 160  # truncation degree in θ of every series: enough for 70 terms of the radius-π series


def add(*xs):
    out = {}
    for x in xs:
        for k, v in x.items():
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v != 0}


def scale(a, c):
    return {k: v * c for k, v in a.items()}


def mul(a, b):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            if i + j <= D:
                out[i + j] = out.get(i + j, 0) + x * y
    return {k: v for k, v in out.items() if v != 0}


def div(a, b):
    """a / b, where b may start at θ^m (the result may then have negative powers until they cancel)."""
    m = min(b)
    b = {k - m: v for k, v in b.items()}
    inv = {0: 1 / b[0]}
    for n in range(1, D + 1):
        inv[n] = -sum(b.get(k, 0) * inv[n - k] for k in range(1, n + 1)) / b[0]
    return {k - m: v for k, v in mul(a, inv).items()}


def t(n=1, c=1):
    return {n: F(c)}


ONE = t(0)
SIN = {2 * k + 1: F((-1) ** k, math.factorial(2 * k + 1)) for k in range(D // 2)}
COS = {2 * k: F((-1) ** k, math.factorial(2 * k)) for k in range(D // 2 + 1)}
TSIN, TCOS = mul(t(), SIN), mul(t(), COS)
s, c = math.sin, math.cos

# name: (doc, threshold θ, exact series, f64 closed form)
COEFFS = {
    "SINC": ("sin θ / θ.", 0.5, div(SIN, t()), lambda x: s(x) / x),
    "ONE_MINUS_COS": ("(1 − cos θ) / θ².", 0.5, div(add(ONE, scale(COS, -1)), t(2)), lambda x: (1 - c(x)) / x**2),
    "THETA_MINUS_SIN": ("(θ − sin θ) / θ³.", 0.5, div(add(t(), scale(SIN, -1)), t(3)), lambda x: (x - s(x)) / x**3),
    "SINC_DERIV": ("(θ cos θ − sin θ) / θ³.", 0.5, div(add(TCOS, scale(SIN, -1)), t(3)),
                   lambda x: (x * c(x) - s(x)) / x**3),
    "SO3_JINV": ("1/θ² − (1 + cos θ) / (2 θ sin θ).", 1.0,
                 add(div(ONE, t(2)), scale(div(add(ONE, COS), scale(TSIN, 2)), -1)),
                 lambda x: 1 / x**2 - (1 + c(x)) / (2 * x * s(x))),
    "Q_C": ("(1 − θ²/2 − cos θ) / θ⁴.", 1.0, div(add(ONE, t(2, F(-1, 2)), scale(COS, -1)), t(4)),
            lambda x: (1 - x * x / 2 - c(x)) / x**4),
    "Q_D": ("(3 sin θ − 2θ − θ cos θ) / θ⁵.", 1.5, div(add(scale(SIN, 3), t(1, -2), scale(TCOS, -1)), t(5)),
            lambda x: (3 * s(x) - 2 * x - x * c(x)) / x**5),
    "COS_SERIES_4": ("(θ² + 2 cos θ − 2) / (2θ⁴).", 1.0, div(add(t(2), scale(COS, 2), t(0, -2)), t(4, 2)),
                     lambda x: (x * x + 2 * c(x) - 2) / (2 * x**4)),
    "SIN_MINUS_THETA_COS": ("(sin θ − θ cos θ) / θ³.", 0.5, div(add(SIN, scale(TCOS, -1)), t(3)),
                            lambda x: (s(x) - x * c(x)) / x**3),
    "GAL_B1": ("(θ² + 2(1 − θ sin θ − cos θ)) / (2θ⁴).", 1.0,
               div(add(t(2), scale(add(ONE, scale(TSIN, -1), scale(COS, -1)), 2)), t(4, 2)),
               lambda x: (x * x + 2 * (1 - x * s(x) - c(x))) / (2 * x**4)),
    "GAL_A2": ("(2 − θ sin θ − 2 cos θ) / θ⁴.", 1.0, div(add(t(0, 2), scale(TSIN, -1), scale(COS, -2)), t(4)),
               lambda x: (2 - x * s(x) - 2 * c(x)) / x**4),
    "GAL_B2": ("(θ³ + 6θ + 6θ cos θ − 12 sin θ) / (6θ⁵).", 1.5,
               div(add(t(3), t(1, 6), scale(TCOS, 6), scale(SIN, -12)), t(5, 6)),
               lambda x: (x**3 + 6 * x + 6 * x * c(x) - 12 * s(x)) / (6 * x**5)),
    "GAL_C": ("(12 sin θ − θ³ − 3θ² sin θ − 12θ cos θ) / (6θ⁵).", 1.5,
              div(add(scale(SIN, 12), t(3, -1), scale(mul(t(2), SIN), -3), scale(TCOS, -12)), t(5, 6)),
              lambda x: (12 * s(x) - x**3 - 3 * x * x * s(x) - 12 * x * c(x)) / (6 * x**5)),
    "GAL_D": ("(4 + θ²(1 + cos θ) − 4(θ sin θ + cos θ)) / (2θ⁶).", 1.5,
              div(add(t(0, 4), mul(t(2), add(ONE, COS)), scale(add(TSIN, COS), -4)), t(6, 2)),
              lambda x: (4 + x * x * (1 + c(x)) - 4 * (x * s(x) + c(x))) / (2 * x**6)),
    "GAL_F": ("(θ³ + 6(sin θ − θ)) / (6θ⁵).", 1.5, div(add(t(3), scale(add(SIN, t(1, -1)), 6)), t(5, 6)),
              lambda x: (x**3 + 6 * (s(x) - x)) / (6 * x**5)),
    "LOG_K": ("(cos θ − θ / sin θ) / sin² θ.", 0.5, div(add(COS, scale(div(t(), SIN), -1)), mul(SIN, SIN)),
              lambda x: (c(x) - x / s(x)) / s(x) ** 2),
}


def even_coeffs(series, n):
    assert all(k >= 0 and k % 2 == 0 for k in series if k < 2 * n), "not an even power series"
    return [series.get(2 * i, F(0)) for i in range(n)]


def evaluate(series, x, n):
    x2, acc = F(x) ** 2, F(0)
    for k in reversed(even_coeffs(series, n)):
        acc = acc * x2 + k
    return acc


def terms_needed(series, th):
    exact = evaluate(series, th, 80)
    return next(n for n in range(4, 80) if abs((evaluate(series, th, n) - exact) / exact) < 1e-17)


def literal(x):
    if abs(x.numerator) < 2**53 and x.denominator < 2**53:
        return f"{x.numerator}.0" if x.denominator == 1 else f"{x.numerator}.0 / {x.denominator}.0"
    return repr(float(x))


SMALL = 0.5  # below this θ, every coefficient uses only the first `small_terms` terms of its series


def emit():
    for name, (doc, th, series, _) in COEFFS.items():
        n, small = terms_needed(series, th), terms_needed(series, min(th, SMALL))
        terms = ", ".join(literal(k) for k in even_coeffs(series, n))
        print(f"/// {doc} Series below θ = {th} ({n} terms, {small} below θ = {SMALL}).")
        print(f"pub(crate) const {name}: Coeff = Coeff {{")
        print(f"    theta_sq_max: {th * th},\n    small_terms: {small},\n    series: &[{terms}],\n}};")


def check():
    # θ up to 2.0 keeps every exact series (radius π for SO3_JINV and LOG_K) well converged.
    grid = [0.05 * i for i in range(1, 41)]
    print(f"{'coefficient':20} {'used above':>10}   worst f64 closed-form relative error at θ ≥ 0.5 / 1.0 / 1.5")
    for name, (_, th, series, closed) in COEFFS.items():
        errs = [(x, float(abs((F(closed(x)) - e) / e))) for x in grid for e in [evaluate(series, x, 70)]]
        worst = [max(err for x, err in errs if x >= lo - 1e-9) for lo in (0.5, 1.0, 1.5)]
        print(f"{name:20} {th:>10}   " + "  ".join(f"{w:8.1e}" for w in worst))


# ---- Coefficients of two variables, or with odd powers --------------------------------------------------------
#
# Sim(3)'s W(θ, σ) = a I + b [θ]× + c [θ]×², Sim(2)'s ψ(z) and the intrinsics' ψ(σ) are not even series in one
# angle, so the Rust code sums their series at run time (with the recurrences below) instead of storing
# constants. This section measures where their f64 closed forms become accurate, against the same series in
# exact rational arithmetic. With z = σ + iθ and φ(z) = (e^z − 1)/z: a = φ(σ), b = Im φ(z)/θ,
# c = (φ(σ) − Re φ(z))/θ², ψ(z) = (φ(z) − 1)/z = Σ zᵏ/(k+2)!.


def w_exact(sigma, theta, n=100):
    """(a, b, c), summed exactly: zᵏ = pₖ + iθ qₖ and rₖ = (σᵏ − pₖ)/θ² follow polynomial recurrences."""
    sg, t2 = F(sigma), F(theta) ** 2
    sk, p, q, r, f = F(1), F(1), F(0), F(0), F(1)
    a = b = cc = F(0)
    for k in range(n):
        f /= k + 1
        a, b, cc = a + sk * f, b + q * f, cc + r * f
        p, q, r, sk = sg * p - t2 * q, p + sg * q, sg * r + q, sk * sg
    return a, b, cc


def phi_real(x):
    return math.expm1(x) / x if abs(x) >= 1e-5 else 1 + x * (0.5 + x / 6)


def w_closed(sigma, theta):
    """The f64 closed forms of src/sim3.rs, with sinc and (1 − cos)/θ² evaluated accurately as Angle does."""
    t2 = theta * theta
    r2 = sigma * sigma + t2
    sinc = s(theta) / theta if theta > 0 else 1.0
    omc = 2 * (s(theta / 2) / theta) ** 2 if theta > 0 else 0.5
    e = math.exp(sigma)
    a = phi_real(sigma)
    return a, (sigma * e * sinc + 1 - e * c(theta)) / r2, (sigma * e * omc + a - e * sinc) / r2


def psi_complex_exact(sigma, theta, n=100):
    zr, zi = F(sigma), F(theta)
    pr, pi, f = F(1), F(0), F(1)
    acc_r = acc_i = F(0)
    for k in range(n):
        f /= k + 2 if k else 2
        acc_r, acc_i = acc_r + pr * f, acc_i + pi * f
        pr, pi = pr * zr - pi * zi, pr * zi + pi * zr
    return acc_r, acc_i


def psi_complex_closed(sigma, theta):
    """(φ(z) − 1)/z in f64, with φ(z) = (a − θ²c) + iθb from the W coefficients."""
    a, b, cc = w_closed(sigma, theta)
    nr, ni = a - theta * theta * cc - 1, theta * b
    d = sigma * sigma + theta * theta
    return (nr * sigma + ni * theta) / d, (ni * sigma - nr * theta) / d


def psi_real_exact(x, n=100):
    acc, f, xk = F(0), F(1, 2), F(1)
    for k in range(n):
        acc += xk * f
        f /= k + 3
        xk *= F(x)
    return acc


def check_two_variable():
    radii = [0.25 * i for i in range(1, 9)]
    angles = [math.pi * j / 32 for j in range(33)]
    pts = [(r, r * c(ph), r * s(ph)) for r in radii for ph in angles]
    print(f"\n{'coefficient':20} {'used above':>10}   worst f64 closed-form relative error at |z| ≥ 0.5 / 1.0 / 1.5")
    w = {}
    for r, sg, th in pts:
        ex, cl = w_exact(sg, th), w_closed(sg, th)
        for name, e, f in zip(("SIM3_W_A", "SIM3_W_B", "SIM3_W_C"), ex, cl):
            w.setdefault(name, []).append((r, float(abs((F(f) - e) / e))))
        er, ei = psi_complex_exact(sg, th)
        fr, fi = psi_complex_closed(sg, th)
        err = math.hypot(fr - float(er), fi - float(ei)) / math.hypot(float(er), float(ei))
        w.setdefault("SIM2_PSI_Z", []).append((r, err))
    used = {"SIM3_W_A": "|σ|≥1e-5", "SIM3_W_B": "|z| ≥ 1", "SIM3_W_C": "|z| ≥ 1", "SIM2_PSI_Z": "|z| ≥ 1"}
    for name, errs in w.items():
        worst = [max(e for r, e in errs if r >= lo - 1e-9) for lo in (0.5, 1.0, 1.5)]
        print(f"{name:20} {used[name]:>10}   " + "  ".join(f"{x:8.1e}" for x in worst))
    errs = [(abs(x), float(abs((F((math.expm1(x) - x) / (x * x)) - e) / e)))
            for x in [0.05 * i * sg for i in range(1, 41) for sg in (1, -1)] for e in [psi_real_exact(x)]]
    worst = [max(e for a, e in errs if a >= lo - 1e-9) for lo in (0.5, 1.0, 1.5)]
    print(f"{'INTRINSICS_PSI':20} {'|σ| ≥ 1':>10}   " + "  ".join(f"{x:8.1e}" for x in worst))


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        check_two_variable()
    else:
        emit()
