#!/usr/bin/env python3
"""The polynomial in thor::math::normcdf (Utilities/Common/DeviceMath.h). Needs numpy and scipy.

For a = |z| and q = (a - 4) / (a + 4):
    Phi(-a) = exp(-a^2 / 2) * G(a),   G(a) = erfcx(a / sqrt 2) / 2 = (1 - q) * S(q) / 8,
    S(q) = (a + 4) * G(a).
S is smooth on [-1, 1). This fits S / 8 with a degree-9 polynomial in q for a in [0, 14.5] (q up to 0.5676), to the
smallest largest relative error (Lawson's iteration on 8000 Chebyshev points), and rounds the coefficients to FP32
one at a time from the constant term up, refitting the rest after each so they absorb its rounding.

Prints the coefficients as DeviceMath.h writes them (highest degree first) and the relative error of the rounded
polynomial over a fine grid.
"""

import numpy as np
from scipy.special import erfcx

K = 4.0
DEGREE = 9
A_MAX = 14.5


def scaled_tail(q):
    """S(q) / 8."""
    a = K * (1 + q) / (1 - q)
    return (a + K) * 0.5 * erfcx(a / np.sqrt(2)) / 8


def fit(fixed, iterations=200):
    q_max = (A_MAX - K) / (A_MAX + K)
    t = np.cos(np.linspace(0, np.pi, 8000))
    q = (-1 + q_max) / 2 + (q_max + 1) / 2 * t
    f = scaled_tail(q)
    weight = 1 / np.abs(f)
    vander = np.vander(q, DEGREE + 1, increasing=True)
    rest = f - vander[:, : len(fixed)] @ np.array(fixed) if fixed else f.copy()
    lawson = np.ones_like(q)
    for _ in range(iterations):
        scale = weight * np.sqrt(lawson)
        c, *_ = np.linalg.lstsq(vander[:, len(fixed):] * scale[:, None], rest * scale, rcond=None)
        error = (vander[:, len(fixed):] @ c - rest) * weight
        lawson = lawson * np.abs(error) + 1e-300
        lawson /= lawson.sum()
    return list(fixed) + list(c)


def literal(value):
    mantissa, exponent = float(np.float32(value)).hex().split("p")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}p{exponent}f"


def main():
    fixed = []
    for i in range(DEGREE + 1):
        fixed.append(float(np.float32(fit(fixed)[i])))
    q = np.linspace(-1, (A_MAX - K) / (A_MAX + K), 400001)
    error = np.max(np.abs(np.polyval(fixed[::-1], q) / scaled_tail(q) - 1))
    print(f"relative error of the FP32 polynomial: {error:.3e}")
    for value in reversed(fixed):
        print(f"    {literal(value)}")


if __name__ == "__main__":
    main()
