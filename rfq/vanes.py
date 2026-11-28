"""Vane-tip geometry from the two-term potential.

The horizontal vane (at +V/2) is the equipotential U(x, 0, z) = +V/2:
    X x^2/a^2 + s A I0(k x) cos(k zeta) = 1
and the vertical vane (at -V/2) is U(0, y, z) = -V/2:
    X y^2/a^2 - s A I0(k y) cos(k zeta) = 1
with s = (-1)^cell and zeta the position inside the cell.  These are the
vane-tip longitudinal profiles that would be machined; the transverse tip
shape is a circular arc of radius rho.
"""
from __future__ import annotations

import numpy as np
from scipy.special import i0, i1


def tip_radius(a, X, A, k, s, zeta, horizontal=True, iters=40):
    """Vectorized Newton solve for the tip distance from the axis."""
    a = np.asarray(a, float); X = np.asarray(X, float); A = np.asarray(A, float)
    k = np.asarray(k, float); s = np.asarray(s, float); zeta = np.asarray(zeta, float)
    sign = s if horizontal else -s
    c = sign * A * np.cos(k * zeta)
    # initial guess: pure sinusoid between a and m*a  (r^2 ~ (1 - c)/X * a^2)
    r = a * np.sqrt(np.clip((1.0 - c) / np.maximum(X, 1e-9), 0.05, None))
    for _ in range(iters):
        f = X * r * r / (a * a) + c * i0(k * r) - 1.0
        df = 2.0 * X * r / (a * a) + c * k * i1(k * r)
        step = f / np.where(np.abs(df) < 1e-30, 1e-30, df)
        r = np.clip(r - step, 0.2 * a, 10.0 * a)
        if np.nanmax(np.abs(step)) < 1e-12:
            break
    return r


def profile(design, samples_per_cell=24):
    """Return z, x_tip(z), y_tip(z) along the full RFQ [m]."""
    zs, xs, ys = [], [], []
    for i in range(design.n):
        zeta = np.linspace(0.0, design.L[i], samples_per_cell, endpoint=False)
        s = 1.0 if i % 2 == 0 else -1.0
        args = (design.a[i], design.X[i], design.A[i], design.k[i], s, zeta)
        xs.append(tip_radius(*args, horizontal=True))
        ys.append(tip_radius(*args, horizontal=False))
        zs.append(design.z0[i] + zeta)
    z = np.concatenate(zs + [[design.length]])
    x = np.concatenate(xs + [[xs[-1][0] if design.n % 2 == 0 else xs[-1][0]]])
    y = np.concatenate(ys + [[ys[-1][0]]])
    # endpoint: evaluate exactly at the end of the last cell
    i = design.n - 1
    s = 1.0 if i % 2 == 0 else -1.0
    x[-1] = tip_radius(design.a[i], design.X[i], design.A[i], design.k[i], s, design.L[i], True)
    y[-1] = tip_radius(design.a[i], design.X[i], design.A[i], design.k[i], s, design.L[i], False)
    return z, x, y
