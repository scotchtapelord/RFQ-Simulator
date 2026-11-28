"""Core RFQ physics: constants, species, two-term potential coefficients,
Kilpatrick limit and smooth-approximation phase advances.

Conventions (SI unless stated):
  * V        intervane voltage [V] (vanes at +V/2 and -V/2)
  * a        minimum aperture of a cell [m]
  * m        modulation factor (max aperture = m*a)
  * r0       mean aperture: quadrupole term = V/r0^2  (r0 = a/sqrt(X))
  * k        2*pi/(beta*lambda) = pi/L_cell
  * phi_s    synchronous phase [rad], negative for bunching (-90 deg = no accel.)

Two-term potential (Kapchinskiy-Teplyakov / Crandall-Wangler):
  U(r,theta,z,t) = V/2 [ X (r/a)^2 cos(2 theta) + A I0(k r) cos(k z) ] sin(wt+phi)
  A = (m^2 - 1) / (m^2 I0(ka) + I0(mka))
  X = 1 - A I0(ka)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import i0, i1

C = 299_792_458.0             # m/s
E_CHARGE = 1.602176634e-19    # C
EPS0 = 8.8541878128e-12       # F/m
AMU_MEV = 931.49410242        # MeV/c^2
ELECTRON_MEV = 0.51099895


@dataclass(frozen=True)
class Species:
    name: str
    mass_amu: float      # ion mass in amu (electron masses removed is ignored: <0.01%)
    charge: int          # charge state (units of e, sign included)

    @property
    def rest_mev(self) -> float:
        return self.mass_amu * AMU_MEV - self.charge * ELECTRON_MEV

    @property
    def q_over_a(self) -> float:
        return abs(self.charge) / self.mass_amu


# Isotope-averaged masses; Hg-202 is the most abundant isotope.
PRESETS = {
    "Proton (H+)": (1.007276, 1),
    "H- ": (1.008374, -1),
    "Deuteron (D+)": (2.013553, 1),
    "He 2+": (4.001506, 2),
    "C 4+": (12.0, 4),
    "Ar 8+": (39.962, 8),
    "Xe 20+": (131.29, 20),
    "Hg-202 1+": (201.970644, 1),
    "Hg-202 2+": (201.970644, 2),
    "Hg-202 4+": (201.970644, 4),
    "Hg-202 8+": (201.970644, 8),
    "Hg (natural, 200.59) 1+": (200.59, 1),
    "U-238 28+": (238.0508, 28),
}


def gamma_from_w(w_mev: float | np.ndarray, rest_mev: float):
    return 1.0 + np.asarray(w_mev) / rest_mev


def beta_from_w(w_mev, rest_mev):
    g = gamma_from_w(w_mev, rest_mev)
    return np.sqrt(1.0 - 1.0 / g**2)


def w_from_beta(beta, rest_mev):
    return rest_mev * (1.0 / np.sqrt(1.0 - np.asarray(beta) ** 2) - 1.0)


def two_term_coeffs(a: float, m: float, k: float) -> tuple[float, float]:
    """Return (A, X) for aperture a, modulation m, wavenumber k."""
    I0a = i0(k * a)
    I0ma = i0(m * k * a)
    A = (m * m - 1.0) / (m * m * I0a + I0ma)
    X = 1.0 - A * I0a
    return float(A), float(X)


def aperture_for_r0(r0: float, m: float, k: float, tol=1e-12) -> tuple[float, float, float]:
    """Find a such that a = r0*sqrt(X(a,m,k)) (constant-r0 design).

    Returns (a, A, X)."""
    a = r0 / math.sqrt(1.0 + 0.0 * m)
    for _ in range(200):
        A, X = two_term_coeffs(a, m, k)
        a_new = r0 * math.sqrt(max(X, 1e-6))
        if abs(a_new - a) < tol * r0:
            a = a_new
            break
        a = 0.5 * (a + a_new)
    A, X = two_term_coeffs(a, m, k)
    return a, A, X


def kilpatrick_field(f_hz: float) -> float:
    """Kilpatrick limit E_K [V/m] from f[MHz] = 1.64 E^2 exp(-8.5/E), E in MV/m."""
    f_mhz = f_hz / 1e6
    lo, hi = 0.1, 500.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.64 * mid * mid * math.exp(-8.5 / mid) < f_mhz:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) * 1e6


_KAPPA_TABLE = ([0.6, 0.75, 0.85, 1.0, 1.2], [1.22, 1.25, 1.34, 1.41, 1.57])


def kappa_unmodulated(rho_over_r0: float) -> float:
    """Peak-surface-field factor for circular vane tips, E_s = kappa*V/r0.

    Table computed with this program's 2D solver (fieldsolve.solve_2d,
    vane body half-width = rho, 80 nodes per r0).  Used as a fast default;
    running the 2D solve in the GUI replaces it with the exact value.
    """
    xs, ys = _KAPPA_TABLE
    x = float(rho_over_r0)
    if x <= xs[0]:
        return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    if x >= xs[-1]:
        return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return float(np.interp(x, xs, ys))


def peak_surface_field(V: float, a: float, m: float, r0: float, kappa: float) -> float:
    """Approximate peak vane-tip surface field of a modulated cell [V/m].

    Uses E_s ~ kappa*V/r0 scaled by the closest-approach factor r0/a raised
    to a mild power (modulated vanes concentrate field at the minimum
    aperture).  Conservative compared with 3D solves for m < 2.5.
    """
    return kappa * V / r0 * (r0 / a) ** 0.5


def focusing_B(q: int, V: float, lam: float, r0: float, rest_mev: float) -> float:
    """Dimensionless focusing strength B = q V lambda^2 / (m c^2 r0^2)."""
    mc2_v = rest_mev * 1e6  # rest energy in volts per unit charge
    return abs(q) * V * lam ** 2 / (mc2_v * r0 ** 2)


def rf_defocus(q: int, A: float, V: float, phi_s: float, beta: float, rest_mev: float) -> float:
    """Delta_rf = pi^2 q A V sin(phi_s) / (2 m c^2 beta^2)  (negative for phi_s<0)."""
    mc2_v = rest_mev * 1e6
    return math.pi ** 2 * abs(q) * A * V * math.sin(phi_s) / (2.0 * mc2_v * beta ** 2)


def transverse_phase_advance(B: float, delta_rf: float) -> float:
    """Zero-current transverse phase advance per focusing period (beta*lambda) [rad]."""
    s2 = B * B / (8.0 * math.pi ** 2) + delta_rf
    return math.sqrt(s2) if s2 > 0 else float("nan")


def longitudinal_phase_advance(q: int, A: float, V: float, phi_s: float, beta: float,
                               rest_mev: float, gamma: float = 1.0) -> float:
    """Zero-current longitudinal phase advance per period (beta*lambda) [rad]."""
    mc2_v = rest_mev * 1e6
    s2 = math.pi ** 2 * abs(q) * A * V * (-math.sin(phi_s)) / (mc2_v * beta ** 2 * gamma ** 3)
    return math.sqrt(s2) if s2 > 0 else 0.0


def energy_gain_per_cell(q: int, A: float, V: float, phi_s: float) -> float:
    """Delta W = q (pi/4) A V cos(phi_s)  [MeV]."""
    return abs(q) * math.pi / 4.0 * A * V * math.cos(phi_s) / 1e6


def separatrix_phase_width(phi_s: float) -> tuple[float, float]:
    """Return (phi_2, phi_1): lower turning point and upper limit (= -phi_s)."""
    phi1 = -phi_s
    # solve sin(p)-p cos(phis) = -(sin(phi1)-phi1 cos(phis)) for p in (-pi, phi_s)
    target = -(math.sin(phi1) - phi1 * math.cos(phi_s))
    g = lambda p: math.sin(p) - p * math.cos(phi_s) - target
    lo, hi = -math.pi * 1.5, phi_s
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(lo) * g(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), phi1


def i0v(x):
    return i0(x)


def i1v(x):
    return i1(x)
