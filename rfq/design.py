"""Cell-by-cell RFQ design generator.

The RFQ is built from four classic sections (LANL / PARMTEQ style):

  1. Radial matching section (RMS): m = 1, phi_s = -90 deg, focusing ramps up
     from ~0 so a DC, axially symmetric beam is matched into the time-varying
     quadrupole channel.
  2. Shaper: m ramps 1 -> m_shaper, phi_s ramps -90 deg -> phi_shaper, starting
     a gentle longitudinal bunching.
  3. Gentle buncher: phi_s ramps phi_shaper -> phi_final and m -> m_acc
     (power-law ramps; exponent tuned by the optimizer).
  4. Accelerator: constant phi_final and m_acc.

The mean aperture r0 (and therefore the quadrupole focusing strength B for a
fixed intervane voltage) is held constant, as in most practical designs.
With N_cells fixed by the user, the accelerator modulation m_acc is found by a
root solve so that the output energy equals the requested W_out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.optimize import brentq

from . import physics as ph


@dataclass
class DesignInputs:
    species_name: str = "Hg-202 2+"
    mass_amu: float = 201.970644
    charge: int = 2
    w_in_kev_u: float = 2.0          # input kinetic energy per nucleon [keV/u]
    w_out_kev_u: float = 60.0        # requested output energy per nucleon [keV/u]
    n_cells: int = 180
    freq_mhz: float = 27.0
    voltage_kv: float = 70.0         # intervane voltage
    current_ma: float = 0.5
    emit_n_rms_mm_mrad: float = 0.02  # normalized rms emittance (both planes)
    dw_rel_in: float = 0.0           # rms relative energy spread of the DC input beam
    bravery: float = 1.8             # allowed E_s / E_Kilpatrick
    rho_over_r0: float = 0.85        # vane tip transverse radius of curvature / r0
    m_cap: float = 3.0               # largest modulation allowed
    a_corr: float = 1.0              # A_real/A_two_term (scalar), used if no per-cell table
    a_corr_cells: list = field(default_factory=list)   # cell indices of 3D-solve samples
    a_corr_vals: list = field(default_factory=list)    # A_3d/A_two_term at those cells

    def corr_at(self, i: int) -> float:
        if self.a_corr_cells:
            return float(np.interp(i, self.a_corr_cells, self.a_corr_vals))
        return self.a_corr

    @property
    def species(self) -> ph.Species:
        return ph.Species(self.species_name, self.mass_amu, self.charge)

    @property
    def lam(self) -> float:
        return ph.C / (self.freq_mhz * 1e6)

    @property
    def V(self) -> float:
        return self.voltage_kv * 1e3

    @property
    def w_in_mev(self) -> float:
        return self.w_in_kev_u * 1e-3 * self.mass_amu

    @property
    def w_out_mev(self) -> float:
        return self.w_out_kev_u * 1e-3 * self.mass_amu


@dataclass
class DesignParams:
    """Free parameters of the design laws (what the optimizer varies)."""
    r0_mm: float = 3.5
    phis_final_deg: float = -30.0
    n_rms: int = 6
    frac_shaper: float = 0.15
    frac_buncher: float = 0.45
    phis_shaper_deg: float = -85.0
    m_shaper: float = 1.08
    p_buncher: float = 1.0           # exponent of the phi_s ramp in the buncher
    p_m: float = 1.0                 # exponent of the m ramp in the buncher

    # bounds used by the optimizer: (low, high)
    BOUNDS = {
        "r0_mm": (0.5, 30.0),
        "phis_final_deg": (-45.0, -18.0),
        "frac_shaper": (0.03, 0.35),
        "frac_buncher": (0.15, 0.75),
        "phis_shaper_deg": (-89.0, -70.0),
        "m_shaper": (1.01, 1.3),
        "p_buncher": (0.5, 2.5),
        "p_m": (0.5, 2.5),
    }


@dataclass
class Design:
    inputs: DesignInputs
    params: DesignParams
    m_acc: float
    feasible: bool
    message: str
    kappa: float
    # per-cell arrays
    section: np.ndarray = field(repr=False)
    m: np.ndarray = field(repr=False)
    phis: np.ndarray = field(repr=False)       # rad
    a: np.ndarray = field(repr=False)          # m
    A: np.ndarray = field(repr=False)          # geometric two-term A (defines vane shape)
    A_eff: np.ndarray = field(repr=False)      # A used for dynamics (= a_corr * A)
    X: np.ndarray = field(repr=False)
    k: np.ndarray = field(repr=False)          # 1/m
    w0: np.ndarray = field(repr=False)         # MeV, entrance
    w1: np.ndarray = field(repr=False)         # MeV, exit
    beta: np.ndarray = field(repr=False)       # mid-cell
    L: np.ndarray = field(repr=False)          # m
    z0: np.ndarray = field(repr=False)         # m, cell start
    B: np.ndarray = field(repr=False)
    sig_t0: np.ndarray = field(repr=False)     # rad / period
    sig_l0: np.ndarray = field(repr=False)     # rad / period
    es: np.ndarray = field(repr=False)         # V/m
    es_ratio: np.ndarray = field(repr=False)   # E_s/E_K

    @property
    def n(self) -> int:
        return len(self.m)

    @property
    def length(self) -> float:
        return float(self.z0[-1] + self.L[-1]) if self.n else 0.0

    @property
    def r0(self) -> float:
        return self.params.r0_mm * 1e-3

    def w_out_kev_u(self) -> float:
        return float(self.w1[-1]) * 1e3 / self.inputs.mass_amu

    def table(self) -> list[dict]:
        rows = []
        mu = self.inputs.mass_amu
        for i in range(self.n):
            rows.append({
                "cell": i + 1,
                "section": SECTION_NAMES[int(self.section[i])],
                "W_in_keV_u": self.w0[i] * 1e3 / mu,
                "W_out_keV_u": self.w1[i] * 1e3 / mu,
                "beta": self.beta[i],
                "phis_deg": math.degrees(self.phis[i]),
                "m": self.m[i],
                "a_mm": self.a[i] * 1e3,
                "ma_mm": self.m[i] * self.a[i] * 1e3,
                "r0_mm": self.r0 * 1e3,
                "A": self.A[i],
                "A_eff": self.A_eff[i],
                "X": self.X[i],
                "L_mm": self.L[i] * 1e3,
                "z_start_mm": self.z0[i] * 1e3,
                "B": self.B[i],
                "sigma_t0_deg": math.degrees(self.sig_t0[i]),
                "sigma_l0_deg": math.degrees(self.sig_l0[i]),
                "Es_MV_m": self.es[i] / 1e6,
                "Es_over_EK": self.es_ratio[i],
            })
        return rows

    def summary(self) -> dict:
        inp = self.inputs
        ek = ph.kilpatrick_field(inp.freq_mhz * 1e6)
        acc = self.section == 3
        return {
            "species": f"{inp.species_name} (A={inp.mass_amu:.3f}, q={inp.charge})",
            "frequency_MHz": inp.freq_mhz,
            "wavelength_m": inp.lam,
            "intervane_voltage_kV": inp.voltage_kv,
            "cells": self.n,
            "length_m": self.length,
            "W_in_keV_u": inp.w_in_kev_u,
            "W_out_keV_u": self.w_out_kev_u(),
            "W_out_target_keV_u": inp.w_out_kev_u,
            "r0_mm": self.params.r0_mm,
            "rho_mm": self.params.r0_mm * inp.rho_over_r0,
            "min_aperture_mm": float(self.a.min() * 1e3),
            "m_max": float(self.m.max()),
            "m_acc": self.m_acc,
            "phis_final_deg": self.params.phis_final_deg,
            "B": float(self.B[-1]),
            "sigma_t0_acc_deg": float(np.nanmean(np.degrees(self.sig_t0[acc]))) if acc.any() else float("nan"),
            "E_kilpatrick_MV_m": ek / 1e6,
            "Es_max_MV_m": float(self.es.max() / 1e6),
            "bravery_max": float(self.es_ratio.max()),
            "kappa": self.kappa,
            "feasible": self.feasible,
            "message": self.message,
        }

    def to_dict(self) -> dict:
        return {"inputs": asdict(self.inputs), "params": {k: v for k, v in asdict(self.params).items()},
                "m_acc": self.m_acc, "summary": self.summary(), "cells": self.table()}


SECTION_NAMES = ["RMS", "Shaper", "Buncher", "Accelerator"]


def _profiles(inp: DesignInputs, p: DesignParams, m_acc: float):
    """Return per-cell (section, m, phis[rad], rms_strength) laws."""
    N = int(inp.n_cells)
    n_rms = max(0, min(int(p.n_rms), N - 2))
    rest = N - n_rms
    n_sh = max(1, int(round(p.frac_shaper * rest)))
    n_gb = max(1, int(round(p.frac_buncher * rest)))
    if n_sh + n_gb > rest:
        n_gb = max(1, rest - n_sh)
    n_acc = max(0, rest - n_sh - n_gb)

    sec, m, phi, s = [], [], [], []
    for j in range(n_rms):
        t = (j + 1) / n_rms
        sec.append(0); m.append(1.0); phi.append(-90.0); s.append(max(0.04, t ** 1.5))
    for j in range(n_sh):
        t = (j + 1) / n_sh
        sec.append(1); m.append(1.0 + (p.m_shaper - 1.0) * t)
        phi.append(-90.0 + (p.phis_shaper_deg + 90.0) * t); s.append(1.0)
    for j in range(n_gb):
        t = (j + 1) / n_gb
        sec.append(2)
        m.append(p.m_shaper + (m_acc - p.m_shaper) * t ** p.p_m)
        phi.append(p.phis_shaper_deg + (p.phis_final_deg - p.phis_shaper_deg) * t ** p.p_buncher)
        s.append(1.0)
    for _ in range(n_acc):
        sec.append(3); m.append(m_acc); phi.append(p.phis_final_deg); s.append(1.0)
    return (np.array(sec), np.array(m), np.radians(np.array(phi)), np.array(s))


def _build(inp: DesignInputs, p: DesignParams, m_acc: float, kappa: float, w_stop: float | None = None):
    sp = inp.species
    rest = sp.rest_mev
    lam = inp.lam
    V = inp.V
    r0 = p.r0_mm * 1e-3
    sec, m, phis, s = _profiles(inp, p, m_acc)
    N = len(m)
    out = {k: np.zeros(N) for k in ("a", "A", "A_eff", "X", "k", "w0", "w1", "beta", "L", "z0", "B",
                                    "sig_t0", "sig_l0", "es", "es_ratio")}
    ek = ph.kilpatrick_field(inp.freq_mhz * 1e6)
    w = inp.w_in_mev
    z = 0.0
    n_used = N
    for i in range(N):
        b_in = float(ph.beta_from_w(w, rest))
        bmid = b_in
        for _ in range(3):
            k = 2.0 * math.pi / (bmid * lam)
            if sec[i] == 0:
                a = r0 / math.sqrt(s[i]); A = 0.0; X = 1.0
            else:
                a, A, X = ph.aperture_for_r0(r0, m[i], k)
            dw = ph.energy_gain_per_cell(sp.charge, A * inp.corr_at(i), V, phis[i])
            bmid = float(ph.beta_from_w(w + 0.5 * dw, rest))
        dphi = (phis[i + 1] - phis[i]) if i + 1 < N else 0.0
        L = bmid * lam / 2.0 * (1.0 + dphi / math.pi)
        Bf = ph.focusing_B(sp.charge, V, lam, a / math.sqrt(X), rest)
        Ae = A * inp.corr_at(i)
        drf = ph.rf_defocus(sp.charge, Ae, V, phis[i], bmid, rest)
        out["a"][i] = a; out["A"][i] = A; out["A_eff"][i] = Ae; out["X"][i] = X; out["k"][i] = math.pi / L
        out["w0"][i] = w; out["w1"][i] = w + dw; out["beta"][i] = bmid
        out["L"][i] = L; out["z0"][i] = z; out["B"][i] = Bf
        out["sig_t0"][i] = ph.transverse_phase_advance(Bf, drf)
        out["sig_l0"][i] = ph.longitudinal_phase_advance(sp.charge, Ae, V, phis[i], bmid, rest)
        r0_eff = a / math.sqrt(X)
        es = ph.peak_surface_field(V, a, m[i], r0_eff, kappa) if sec[i] else kappa * V / r0_eff
        out["es"][i] = es; out["es_ratio"][i] = es / ek
        w += dw; z += L
        if w_stop is not None and w >= w_stop and sec[i] >= 2:
            n_used = i + 1
            break
    sl = slice(0, n_used)
    return sec[sl], m[sl], phis[sl], {k: v[sl] for k, v in out.items()}


def generate(inp: DesignInputs, p: DesignParams, kappa: float | None = None) -> Design:
    """Generate a full cell table; m_acc is solved to hit W_out."""
    if kappa is None:
        kappa = ph.kappa_unmodulated(inp.rho_over_r0)
    target = inp.w_out_mev

    def w_end(m_acc):
        _, _, _, o = _build(inp, p, m_acc, kappa)
        return o["w1"][-1]

    lo = max(p.m_shaper + 1e-3, 1.0 + 1e-3)
    hi = inp.m_cap
    feasible, msg = True, "OK"
    w_lo, w_hi = w_end(lo), w_end(hi)
    if w_hi < target:
        m_acc = hi
        feasible = False
        msg = (f"Cannot reach W_out with {inp.n_cells} cells at m<= {hi:g}: reaches "
               f"{w_hi * 1e3 / inp.mass_amu:.2f} keV/u. Add cells, raise voltage, lower r0 or phi_s.")
        sec, m, phis, o = _build(inp, p, m_acc, kappa)
    elif w_lo > target:
        m_acc = lo
        msg = "W_out reached before the last cell: RFQ truncated (fewer cells than requested)."
        sec, m, phis, o = _build(inp, p, m_acc, kappa, w_stop=target)
    else:
        m_acc = brentq(lambda mm: w_end(mm) - target, lo, hi, xtol=1e-5)
        sec, m, phis, o = _build(inp, p, m_acc, kappa)
    return Design(inputs=inp, params=p, m_acc=float(m_acc), feasible=feasible, message=msg,
                  kappa=float(kappa), section=sec, m=m, phis=phis, **o)


def r0_from_kilpatrick(inp: DesignInputs, kappa: float | None = None) -> float:
    """Smallest r0 [mm] for which the unmodulated tip field is at the bravery limit."""
    if kappa is None:
        kappa = ph.kappa_unmodulated(inp.rho_over_r0)
    ek = ph.kilpatrick_field(inp.freq_mhz * 1e6)
    return kappa * inp.V / (inp.bravery * ek) * 1e3


def initial_guess(inp: DesignInputs) -> DesignParams:
    """Reasonable starting parameters from rules of thumb."""
    p = DesignParams()
    # r0: aim for unmodulated E_s at ~85% of the bravery limit, then make
    # sure the focusing is not absurdly strong or weak (B between 3 and 8)
    r0 = r0_from_kilpatrick(inp) / 0.85
    sp = inp.species
    for _ in range(50):
        B = ph.focusing_B(sp.charge, inp.V, inp.lam, r0 * 1e-3, sp.rest_mev)
        if B > 8.0:
            r0 *= 1.05
        elif B < 3.0 and r0 > r0_from_kilpatrick(inp) * 1.02:
            r0 /= 1.05
        else:
            break
    p.r0_mm = float(np.clip(r0, *DesignParams.BOUNDS["r0_mm"]))
    # the modulated vanes raise the tip field above the unmodulated estimate,
    # so grow r0 until the whole generated design respects the bravery limit
    for _ in range(40):
        d = generate(inp, p)
        worst = float(d.es_ratio.max())
        if worst <= inp.bravery or p.r0_mm >= DesignParams.BOUNDS["r0_mm"][1]:
            break
        p.r0_mm = float(min(p.r0_mm * max(1.005, (worst / inp.bravery) ** 1.2),
                            DesignParams.BOUNDS["r0_mm"][1]))
    return p
