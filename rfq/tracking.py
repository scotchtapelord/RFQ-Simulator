"""Multiparticle beam dynamics through the designed RFQ.

Model
-----
* External fields: the two-term potential of each cell (quadrupole + accelerating
  term, including the radial I1 term that gives RF defocusing), oscillating as
  cos(psi) with psi = omega*t + phi0.  Cell n has polarity s = (-1)^n.
* Integration: z is the independent variable; leapfrog drift-kick-drift with
  normalized transverse momenta px = p_x/(m c) (so adiabatic damping is exact).
  Magnetic RF fields are neglected (quasi-electrostatic, beta << 1).
* Space charge: rms-equivalent uniform ellipsoid (linear fields inside, 1/r^2
  falloff outside) computed every step from the particles in the main bucket;
  bunch charge Q = I/f.  The DC input beam is treated as one RF period long.
* Losses: a particle is lost when |x| exceeds the horizontal vane-tip radius or
  |y| the vertical one at that z (tip profiles from vanes.tip_radius).
* "Accelerated" = alive at the exit with W within +/-5% of the reference
  particle's output energy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import i0, i1

from . import physics as ph
from .vanes import tip_radius


@dataclass
class TrackSettings:
    n_particles: int = 1000
    steps_per_cell: int = 12
    space_charge: bool = True
    alpha_in: float = 1.0        # input Twiss alpha (both planes)
    beta_in_m: float = 0.05      # input Twiss beta [m/rad] (= mm/mrad)
    seed: int = 1
    accepted_dw: float = 0.05    # relative energy window for "accelerated"


@dataclass
class TrackResult:
    z_cell_end: np.ndarray            # [m]
    transmission: np.ndarray          # fraction alive at each cell end
    accelerated_frac: float
    transmission_final: float
    x_rms: np.ndarray                 # [m]
    y_rms: np.ndarray
    x_max: np.ndarray
    y_max: np.ndarray
    phi_rms: np.ndarray               # deg (particles in main bucket)
    w_mean: np.ndarray                # MeV
    w_ref: np.ndarray                 # MeV (reference particle)
    phi_ref_err: np.ndarray           # deg: reference phase minus design phi_s
    emit_x_n: np.ndarray              # normalized rms [m rad]
    emit_y_n: np.ndarray
    emit_acc_x_n: float
    emit_acc_y_n: float
    snapshots: dict = field(repr=False)   # name -> dict of arrays
    message: str = ""

    def summary(self, design) -> dict:
        mu = design.inputs.mass_amu
        return {
            "transmission_%": 100 * self.transmission_final,
            "accelerated_%": 100 * self.accelerated_frac,
            "W_ref_out_keV_u": self.w_ref[-1] * 1e3 / mu,
            "emit_x_n_in_mm_mrad": self.emit_x_n[0] * 1e6,
            "emit_x_n_out_mm_mrad": self.emit_x_n[-1] * 1e6,
            "emit_y_n_out_mm_mrad": self.emit_y_n[-1] * 1e6,
            "emit_x_n_out_accelerated_mm_mrad": self.emit_acc_x_n * 1e6,
            "emit_y_n_out_accelerated_mm_mrad": self.emit_acc_y_n * 1e6,
            "phase_rms_out_deg": self.phi_rms[-1],
            "max_ref_phase_error_deg": float(np.nanmax(np.abs(self.phi_ref_err))),
        }


def _uniform_ellipsoid_field(dx, dy, dz, sx, sy, sz, Q):
    """Fields [V/m] of a uniform ellipsoid with rms sizes sx, sy, sz and charge Q."""
    rx, ry, rz = (math.sqrt(5.0) * max(s, 1e-9) for s in (sx, sy, sz))
    p = rz / math.sqrt(rx * ry)
    if abs(p - 1.0) < 1e-4:
        f = 1.0 / 3.0
    elif p < 1.0:
        f = 1.0 / (1 - p * p) - p * math.acos(p) / (1 - p * p) ** 1.5
    else:
        f = p * math.log(p + math.sqrt(p * p - 1)) / (p * p - 1) ** 1.5 - 1.0 / (p * p - 1)
    k = 3.0 * Q / (4.0 * math.pi * ph.EPS0)
    ex = k * (1.0 - f) / (rx * (rx + ry) * rz) * dx
    ey = k * (1.0 - f) / (ry * (rx + ry) * rz) * dy
    ez = k * f / (rx * ry * rz) * dz
    s2 = (dx / rx) ** 2 + (dy / ry) ** 2 + (dz / rz) ** 2
    out = s2 > 1.0
    if np.any(out):
        sc = np.ones_like(s2)
        sc[out] = s2[out] ** -1.5
        ex *= sc; ey *= sc; ez *= sc
    return ex, ey, ez


def _rms_emit(x, xp):
    if len(x) < 3:
        return float("nan")
    x = x - x.mean(); xp = xp - xp.mean()
    v = np.mean(x * x) * np.mean(xp * xp) - np.mean(x * xp) ** 2
    return math.sqrt(max(v, 0.0))


def initial_beam(design, st: TrackSettings, rng):
    inp = design.inputs
    rest = inp.species.rest_mev
    w0 = inp.w_in_mev
    beta0 = float(ph.beta_from_w(w0, rest)); gamma0 = 1 + w0 / rest
    eps = inp.emit_n_rms_mm_mrad * 1e-6 / (beta0 * gamma0)   # geometric rms
    n = st.n_particles
    out = {}
    for plane in ("x", "y"):
        # 4D waterbag-ish: truncated Gaussian at 3 sigma
        u = rng.standard_normal(n); v = rng.standard_normal(n)
        bad = u * u + v * v > 9.0
        while bad.any():
            u[bad] = rng.standard_normal(bad.sum()); v[bad] = rng.standard_normal(bad.sum())
            bad = u * u + v * v > 9.0
        u = (u - u.mean()) / u.std(); v = (v - v.mean()) / v.std()
        pos = math.sqrt(eps * st.beta_in_m) * u
        ang = math.sqrt(eps / st.beta_in_m) * (v - st.alpha_in * u)
        out[plane] = pos; out[plane + "p"] = ang
    psi = rng.uniform(-math.pi, math.pi, n)
    w = w0 * (1.0 + inp.dw_rel_in * rng.standard_normal(n))
    return out["x"], out["xp"], out["y"], out["yp"], psi, w


def track(design, st: TrackSettings | None = None, progress=None, stop=None,
          snapshot_cells=None) -> TrackResult:
    st = st or TrackSettings()
    inp = design.inputs
    sp = inp.species
    rest = sp.rest_mev
    mc2_v = rest * 1e6
    q = abs(sp.charge)
    V = inp.V
    omega = 2 * math.pi * inp.freq_mhz * 1e6
    rng = np.random.default_rng(st.seed)

    x, xp, y, yp, dpsi, w = initial_beam(design, st, rng)
    # index 0 = reference particle (on axis, design energy, phase 0 offset)
    x = np.concatenate([[0.0], x]); y = np.concatenate([[0.0], y])
    xp = np.concatenate([[0.0], xp]); yp = np.concatenate([[0.0], yp])
    w = np.concatenate([[inp.w_in_mev], w])
    psi0 = design.phis[0] - math.pi / 2.0
    psi = psi0 + np.concatenate([[0.0], dpsi])
    n_tot = len(x)
    alive = np.ones(n_tot, bool)

    beta = ph.beta_from_w(w, rest); gamma = 1.0 + w / rest
    px = xp * beta * gamma; py = yp * beta * gamma

    Q_full = inp.current_ma * 1e-3 / (inp.freq_mhz * 1e6)
    n_beam = n_tot - 1

    N = design.n
    rec = {k: np.zeros(N + 1) for k in ("trans", "xr", "yr", "xm", "ym", "pr", "wm", "wr", "pe", "ex", "ey")}
    z_end = np.concatenate([[0.0], design.z0 + design.L])
    snaps = {}
    if snapshot_cells is None:
        snapshot_cells = sorted(set([0, N // 4, N // 2, 3 * N // 4, N]))

    def record(idx):
        b = alive.copy(); b[0] = False
        nb = b.sum()
        rec["trans"][idx] = nb / n_beam
        rec["wr"][idx] = w[0]
        if nb > 2:
            rec["xr"][idx] = x[b].std(); rec["yr"][idx] = y[b].std()
            rec["xm"][idx] = np.abs(x[b]).max(); rec["ym"][idx] = np.abs(y[b]).max()
            d = np.angle(np.exp(1j * (psi[b] - psi[0])))
            rec["pr"][idx] = math.degrees(d.std())
            rec["wm"][idx] = w[b].mean()
            bg = beta[b] * gamma[b]
            rec["ex"][idx] = _rms_emit(x[b], px[b] / bg) * bg.mean()
            rec["ey"][idx] = _rms_emit(y[b], py[b] / bg) * bg.mean()
        if idx < N:
            # phase of reference relative to design at cell entrance
            want = design.phis[idx] - math.pi / 2 + idx * math.pi
            rec["pe"][idx] = math.degrees(math.remainder(psi[0] - want, 2 * math.pi))
        else:
            rec["pe"][idx] = rec["pe"][idx - 1]
        if idx in snapshot_cells:
            snaps[idx] = {
                "x": x[b].copy(), "xp": (px[b] / (beta[b] * gamma[b])).copy(),
                "y": y[b].copy(), "yp": (py[b] / (beta[b] * gamma[b])).copy(),
                "dphi_deg": np.degrees(np.angle(np.exp(1j * (psi[b] - psi[0])))),
                "w": w[b].copy(), "z": float(z_end[idx]),
                "accelerated": (np.abs(w[b] - w[0]) < st.accepted_dw * w[0]),
            }

    record(0)
    ns = max(4, int(st.steps_per_cell))
    message = ""
    for i in range(N):
        if stop is not None and stop():
            message = "stopped"
            break
        L = design.L[i]; dz = L / ns
        a = design.a[i]; X = design.X[i]; A = design.A_eff[i]; Ageo = design.A[i]; k = design.k[i]
        s = 1.0 if i % 2 == 0 else -1.0
        zeta_mid = (np.arange(ns) + 0.5) * dz
        Rh = tip_radius(np.full(ns, a), X, Ageo, k, s, zeta_mid, True)
        Rv = tip_radius(np.full(ns, a), X, Ageo, k, s, zeta_mid, False)
        gq = X * V / (a * a)
        for j in range(ns):
            idx = np.nonzero(alive)[0]
            xa, ya = x[idx], y[idx]
            ba, ga = beta[idx], gamma[idx]
            # half drift
            xa = xa + 0.5 * dz * px[idx] / (ba * ga)
            ya = ya + 0.5 * dz * py[idx] / (ba * ga)
            pa = psi[idx] + 0.5 * dz * omega / (ba * ph.C)
            zeta = zeta_mid[j]
            c = np.cos(pa)
            ex = -gq * xa * c
            ey = gq * ya * c
            ez = np.zeros_like(xa)
            if A != 0.0:
                r = np.hypot(xa, ya)
                kr = k * r
                ez = 0.5 * V * A * s * k * i0(kr) * math.sin(k * zeta) * c
                er = -0.5 * V * A * s * k * i1(kr) * math.cos(k * zeta) * c
                with np.errstate(invalid="ignore", divide="ignore"):
                    ux = np.where(r > 0, xa / r, 0.0); uy = np.where(r > 0, ya / r, 0.0)
                ex = ex + er * ux; ey = ey + er * uy
            if st.space_charge and Q_full > 0:
                bmask = idx != 0
                dph = np.angle(np.exp(1j * (pa - pa[0])))   # pa[0] is reference (always alive)
                inb = bmask & (np.abs(dph) < math.pi)
                nb = inb.sum()
                if nb > 10:
                    lam_b = ba[0] * ph.C * 2 * math.pi / omega
                    dzb = -dph * lam_b / (2 * math.pi)
                    xc, yc, zc = xa[inb].mean(), ya[inb].mean(), dzb[inb].mean()
                    sx, sy, szz = xa[inb].std(), ya[inb].std(), dzb[inb].std()
                    Qb = Q_full * nb / n_beam
                    sex, sey, sez = _uniform_ellipsoid_field(xa - xc, ya - yc, dzb - zc, sx, sy, szz, Qb)
                    g2 = 1.0 / ga ** 2   # electric minus magnetic self-force
                    sex = np.where(bmask, sex * g2, 0.0); sey = np.where(bmask, sey * g2, 0.0)
                    sez = np.where(bmask, sez, 0.0)
                    ex = ex + sex; ey = ey + sey; ez = ez + sez
            # kick (normalized momenta: dp/dz = qE/(m c^2 beta))
            pxa = px[idx] + dz * q * ex / (mc2_v * ba)
            pya = py[idx] + dz * q * ey / (mc2_v * ba)
            wa = w[idx] + dz * q * ez * 1e-6
            wa = np.maximum(wa, 1e-9)
            ba = ph.beta_from_w(wa, rest); ga = 1.0 + wa / rest
            # half drift
            xa = xa + 0.5 * dz * pxa / (ba * ga)
            ya = ya + 0.5 * dz * pya / (ba * ga)
            pa = pa + 0.5 * dz * omega / (ba * ph.C)
            x[idx], y[idx], px[idx], py[idx], w[idx], psi[idx] = xa, ya, pxa, pya, wa, pa
            beta[idx], gamma[idx] = ba, ga
            lost = (np.abs(xa) > Rh[j]) | (np.abs(ya) > Rv[j])
            lost[idx == 0] = False
            if lost.any():
                alive[idx[lost]] = False
        record(i + 1)
        if progress is not None:
            progress((i + 1) / N)

    nrec = (i + 1) if message == "stopped" else N + 1
    b = alive.copy(); b[0] = False
    acc = b & (np.abs(w - w[0]) < st.accepted_dw * w[0])
    bga = beta[acc] * gamma[acc]
    eax = _rms_emit(x[acc], px[acc] / bga) * bga.mean() if acc.sum() > 2 else float("nan")
    eay = _rms_emit(y[acc], py[acc] / bga) * bga.mean() if acc.sum() > 2 else float("nan")
    for kk in rec:
        rec[kk] = rec[kk][:nrec]
    return TrackResult(
        z_cell_end=z_end[:nrec], transmission=rec["trans"],
        accelerated_frac=acc.sum() / n_beam, transmission_final=b.sum() / n_beam,
        x_rms=rec["xr"], y_rms=rec["yr"], x_max=rec["xm"], y_max=rec["ym"],
        phi_rms=rec["pr"], w_mean=rec["wm"], w_ref=rec["wr"], phi_ref_err=rec["pe"],
        emit_x_n=rec["ex"], emit_y_n=rec["ey"], emit_acc_x_n=eax, emit_acc_y_n=eay, snapshots=snaps, message=message)
