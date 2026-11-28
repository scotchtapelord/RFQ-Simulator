"""Design optimization.

The optimizer varies the free design-law parameters (r0, final synchronous
phase, section lengths, shaper end point, buncher ramp exponent) for the user's
fixed number of cells, voltage and frequency.  For every candidate the
accelerator modulation is root-solved to reach W_out, the cell table is built,
and a fast multiparticle run (common random numbers so the objective is
smooth) scores it:

    J = -(accelerated fraction)
        + 4 * max(0, Es/E_K - bravery)          (sparking limit)
        + 4 * energy shortfall / W_out            (if W_out is unreachable)
        + 0.02 * (emittance growth factor - 1)
        + 0.5 * max(0, sigma_t0 - 80 deg)/80      (envelope-instability guard)

Input-beam matching (Twiss alpha, beta) is a separate small Nelder-Mead
over the radial matcher and the first part of the shaper.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
from scipy.optimize import minimize, differential_evolution

from .design import DesignInputs, DesignParams, Design, generate
from .tracking import TrackSettings, track

OPT_KEYS = ["r0_mm", "phis_final_deg", "frac_shaper", "frac_buncher",
            "phis_shaper_deg", "m_shaper", "p_buncher"]


class Stopped(Exception):
    pass


def truncate(design: Design, n: int) -> Design:
    n = max(1, min(n, design.n))
    kw = {}
    for f in dataclasses.fields(design):
        v = getattr(design, f.name)
        kw[f.name] = v[:n] if isinstance(v, np.ndarray) else v
    return Design(**kw)


def match_input(design: Design, st: TrackSettings, progress=None, stop=None, n_eval=60):
    """Find input Twiss (alpha, beta) minimizing emittance growth/losses through
    the RMS and the first ~25 cells after it."""
    n_cut = min(design.n, design.params.n_rms + 25)
    short = truncate(design, n_cut)
    base = dataclasses.replace(st, n_particles=min(st.n_particles, 300), steps_per_cell=max(8, st.steps_per_cell))
    count = [0]

    def f(v):
        if stop is not None and stop():
            raise Stopped
        alpha, lb = v
        s = dataclasses.replace(base, alpha_in=float(alpha), beta_in_m=float(math.exp(lb)))
        r = track(short, s)
        count[0] += 1
        if progress:
            progress(min(1.0, count[0] / n_eval), f"matching {count[0]}/{n_eval}")
        growth = (r.emit_x_n[-1] + r.emit_y_n[-1]) / (2 * r.emit_x_n[0]) if r.emit_x_n[0] > 0 else 10
        return (1 - r.transmission_final) * 5 + growth

    x0 = [st.alpha_in, math.log(st.beta_in_m)]
    # coarse grid first (robust), then polish
    best = (f(x0), x0)
    for al in (0.5, 1.5, 3.0):
        for lb in (math.log(0.01), math.log(0.03), math.log(0.1)):
            val = f([al, lb])
            if val < best[0]:
                best = (val, [al, lb])
    res = minimize(f, best[1], method="Nelder-Mead",
                   options={"maxfev": max(10, n_eval - 10), "xatol": 1e-2, "fatol": 1e-3})
    alpha, lb = res.x if res.fun < best[0] else best[1]
    return float(alpha), float(math.exp(lb))


def objective(design: Design, st: TrackSettings, return_parts=False):
    inp = design.inputs
    r = track(design, st)
    J = -r.accelerated_frac
    parts = {"accelerated": r.accelerated_frac, "transmission": r.transmission_final}
    over = max(0.0, float(design.es_ratio.max()) - inp.bravery)
    J += 4 * over
    short = max(0.0, (inp.w_out_mev - design.w1[-1]) / inp.w_out_mev)
    J += 4 * short
    if r.emit_x_n[0] > 0:
        g = 0.5 * (r.emit_x_n[-1] + r.emit_y_n[-1]) / r.emit_x_n[0]
        J += 0.02 * max(0.0, g - 1.0)
        parts["emit_growth"] = g
    st0 = np.degrees(np.nanmax(design.sig_t0))
    if not np.isfinite(st0):
        J += 1.0
    else:
        J += 0.5 * max(0.0, st0 - 80.0) / 80.0
    parts.update(over_bravery=over, energy_short=short, J=J)
    return (J, parts, r) if return_parts else J


def _vec_to_params(v, base: DesignParams) -> DesignParams:
    d = {k: float(x) for k, x in zip(OPT_KEYS, v)}
    p = dataclasses.replace(base, **d)
    lo, hi = DesignParams.BOUNDS["frac_buncher"]
    if p.frac_shaper + p.frac_buncher > 0.95:
        p.frac_buncher = max(lo, 0.95 - p.frac_shaper)
    return p


def optimize(inp: DesignInputs, p0: DesignParams, st: TrackSettings, method="nelder-mead",
             max_evals=150, fast_particles=300, fast_steps=8, do_match=True,
             progress=None, stop=None, log=None):
    """Return (best_params, best_settings, history list of (eval, J, parts))."""
    t0 = time.time()
    history = []
    st_fast = dataclasses.replace(st, n_particles=fast_particles, steps_per_cell=fast_steps)
    bounds = [DesignParams.BOUNDS[k] for k in OPT_KEYS]
    # adapt r0 bounds around the start point so the search stays physical
    r0b = (max(bounds[0][0], 0.4 * p0.r0_mm), min(bounds[0][1], 2.5 * p0.r0_mm))
    bounds[0] = r0b
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    best = {"J": np.inf, "p": p0, "parts": None}
    n_eval = [0]

    def say(msg):
        if log:
            log(msg)

    if do_match:
        say("Matching input beam to the initial design...")
        d0 = generate(inp, p0)
        a, b = match_input(d0, st_fast, stop=stop,
                           progress=(lambda f, m: progress(0.1 * f, m)) if progress else None)
        st_fast = dataclasses.replace(st_fast, alpha_in=a, beta_in_m=b)
        say(f"  matched alpha={a:.3f}, beta={b * 1e3:.2f} mm/mrad")

    def f(vn):
        if stop is not None and stop():
            raise Stopped
        v = lo + np.clip(vn, 0, 1) * (hi - lo)
        p = _vec_to_params(v, p0)
        try:
            d = generate(inp, p)
            J, parts, _ = objective(d, st_fast, return_parts=True)
        except Exception as e:  # numerical failure -> bad score
            J, parts = 10.0, {"error": str(e)}
        if np.any((vn < 0) | (vn > 1)):
            J += 10 * float(np.sum(np.clip(-vn, 0, None) + np.clip(vn - 1, 0, None)))
        n_eval[0] += 1
        history.append((n_eval[0], J, parts))
        if J < best["J"]:
            best.update(J=J, p=p, parts=parts)
            say(f"  eval {n_eval[0]}: J={J:.4f}  acc={parts.get('accelerated', 0) * 100:.1f}%  "
                f"r0={p.r0_mm:.2f}mm phis={p.phis_final_deg:.1f}  Es/EK over={parts.get('over_bravery', 0):.3f}")
        if progress:
            progress(0.1 + 0.85 * min(1.0, n_eval[0] / max_evals), f"eval {n_eval[0]}  best J={best['J']:.4f}")
        return J

    x0 = np.array([getattr(p0, k) for k in OPT_KEYS], float)
    x0n = np.clip((x0 - lo) / (hi - lo), 0, 1)
    try:
        if method == "differential-evolution":
            pop = 6
            gens = max(1, max_evals // (pop * len(OPT_KEYS)) - 1)
            differential_evolution(f, [(0, 1)] * len(OPT_KEYS), popsize=pop, maxiter=gens,
                                   x0=x0n, seed=st.seed, polish=False, tol=1e-6, init="sobol")
        else:
            minimize(f, x0n, method="Nelder-Mead",
                     options={"maxfev": max_evals, "initial_simplex": _simplex(x0n, 0.12),
                              "xatol": 1e-3, "fatol": 1e-4})
    except Stopped:
        say("Optimization stopped by user.")

    st_best = st_fast
    if do_match and not (stop and stop()):
        say("Re-matching input beam to the optimized design...")
        try:
            a, b = match_input(generate(inp, best["p"]), st_fast, stop=stop)
            st_best = dataclasses.replace(st_fast, alpha_in=a, beta_in_m=b)
            say(f"  matched alpha={a:.3f}, beta={b * 1e3:.2f} mm/mrad")
        except Stopped:
            pass
    if progress:
        progress(1.0, "done")
    say(f"Done: {n_eval[0]} evaluations in {time.time() - t0:.0f} s, best J={best['J']:.4f}")
    st_out = dataclasses.replace(st, alpha_in=st_best.alpha_in, beta_in_m=st_best.beta_in_m)
    return best["p"], st_out, history


def _simplex(x0, step):
    n = len(x0)
    S = [x0.copy()]
    for i in range(n):
        v = x0.copy()
        v[i] = v[i] + step if v[i] + step <= 1 else v[i] - step
        S.append(v)
    return np.array(S)
