"""Specialized finite-difference electrostatic solvers for RFQ vanes.

Rather than a general FEA package, these solve Laplace's equation only where
it matters, using the RFQ's symmetries:

* solve_2d  - transverse cross-section of unmodulated vanes with circular
  tips of radius rho at distance r0 (one quadrant, symmetry planes x=0, y=0).
  Gives the peak surface field factor kappa = E_max r0 / V and the multipole
  content (A01 quadrupole, A03 duodecapole, A05) of the real vane shape.

* solve_cell_3d - one modulated cell (z from 0 to L) with the actual
  two-term-equipotential tip profiles and circular transverse tip radius.
  The planes x=0, y=0 (quadrant symmetry) and z=0, z=L (cell symmetry for a
  periodic structure of identical cells) are Neumann boundaries.  Gives the
  real accelerating efficiency A, quadrupole coefficient X, on-axis Ez and the
  peak surface field, compared against the two-term model.

Discretization: vertex-centred finite volumes on a uniform (anisotropic in z)
grid; electrodes are staircased Dirichlet nodes at +V/2 (horizontal vanes)
and -V/2 (vertical vanes); outer box walls are zero-flux.  Linear systems
are solved with algebraic multigrid (pyamg) if installed, else sparse
direct (2D) / preconditioned CG (3D).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import physics as ph
from .vanes import tip_radius

try:
    import pyamg  # type: ignore
except Exception:  # pragma: no cover
    pyamg = None


def _laplace_solve(shape, spacing, fixed_mask, fixed_val, tol=1e-9):
    """Solve the zero-flux-boundary Laplace problem with Dirichlet nodes."""
    n = int(np.prod(shape))
    idx = np.arange(n).reshape(shape)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for ax, h in enumerate(spacing):
        w = 1.0 / (h * h)
        sl_a = [slice(None)] * len(shape); sl_b = [slice(None)] * len(shape)
        sl_a[ax] = slice(0, -1); sl_b[ax] = slice(1, None)
        ia = idx[tuple(sl_a)].ravel(); ib = idx[tuple(sl_b)].ravel()
        # zero-flux boundaries: half-weight for faces lying on the box boundary
        # is not needed for a vertex scheme with mirrored ghost points; we use
        # the simple graph Laplacian (first-order accurate at walls).
        rows += [ia, ib]; cols += [ib, ia]; vals += [np.full(ia.size, -w)] * 2
        np.add.at(diag, ia, w); np.add.at(diag, ib, w)
    Lap = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    Lap = Lap + sp.diags(diag)
    fixed = fixed_mask.ravel()
    free = ~fixed
    u = np.zeros(n)
    u[fixed] = fixed_val.ravel()[fixed]
    Aff = Lap[free][:, free].tocsr()
    rhs = -Lap[free][:, fixed] @ u[fixed]
    if pyamg is not None:
        ml = pyamg.smoothed_aggregation_solver(Aff, symmetry="symmetric", max_coarse=500)
        uf = ml.solve(rhs, tol=tol, accel="cg", maxiter=500)
    elif len(shape) == 2 or Aff.shape[0] < 60_000:
        uf = spla.spsolve(Aff.tocsc(), rhs)
    else:
        M = sp.diags(1.0 / Aff.diagonal())
        uf, _ = spla.cg(Aff, rhs, M=M, rtol=tol, maxiter=20000)
    u[free] = uf
    return u.reshape(shape)


# --------------------------------------------------------------------------- 2D
@dataclass
class Result2D:
    x: np.ndarray
    y: np.ndarray
    U: np.ndarray                 # potential [V] on (y, x) grid of one quadrant
    electrode: np.ndarray         # bool mask
    emag: np.ndarray              # |E| [V/m]
    kappa: float
    e_max: float
    multipoles: dict              # A01, A03, A05 (normalized to V/2 at r0)
    r0: float
    rho: float
    V: float


def solve_2d(r0: float, rho: float, V: float, n_per_r0: int = 60, extent: float = 3.2) -> Result2D:
    h = r0 / n_per_r0
    D = r0 + extent * rho + 0.5 * r0
    nx = int(round(D / h)) + 1
    x = np.arange(nx) * h
    y = np.arange(nx) * h
    X, Y = np.meshgrid(x, y)        # array index [iy, ix]
    xc = r0 + rho
    horiz = ((X - xc) ** 2 + Y ** 2 <= rho ** 2) | ((X >= xc) & (Y <= rho))
    vert = ((Y - xc) ** 2 + X ** 2 <= rho ** 2) | ((Y >= xc) & (X <= rho))
    fixed = horiz | vert
    val = np.where(horiz, V / 2, 0.0) + np.where(vert, -V / 2, 0.0)
    U = _laplace_solve(X.shape, (h, h), fixed, val)
    gy, gx = np.gradient(U, h, h)
    emag = np.hypot(gx, gy)
    e_max, phi_max = _tip_surface_field(U, h, xc, rho, V)
    kappa = e_max * r0 / V
    mp = _multipoles_2d(U, h, r0, V)
    mp["peak_angle_deg"] = phi_max
    return Result2D(x=x, y=y, U=U, electrode=fixed, emag=np.where(fixed, np.nan, emag), kappa=kappa,
                    e_max=e_max, multipoles=mp, r0=r0, rho=rho, V=V)


def _bilinear(U, h, px, py):
    fx = px / h; fy = py / h
    ix = np.clip(np.floor(fx).astype(int), 0, U.shape[1] - 2)
    iy = np.clip(np.floor(fy).astype(int), 0, U.shape[0] - 2)
    tx = fx - ix; ty = fy - iy
    return (U[iy, ix] * (1 - tx) * (1 - ty) + U[iy, ix + 1] * tx * (1 - ty)
            + U[iy + 1, ix] * (1 - tx) * ty + U[iy + 1, ix + 1] * tx * ty)


def _tip_surface_field(U, h, xc, rho, V):
    """Surface field on the horizontal vane tip (circle centred at (xc, 0)).

    Along rays normal to the tip, U is sampled 1.5..5.5 grid spacings from
    the exact surface and a quadratic is fitted; its slope extrapolated to the
    surface is |E|.  This removes most of the staircase error."""
    phis = np.radians(np.linspace(0.0, 85.0, 86))
    d = np.array([1.5, 2.5, 3.5, 4.5, 5.5]) * h
    best, best_phi = 0.0, 0.0
    for p in phis:
        nxv, nyv = -math.cos(p), math.sin(p)
        px = xc + (rho + d) * nxv; py = (rho + d) * nyv
        ok = (px >= 0) & (py >= 0)
        if ok.sum() < 3:
            continue
        uu = _bilinear(U, h, px[ok], py[ok])
        dd = d[ok]
        # free quadratic fit (the staircased surface is not exactly at d=0),
        # slope extrapolated to the true surface d=0
        M = np.stack([np.ones_like(dd), dd, dd ** 2], axis=1)
        c, *_ = np.linalg.lstsq(M, uu, rcond=None)
        e = abs(c[1])
        if e > best:
            best, best_phi = e, math.degrees(p)
    return float(best), best_phi


def _multipoles_2d(U, h, r0, V, rfit=0.7):
    """Fit U(r, theta) on a circle r = rfit*r0 inside the quadrant."""
    th = np.linspace(0, math.pi / 2, 91)
    r = rfit * r0
    px = r * np.cos(th) / h; py = r * np.sin(th) / h
    ix = np.floor(px).astype(int); iy = np.floor(py).astype(int)
    fx = px - ix; fy = py - iy
    u = (U[iy, ix] * (1 - fx) * (1 - fy) + U[iy, ix + 1] * fx * (1 - fy)
         + U[iy + 1, ix] * (1 - fx) * fy + U[iy + 1, ix + 1] * fx * fy)
    orders = [1, 3, 5, 7]   # cos(2(2n-1) theta) -> n = 2, 6, 10
    M = np.stack([(rfit ** (2 * o)) * np.cos(2 * o * th) for o in orders], axis=1)
    coef, *_ = np.linalg.lstsq(M, u / (V / 2), rcond=None)
    return {f"A0{o}": float(c) for o, c in zip(orders, coef)}


# --------------------------------------------------------------------------- 3D
@dataclass
class Result3D:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    U: np.ndarray                 # [iz, iy, ix]
    electrode: np.ndarray
    cell: int
    L: float
    a: float
    m: float
    V: float
    A_two_term: float
    X_two_term: float
    A_3d: float
    X_3d: float
    ez_axis_3d: np.ndarray
    ez_axis_two_term: np.ndarray
    e_max: float
    info: dict = field(default_factory=dict)


def solve_cell_3d(design, cell: int, n_per_a: int = 24, nz: int = 80, extent_rho: float = 2.0,
                  progress=None) -> Result3D:
    """3D Laplace solve of one modulated cell (quadrant, cell-symmetric)."""
    i = int(np.clip(cell, 0, design.n - 1))
    a = float(design.a[i]); m = float(design.m[i]); X2 = float(design.X[i]); A2 = float(design.A[i])
    L = float(design.L[i]); k = math.pi / L
    V = design.inputs.V
    r0 = a / math.sqrt(X2)
    rho = design.inputs.rho_over_r0 * design.r0
    h = a / n_per_a
    Rmax = m * a * 1.02 + extent_rho * rho + 0.3 * r0
    nx = int(math.ceil(Rmax / h)) + 1
    x = np.arange(nx) * h; y = x.copy()
    z = np.linspace(0.0, L, nz)
    hz = z[1] - z[0]
    # tip profiles (cell treated as an even cell: horizontal vane at a at z=0)
    Rh = tip_radius(np.full(nz, a), X2, A2, k, 1.0, z, True)
    Rv = tip_radius(np.full(nz, a), X2, A2, k, 1.0, z, False)
    Z, Y, Xg = np.meshgrid(z, y, x, indexing="ij")
    Rh3 = Rh[:, None, None]; Rv3 = Rv[:, None, None]
    horiz = ((Xg - (Rh3 + rho)) ** 2 + Y ** 2 <= rho ** 2) | ((Xg >= Rh3 + rho) & (Y <= rho))
    vert = ((Y - (Rv3 + rho)) ** 2 + Xg ** 2 <= rho ** 2) | ((Y >= Rv3 + rho) & (Xg <= rho))
    fixed = horiz | vert
    val = np.where(horiz, V / 2, 0.0) + np.where(vert, -V / 2, 0.0)
    if progress:
        progress(0.2, f"solving {fixed.size:,} nodes")
    U = _laplace_solve(fixed.shape, (hz, h, h), fixed, val)
    if progress:
        progress(0.9, "post-processing")
    u_axis = U[:, 0, 0]
    M = np.stack([np.ones_like(z), np.cos(k * z)], axis=1)
    c, *_ = np.linalg.lstsq(M, u_axis, rcond=None)
    A3 = 2.0 * c[1] / V
    # quadrupole coefficient at mid-cell (accelerating term ~ cos(pi/2)=0)
    izm = nz // 2
    nfit = max(3, int(0.5 * a / h))
    xs = x[1:nfit]; us = U[izm, 0, 1:nfit] - U[izm, 0, 0]
    ys_ = y[1:nfit]; vs = U[izm, 1:nfit, 0] - U[izm, 0, 0]
    # U(x,0) - U(0) = V/2 [X x^2/a^2 + A (I0(kx)-1) cos kz];  cos(kz)~0 at mid-cell
    g_x = np.sum(us * xs ** 2) / np.sum(xs ** 4)
    g_y = -np.sum(vs * ys_ ** 2) / np.sum(ys_ ** 4)
    X3 = 0.5 * (g_x + g_y) * a * a / (V / 2)
    ez3 = -np.gradient(u_axis, hz)
    ez2 = 0.5 * V * A2 * k * np.sin(k * z)
    gz, gy, gx = np.gradient(U, hz, h, h)
    emag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    adj = np.zeros_like(fixed)
    for ax in range(3):
        adj |= np.roll(fixed, 1, ax) | np.roll(fixed, -1, ax)
    surf = adj & ~fixed
    e_max = float(emag[surf].max())
    if progress:
        progress(1.0, "done")
    return Result3D(x=x, y=y, z=z, U=U, electrode=fixed, cell=i, L=L, a=a, m=m, V=V,
                    A_two_term=A2, X_two_term=X2, A_3d=float(A3), X_3d=float(X3),
                    ez_axis_3d=ez3, ez_axis_two_term=ez2, e_max=e_max,
                    info={"grid": fixed.shape, "h_mm": h * 1e3, "hz_mm": hz * 1e3,
                          "rho_mm": rho * 1e3, "r0_mm": r0 * 1e3,
                          "Es_two_term_estimate_MV_m": float(design.es[i] / 1e6)})


def two_term_map_transverse(design, cell: int, zeta_frac: float, n=161, span=1.6):
    """Two-term potential on a transverse plane of a cell (for plots)."""
    i = int(np.clip(cell, 0, design.n - 1))
    a, A, X, k = design.a[i], design.A[i], design.X[i], design.k[i]
    s = 1.0 if i % 2 == 0 else -1.0
    V = design.inputs.V
    R = span * design.m[i] * a
    g = np.linspace(-R, R, n)
    Xg, Yg = np.meshgrid(g, g)
    zeta = zeta_frac * design.L[i]
    from scipy.special import i0
    U = V / 2 * (X * (Xg ** 2 - Yg ** 2) / a ** 2 + A * s * i0(k * np.hypot(Xg, Yg)) * np.cos(k * zeta))
    return g, U


def two_term_map_longitudinal(design, c0: int, c1: int, nz_per_cell=30, nx=81, span=1.5):
    """Two-term potential on the y=0 plane over cells c0..c1 (x-z map)."""
    c0 = max(0, c0); c1 = min(design.n - 1, c1)
    from scipy.special import i0
    V = design.inputs.V
    R = span * float(np.max(design.m[c0:c1 + 1] * design.a[c0:c1 + 1]))
    xg = np.linspace(-R, R, nx)
    zs, cols = [], []
    for i in range(c0, c1 + 1):
        zeta = np.linspace(0, design.L[i], nz_per_cell, endpoint=False)
        s = 1.0 if i % 2 == 0 else -1.0
        a, A, X, k = design.a[i], design.A[i], design.X[i], design.k[i]
        U = V / 2 * (X * xg[None, :] ** 2 / a ** 2 + A * s * i0(k * np.abs(xg[None, :])) * np.cos(k * zeta[:, None]))
        zs.append(design.z0[i] + zeta); cols.append(U)
    return np.concatenate(zs), xg, np.concatenate(cols, axis=0)


def a_correction(design, cells=None, n_per_a=16, nz=60, progress=None):
    """A_3d/A_two_term at sample cells of the buncher and accelerator.

    Returns (mean ratio, cells, ratios); feed cells/ratios into
    DesignInputs.a_corr_cells / a_corr_vals and regenerate the design."""
    if cells is None:
        cand = np.nonzero(design.section >= 2)[0]
        if len(cand) == 0:
            cand = np.arange(design.n)
        cells = np.unique(cand[np.linspace(0, len(cand) - 1, 6).astype(int)])
    ratios = []
    for j, c in enumerate(cells):
        r = solve_cell_3d(design, int(c), n_per_a=n_per_a, nz=nz)
        if r.A_two_term > 1e-4:
            ratios.append(r.A_3d / r.A_two_term)
        if progress:
            progress((j + 1) / len(cells), f"cell {int(c) + 1}: A3d/A2t = {ratios[-1] if ratios else float('nan'):.3f}")
    return float(np.mean(ratios)) if ratios else 1.0, list(map(int, cells)), ratios
