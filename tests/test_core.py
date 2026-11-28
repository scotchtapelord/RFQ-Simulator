"""Basic physics checks:  python -m pytest tests"""
import math
import numpy as np
from scipy.special import i0

from rfq import physics as ph
from rfq.design import DesignInputs, generate, initial_guess
from rfq.tracking import TrackSettings, track
from rfq.vanes import tip_radius
from rfq.fieldsolve import solve_2d


def test_two_term_vane_boundary():
    a, m, k = 3e-3, 1.8, 2 * math.pi / 0.05
    A, X = ph.two_term_coeffs(a, m, k)
    # horizontal vane passes through (a, z=0) and (m a, z=L)
    assert abs(X + A * i0(k * a) - 1) < 1e-12
    assert abs(X * m * m - A * i0(m * k * a) - 1) < 1e-12
    r = tip_radius(a, X, A, k, 1.0, 0.0, True)
    assert abs(r - a) < 1e-9


def test_kilpatrick():
    # f[MHz] = 1.64 E^2 exp(-8.5/E), E in MV/m
    for f in (27.0, 100.0, 425.0):
        e = ph.kilpatrick_field(f * 1e6) / 1e6
        assert abs(1.64 * e * e * math.exp(-8.5 / e) - f) / f < 1e-6


def test_reference_particle_stays_synchronous():
    inp = DesignInputs(n_cells=200, charge=4, w_out_kev_u=20)
    d = generate(inp, initial_guess(inp))
    r = track(d, TrackSettings(n_particles=100, space_charge=False))
    assert np.nanmax(np.abs(r.phi_ref_err)) < 3.0
    assert abs(r.w_ref[-1] - d.w1[-1]) / d.w1[-1] < 0.01


def test_2d_quadrupole_strength():
    res = solve_2d(5e-3, 0.85 * 5e-3, 1.0, n_per_r0=60)
    assert 0.94 < res.multipoles["A01"] < 1.0
    assert 1.1 < res.kappa < 1.6
