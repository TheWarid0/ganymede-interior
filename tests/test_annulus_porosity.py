"""Stage 8b: porosity transport and the solitary-wave benchmark."""
import os
import sys

import numpy as np
import pytest

from ganymede.annulus import AnnulusGrid, solve_stokes
from ganymede.annulus_porosity import PorosityFlow, TwoPhaseLaws, advective_divergence


@pytest.mark.parametrize("d", [1, 2])
def test_water_conserved(d):
    """Porosity blob, porosity-dependent K, zeta and eta, closed walls: the total water volume stays
    constant to round-off while the porosity changes several-fold."""
    g = AnnulusGrid.refined(1.22, 2.22, 16, 48, ratio=2, d=d)
    flow = PorosityFlow(g, TwoPhaseLaws(phi0=0.02, K0=0.01, n=3, zeta0=1.0, m=1.0, alpha=2.0), drho_g=-1.0)
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    phi = 0.02 * (1 + 0.8 * np.exp(-((R - 1.7) ** 2 + (R * (T - 1.2)) ** 2) / 0.05))
    W0 = flow.water_volume(phi)
    for _ in range(20):
        phi, _, _ = flow.step(phi)
    assert abs(flow.water_volume(phi) - W0) < 1e-13 * W0
    assert phi.max() > 0.04


@pytest.mark.parametrize("limiter", ["upwind", "minmod"])
def test_no_new_extrema(limiter):
    """A sharp step advected by a divergence-free Stokes flow stays within [0, 1]."""
    g = AnnulusGrid.refined(1.22, 2.22, 24, 72, ratio=2, d=2)
    vr, vt, _ = solve_stokes(g, np.ones((g.nr, g.nt)), np.ones((g.nr + 1, g.nt + 1)),
                             np.cos(3 * g.vr_points()[1]), np.zeros((g.nr, g.nt - 1)))
    ph = (g.r_c[:, None] > 1.6) * np.ones((1, g.nt))
    dt = 0.2 / max((np.abs(vr) / g.drc[:, None]).max(), (np.abs(vt) / (g.r_c[:, None] * g.dt)).max())
    for _ in range(100):
        p1 = ph - dt * advective_divergence(g, ph, vr, vt, limiter)
        ph = 0.5 * ph + 0.5 * (p1 - dt * advective_divergence(g, p1, vr, vt, limiter))
    assert ph.min() > -1e-12 and ph.max() < 1 + 1e-12


def test_solitary_wave():
    """Barcilon & Richter (1986) solitary wave, A = 5: speed, amplitude and shape after travelling
    15 compaction lengths (cell size 0.2 compaction lengths)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from solitary_wave_annulus import run
    r, _ = run(A=5.0, dz=0.2, log=None)
    assert abs(r["speed_err"]) < 2e-4
    assert abs(r["amp_err"]) < 1e-3
    assert r["shape_err"] < 1e-3
    assert r["water_err"] < 1e-13
