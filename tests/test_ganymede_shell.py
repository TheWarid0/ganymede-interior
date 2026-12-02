"""Stage 8d: implicit conduction, the open (ocean) base, and Ganymede's shell setup."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf

from ganymede.annulus import AnnulusGrid
from ganymede.annulus_enthalpy import EnthalpyModel, EnthalpyParams, WallBC, enthalpy
from ganymede.annulus_porosity import TwoPhaseLaws
from ganymede.ganymede_shell import conductive_start, ganymede_model


def _column(nz, R=1e6):
    return AnnulusGrid.uniform(R, R + 1.0, nz, 2, span=2.0 / nz / R), R


def test_implicit_stefan_large_steps():
    """Implicit conduction at 100x the explicit step limit: front converges with refinement, the
    energy budget (heat in through the hot base) closes to round-off."""
    lam = brentq(lambda l: l * np.exp(l**2) * erf(l) - 1 / np.sqrt(np.pi), 1e-6, 5)
    errs = []
    for nz in (50, 100):
        g, R = _column(nz)
        m = EnthalpyModel(g, TwoPhaseLaws(), EnthalpyParams(St=1.0, theta_m=0.0, top=WallBC("flux", 0),
                                                            bottom=WallBC("T", 1.0), mechanics=False, implicit=True))
        dt = 100 * 0.2 / nz**2
        H, t, E0, Eout = np.zeros((g.nr, g.nt)), 0.0, 0.0, 0.0
        while t < 0.05 - 1e-14:
            H, dtu, _ = m.step(H, dt=min(dt, 0.05 - t))
            t += dtu
            Eout += m.last_out[1]
            assert m.newton_its < 30
        assert abs(m.total_energy(H) - E0 + Eout) < 1e-13 * m.total_energy(H)
        th, ph = m.diagnose(H)
        errs.append(abs((ph[:, 0] * g.dr).sum() - 2 * lam * np.sqrt(t)) / (2 * lam * np.sqrt(t)))
    assert errs[1] < errs[0] and errs[1] < 5e-3


def test_open_base_exchanges_water_at_zero_net_volume():
    """Temperate wet ice over a permeable base: water flows out of the shell where the ice is wet and
    ocean water flows in elsewhere; net volume exchange is zero (fixed domain, incompressible phases)
    and the energy budget, including the enthalpy of the exchanged water, closes to round-off."""
    g = AnnulusGrid.refined(1.22, 2.22, 12, 32, ratio=2, d=2)
    laws = TwoPhaseLaws(phi0=0.05, K0=1e-3, n=3, zeta0=1.0, m=1.0, phi_min=1e-6)
    m = EnthalpyModel(g, laws, EnthalpyParams(St=0.8, B=-100.0, Ra=1e4, theta_m=0.0, top=WallBC("flux", 0),
                                              bottom=WallBC("flux", 0), open_bottom=True, theta_ocean=0.0))
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    phi = 0.05 * (1 + 0.8 * np.exp(-((R - 1.5) ** 2 + (R * (T - 1.0)) ** 2) / 0.05))
    H = enthalpy(0.0, phi, 0.8)
    E0, Eout, Wout = m.total_energy(H), 0.0, 0.0
    qb_all = []
    for _ in range(30):
        H, dt, st = m.step(H)
        Eout += m.last_out[1]
        qb_all.append(st[2][4][2])
    assert abs(m.total_energy(H) - E0 + Eout) < 1e-13 * abs(E0)
    qb = np.array(qb_all)
    A_b = g.r_f[0] ** 2 * g.dt
    assert np.abs((qb * A_b).sum(axis=1)).max() < 1e-12 * np.abs(qb * A_b).sum(axis=1).max()
    assert (qb < 0).any() and (qb > 0).any()


def test_ganymede_setup():
    """150 km shell: melting point 252.4 K at the base, ~273 K at the surface, dimensionless numbers as
    in Stage 5; conductive start is dry and stays dry (ice Ih: rising ice moves away from melting)."""
    g, m, sc, info = ganymede_model(nr=12, span_deg=10, grain=0.3e-3)
    assert info["T_base"] == pytest.approx(252.39, abs=0.05)
    assert sc.T(m.theta_m[-1, 0]) == pytest.approx(272.8, abs=0.3)
    assert np.all(np.diff(m.theta_m[:, 0]) > 0)             # melting point rises towards the surface
    assert info["Ra"] == pytest.approx(sc.Ra) and m.prm.B < 0
    H = conductive_start(g, m)
    E0, Eout = m.total_energy(H), 0.0
    for _ in range(5):
        H, dt, _ = m.step(H, dt_max=1e-3)
        Eout += m.last_out[1]
    th, ph = m.diagnose(H)
    assert ph.max() == 0
    assert abs(m.total_energy(H) - E0 + Eout) < 1e-12 * abs(E0)
