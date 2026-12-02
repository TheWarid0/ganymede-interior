"""Stage 8c: melting and freezing (enthalpy method) coupled to two-phase flow."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf

from ganymede.annulus import AnnulusGrid
from ganymede.annulus_enthalpy import EnthalpyModel, EnthalpyParams, WallBC, diagnose, enthalpy
from ganymede.annulus_porosity import PorosityFlow, TwoPhaseLaws

LAWS = TwoPhaseLaws(phi0=0.05, K0=1e-3, n=3, zeta0=1.0, m=1.0, eta0=1.0, alpha=2.0, phi_min=1e-6)


def test_diagnose_round_trip():
    th = np.array([-0.5, 0.2, 0.2, 0.9])
    ph = np.array([0.0, 0.0, 0.3, 1.0])
    t2, p2 = diagnose(enthalpy(th, ph, 0.8), 0.2, 0.8)
    assert np.allclose(t2, th) and np.allclose(p2, ph)


def _column(nz):
    R = 1e6
    return AnnulusGrid.uniform(R, R + 1.0, nz, 2, span=2.0 / nz / R), R


@pytest.mark.parametrize("St", [0.5, 2.0])
def test_stefan_problem(St):
    """Ice at the melting point melted from a hot base: the melt front follows the Neumann solution
    s = 2 lambda sqrt(t), and the water temperature its error-function profile."""
    lam = brentq(lambda l: l * np.exp(l**2) * erf(l) - St / np.sqrt(np.pi), 1e-6, 5)
    errs = []
    for nz in (50, 100):
        g, R = _column(nz)
        m = EnthalpyModel(g, LAWS, EnthalpyParams(St=St, theta_m=0.0, top=WallBC("flux", 0.0),
                                                  bottom=WallBC("T", 1.0), mechanics=False))
        H, t = np.zeros((g.nr, g.nt)), 0.0
        while t < 0.05 - 1e-14:
            H, dt, _ = m.step(H, dt_max=0.05 - t)
            t += dt
        theta, phi = m.diagnose(H)
        s_ex = 2 * lam * np.sqrt(t)
        errs.append(abs((phi[:, 0] * g.dr).sum() - s_ex) / s_ex)
    assert errs[1] < 1e-3
    assert errs[1] < errs[0]


def test_refreezing_conserves_energy():
    """A temperate layer (5 % water) above cold ice, insulated walls, water draining down: all water
    refreezes, energy is conserved to round-off, and the final temperature is the energy-budget value."""
    g, R = _column(20)
    m = EnthalpyModel(g, LAWS, EnthalpyParams(St=1.0, B=-100.0, theta_m=0.0, top=WallBC("flux", 0),
                                              bottom=WallBC("flux", 0)))
    z = (g.r_c - R)[:, None] * np.ones((1, g.nt))
    H = np.where(z > 0.5, enthalpy(0.0, 0.05, 1.0), -0.5)
    E0 = m.total_energy(H)
    t = 0.0
    while t < 0.6:
        H, dt, _ = m.step(H)
        t += dt
    theta, phi = m.diagnose(H)
    assert abs(m.total_energy(H) - E0) < 1e-13 * abs(E0)
    assert phi.max() == 0
    assert np.abs(theta - E0 / m.V.sum()).max() < 1e-3


@pytest.mark.parametrize("d", [1, 2])
def test_temperate_ice_equals_porosity_model(d):
    """At the melting point everywhere the enthalpy model is exactly the porosity model of Stage 8b."""
    g = AnnulusGrid.refined(1.22, 2.22, 12, 32, ratio=2, d=d)
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    phi = 0.05 * (1 + 0.8 * np.exp(-((R - 1.8) ** 2 + (R * (T - 1.2)) ** 2) / 0.03))
    em = EnthalpyModel(g, LAWS, EnthalpyParams(St=0.7, B=-100.0, theta_m=0.3, top=WallBC("flux", 0),
                                               bottom=WallBC("flux", 0)))
    pf = PorosityFlow(g, LAWS, -100.0, k_mean="harmonic")
    H = enthalpy(0.3, phi, 0.7)
    for _ in range(15):
        H, dt, _ = em.step(H)
        phi, _, _ = pf.step(phi, dt=dt)
    th, ph = em.diagnose(H)
    assert np.abs(ph - phi).max() < 1e-13
    assert np.abs(th - 0.3).max() == 0


def test_wet_blob_2d_conserves_energy():
    """Warm wet blob in cold ice, thermal and water buoyancy, spherical annulus, insulated walls."""
    g = AnnulusGrid.refined(1.22, 2.22, 12, 32, ratio=2, d=2)
    m = EnthalpyModel(g, LAWS, EnthalpyParams(St=0.5, B=-50.0, Ra=1e4, theta_m=0.0, top=WallBC("flux", 0),
                                              bottom=WallBC("flux", 0)))
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    blob = np.exp(-((R - 1.9) ** 2 + (R * (T - 1.0)) ** 2) / 0.03)
    H = enthalpy(-0.4 + 0.4 * (blob > 0.3), 0.08 * blob * (blob > 0.3), 0.5)
    E0 = m.total_energy(H)
    for _ in range(60):
        H, _, _ = m.step(H)
    assert abs(m.total_energy(H) - E0) < 1e-13 * abs(E0)
