"""Stage 8e: the melting/freezing (phase-change) ice-ocean base."""
import numpy as np
import pytest

from ganymede.annulus import AnnulusGrid
from ganymede.annulus_enthalpy import EnthalpyModel, EnthalpyParams, WallBC, enthalpy
from ganymede.annulus_phasechange import solve_pc
from ganymede.annulus_porosity import TwoPhaseLaws, _node_average
from ganymede.annulus_twophase import faces_from_centres, solve_twophase

pytest.importorskip("sympy")
from ganymede.annulus_twophase_mms import errors_twophase, manufactured_twophase  # noqa: E402


def _fields(g):
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    eta = np.exp(-2 * (R - g.r_f[0])) * (1 + 0.3 * np.cos(T))
    K = 1e-3 * (1 + 0.5 * np.sin(2 * T))
    phi = 0.02 * (1 + np.exp(-((R - 1.7) ** 2 + (R * (T - 1.0)) ** 2) / 0.05))
    th_r, _ = faces_from_centres(g, np.cos(3 * T) * (R - g.r_f[0]))
    return eta, 5 * eta, K, phi, 1e3 * th_r


@pytest.mark.parametrize("d", [1, 2])
def test_stiff_base_is_impermeable(d):
    """Phi -> infinity reproduces the impermeable base, with differences shrinking as 1 / Phi."""
    g = AnnulusGrid.refined(1.22, 2.22, 12, 36, ratio=2, d=d)
    eta, zeta, K, phi, fr = _fields(g)
    a = solve_twophase(g, eta, _node_average(g, eta), zeta, K, phi, -50.0, f_r_extra=fr, k_mean="harmonic",
                       open_bottom=True)
    diffs = []
    for Phi in (1e6, 1e8):
        b = solve_pc(g, eta, _node_average(g, eta), zeta, K, phi, -50.0, np.zeros(g.nt), Phi, f_r_extra=fr)
        diffs.append(np.abs(b[0][1:] - a[0]).max() / np.abs(a[0]).max())
    assert diffs[1] < 1e-6 and diffs[0] / diffs[1] == pytest.approx(100, rel=0.05)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("Phi", [0.1, 10.0])
def test_manufactured_flow_through_base(d, Phi):
    """Manufactured compacting flow that crosses the inner wall (shear-free), Robin condition with the
    exact freezing rate: all fields and the wall velocity converge at second order."""
    ri = 1.22 / 2.22
    sol = manufactured_twophase(ri, 1.0, k=2, d=d, wall_flow=1.0, Phi=Phi)
    errs = []
    for n in (12, 24):
        g = AnnulusGrid.uniform(ri, 1.0, n, 4 * n, d=d)
        Rc, Tc = g.p_points(); Rn, Tn = g.node_points(); R, T = g.vr_points(); R2, T2 = g.vt_points()
        bc = lambda f, A, B: np.broadcast_to(f(A, B), A.shape)
        src = dict(f_r=bc(sol["fr"], R, T), f_t=bc(sol["ft"], R2, T2), s_mass=bc(sol["s_mass"], Rc, Tc),
                   s_comp=bc(sol["s_comp"], Rc, Tc))
        ur, vt, p, Pc, _ = solve_pc(g, bc(sol["eta"], Rc, Tc), bc(sol["eta"], Rn, Tn), bc(sol["zeta"], Rc, Tc),
                                    bc(sol["K"], Rc, Tc), np.zeros((g.nr, g.nt)), 0.0, sol["V"](g.t_c), Phi,
                                    open_water=False, src=src)
        e = list(errors_twophase(g, sol, ur[1:], vt, p, Pc))
        e.append(np.abs(ur[0] - sol["ub"](g.t_c)).max() / np.abs(sol["ub"](g.t_c)).max())
        errs.append(e)
    for e0, e1 in zip(*errs):
        assert e0 / e1 == pytest.approx(4.0, rel=0.15)


def test_energy_budget_with_melting_and_freezing_base():
    """Wet blob, buoyancy, permeable melting/freezing base, ocean heat flux: total energy changes only by
    what crosses the walls (conduction, water exchange, ice melting and freezing) to round-off."""
    g = AnnulusGrid.refined(1.22, 2.22, 12, 32, ratio=2, d=2)
    laws = TwoPhaseLaws(phi0=0.05, K0=1e-3, n=3, zeta0=1.0, m=1.0, phi_min=1e-6)
    prm = EnthalpyParams(St=0.8, B=-100.0, Ra=1e4, theta_m=1.0, top=WallBC("T", 0.0), bottom=WallBC("T", 1.0),
                         open_bottom=True, theta_ocean=1.0, phase_Phi=1.0, q_ocean=0.5, implicit=True)
    m = EnthalpyModel(g, laws, prm)
    R, T = np.meshgrid(g.r_c, g.t_c, indexing="ij")
    blob = np.exp(-((R - 1.7) ** 2 + (R * (T - 1.0)) ** 2) / 0.03)
    H = enthalpy(np.clip(1.6 - (R - 1.22) * 1.6, 0, 1) * (1 - blob) + blob, 0.05 * blob * (blob > 0.3), 0.8)
    E0, Eout = m.total_energy(H), 0.0
    for _ in range(25):
        H, dt, _ = m.step(H, dt_max=2e-3)
        Eout += m.last_out[1]
    assert np.abs(m.u_b).max() > 0
    assert abs(m.total_energy(H) - E0 + Eout) < 1e-13 * abs(E0)
