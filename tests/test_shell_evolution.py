"""Stage 8f: moving ice-ocean base."""
import numpy as np
import pytest

from ganymede.ganymede_shell import conductive_start, ganymede_model, ice_Ih_max_depth
from ganymede.shell2p import ShellParams
from ganymede.shell_evolution import ShellEvolution


def test_ice_Ih_limit():
    """The ice Ih shell cannot reach below the Ih-III-liquid triple point (~210 MPa, ~157 km here)."""
    lim = ice_Ih_max_depth(ShellParams())
    assert 150e3 < lim < 165e3
    with pytest.raises(ValueError):
        ganymede_model(nr=8, span_deg=5, thickness=lim + 2e3)


def test_melting_point_follows_depth():
    g1, m1, sc, i1 = ganymede_model(nr=8, span_deg=5, grain=0.3e-3, thickness=150e3)
    g2, m2, sc, i2 = ganymede_model(nr=8, span_deg=5, grain=0.3e-3, thickness=120e3)
    assert i1["T_base_now"] == pytest.approx(252.39, abs=0.05)
    assert i2["T_base_now"] > i1["T_base_now"] + 3       # shallower base: higher melting point
    assert g2.r_f[-1] == pytest.approx(g1.r_f[-1])        # same surface


@pytest.mark.parametrize("D_new", [153e3, 147e3, 130e3])
def test_regrid_conserves_energy(D_new):
    ev = ShellEvolution(D0=150e3, grain=0.3e-3, nr=10, span_deg=5, phase_tau_kyr=100, q_ocean_mW=4.7)
    H = conductive_start(ev.g, ev.m)
    E0 = ev.energy(H)
    H = ev.regrid(H, D_new)
    assert abs(ev.energy(H) - (E0 + ev.E_added - ev.E_removed)) < 1e-13 * abs(E0)
    assert (ev.E_added > 0) == (D_new > 150e3)


def test_evolution_energy_budget_and_direction():
    """Short runs: with little ocean heat the shell thickens, with a lot it thins; the energy budget
    (walls, exchanged water, ice through the base, frozen-on and melted-off layers) closes."""
    rates = []
    for q in (0.0, 12.0):
        ev = ShellEvolution(D0=150e3, grain=0.3e-3, nr=10, span_deg=10, phase_tau_kyr=100, q_ocean_mW=q,
                            remap_frac=0.02)
        H = conductive_start(ev.g, ev.m)
        E0 = ev.energy(H)
        H, hist = ev.run(H, 0.01, 0.002)
        assert ev.remaps > 0
        assert abs(ev.energy(H) - (E0 - ev.Eout + ev.E_added - ev.E_removed)) < 1e-12 * abs(E0)
        rates.append(ev.D - 150e3)
    assert rates[0] > 0 > rates[1]


def test_regrid_keeps_grid_and_stops_at_ice_Ih_limit():
    """The angular resolution stays fixed when the shell thins a lot, and a thickening shell is
    stopped exactly at the ice Ih limit without leaving the melting curve."""
    ev = ShellEvolution(D0=150e3, grain=0.3e-3, nr=10, span_deg=30, phase_tau_kyr=100, q_ocean_mW=0.0,
                        remap_frac=0.02)
    nt = ev.g.nt
    H = conductive_start(ev.g, ev.m)
    H = ev.regrid(H, 100e3)
    assert ev.g.nt == nt and H.shape == (10, nt)
    H = ev.regrid(H, ev.p_lim)
    assert ev.D == ev.p_lim and np.isfinite(H).all()
