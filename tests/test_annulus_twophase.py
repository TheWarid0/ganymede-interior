"""Stage 8a: full two-phase (McKenzie) mechanics in the annulus."""
import numpy as np
import pytest
import scipy.sparse as sp

from ganymede.annulus import AnnulusGrid, solve_stokes
from ganymede.annulus_twophase import (solve_twophase, twophase_matrix, twophase_rhs, twophase_weights,
                                       unpack_twophase)

sympy = pytest.importorskip("sympy")
from ganymede.annulus_mms import manufactured  # noqa: E402
from ganymede.annulus_twophase_mms import errors_twophase, manufactured_twophase, solve_mms  # noqa: E402


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("r_in, span, kind", [(1.22 / 2.22, np.pi, "uniform"),
                                              (1 - 150 / 2631.2, np.radians(30), "refined")])
def test_manufactured_second_order(d, r_in, span, kind):
    """Compacting velocity, fluid and compaction pressure, variable eta / zeta / K: all four fields
    converge at second order."""
    sol = manufactured_twophase(r_in, 1.0, k=2, span=span, d=d)
    errs = []
    for n in (16, 32):
        nt = 4 * n if span > 1 else 2 * n
        g = (AnnulusGrid.uniform(r_in, 1.0, n, nt, span=span, d=d) if kind == "uniform"
             else AnnulusGrid.refined(r_in, 1.0, n, nt, ratio=3, span=span, d=d))
        errs.append(errors_twophase(g, sol, *solve_mms(g, sol)))
    for e0, e1 in zip(*errs):
        assert e0 / e1 == pytest.approx(4.0, rel=0.15)


@pytest.mark.parametrize("d", [1, 2])
def test_weighted_matrix_symmetric(d):
    g = AnnulusGrid.refined(0.55, 1.0, 10, 20, ratio=3, d=d)
    rng = np.random.default_rng(1)
    f = lambda *s: np.exp(rng.normal(size=s))
    A = twophase_matrix(g, f(g.nr, g.nt), f(g.nr + 1, g.nt + 1), f(g.nr, g.nt), f(g.nr, g.nt), fix_pressure=False)
    W = sp.diags(twophase_weights(g)) @ A
    assert abs(W - W.T).max() < 1e-13 * abs(W).max()


def _column_reference(ri, ro, d, eta, zeta, K, phi, drho_g):
    from scipy.integrate import solve_bvp
    s = sympy
    r = s.symbols("r", positive=True)
    V = s.Function("v")(r)
    div = s.diff(V, r) + d * V / r
    trr, ttt = 2 * eta * (s.diff(V, r) - div / 3), 2 * eta * (V / r - div / 3)
    ode = -(s.diff(r**d * trr, r) / r**d - d * ttt / r) + V / K - zeta * s.diff(div, r) - (phi - 1) * drho_g
    v0, v1, v2 = s.symbols("v0 v1 v2")
    ode = ode.subs(s.Derivative(V, (r, 2)), v2).subs(s.Derivative(V, r), v1).subs(V, v0)
    f = s.lambdify((r, v0, v1), s.solve(ode, v2)[0], "numpy")
    x = np.linspace(ri, ro, 2001)
    sol = solve_bvp(lambda x, y: np.vstack([y[1], f(x, y[0], y[1])]), lambda a, b: np.array([a[0], b[0]]),
                    x, np.zeros((2, x.size)), tol=1e-11, max_nodes=10**6)
    assert sol.success
    return sol


@pytest.mark.parametrize("d", [1, 2])
def test_compaction_column(d):
    """Uniform porosity, water denser than ice, impermeable walls, compaction length 0.1: matches the
    1D radial reference at second order; water flux = -(ice flux) everywhere (water conserved); water
    moves down."""
    ri, ro, eta, zeta, phi, drho_g = 1.22, 2.22, 1.0, 1.0, 0.05, -1.0
    K = 0.1**2 / (zeta + 4 * eta / 3)
    ref = _column_reference(ri, ro, d, eta, zeta, K, phi, drho_g)
    errs = []
    for n in (32, 64):
        g = AnnulusGrid.uniform(ri, ro, n, 8, d=d)
        one = np.ones((g.nr, g.nt))
        vr, vt, p, Pc, (qr, qt, _) = solve_twophase(g, one, np.ones((g.nr + 1, g.nt + 1)), zeta * one, K * one,
                                                 phi * one, drho_g)
        vref = ref.sol(g.r_f[1:-1])[0]
        errs.append(np.abs(vr - vref[:, None]).max() / np.abs(vref).max())
        assert np.abs(qr + vr).max() < 1e-10 * np.abs(vref).max()
        assert np.abs(vt).max() < 1e-12
        assert qr[g.nr // 2, 0] < 0
    assert errs[1] < 1e-3
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.1)


@pytest.mark.parametrize("d", [1, 2])
def test_zero_porosity_limit(d):
    """K = phi^3, zeta = eta / phi: the solid velocity tends to the Stokes solution as phi -> 0."""
    ri = 1 - 150 / 2631.2
    span = np.radians(30)
    g = AnnulusGrid.uniform(ri, 1.0, 16, 64, span=span, d=d)
    sol = manufactured(ri, 1.0, k=2, span=span, d=d)
    Rc, Tc = g.p_points(); Rn, Tn = g.node_points(); R, T = g.vr_points(); R2, T2 = g.vt_points()
    eta_c, eta_n = sol["eta"](Rc, Tc), sol["eta"](Rn, Tn)
    vr0, vt0, _ = solve_stokes(g, eta_c, eta_n, sol["fr"](R, T), sol["ft"](R2, T2))
    scale = max(np.abs(vr0).max(), np.abs(vt0).max())
    from scipy.sparse.linalg import spsolve
    out = []
    for phi in (1e-3, 1e-4):
        A = twophase_matrix(g, eta_c, eta_n, eta_c / phi, phi**3 * np.ones_like(eta_c))
        b = twophase_rhs(g, sol["fr"](R, T), sol["ft"](R2, T2))
        b[g.n_vr + g.n_vt] = 0
        vr, vt, _, _ = unpack_twophase(g, spsolve(A, b))
        out.append(max(np.abs(vr - vr0).max(), np.abs(vt - vt0).max()) / scale)
    assert out[1] < 1e-7
    assert out[0] / out[1] > 300
