"""Stage 8a: full two-phase (ice + water) mechanics in the annulus -- McKenzie (1984) compaction equations.

Unknowns: solid (ice) velocity v = (v_r, v_theta) on faces, fluid-pressure perturbation p (fluid
pressure minus the lithostatic pressure of pure ice) and compaction pressure Pc at cell centres.

    momentum (mixture)   -div(tau) + grad p + grad Pc = phi * drho * g * e_r
    mass (both phases)   div v + div q = 0,          q = phi (v_f - v) = -K (grad p - drho g e_r)
    compaction           div v + Pc / zeta = 0

with tau = 2 eta (eps - (1/3) div v I) (deviatoric, so the solid can compact), K = k / mu the Darcy
mobility, zeta the bulk (compaction) viscosity and drho = rho_ice - rho_water. Gravity points inwards
with magnitude g; for ice drho < 0, so water-rich ice is heavy and water percolates down.
The combined isotropic stress is -(zeta - 2 eta / 3) div v, McKenzie's form.

Discretisation: the Stage 7 staggered polar grid (cylindrical d = 1 or spherical annulus d = 2).
The isotropic part of tau is applied as a gradient of (2 eta / 3) div v, and Darcy fluxes live on the
velocity faces (K averaged to faces), so after weighting by control volumes the matrix
    [ Kv + G E D    G       G     ]
    [ -D            D Kf G  0     ]
    [ -D            0       -1/zeta ]
is exactly symmetric (E = diag(2 eta / 3), D = discrete divergence, G = discrete gradient).
Walls: free slip and impermeable (q . n = 0). The constant in p is fixed by pinning one value.

Porosity must stay above a small background value phi_min > 0: where K = 0 and 1/zeta = 0 the mass
and compaction rows coincide and p and Pc are no longer separately determined (only p + Pc matters).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .annulus import operators, stokes_matrix, unpack


def faces_from_centres(g, a, mean="linear"):
    """Cell-centre field -> (interior radial faces, interior angular faces).
    mean = "linear" (interpolation) or "harmonic" (width-weighted; zero if either side is zero, the
    natural choice for a permeability: no water flows out of a dry cell)."""
    a = np.asarray(a, float)
    w1 = (g.dr[1:] / (g.dr[1:] + g.dr[:-1]))[:, None]
    if mean == "harmonic":
        with np.errstate(divide="ignore"):
            inv = lambda x: np.where(x > 0, 1.0 / np.where(x > 0, x, 1.0), np.inf)
            fr = 1.0 / ((1 - w1) * inv(a[:-1]) + w1 * inv(a[1:]))
            ft = 1.0 / (0.5 * inv(a[:, :-1]) + 0.5 * inv(a[:, 1:]))
        return fr, ft
    return w1 * a[:-1] + (1 - w1) * a[1:], 0.5 * (a[:, :-1] + a[:, 1:])


def twophase_matrix(g, eta_c, eta_n, zeta_c, K_c, ops=None, fix_pressure=True, k_mean="linear"):
    """Matrix for unknowns [v_r, v_theta, p, Pc] (each block row-major, radial index outermost)."""
    o = ops or operators(g)
    nv = g.n_vr + g.n_vt
    npc = g.n_p
    Kv = stokes_matrix(g, eta_c, eta_n, ops=o, fix_pressure=False).tocsr()[:nv, :nv]
    D = sp.hstack([o["Div_vr"], o["Div_vt"]]).tocsr()          # div v at centres
    G = sp.vstack([o["Gp_r"], o["Gp_t"]]).tocsr()              # grad of centre field at faces
    E = sp.diags(2.0 / 3.0 * np.ravel(eta_c))
    Kr, Kt = faces_from_centres(g, K_c, k_mean)
    Kf = sp.diags(np.concatenate([Kr.ravel(), Kt.ravel()]))
    iz = sp.diags(1.0 / np.ravel(zeta_c))
    A = sp.bmat([[Kv + G @ E @ D, G, G],
                 [-D, D @ Kf @ G, None],
                 [-D, None, -iz]], format="lil")
    if fix_pressure:
        r0 = nv
        A[r0, :] = 0
        A[r0, r0] = 1.0
    return A.tocsc()


def twophase_weights(g):
    """Control-volume weights for the rows [v_r, v_theta, p, Pc]; diag(w) @ A is symmetric."""
    from .annulus import volume_weights
    w = volume_weights(g)
    return np.concatenate([w, w[g.n_vr + g.n_vt:]])


def twophase_rhs(g, f_r, f_t, s_mass=None, s_comp=None, darcy_r=None, ops=None):
    """Right-hand side. f_r, f_t: body force at the velocity points; s_mass, s_comp: sources of the
    mass and compaction rows (cell centres); darcy_r: the gravity part of the Darcy flux K drho g at
    the interior radial faces (its divergence enters the mass row)."""
    o = ops or operators(g)
    n = g.n_p
    sm = np.zeros(n) if s_mass is None else np.ravel(s_mass).astype(float).copy()
    if darcy_r is not None:
        sm = sm + o["Div_vr"] @ np.ravel(darcy_r)
    sc = np.zeros(n) if s_comp is None else np.ravel(s_comp)
    return np.concatenate([np.ravel(f_r), np.ravel(f_t), sm, sc])


def unpack_twophase(g, x):
    vr, vt, p = unpack(g, x[:g.n_vr + g.n_vt + g.n_p])
    Pc = x[g.n_vr + g.n_vt + g.n_p:].reshape(g.nr, g.nt)
    return vr, vt, p, Pc


def solve_twophase(g, eta_c, eta_n, zeta_c, K_c, phi_c, drho_g, ops=None, f_r_extra=None, k_mean="linear",
                   open_bottom=False):
    """Instantaneous two-phase flow for a porosity field phi_c (cell centres).
    drho_g = (rho_ice - rho_water) * g (negative for ice). f_r_extra: any other radial body force at the
    interior radial faces (e.g. thermal buoyancy).
    open_bottom: the inner wall is permeable and connected to a water reservoir (the ocean) whose
    pressure is the ice overburden, i.e. fluid-pressure perturbation p = 0 at the wall; the ice itself
    still cannot cross the wall (v_r = 0). The constant in p is then fixed by this condition.
    Returns v_r, v_theta, p, Pc and the Darcy flux (q_r on interior radial faces, q_theta on interior
    angular faces, q_b: radial flux through the inner wall, negative = into the ocean)."""
    o = ops or operators(g)
    phr, _ = faces_from_centres(g, phi_c)
    Kr, Kt = faces_from_centres(g, K_c, k_mean)
    f_r = phr * drho_g                                   # buoyancy of the water-bearing ice
    if f_r_extra is not None:
        f_r = f_r + f_r_extra
    A = twophase_matrix(g, eta_c, eta_n, zeta_c, K_c, ops=o, k_mean=k_mean, fix_pressure=not open_bottom)
    b = twophase_rhs(g, f_r, np.zeros((g.nr, g.nt - 1)), darcy_r=Kr * drho_g, ops=o)
    nv = g.n_vr + g.n_vt
    Kb = np.asarray(K_c, float)[0] * np.ones(g.nt)
    if open_bottom:
        # wall flux q_b = -K_b (2 p_0 / dr_0 - drho_g); cell-0 mass row: ... + A_b q_b / V_0 = 0
        AV = g.r_f[0] ** g.d / (g.r_c[0] ** g.d * g.dr[0])
        rows = nv + np.arange(g.nt)
        A = A + sp.csc_matrix((-AV * Kb * 2.0 / g.dr[0], (rows, rows)), shape=A.shape)
        b[rows] -= AV * Kb * drho_g
    else:
        b[nv] = 0.0                                      # pinned pressure value
    vr, vt, p, Pc = unpack_twophase(g, spsolve(A, b))
    q_r = -Kr * ((o["Gp_r"] @ p.ravel()).reshape(Kr.shape) - drho_g)
    q_t = -Kt * (o["Gp_t"] @ p.ravel()).reshape(Kt.shape)
    q_b = -Kb * (2.0 * p[0] / g.dr[0] - drho_g) if open_bottom else np.zeros(g.nt)
    return vr, vt, p, Pc, (q_r, q_t, q_b)
