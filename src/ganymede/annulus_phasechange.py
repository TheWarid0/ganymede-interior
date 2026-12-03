"""Stage 8e: a melting / freezing base for the two-phase annulus model (ice-ocean phase-change boundary).

At the ice-ocean interface the ice may cross the boundary: ice moving down into the ocean melts,
ocean water freezing onto the base becomes ice moving up. Following Deguen et al. (2013), dynamic
topography that the flow would build on the interface is erased by melting/freezing on a time scale
tau, which gives a Robin condition on the normal stress
    sigma_rr = Phi (u_r - V)          Phi = delta_rho_io g tau  (nondimensional: Phi D / eta_ref)
with u_r the ice velocity at the interface and V the freezing rate set by the heat budget
(Stefan condition, see annulus_enthalpy): V = St (q_ice - q_ocean) in model units, q_ice the heat
conducted from the interface up into the ice and q_ocean the heat the ocean delivers.
Phi -> infinity gives back the impermeable base; Phi -> 0 lets ice cross freely.
The shear stress stays zero (free slip) and water still exchanges with the ocean (p = 0 at the base).

Discretisation: the radial ice velocities on the inner wall become unknowns. Strain rates and the
divergence of cell layer 0 use them, so the stresses and both pressures couple to them through the
usual staggered stencils; their own rows are the Robin condition, with sigma_rr extrapolated linearly
from the first two cell centres to the wall (second order). The pressure level is fixed by the Robin
condition, so no value is pinned. The matrix is no longer symmetric (direct solve).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .annulus import operators
from .annulus_twophase import faces_from_centres


def _d(v):
    return sp.diags(np.asarray(v, float))


def extended_ops(g, o=None):
    """Operators acting on v_r at the inner wall + interior radial faces (nr faces, wall first)."""
    o = o or operators(g)
    nr, nt, d = g.nr, g.nt, g.d
    Dr = sp.lil_matrix((nr, nr)); Ar = sp.lil_matrix((nr, nr))
    for i in range(nr):
        Dr[i, i] -= 1 / g.dr[i]; Ar[i, i] += 0.5               # face below cell i (the wall for i = 0)
        if i + 1 < nr:
            Dr[i, i + 1] += 1 / g.dr[i]; Ar[i, i + 1] += 0.5   # face above (top wall: v_r = 0)
    Dr, Ar = Dr.tocsr(), Ar.tocsr()
    rf = g.r_f[:-1]
    It = sp.identity(nt)
    sel = sp.hstack([sp.csr_matrix((nr - 1, 1)), sp.identity(nr - 1)]).tocsr()   # interior faces only
    K = sp.kron
    return dict(
        Err=K(Dr, It),
        Ett=K(_d(1 / g.r_c) @ Ar, It),
        Div_vr=K(_d(1 / g.r_c**d) @ Dr @ _d(rf**d), It),
        Srt_vr=K(_d(1 / g.r_f[1:-1]) @ sel, _gt(g)),
        n=nr * nt,
    )


def _gt(g):
    nt = g.nt
    Gt = sp.lil_matrix((nt - 1, nt))
    for k in range(nt - 1):
        Gt[k, k + 1] = 1 / g.dt; Gt[k, k] = -1 / g.dt
    return Gt.tocsr()


def pc_matrix(g, eta_c, eta_n, zeta_c, K_c, Phi, k_mean="harmonic", open_water=True, ops=None):
    """Matrix for unknowns [u_r (wall + interior radial faces), v_theta, p, Pc]."""
    o = ops or operators(g)
    e = extended_ops(g, o)
    d = g.d
    Ec = _d(np.ravel(eta_c))
    En = _d(np.asarray(eta_n)[1:-1, 1:-1].ravel())
    Trr = 2 * Ec @ e["Err"]
    Ttt_r = 2 * Ec @ e["Ett"]
    Ttt_t = 2 * Ec @ o["Ett_vt"]
    Trt_r = En @ e["Srt_vr"]
    Trt_t = En @ o["Srt_vt"]
    Krr = -(o["Fr_rr"] @ Trr + o["Fr_rt"] @ Trt_r - o["Fr_tt"] @ (d * Ttt_r))
    Krt = -(o["Fr_rt"] @ Trt_t - o["Fr_tt"] @ Ttt_t)
    Ktr = -(o["Ft_rt"] @ Trt_r + o["Ft_tt"] @ Ttt_r)
    Ktt = -(o["Ft_rt"] @ Trt_t + o["Ft_tt"] @ Ttt_t)
    De = sp.hstack([e["Div_vr"], o["Div_vt"]]).tocsr()
    G = sp.vstack([o["Gp_r"], o["Gp_t"]]).tocsr()
    E = _d(2.0 / 3.0 * np.ravel(eta_c))
    Kr, Kt = faces_from_centres(g, K_c, k_mean)
    Kf = _d(np.concatenate([Kr.ravel(), Kt.ravel()]))
    iz = _d(1.0 / np.ravel(zeta_c))
    n_p = g.n_p
    # momentum rows of the interior faces (v_r interior, v_theta)
    Kv = sp.bmat([[Krr, Krt], [Ktr, Ktt]]) + G @ E @ De
    # Robin rows: sigma_rr extrapolated from cells 0 and 1 to the wall, minus Phi u_b
    a = 0.5 * g.dr[0] / g.drc[0]
    nt = g.nt
    S = sp.hstack([sp.identity(nt) * (1 + a), -a * sp.identity(nt), sp.csr_matrix((nt, n_p - 2 * nt))]).tocsr()
    sig_v = S @ (2 * Ec @ (sp.hstack([e["Err"], sp.csr_matrix((n_p, g.n_vt))]) - De / 3))
    nb = nt
    Phi_v = sp.hstack([Phi * sp.identity(nb), sp.csr_matrix((nb, e["n"] - nb + g.n_vt))])
    rob = sp.bmat([[sig_v - Phi_v, -S, -S]])
    mom = sp.bmat([[Kv, G, G]])
    LK = sp.hstack([o["Div_vr"], o["Div_vt"]]).tocsr() @ Kf @ G
    if open_water:
        AV = g.r_f[0] ** d / (g.r_c[0] ** d * g.dr[0])
        Kb = np.asarray(K_c, float)[0]
        diag = np.zeros(n_p); diag[:nt] = -AV * Kb * 2.0 / g.dr[0]
        LK = LK + _d(diag)
    mass = sp.hstack([-De, LK, sp.csr_matrix((n_p, n_p))])
    comp = sp.hstack([-De, sp.csr_matrix((n_p, n_p)), -iz])
    A = sp.vstack([rob, mom, mass, comp]).tocsc()
    return A


def solve_pc(g, eta_c, eta_n, zeta_c, K_c, phi_c, drho_g, V_b, Phi, f_r_extra=None, k_mean="harmonic",
             open_water=True, ops=None, src=None):
    """Two-phase flow with a phase-change inner wall. V_b: freezing rate along the wall (nt,).
    src: optional manufactured sources dict (f_r, f_t, s_mass, s_comp) for testing.
    Returns u_r (nr, nt; row 0 = the wall), v_theta, p, Pc, (q_r, q_theta, q_b)."""
    o = ops or operators(g)
    nt, n_p = g.nt, g.n_p
    phr, _ = faces_from_centres(g, phi_c)
    Kr, Kt = faces_from_centres(g, K_c, k_mean)
    A = pc_matrix(g, eta_c, eta_n, zeta_c, K_c, Phi, k_mean, open_water, o)
    if src is None:
        f_r = phr * drho_g + (0 if f_r_extra is None else f_r_extra)
        f_t = np.zeros((g.nr, nt - 1))
        sm = o["Div_vr"] @ (Kr * drho_g).ravel()
        sc = np.zeros(n_p)
    else:
        f_r, f_t, sm, sc = src["f_r"], src["f_t"], np.ravel(src["s_mass"]).copy(), np.ravel(src["s_comp"])
    Kb = np.asarray(K_c, float)[0] * np.ones(nt)
    if open_water:
        AV = g.r_f[0] ** g.d / (g.r_c[0] ** g.d * g.dr[0])
        sm[:nt] -= AV * Kb * drho_g
    b = np.concatenate([-Phi * np.asarray(V_b, float) * np.ones(nt), np.ravel(f_r), np.ravel(f_t), sm, sc])
    x = spsolve(A, b)
    nvr = g.nr * nt
    ur = x[:nvr].reshape(g.nr, nt)
    vt = x[nvr:nvr + g.n_vt].reshape(g.nr, nt - 1)
    p = x[nvr + g.n_vt:nvr + g.n_vt + n_p].reshape(g.nr, nt)
    Pc = x[nvr + g.n_vt + n_p:].reshape(g.nr, nt)
    q_r = -Kr * ((o["Gp_r"] @ p.ravel()).reshape(Kr.shape) - drho_g)
    q_t = -Kt * (o["Gp_t"] @ p.ravel()).reshape(Kt.shape)
    q_b = -Kb * (2.0 * p[0] / g.dr[0] - drho_g) if open_water else np.zeros(nt)
    return ur, vt, p, Pc, (q_r, q_t, q_b)
