"""Manufactured solution for the two-phase annulus equations (needs sympy; used by the tests).

Velocity = divergence-free part (stream function, as for Stokes) + compacting part (gradient of
chi = H(r) cos(k theta) with H = (r - r_in)^2 (r - r_out)^2). Both satisfy every wall condition exactly:
v_r = 0 and zero shear stress on the radial walls, v_theta = 0 and zero shear on the side walls.
Fluid pressure p = cos(pi (r - r_in) / L) cos(k theta) has zero normal gradient on all walls
(impermeable walls with no gravity term). Compaction pressure, viscosities and mobility are smooth
and positive, varying in both directions.
"""
import numpy as np


def manufactured_twophase(r_in, r_out, k=2, span=np.pi, d=1, a_visc=2.0, b_comp=0.5, wall_flow=0.0, Phi=None):
    """wall_flow != 0 adds a flow through the inner wall (Stage 8e phase-change base): chi2 = G(r) cos(k theta)
    with G = (r - r_out)^2 (1 + b (r - r_in)), b chosen so the wall stays shear-free (G' = G / r at r_in);
    with Phi given, the returned V(theta) is the freezing rate that satisfies sigma_rr = Phi (u_r - V)."""
    import sympy as s
    r, t = s.symbols("r theta", positive=True)
    c0, c1 = s.symbols("c0 c1")
    F = (r - r_in) * (r - r_out) * (1 + c0 * r + c1 * r**2)
    Fp, Fpp = s.diff(F, r), s.diff(F, r, 2)
    F = F.subs(s.solve([(Fpp - d * Fp / r).subs(r, r_in), (Fpp - d * Fp / r).subs(r, r_out)], [c0, c1]))
    kk = k * s.pi / s.nsimplify(span) if abs(span - np.pi) > 1e-12 else k
    L = r_out - r_in
    psi = F * s.sin(kk * t)
    H = b_comp * (r - r_in)**2 * (r - r_out)**2 / L**4 * 16
    chi = H * s.cos(kk * t)
    if wall_flow:
        bb = s.symbols("bb")
        G = (r - r_out)**2 * (1 + bb * (r - r_in)) / L**2
        bsol = s.solve((s.diff(G, r) - G / r).subs(r, r_in), bb)[0]
        chi = chi + wall_flow * G.subs(bb, bsol) * s.cos(kk * t)
    vr = s.diff(psi, t) / r**d + s.diff(chi, r)
    vt = -s.diff(psi, r) * r**(1 - d) + s.diff(chi, t) / r
    p = s.cos(s.pi * (r - r_in) / L) * s.cos(kk * t)
    Pc = r * s.cos(t) + s.sin(2 * t) / 2
    eta = s.exp(a_visc * (r - r_in) / L) * (1 + s.Rational(1, 2) * s.cos(t))
    zeta = 2 + s.Rational(1, 2) * s.sin(t) * r / r_out
    K = s.Rational(1, 2) + s.Rational(3, 10) * s.cos(t) * r / r_out
    div = s.diff(r**d * vr, r) / r**d + s.diff(vt, t) / r
    err = s.diff(vr, r)
    ett = s.diff(vt, t) / r + vr / r
    eoo = vr / r
    srt = r * s.diff(vt / r, r) + s.diff(vr, t) / r
    trr = 2 * eta * (err - div / 3)
    ttt = 2 * eta * (ett - div / 3)
    too = 2 * eta * (eoo - div / 3)
    trt = eta * srt
    div_r = s.diff(r**d * trr, r) / r**d + s.diff(trt, t) / r - (ttt + (d - 1) * too) / r
    div_t = s.diff(r**(d + 1) * trt, r) / r**(d + 1) + s.diff(ttt, t) / r
    fr = -div_r + s.diff(p + Pc, r)
    ft = -div_t + s.diff(p + Pc, t) / r
    dKgp = s.diff(r**d * K * s.diff(p, r), r) / r**d + s.diff(K * s.diff(p, t) / r, t) / r
    s_mass = -div + dKgp
    s_comp = -div - Pc / zeta
    lam = lambda e: s.lambdify((r, t), e, "numpy")
    out = dict(vr=lam(vr), vt=lam(vt), p=lam(p), Pc=lam(Pc), eta=lam(eta), zeta=lam(zeta), K=lam(K),
               fr=lam(fr), ft=lam(ft), s_mass=lam(s_mass), s_comp=lam(s_comp), div=lam(div))
    if Phi is not None:
        sig_rr = -(p + Pc) + trr
        V = (vr - sig_rr / Phi).subs(r, r_in)
        out["V"] = s.lambdify(t, V, "numpy")
        out["ub"] = s.lambdify(t, vr.subs(r, r_in), "numpy")
        out["shear_wall"] = s.lambdify(t, trt.subs(r, r_in), "numpy")
    return out


def solve_mms(g, sol):
    """Assemble and solve the manufactured problem on grid g; returns (vr, vt, p, Pc)."""
    from scipy.sparse.linalg import spsolve
    from .annulus_twophase import twophase_matrix, twophase_rhs, unpack_twophase
    Rc, Tc = g.p_points(); Rn, Tn = g.node_points(); R, T = g.vr_points(); R2, T2 = g.vt_points()
    bc = lambda f, A, B: np.broadcast_to(f(A, B), A.shape)
    A = twophase_matrix(g, bc(sol["eta"], Rc, Tc), bc(sol["eta"], Rn, Tn), bc(sol["zeta"], Rc, Tc),
                        bc(sol["K"], Rc, Tc))
    b = twophase_rhs(g, bc(sol["fr"], R, T), bc(sol["ft"], R2, T2), bc(sol["s_mass"], Rc, Tc),
                     bc(sol["s_comp"], Rc, Tc))
    b[g.n_vr + g.n_vt] = 0.0
    return unpack_twophase(g, spsolve(A, b))


def errors_twophase(g, sol, vr, vt, p, Pc):
    """Relative RMS errors of v_r, v_theta (volume weighted), p (up to its mean) and Pc."""
    R, T = g.vr_points(); R2, T2 = g.vt_points(); Rc, Tc = g.p_points()
    A = g.cell_area()
    vscale = max(np.abs(sol["vr"](R, T)).max(), np.abs(sol["vt"](R2, T2)).max())
    e_vr = np.sqrt(np.mean((vr - sol["vr"](R, T))**2)) / vscale
    e_vt = np.sqrt(np.mean((vt - sol["vt"](R2, T2))**2)) / vscale
    pe = sol["p"](Rc, Tc)
    dp = (p - (p * A).sum() / A.sum()) - (pe - (pe * A).sum() / A.sum())
    e_p = np.sqrt((dp**2 * A).sum() / A.sum()) / np.abs(pe).max()
    Pce = sol["Pc"](Rc, Tc)
    # Pc = -zeta (div v + s_comp): scale by the larger of |Pc| and |zeta div v|, the terms it balances
    Pscale = max(np.abs(Pce).max(), np.abs(sol["zeta"](Rc, Tc) * sol["div"](Rc, Tc)).max())
    e_Pc = np.sqrt(((Pc - Pce)**2 * A).sum() / A.sum()) / Pscale
    return e_vr, e_vt, e_p, e_Pc
