"""Stage 8d: Ganymede's ice Ih shell in the two-phase annulus model (physical parameters).

Maps the Stage 5 ice physics (ShellParams / ShellScales) onto the nondimensional enthalpy model of
Stage 8c, in the spherical annulus:
  * length: shell thickness D; the shell spans r = R_G/D - 1 ... R_G/D; time D^2/kappa_base;
    temperature theta = (T - T_s) / (T_base - T_s); viscosity relative to the base.
  * melting temperature theta_m(r) from the IAPWS ice Ih melting curve at the ice overburden pressure
    (decreasing with depth: 273 K at the surface, ~252 K at 150 km);
  * shear viscosity: Arrhenius diffusion creep, capped (ShellParams.eta_cap), times exp(-alpha_melt phi)
    (melt weakening); bulk viscosity zeta = eta / phi;
  * permeability k = K0 phi^n (Stage 5 values), Darcy mobility k / mu_water;
  * conductivity k = 651 / T; Stefan number from c(T_base) and L;
  * buoyancy: thermal (Ra) and water (B < 0: water is denser than ice Ih, it sinks);
  * optional tidal heating (Maxwell, Stage 5), off by default: present-day Ganymede has none;
  * surface: T_s, free slip, impermeable; base (ocean): T = T_m(base), free slip, exchanges water with
    the ocean at zero net volume (fixed domain, see annulus_twophase.solve_twophase); side walls of the
    sector: mirror planes.
"""
from dataclasses import replace

import numpy as np

from .annulus import AnnulusGrid
from .annulus_enthalpy import EnthalpyModel, EnthalpyParams, WallBC, enthalpy
from .annulus_porosity import TwoPhaseLaws
from .constants import R_GANYMEDE
from .shell2p import ShellParams, ShellScales


def ice_Ih_max_depth(p):
    """Depth (m) at which the overburden reaches the ice Ih - III - liquid triple point: an ice Ih shell
    cannot be thicker than this."""
    from .shell2p import P_melt_Ih
    return P_melt_Ih(251.165) / (p.rho_i * p.g)


def ganymede_model(D=150e3, grain=1e-3, span_deg=30.0, nr=32, nt=None, refine=1.0, alpha_melt=0.0,
                   edot0=0.0, phi_ref=0.01, phi_min=1e-7, open_bottom=True, eta_cap=1e8,
                   phase_tau_kyr=None, q_ocean_mW=0.0, thickness=None, **shell_kw):
    """Build (grid, model, scales, info) for a sector of Ganymede's shell.
    phase_tau_kyr: Stage 8e melting/freezing base; dynamic topography of the ice-ocean interface is
    erased by melting/freezing on this time scale (None = impermeable base). q_ocean_mW: heat flux the
    ocean delivers to the base. thickness: actual shell thickness (m) when it differs from D, which then
    only sets the scales (Stage 8f, moving base); the melting point follows the depth below the surface."""
    p = ShellParams(D=D, d=grain, edot0=edot0, eta_cap=eta_cap, **shell_kw)
    sc = ShellScales(p)
    r_out = R_GANYMEDE / D
    Dh = D if thickness is None else thickness
    if Dh > ice_Ih_max_depth(p) + 1.0:
        raise ValueError(f"a {Dh/1e3:.1f} km shell is deeper than the ice Ih limit ({ice_Ih_max_depth(p)/1e3:.1f} km)")
    r_in = r_out - Dh / D
    span = np.radians(span_deg)
    if nt is None:                                      # roughly square cells at mid-depth
        nt = max(4, int(round(nr * span * (r_in + 0.5))))
    g = (AnnulusGrid.uniform(r_in, r_out, nr, nt, span=span, d=2) if refine <= 1
         else AnnulusGrid.refined(r_in, r_out, nr, nt, ratio=refine, span=span, d=2))
    from .shell2p import T_melt_Ih
    depth = lambda r: (r_out - r) * D
    tm_tab_r = np.linspace(r_in, r_out, 80)
    tm_tab = np.array([(T_melt_Ih(p.rho_i * p.g * depth(r)) - p.T_s) / sc.dT for r in tm_tab_r])
    theta_m = np.interp(g.r_c, tm_tab_r, tm_tab)
    theta_base = tm_tab[0]
    K_ref = p.K0 * phi_ref ** p.n / p.mu_w * sc.eta_b / D**2       # nondimensional mobility at phi_ref
    laws = TwoPhaseLaws(phi0=phi_ref, K0=K_ref, n=p.n, zeta0=1.0 / phi_ref, m=1.0, eta0=1.0, alpha=0.0,
                        phi_min=phi_min)

    def eta_fn(theta, phi):
        return sc.viscosity(theta) * np.exp(-alpha_melt * phi)

    def Q(theta, phi, eta):
        return sc.tidal(eta)

    prm = EnthalpyParams(St=sc.S, B=-sc.Rphi, Ra=sc.Ra, theta_m=theta_m, k=sc.conductivity,
                         Q=Q if edot0 > 0 else 0.0, top=WallBC("T", 0.0), bottom=WallBC("T", theta_base),
                         eta_fn=eta_fn, zeta_with_eta=True, open_bottom=open_bottom,
                         theta_ocean=theta_base, implicit=True)
    Phi = None
    if phase_tau_kyr is not None:
        Phi = (p.rho_w - p.rho_i) * p.g * phase_tau_kyr * 3.156e10 * D / sc.eta_b
        prm.phase_Phi = Phi
        prm.q_ocean = q_ocean_mW * 1e-3 / sc.qd
    model = EnthalpyModel(g, laws, prm)
    info = dict(thickness_km=Dh / 1e3, theta_base=theta_base, T_base_now=sc.T(theta_base), phase_Phi=Phi, q_ocean_mW=q_ocean_mW, thickening_unit_km_Myr=sc.v * 3.156e13 / 1e3 * 1.0,D_km=D / 1e3, grain_mm=grain * 1e3, T_base=sc.T_b, eta_base=sc.eta_b, Ra=sc.Ra, B=-sc.Rphi,
                St=sc.S, time_unit_Myr=sc.t / 3.156e7 / 1e6, velocity_unit_mm_yr=sc.v * 3.156e7 * 1e3,
                compaction_length_km=np.sqrt(K_ref * (1 / phi_ref + 4 / 3)) * D / 1e3, nr=nr, nt=nt,
                cell_km=D / nr / 1e3, span_deg=span_deg, edot0=edot0, alpha_melt=alpha_melt)
    return g, model, sc, info


def conductive_start(g, model, perturb=0.02, mode=None, seed=0):
    """Steady conductive temperature (k = 651/T, spherical) with a small perturbation; dry ice."""
    prm = model.prm
    mech = prm.mechanics
    prm.mechanics = False
    H = np.linspace(1.0, 0.0, g.nr)[:, None] * np.ones((1, g.nt))
    for _ in range(3):
        H, _, _ = model.conduct_implicit(H, 1e6)
    prm.mechanics = mech
    theta = H
    rng = np.random.default_rng(seed)
    z = (g.r_c - g.r_f[0])[:, None]
    if mode is None:
        pert = rng.normal(size=(g.nr, g.nt)) * np.sin(np.pi * z)
    else:
        pert = np.cos(mode * np.pi * (g.t_c - g.t_f[0]) / (g.t_f[-1] - g.t_f[0]))[None, :] * np.sin(np.pi * z)
    theta = np.minimum(theta + perturb * pert, model.theta_m - 1e-6)
    return enthalpy(theta, 0.0, prm.St)
