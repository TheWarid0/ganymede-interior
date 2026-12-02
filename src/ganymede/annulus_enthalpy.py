"""Stage 8c: melting and freezing in the two-phase annulus model (enthalpy method).

Each cell carries the bulk enthalpy of its ice + water mixture (nondimensional, Boussinesq,
equal densities and heat capacities of ice and water in the heat budget):
    H = theta + phi / St                St = c dT / L (Stefan number)
from which temperature and water fraction follow:
    H < theta_m                     cold ice:       theta = H,                 phi = 0
    theta_m <= H < theta_m + 1/St   temperate ice:  theta = theta_m,           phi = St (H - theta_m)
    H >= theta_m + 1/St             water:          theta = H - 1/St,          phi = 1
theta_m is the melting temperature (a number, a radial profile, or a field). Melting and freezing need
no source term: they are what happens when H crosses theta_m.

Energy conservation, with the ice velocity v and the Darcy flux q of Stage 8a:
    dH/dt + div( H v + (theta + 1/St) q ) = div( k grad theta ) + Q
The first flux moves the mixture with the ice; the second carries the water's sensible and latent heat
relative to the ice. Water is conserved through H: d(phi)/dt + div(phi v + q) = 0 wherever nothing
melts or freezes, because the mass row of Stage 8a makes div v = -div q.

Numerics: conservative finite volumes on the Stage 7 polar grid; MUSCL/TVD for H v (as for porosity in
Stage 8b), upwind for the water heat flux (only from cells that hold water), central conduction with
the walls isothermal (Dirichlet) or insulating; explicit SSP-RK2 with a step limited by advection,
water velocity and conduction. The water-flux permeability at a face is the harmonic mean of the two
cells, so no water leaves a dry cell. Mechanics: the two-phase system of Stage 8a with buoyancy
Ra * theta (thermal) + B * phi (water: B < 0 because water is denser than ice); cold ice is given the
small floor porosity laws.phi_min for the mechanics only (Stage 8a needs phi > 0).
"""
from dataclasses import dataclass, field

import numpy as np

from .annulus import operators
from .annulus_porosity import TwoPhaseLaws, _node_average, _volumes, advective_divergence
from .annulus_twophase import faces_from_centres, solve_twophase


def diagnose(H, theta_m, St):
    """Bulk enthalpy -> (temperature, water fraction)."""
    over = H - theta_m
    phi = np.clip(St * over, 0.0, 1.0)
    theta = np.where(over < 0, H, theta_m + np.maximum(over - 1.0 / St, 0.0))
    return theta, phi


def enthalpy(theta, phi, St):
    return theta + phi / St


@dataclass
class WallBC:
    kind: str = "T"           # "T" isothermal, "flux" prescribed outward heat flux (0 = insulating)
    value: float = 0.0


@dataclass
class EnthalpyParams:
    St: float = 1.0                   # Stefan number c dT / L
    B: float = 0.0                    # water buoyancy (rho_ice - rho_water) g scaled; < 0 for ice
    Ra: float = 0.0                   # thermal buoyancy (Rayleigh number)
    theta_m: object = 0.0             # melting temperature: number, (nr,) radial profile or (nr, nt)
    k: object = 1.0                   # conductivity: number or function k(theta)
    Q: object = 0.0                   # internal heating
    top: WallBC = field(default_factory=lambda: WallBC("T", 0.0))
    bottom: WallBC = field(default_factory=lambda: WallBC("flux", 0.0))
    mechanics: bool = True
    eta_fn: object = None             # optional eta(theta, phi) replacing laws' eta
    limiter: str = "vanleer"


class EnthalpyModel:
    def __init__(self, g, laws: TwoPhaseLaws, prm: EnthalpyParams):
        self.g, self.laws, self.prm = g, laws, prm
        self.ops = operators(g)
        self.V = _volumes(g)
        tm = np.asarray(prm.theta_m, float)
        self.theta_m = tm[:, None] * np.ones((1, g.nt)) if tm.ndim == 1 else tm * np.ones((g.nr, g.nt))

    # --- state helpers
    def diagnose(self, H):
        return diagnose(H, self.theta_m, self.prm.St)

    def total_energy(self, H):
        return (H * self.V).sum()

    def water_volume(self, H):
        return (self.diagnose(H)[1] * self.V).sum()

    def _k(self, theta):
        k = self.prm.k
        return k(theta) if callable(k) else np.full_like(theta, float(k))

    # --- mechanics
    def mechanics(self, theta, phi):
        g = self.g
        if not self.prm.mechanics:
            z = lambda *s: np.zeros(s)
            return z(g.nr - 1, g.nt), z(g.nr, g.nt - 1), z(g.nr, g.nt), z(g.nr, g.nt), (z(g.nr - 1, g.nt), z(g.nr, g.nt - 1))
        eta, zeta, K = self.laws.coefficients(np.maximum(phi, self.laws.phi_min))
        if self.prm.eta_fn is not None:
            eta = self.prm.eta_fn(theta, phi)
        th_r, _ = faces_from_centres(g, theta)
        return solve_twophase(g, eta, _node_average(g, eta), zeta, K, phi, self.prm.B, ops=self.ops,
                              f_r_extra=self.prm.Ra * th_r, k_mean="harmonic")

    # --- energy fluxes
    def _wall_flux(self, theta, k, which):
        """Outward heat flux through a radial wall (per unit area)."""
        g, prm = self.g, self.prm
        bc = prm.top if which == "top" else prm.bottom
        if bc.kind == "flux":
            return np.full(g.nt, bc.value)
        i = -1 if which == "top" else 0
        grad = (bc.value - theta[i]) / (0.5 * g.dr[i])          # towards the wall
        return -k[i] * grad                                       # outward: -k dtheta/dn

    def rate(self, H):
        """dH/dt and the mechanical solution."""
        g, prm, St = self.g, self.prm, self.prm.St
        theta, phi = self.diagnose(H)
        sol = self.mechanics(theta, phi)
        vr, vt, p, Pc, (qr, qt) = sol
        d = g.d
        net = np.zeros_like(H)
        # conduction
        k = self._k(theta)
        kr, kt = faces_from_centres(g, k, "harmonic")
        Ar = (g.r_f[1:-1, None] ** d * g.dt)
        Fr = -kr * (theta[1:] - theta[:-1]) / g.drc[:, None] * Ar
        At = (g.r_c[:, None] ** (d - 1) * g.dr[:, None])
        Ft = -kt * (theta[:, 1:] - theta[:, :-1]) / (g.r_c[:, None] * g.dt) * At
        # water heat (sensible + latent) carried by the Darcy flux, upwind, only out of wet cells
        e = theta + 1.0 / St
        wet = phi > 0
        er = np.where(qr > 0, np.where(wet[:-1], e[:-1], 0.0), np.where(wet[1:], e[1:], 0.0))
        et = np.where(qt > 0, np.where(wet[:, :-1], e[:, :-1], 0.0), np.where(wet[:, 1:], e[:, 1:], 0.0))
        Fr = Fr + qr * er * Ar
        Ft = Ft + qt * et * At
        net[:-1] -= Fr; net[1:] += Fr
        net[:, :-1] -= Ft; net[:, 1:] += Ft
        # radial walls
        net[-1] -= self._wall_flux(theta, k, "top") * g.r_f[-1] ** d * g.dt
        net[0] -= self._wall_flux(theta, k, "bottom") * g.r_f[0] ** d * g.dt
        dH = net / self.V - advective_divergence(g, H, vr, vt, prm.limiter) + prm.Q
        return dH, (theta, phi, sol)

    def max_dt(self, state, cfl=0.4, diff=0.2):
        g = self.g
        theta, phi, (vr, vt, p, Pc, (qr, qt)) = state
        dr_min = g.dr.min()
        hmin_t = (g.r_c * g.dt).min()
        # ice advection
        s = max((np.abs(vr) / g.drc[:, None]).max(), (np.abs(vt) / (g.r_c[:, None] * g.dt)).max(), 1e-300)
        # water velocity out of wet cells
        up_r = np.where(qr > 0, phi[:-1], phi[1:])
        up_t = np.where(qt > 0, phi[:, :-1], phi[:, 1:])
        wr = np.where(up_r > 0, np.abs(qr) / np.where(up_r > 0, up_r, 1), 0.0) / g.drc[:, None]
        wt = np.where(up_t > 0, np.abs(qt) / np.where(up_t > 0, up_t, 1), 0.0) / (g.r_c[:, None] * g.dt)
        s = max(s, wr.max(initial=0), wt.max(initial=0))
        kmax = self._k(theta).max()
        dt_diff = diff * min(dr_min, hmin_t) ** 2 / kmax
        return min(cfl / s, dt_diff)

    def step(self, H, dt=None, cfl=0.4, dt_max=np.inf):
        k1, state = self.rate(H)
        if dt is None:
            dt = min(self.max_dt(state, cfl), dt_max)
        H1 = H + dt * k1
        k2, _ = self.rate(H1)
        return 0.5 * H + 0.5 * (H1 + dt * k2), dt, state

    def boundary_heat_out(self, H):
        """Total heat leaving through the radial walls per unit time (for energy budgets)."""
        g = self.g
        theta, _ = self.diagnose(H)
        k = self._k(theta)
        return ((self._wall_flux(theta, k, "top") * g.r_f[-1] ** g.d * g.dt).sum()
                + (self._wall_flux(theta, k, "bottom") * g.r_f[0] ** g.d * g.dt).sum())
