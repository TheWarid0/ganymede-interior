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
    Q: object = 0.0                   # internal heating: number, field, or function Q(theta, phi, eta)
    top: WallBC = field(default_factory=lambda: WallBC("T", 0.0))
    bottom: WallBC = field(default_factory=lambda: WallBC("flux", 0.0))
    mechanics: bool = True
    eta_fn: object = None             # optional eta(theta, phi) replacing laws' eta
    limiter: str = "vanleer"
    open_bottom: bool = False         # inner wall exchanges water with an ocean at theta_ocean (Stage 8d)
    theta_ocean: float = 0.0          # temperature of ocean water entering through an open bottom
    implicit: bool = False            # conduction implicit (operator split, backward Euler, Newton)
    zeta_with_eta: bool = False       # bulk viscosity scales with the local shear viscosity (eta_fn)
    phase_Phi: object = None          # Stage 8e: melting/freezing base, sigma_rr = Phi (u_r - V); None = off
    q_ocean: float = 0.0              # heat delivered by the ocean to the base (per unit area)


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
            self.u_b = np.zeros(g.nt)
            z = lambda *s: np.zeros(s)
            return z(g.nr - 1, g.nt), z(g.nr, g.nt - 1), z(g.nr, g.nt), z(g.nr, g.nt), (z(g.nr - 1, g.nt), z(g.nr, g.nt - 1), z(g.nt))
        eta, zeta, K = self.laws.coefficients(np.maximum(phi, self.laws.phi_min))
        if self.prm.eta_fn is not None:
            eta = self.prm.eta_fn(theta, phi)
            if self.prm.zeta_with_eta:
                zeta = zeta * eta / self.laws.eta0
        self._eta = eta
        th_r, _ = faces_from_centres(g, theta)
        if self.prm.phase_Phi is not None:
            from .annulus_phasechange import solve_pc
            V = self.freezing_rate(theta)
            self.mean_freezing = V.mean()                 # net thickening rate of the shell (model units)
            ur, vt, p, Pc, q = solve_pc(g, eta, _node_average(g, eta), zeta, K, phi, self.prm.B,
                                        V - self.mean_freezing, self.prm.phase_Phi, f_r_extra=self.prm.Ra * th_r,
                                        open_water=self.prm.open_bottom, ops=self.ops)
            self.u_b = ur[0]
            return ur[1:], vt, p, Pc, q
        self.u_b = np.zeros(g.nt)
        return solve_twophase(g, eta, _node_average(g, eta), zeta, K, phi, self.prm.B, ops=self.ops,
                              f_r_extra=self.prm.Ra * th_r, k_mean="harmonic", open_bottom=self.prm.open_bottom)

    def freezing_rate(self, theta):
        """Stefan condition at the base: V = St (q_ice - q_ocean), q_ice the heat conducted from the
        interface up into the ice. V > 0: the ocean freezes onto the shell."""
        q_ice = -self._wall_flux(theta, self._k(theta), "bottom")
        return self.prm.St * (q_ice - self.prm.q_ocean)

    def _eta_field(self, theta, phi):
        if self.prm.eta_fn is not None:
            return self.prm.eta_fn(theta, phi)
        return self.laws.coefficients(np.maximum(phi, self.laws.phi_min))[0]

    def heating(self, theta, phi):
        Q = self.prm.Q
        if callable(Q):
            return Q(theta, phi, self._eta_field(theta, phi))
        return Q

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

    def _conduction_operator(self, theta):
        """Conduction as C(theta) = Lc @ theta + bc (net heat into each cell per unit time), with k
        evaluated at the given theta; walls per the boundary conditions."""
        import scipy.sparse as sp
        g, prm, d = self.g, self.prm, self.g.d
        n = g.nr * g.nt
        idx = np.arange(n).reshape(g.nr, g.nt)
        k = self._k(theta)
        kr, kt = faces_from_centres(g, k, "harmonic")
        cr = kr * (g.r_f[1:-1, None] ** d * g.dt) / g.drc[:, None]            # conductances
        ct = kt * (g.r_c[:, None] ** (d - 1) * g.dr[:, None]) / (g.r_c[:, None] * g.dt)
        rows, cols, vals = [], [], []
        for (a, b, c) in ((idx[:-1], idx[1:], cr), (idx[:, :-1], idx[:, 1:], ct)):
            a, b, c = a.ravel(), b.ravel(), c.ravel()
            rows += [a, a, b, b]; cols += [a, b, b, a]; vals += [-c, c, -c, c]
        bc = np.zeros((g.nr, g.nt))
        diag = np.zeros((g.nr, g.nt))
        for i, which in ((-1, "top"), (0, "bottom")):
            w = prm.top if which == "top" else prm.bottom
            A_w = g.r_f[i] ** d * g.dt
            if w.kind == "flux":
                bc[i] -= w.value * A_w
            else:
                cw = k[i] * A_w / (0.5 * g.dr[i])
                diag[i] -= cw
                bc[i] += cw * w.value
        rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
        Lc = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        return Lc, bc.ravel()

    def rate(self, H, conduction=True):
        """dH/dt (per unit volume), the state (theta, phi, mechanical solution) and the outflow rates
        through the walls (water volume, energy) for budgets."""
        g, prm, St = self.g, self.prm, self.prm.St
        theta, phi = self.diagnose(H)
        sol = self.mechanics(theta, phi)
        vr, vt, p, Pc, (qr, qt, qb) = sol
        d = g.d
        net = np.zeros_like(H)
        Ar = (g.r_f[1:-1, None] ** d * g.dt)
        At = (g.r_c[:, None] ** (d - 1) * g.dr[:, None])
        # water heat (sensible + latent) carried by the Darcy flux, upwind, only out of wet cells
        e = theta + 1.0 / St
        wet = phi > 0
        er = np.where(qr > 0, np.where(wet[:-1], e[:-1], 0.0), np.where(wet[1:], e[1:], 0.0))
        et = np.where(qt > 0, np.where(wet[:, :-1], e[:, :-1], 0.0), np.where(wet[:, 1:], e[:, 1:], 0.0))
        Fr = qr * er * Ar
        Ft = qt * et * At
        net[:-1] -= Fr; net[1:] += Fr
        net[:, :-1] -= Ft; net[:, 1:] += Ft
        # open bottom: water leaves (q_b < 0) with the cell's enthalpy, enters with the ocean's
        A_b = g.r_f[0] ** d * g.dt
        eb = np.where(qb < 0, np.where(wet[0], e[0], 0.0), prm.theta_ocean + 1.0 / St)
        Fb = qb * eb * A_b                                       # radial (outward-up) energy flux at the wall
        net[0] += Fb
        water_out = -(qb * A_b).sum()
        energy_out = -Fb.sum()
        # ice crossing a melting/freezing base: freshly frozen dry ice at the base temperature comes in,
        # melting ice leaves with its own enthalpy
        ub = self.u_b
        Hb = np.where(ub > 0, prm.theta_ocean, H[0])
        Fi = ub * Hb * A_b
        net[0] += Fi
        energy_out -= Fi.sum()
        if conduction:
            Lc, bc = self._conduction_operator(theta)
            C = (Lc @ theta.ravel() + bc).reshape(H.shape)
            net += C
            energy_out += self.boundary_heat_out(H)
        dH = net / self.V - advective_divergence(g, H, vr, vt, prm.limiter) + self.heating(theta, phi)
        return dH, (theta, phi, sol), (water_out, energy_out)

    def max_dt(self, state, cfl=0.4, diff=0.2, conduction=True):
        g = self.g
        theta, phi, (vr, vt, p, Pc, q) = state
        qr, qt = q[0], q[1]
        hmin_t = (g.r_c * g.dt).min()
        s = max((np.abs(vr) / g.drc[:, None]).max(), (np.abs(vt) / (g.r_c[:, None] * g.dt)).max(), 1e-300)
        up_r = np.where(qr > 0, phi[:-1], phi[1:])
        up_t = np.where(qt > 0, phi[:, :-1], phi[:, 1:])
        wr = np.where(up_r > 0, np.abs(qr) / np.where(up_r > 0, up_r, 1), 0.0) / g.drc[:, None]
        wt = np.where(up_t > 0, np.abs(qt) / np.where(up_t > 0, up_t, 1), 0.0) / (g.r_c[:, None] * g.dt)
        s = max(s, wr.max(initial=0), wt.max(initial=0))
        dt = cfl / s
        if conduction:
            dt = min(dt, diff * min(g.dr.min(), hmin_t) ** 2 / self._k(theta).max())
        return dt

    def conduct_implicit(self, H, dt, tol=1e-12, max_it=60):
        """Backward-Euler conduction step V (H_new - H) / dt = C(theta(H_new)), conservative.
        Semismooth Newton on the piecewise-linear theta(H), k lagged at the start of the step.
        Returns H_new, the heat that left through the walls during the step, and the iteration count."""
        from scipy.sparse.linalg import spsolve
        import scipy.sparse as sp
        theta0, _ = self.diagnose(H)
        Lc, bc = self._conduction_operator(theta0)
        V = self.V.ravel()
        Hs = H.ravel()
        x = Hs.copy()
        scale = np.abs(V * Hs / dt).max() + np.abs(bc).max() + 1e-300

        def resid(x):
            th, _ = self.diagnose(x.reshape(H.shape))
            return V * (x - Hs) / dt - (Lc @ th.ravel() + bc), th

        R, th = resid(x)
        for it in range(1, max_it + 1):
            over = x.reshape(H.shape) - self.theta_m
            Dm = ((over < 0) | (over > 1.0 / self.prm.St)).ravel().astype(float)
            J = sp.diags(V / dt) - Lc @ sp.diags(Dm)
            dx = spsolve(J.tocsc(), -R)
            lam, n0 = 1.0, np.abs(R).max()
            while True:
                xn = x + lam * dx
                Rn, thn = resid(xn)
                if np.abs(Rn).max() < n0 or lam < 1e-3:
                    break
                lam *= 0.5
            x, R, th = xn, Rn, thn
            if np.abs(R).max() < tol * scale:
                break
        Hn = x.reshape(H.shape)
        # heat that left through the walls, with the same (lagged-k) operator: interior fluxes cancel
        out = -dt * (Lc @ th.ravel() + bc).sum()
        return Hn, out, it

    def _wall_heat_out(self, theta):
        g = self.g
        k = self._k(theta)
        return ((self._wall_flux(theta, k, "top") * g.r_f[-1] ** g.d * g.dt).sum()
                + (self._wall_flux(theta, k, "bottom") * g.r_f[0] ** g.d * g.dt).sum())

    def step(self, H, dt=None, cfl=0.4, dt_max=np.inf):
        """One time step. Explicit SSP-RK2 for everything (implicit=False), or SSP-RK2 for transport and
        heating followed by an implicit conduction step (implicit=True). Returns (H, dt, state); the
        water and energy that left through the walls during the step are in self.last_out."""
        cond = not self.prm.implicit
        k1, state, o1 = self.rate(H, conduction=cond)
        if dt is None:
            dt = min(self.max_dt(state, cfl, conduction=cond), dt_max)
            if not np.isfinite(dt):
                raise ValueError("implicit conduction with no flow: give dt or dt_max")
        H1 = H + dt * k1
        k2, _, o2 = self.rate(H1, conduction=cond)
        Hn = 0.5 * H + 0.5 * (H1 + dt * k2)
        water = 0.5 * dt * (o1[0] + o2[0])
        energy = 0.5 * dt * (o1[1] + o2[1])
        self.newton_its = 0
        if self.prm.implicit:
            Hn, e_out, self.newton_its = self.conduct_implicit(Hn, dt)
            energy += e_out
        self.last_out = (water, energy)
        return Hn, dt, state

    def boundary_heat_out(self, H):
        """Heat conducted out through the radial walls per unit time."""
        theta, _ = self.diagnose(H)
        return self._wall_heat_out(theta)
