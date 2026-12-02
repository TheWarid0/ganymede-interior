"""Stage 8b: porosity evolution for the two-phase annulus model.

Conservation of ice mass, with the Boussinesq two-phase equations of Stage 8a:
    d(phi)/dt + div(phi v) = div v          (v = ice velocity; equivalent to D(phi)/Dt = (1 - phi) div v)
Water is then conserved too: the mass row of Stage 8a makes div v = -div q exactly (discretely), so
the total water volume sum(phi V) changes only by what flows through the walls (zero here).

Fluxes phi v are evaluated on the velocity faces with a MUSCL reconstruction and a slope limiter
(van Leer by default; minmod, MC and superbee available), first order next to walls. Time stepping
is the two-stage strong-stability-preserving Runge-Kutta scheme (Heun), and the two-phase system is
solved again at every stage because K, zeta and eta depend on porosity. With the upwind and minmod
limiters the advective part creates no new extrema; van Leer, MC and superbee are sharper but, being
applied direction by direction in 2D, can overshoot a sharp step by ~1e-5 of its height.

Constitutive laws (TwoPhaseLaws): permeability K = K0 (phi / phi0)^n, bulk viscosity
zeta = zeta0 (phi0 / phi)^m, shear viscosity eta = eta0 exp(-alpha (phi - phi0)) (melt weakening).
"""
from dataclasses import dataclass

import numpy as np

from .annulus import operators
from .annulus_twophase import faces_from_centres, solve_twophase


def _limiter(name):
    if name == "minmod":
        return lambda a, b: np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    if name == "vanleer":
        return lambda a, b: np.where(a * b > 0, 2 * a * b / np.where(a + b == 0, 1, a + b), 0.0)
    if name == "mc":
        return lambda a, b: np.where(a * b > 0, np.sign(a) * np.minimum.reduce(
            [2 * np.abs(a), 2 * np.abs(b), 0.5 * np.abs(a + b)]), 0.0)
    if name == "superbee":
        def sb(a, b):
            s = np.sign(a)
            A, B = np.abs(a), np.abs(b)
            return np.where(a * b > 0, s * np.maximum(np.minimum(2 * A, B), np.minimum(A, 2 * B)), 0.0)
        return sb
    if name == "upwind":
        return lambda a, b: np.zeros_like(a)
    raise ValueError(name)


def _volumes(g):
    return (g.r_c[:, None] ** g.d * g.dr[:, None] * g.dt) * np.ones((1, g.nt))


def advective_divergence(g, phi, vr, vt, limiter="vanleer"):
    """div(phi v) per unit volume at cell centres (MUSCL + limiter, upwind face values, walls closed)."""
    lim = _limiter(limiter)
    d = g.d
    # --- radial direction: limited slopes (per unit length) in each cell
    sr = np.zeros_like(phi)
    dm = (phi[1:-1] - phi[:-2]) / g.drc[:-1, None]
    dp = (phi[2:] - phi[1:-1]) / g.drc[1:, None]
    sr[1:-1] = lim(dm, dp)
    up = phi[:-1] + 0.5 * g.dr[:-1, None] * sr[:-1]           # value at the face from the cell below
    dn = phi[1:] - 0.5 * g.dr[1:, None] * sr[1:]              # value at the face from the cell above
    phf = np.where(vr > 0, up, dn)
    Fr = (g.r_f[1:-1, None] ** d * g.dt) * vr * phf            # flux through interior radial faces
    # --- angular direction (uniform spacing)
    st = np.zeros_like(phi)
    st[:, 1:-1] = lim(phi[:, 1:-1] - phi[:, :-2], phi[:, 2:] - phi[:, 1:-1])
    le = phi[:, :-1] + 0.5 * st[:, :-1]
    ri = phi[:, 1:] - 0.5 * st[:, 1:]
    ptf = np.where(vt > 0, le, ri)
    Ft = (g.r_c[:, None] ** (d - 1) * g.dr[:, None]) * vt * ptf
    net = np.zeros_like(phi)
    net[:-1] += Fr; net[1:] -= Fr
    net[:, :-1] += Ft; net[:, 1:] -= Ft
    return net / _volumes(g)


def velocity_divergence(g, vr, vt, ops=None):
    o = ops or operators(g)
    return (o["Div_vr"] @ vr.ravel() + o["Div_vt"] @ vt.ravel()).reshape(g.nr, g.nt)


@dataclass
class TwoPhaseLaws:
    phi0: float = 0.01          # background porosity
    K0: float = 1.0             # Darcy mobility k / mu at phi0
    n: float = 3.0              # permeability exponent
    zeta0: float = 1.0          # bulk viscosity at phi0
    m: float = 0.0              # bulk-viscosity exponent
    eta0: float = 1.0           # shear viscosity at phi0
    alpha: float = 0.0          # melt weakening
    phi_min: float = 1e-8       # floor (porosity must stay > 0, see Stage 8a)

    def coefficients(self, phi):
        ph = np.maximum(phi, self.phi_min)
        K = self.K0 * (ph / self.phi0) ** self.n
        zeta = self.zeta0 * (self.phi0 / ph) ** self.m
        eta = self.eta0 * np.exp(-self.alpha * (ph - self.phi0))
        return eta, zeta, K

    @property
    def compaction_length(self):
        return np.sqrt(self.K0 * (self.zeta0 + 4 * self.eta0 / 3))


def _node_average(g, a):
    """Cell-centre field -> all nodes (average of the surrounding cells; edges use available cells)."""
    p = np.pad(a, 1, mode="edge")
    return 0.25 * (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:])


class PorosityFlow:
    """Couples the instantaneous two-phase solve (Stage 8a) with porosity transport."""

    def __init__(self, g, laws, drho_g, limiter="vanleer", k_mean="linear"):
        self.g, self.laws, self.drho_g, self.limiter, self.k_mean = g, laws, drho_g, limiter, k_mean
        self.ops = operators(g)
        self.V = _volumes(g)

    def solve(self, phi):
        eta, zeta, K = self.laws.coefficients(phi)
        return solve_twophase(self.g, eta, _node_average(self.g, eta), zeta, K, phi, self.drho_g, ops=self.ops,
                              k_mean=self.k_mean)

    def rate(self, phi):
        vr, vt, p, Pc, q = self.solve(phi)
        dphi = -advective_divergence(self.g, phi, vr, vt, self.limiter) + velocity_divergence(self.g, vr, vt, self.ops)
        return dphi, (vr, vt, p, Pc, q)

    def max_speed(self, phi, sol):
        vr, vt, p, Pc, q = sol
        qr, qt = q[0], q[1]
        phr, pht = faces_from_centres(self.g, np.maximum(phi, self.laws.phi_min))
        wr = np.abs(vr) + np.abs(qr) / phr                     # water velocity bounds the porosity-wave speed
        wt = np.abs(vt) + np.abs(qt) / pht
        g = self.g
        return max((wr / g.drc[:, None]).max(), (wt / (g.r_c[:, None] * g.dt)).max(), 1e-300)

    def step(self, phi, dt=None, cfl=0.4):
        """One SSP-RK2 step. Returns (new phi, dt used, solution at the start of the step)."""
        k1, sol = self.rate(phi)
        if dt is None:
            dt = cfl / self.max_speed(phi, sol)
        phi1 = phi + dt * k1
        k2, _ = self.rate(phi1)
        return 0.5 * phi + 0.5 * (phi1 + dt * k2), dt, sol

    def water_volume(self, phi):
        return (phi * self.V).sum()
