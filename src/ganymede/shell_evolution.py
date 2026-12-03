"""Stage 8f: a moving ice-ocean base -- the shell thickens or thins as the ocean freezes or the base melts.

The shell's net freezing rate (the mean of the Stefan condition along the base, Stage 8e) moves the
base: dD/dt = V_mean. The grid keeps its number of cells; whenever the base has moved by a set fraction
of a cell, the grid is rebuilt for the new thickness and the enthalpy is carried over conservatively,
by depth below the (fixed) surface:
  * where old and new shell overlap, energy is transferred exactly (overlap volumes in r^d dr dtheta);
  * newly frozen ice (thickening) enters dry at the melting temperature of its depth;
  * ice that melted away (thinning) leaves its energy to the ocean.
The melting point profile, the base temperature and the ice Ih limit follow the new depth; the
nondimensional scales stay those of the starting thickness. The local melting/freezing pattern and
the convection are those of Stage 8e within each interval.
"""
import numpy as np

from .annulus_enthalpy import enthalpy
from .ganymede_shell import ganymede_model, ice_Ih_max_depth


def _cell_volume(r0, r1, d):
    return (r1 ** (d + 1) - r0 ** (d + 1)) / (d + 1)


def remap_by_depth(H_old, g_old, g_new, H_fill):
    """Conservative remap of a cell field between two grids sharing the outer radius, in the model's
    own cell measure (r_c^d dr dtheta): each old cell's content is shared among the new cells in
    proportion to the exact overlap volumes.
    H_fill: (nr_new, nt) enthalpy for the parts of new cells below the old base.
    Returns (H_new, energy_added, energy_removed) in the same measure (per unit dtheta)."""
    d = g_old.d
    rf_o, rf_n = g_old.r_f, g_new.r_f
    Vo = g_old.r_c ** d * g_old.dr                      # model measure (per unit dtheta)
    Vn = g_new.r_c ** d * g_new.dr
    Xo = _cell_volume(rf_o[:-1], rf_o[1:], d)            # exact volumes
    Xn = _cell_volume(rf_n[:-1], rf_n[1:], d)
    E = np.zeros((g_new.nr, H_old.shape[1]))
    covered = np.zeros(g_new.nr)
    removed = 0.0
    for i in range(g_old.nr):
        content = H_old[i] * Vo[i]
        for j in range(g_new.nr):
            lo, hi = max(rf_n[j], rf_o[i]), min(rf_n[j + 1], rf_o[i + 1])
            if hi > lo:
                w = _cell_volume(lo, hi, d)
                E[j] += content * (w / Xo[i])
                covered[j] += w
        lo, hi = rf_o[i], min(rf_o[i + 1], rf_n[0])        # part of the old cell below the new base
        if hi > lo:
            removed += (content * (_cell_volume(lo, hi, d) / Xo[i])).sum()
    fill = np.clip(1.0 - covered / Xn, 0.0, 1.0)          # fraction of each new cell below the old base
    fill[fill < 1e-12] = 0.0                              # round-off slivers
    add = H_fill * (fill * Vn)[:, None]
    E += add
    return E / Vn[:, None], add.sum(), removed


class ShellEvolution:
    """Convecting two-phase shell whose base moves with its net freezing rate."""

    def __init__(self, D0=150e3, remap_frac=0.25, **model_kw):
        self.D0 = D0
        self.kw = model_kw
        self.frac = remap_frac
        self.D = D0
        self.nt = model_kw.pop("nt", None)
        self.build(D0)
        self.nt = self.g.nt                          # keep the angular resolution fixed across regrids
        self.p_lim = ice_Ih_max_depth(self.sc.p) * (1 - 1e-6)
        self.remaps = 0
        self.E_added = 0.0
        self.E_removed = 0.0

    def build(self, D):
        self.g, self.m, self.sc, self.info = ganymede_model(D=self.D0, thickness=D, nt=self.nt, **self.kw)
        self.D = D

    def energy(self, H):
        """Total enthalpy in the model's measure (same as the remap)."""
        return self.m.total_energy(H)

    def regrid(self, H, D_new):
        g_old = self.g
        self.build(D_new)
        g = self.g
        H_fill = enthalpy(self.m.theta_m, 0.0, self.m.prm.St) * np.ones_like(self.m.theta_m)
        H_new, add, rem = remap_by_depth(H, g_old, g, H_fill)
        self.E_added += add * g.dt
        self.E_removed += rem * g.dt
        self.remaps += 1
        return H_new

    def run(self, H, t_end, dt_max, log=None, log_every=None, stop_at_limit=True):
        """Advance to t_end (model time units of the starting thickness). Returns H and a history."""
        t, hist, acc = 0.0, [], 0.0
        next_log = 0.0
        self.Eout = 0.0
        tu = self.info["time_unit_Myr"]
        while t < t_end:
            H, dt, state = self.m.step(H, dt_max=min(dt_max, t_end - t))
            t += dt
            self.Eout += self.m.last_out[1]
            V = getattr(self.m, "mean_freezing", 0.0)
            acc += V * dt * self.D0                                     # metres
            cell = self.D / self.g.nr
            reached = False
            if abs(acc) > self.frac * cell or self.D + acc >= self.p_lim:
                D_new = self.D + acc
                if D_new > self.p_lim:
                    D_new, reached = self.p_lim, True
                H = self.regrid(H, D_new)
                acc = 0.0
            if log_every is not None and (t >= next_log or t >= t_end or reached):
                th, ph = self.m.diagnose(H)
                k = self.m._k(th)
                rec = dict(t_myr=t * tu, D_km=(self.D + acc) / 1e3,
                           freezing_km_Myr=V * self.info["thickening_unit_km_Myr"],
                           q_top_mW=float((self.m._wall_flux(th, k, "top") * self.sc.qd).mean() * 1e3),
                           q_base_mW=float(-(self.m._wall_flux(th, k, "bottom") * self.sc.qd).mean() * 1e3),
                           T_base_K=float(self.info["T_base_now"]), water=float(ph.max()), remaps=self.remaps)
                hist.append(rec)
                if log:
                    log(f"t={rec['t_myr']:7.1f} Myr  D {rec['D_km']:7.2f} km  freezing {rec['freezing_km_Myr']:+.3f} km/Myr  "
                        f"q_top {rec['q_top_mW']:.2f} q_base {rec['q_base_mW']:.2f} mW/m2  T_base {rec['T_base_K']:.2f} K  "
                        f"water {rec['water']:.0e}  remaps {self.remaps}")
                next_log += log_every
            if reached and stop_at_limit:
                if log:
                    log(f"the base reached the ice Ih limit ({self.p_lim/1e3:.1f} km): below it the ice would be ice III")
                break
        return H, hist
