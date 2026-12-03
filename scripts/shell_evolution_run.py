"""Stage 8f: Ganymede's shell with a moving melting/freezing base.

    python scripts/shell_evolution_run.py --q_ocean_mW 4.7 --t_end_myr 60 --restart results/ganymede_shell_dry.npz --out results/shell_evo_q4.7

Starts from a state on the starting thickness grid (e.g. the steady dry 150 km run of Stage 8d),
lets the base freeze/melt with the heat budget and moves it; stops at the ice Ih limit.
"""
import argparse
import json
import os

import numpy as np

from ganymede.ganymede_shell import conductive_start
from ganymede.shell_evolution import ShellEvolution


def main(a):
    ev = ShellEvolution(D0=a.D_km * 1e3, grain=a.grain_mm * 1e-3, nr=a.nr, span_deg=a.span_deg,
                        phase_tau_kyr=a.phase_tau_kyr, q_ocean_mW=a.q_ocean_mW)
    tu = ev.info["time_unit_Myr"]
    if a.restart:
        H = np.load(a.restart)["H"]
    else:
        H = conductive_start(ev.g, ev.m)
    E0 = ev.energy(H)
    H, hist = ev.run(H, a.t_end_myr / tu, a.dt_max_myr / tu, log=lambda s: print(s, flush=True),
                     log_every=a.log_myr / tu)
    budget = abs(ev.energy(H) - (E0 - ev.Eout + ev.E_added - ev.E_removed)) / abs(E0)
    print(f"energy budget over the run (walls, water, ice crossing the base, freezing/melting of the base): {budget:.1e}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(dict(args=vars(a), history=hist, energy_budget=budget, ice_Ih_limit_km=ev.p_lim / 1e3), f, indent=1)
    np.savez_compressed(a.out + ".npz", H=H, r_f=ev.g.r_f, t_f=ev.g.t_f, u_b=getattr(ev.m, "u_b", np.zeros(ev.g.nt)), D=ev.D)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D_km", type=float, default=150.0)
    ap.add_argument("--grain_mm", type=float, default=0.3)
    ap.add_argument("--nr", type=int, default=24)
    ap.add_argument("--span_deg", type=float, default=30.0)
    ap.add_argument("--phase_tau_kyr", type=float, default=100.0)
    ap.add_argument("--q_ocean_mW", type=float, default=4.7)
    ap.add_argument("--t_end_myr", type=float, default=60.0)
    ap.add_argument("--dt_max_myr", type=float, default=1.0)
    ap.add_argument("--log_myr", type=float, default=5.0)
    ap.add_argument("--restart", default=None)
    ap.add_argument("--out", default="results/shell_evo")
    main(ap.parse_args())
