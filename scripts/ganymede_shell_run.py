"""Stage 8d: Ganymede's ice Ih shell with the full two-phase enthalpy model (spherical annulus sector).

    python scripts/ganymede_shell_run.py --grain_mm 0.3 --nr 32 --t_end_myr 500 --out results/ganymede_shell_dry
    python scripts/ganymede_shell_run.py --edot0 2e-10 ...        (with tidal heating: much slower, see README)

Logs time, surface and basal heat flux, rms ice velocity, water volume, and how close the ice comes
to melting (max T - T_m); saves a JSON history, the final state (.npz) and a ParaView file.
"""
import argparse
import json
import os
import time

import numpy as np

from ganymede.ganymede_shell import conductive_start, ganymede_model


def main(a):
    g, m, sc, info = ganymede_model(D=a.D_km * 1e3, grain=a.grain_mm * 1e-3, span_deg=a.span_deg, nr=a.nr,
                                    refine=a.refine, alpha_melt=a.alpha_melt, edot0=a.edot0,
                                    phase_tau_kyr=a.phase_tau_kyr, q_ocean_mW=a.q_ocean_mW)
    print(json.dumps({k: float(v) if hasattr(v, "__float__") else v for k, v in info.items()}))
    if a.restart:
        H = np.load(a.restart)["H"]
        if H.shape != (g.nr, g.nt):
            raise SystemExit(f"restart file has a {H.shape} grid, this run {(g.nr, g.nt)}")
    else:
        H = conductive_start(g, m, perturb=0.02, mode=a.mode)
    tu = info["time_unit_Myr"]
    t, n, t0, hist = 0.0, 0, time.time(), []
    E0, Eout, W_ex = m.total_energy(H), 0.0, 0.0
    t_end = a.t_end_myr / tu
    next_log = 0.0
    while t < t_end:
        H, dt, (theta, phi, sol) = m.step(H, dt_max=min(a.dt_max_myr / tu, t_end - t))
        t += dt; n += 1
        Eout += m.last_out[1]; W_ex += m.last_out[0]
        if t >= next_log or t >= t_end:
            th, ph = m.diagnose(H)
            k = m._k(th)
            q_top = (m._wall_flux(th, k, "top") * sc.qd).mean() * 1e3
            q_bot = -(m._wall_flux(th, k, "bottom") * sc.qd).mean() * 1e3
            vr, vt = sol[0], sol[1]
            V = m.V
            ur = 0.5 * (np.vstack([np.zeros((1, g.nt)), vr]) + np.vstack([vr, np.zeros((1, g.nt))]))
            ut = 0.5 * (np.hstack([np.zeros((g.nr, 1)), vt]) + np.hstack([vt, np.zeros((g.nr, 1))]))
            vrms = np.sqrt(((ur**2 + ut**2) * V).sum() / V.sum()) * info["velocity_unit_mm_yr"]
            rec = dict(t_myr=t * tu, steps=n, q_top_mW=q_top, q_bot_mW=q_bot, vrms_mm_yr=vrms,
                       water_km3_per_rad=float((ph * V).sum()), temperate_frac=float((ph > 0).mean()),
                       closest_to_melting_K=float(((th - m.theta_m) * sc.dT)[1:].max()),
                       T_mean_K=float(sc.T((th * V).sum() / V.sum())),
                       energy_budget=float(abs(m.total_energy(H) - E0 + Eout) / abs(E0)),
                       dt_kyr=dt * tu * 1e3, wall_s=time.time() - t0,
                       thickening_km_Myr=float(getattr(m, "mean_freezing", 0.0) * info["thickening_unit_km_Myr"]),
                       base_ice_flow_km_Myr=float(np.abs(m.u_b).max() * info["thickening_unit_km_Myr"]))
            hist.append(rec)
            print(f"t={rec['t_myr']:7.1f} Myr  q_top {q_top:6.2f} q_base {q_bot:6.2f} mW/m2  v_rms {vrms:7.3f} mm/yr  "
                  f"T_mean {rec['T_mean_K']:6.1f} K  water {rec['water_km3_per_rad']:.1e}  "
                  f"max(T-Tm) above base {rec['closest_to_melting_K']:+6.2f} K  budget {rec['energy_budget']:.0e}  "
                  f"dt {rec['dt_kyr']:.0f} kyr  ({rec['wall_s']:.0f} s)"
                  + (f"  freezing {rec['thickening_km_Myr']:+.3f} km/Myr, ice through base up to {rec['base_ice_flow_km_Myr']:.3f} km/Myr"
                     if a.phase_tau_kyr is not None else ""), flush=True)
            next_log += a.log_myr / tu
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(dict(info={k: float(v) if hasattr(v, "__float__") else v for k, v in info.items()},
                       args=vars(a), history=hist), f, indent=1)
    np.savez_compressed(a.out + ".npz", H=H, r_f=g.r_f, t_f=g.t_f, theta_m=m.theta_m,
                        u_b=getattr(m, "u_b", np.zeros(g.nt)))
    try:
        from ganymede.annulus_vtk import stokes_fields, write_vts
        th, ph = m.diagnose(H)
        vr, vt, p, Pc, q = m.mechanics(th, ph)
        fields = stokes_fields(g, vr, vt, p, m._eta)
        fields.update(temperature_K=sc.T(th), water_fraction=ph, T_minus_Tmelt_K=(th - m.theta_m) * sc.dT)
        os.makedirs("paraview", exist_ok=True)
        write_vts(os.path.join("paraview", os.path.basename(a.out) + ".vts"), g, fields, scale=a.D_km)
    except Exception as e:                                   # noqa: BLE001
        print("ParaView output skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D_km", type=float, default=150.0)
    ap.add_argument("--grain_mm", type=float, default=0.3)
    ap.add_argument("--span_deg", type=float, default=30.0)
    ap.add_argument("--nr", type=int, default=32)
    ap.add_argument("--refine", type=float, default=1.0)
    ap.add_argument("--alpha_melt", type=float, default=0.0)
    ap.add_argument("--edot0", type=float, default=0.0)
    ap.add_argument("--mode", type=int, default=None, help="seed cos(mode pi theta/span) instead of noise")
    ap.add_argument("--phase_tau_kyr", type=float, default=None,
                    help="melting/freezing base: topography relaxation time (default: impermeable base)")
    ap.add_argument("--q_ocean_mW", type=float, default=0.0, help="heat flux from the ocean into the base")
    ap.add_argument("--restart", default=None, help=".npz written by an earlier run on the same grid")
    ap.add_argument("--t_end_myr", type=float, default=500.0)
    ap.add_argument("--dt_max_myr", type=float, default=1.0)
    ap.add_argument("--log_myr", type=float, default=10.0)
    ap.add_argument("--out", default="results/ganymede_shell_dry")
    main(ap.parse_args())
