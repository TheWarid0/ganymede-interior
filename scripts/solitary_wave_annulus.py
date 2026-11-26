"""Stage 8b benchmark: a 1D solitary porosity wave (Barcilon & Richter 1986) travelling down a radial
column of the two-phase annulus model.

Units: compaction length delta = 1, background water velocity w0 = 1 (time delta / w0).
Permeability K = K0 (phi / phi0)^3, constant bulk and shear viscosity (n = 3, m = 0): the wave of
amplitude A should keep its shape and travel at c = 2A + 1 relative to the ice far away.
The column (100 delta long, the wave starts 25 delta below the top and travels 15 delta, well away
from both impermeable walls) sits at a large radius (default 1e6 delta) so curvature is negligible, and the porosity
is small (default 1e-5) so the (1 - phi) corrections are below the discretisation error.

    python scripts/solitary_wave_annulus.py --A 5 --dz 0.2
"""
import argparse
import json
import time

import numpy as np

from ganymede.annulus import AnnulusGrid
from ganymede.annulus_porosity import PorosityFlow, TwoPhaseLaws
from ganymede.compaction import solitary_wave, solitary_wave_speed


def peak(z, f, near=None, width=5.0):
    """Crest position and height from a parabola through the maximum and its neighbours. With `near`,
    only cells within `width` of that position are searched (so the tracker follows the wave and not
    the porosity piling up at the bottom wall)."""
    ff = f if near is None else np.where(np.abs(z - near) < width, f, -np.inf)
    i = int(np.clip(np.argmax(ff), 1, len(f) - 2))
    y0, y1, y2 = f[i - 1:i + 2]
    den = y0 - 2 * y1 + y2
    s = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    h = z[i + 1] - z[i]
    return z[i] + s * h, y1 - 0.25 * (y0 - y2) * s


def run(A=5.0, dz=0.2, L=100.0, z0=75.0, travel=15.0, phi0=1e-5, R=1e6, d=1, limiter="vanleer", cfl=0.4,
        log=print):
    nr = int(round(L / dz))
    g = AnnulusGrid.uniform(R, R + L, nr, 2, span=2 * dz / R, d=d)
    eta0, zeta0 = 1.0, 1.0
    K0 = 1.0 / (zeta0 + 4 * eta0 / 3)                       # delta = 1
    laws = TwoPhaseLaws(phi0=phi0, K0=K0, n=3, zeta0=zeta0, m=0, eta0=eta0)
    drho_g = -phi0 / K0                                       # w0 = K0 |drho g| / phi0 = 1, water sinks
    flow = PorosityFlow(g, laws, drho_g, limiter=limiter)
    z = g.r_c - R
    phi = phi0 * solitary_wave(A, z, z0)[:, None] * np.ones((1, g.nt))
    W0 = flow.water_volume(phi)
    c = solitary_wave_speed(A)
    t_end = travel / c
    zp, hp = peak(z, phi[:, 0] / phi0, near=z0)
    ts, zs, hs = [0.0], [zp], [hp]
    t, nstep, t0 = 0.0, 0, time.time()
    while t < t_end - 1e-12:
        k1, sol = flow.rate(phi)
        dt = min(cfl / flow.max_speed(phi, sol), t_end - t)
        phi1 = phi + dt * k1
        k2, _ = flow.rate(phi1)
        phi = 0.5 * phi + 0.5 * (phi1 + dt * k2)
        t += dt; nstep += 1
        zp, hp = peak(z, phi[:, 0] / phi0, near=zs[-1])
        ts.append(t); zs.append(zp); hs.append(hp)
    ts, zs, hs = map(np.array, (ts, zs, hs))
    half = ts > 0.3 * t_end
    speed = -np.polyfit(ts[half], zs[half], 1)[0]            # downward
    vsolid = sol[0][nr // 6, 0]                               # ice velocity far below the wave
    win = np.abs(z - zs[-1]) < 10
    shape_err = np.abs(phi[win, 0] / phi0 - solitary_wave(A, z[win], zs[-1])).max() / (A - 1)
    res = dict(A=A, dz=dz, steps=nstep, t=t, speed=speed, speed_exact=c, speed_err=(speed + vsolid) / c - 1,
               amp_err=hs[-1] / A - 1, shape_err=shape_err, water_err=abs(flow.water_volume(phi) - W0) / W0,
               theta_var=float(np.ptp(phi, axis=1).max() / phi0), runtime=time.time() - t0)
    if log:
        log(f"A={A:g} dz={dz:g} ({nr} cells, {nstep} steps, {res['runtime']:.0f} s): speed {speed:.4f} "
            f"(exact {c:g}, rel. error {res['speed_err']:+.2e}), amplitude error {res['amp_err']:+.2e}, "
            f"shape error {shape_err:.2e}, water volume error {res['water_err']:.1e}")
    return res, (z, phi[:, 0] / phi0, zs[-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", type=float, default=5.0)
    ap.add_argument("--dz", type=float, nargs="+", default=[0.4, 0.2, 0.1])
    ap.add_argument("--travel", type=float, default=15.0)
    ap.add_argument("--geometry", choices=["cylindrical", "spherical"], default="cylindrical")
    ap.add_argument("--limiter", default="vanleer")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = [run(A=a.A, dz=dz, travel=a.travel, d=2 if a.geometry == "spherical" else 1, limiter=a.limiter)[0]
           for dz in a.dz]
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
