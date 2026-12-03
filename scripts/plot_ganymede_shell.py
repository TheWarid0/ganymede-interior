"""Figure: temperature in the Ganymede shell sector and the melting/freezing pattern along its base.

    python scripts/plot_ganymede_shell.py results/ganymede_shell_pc.npz --grain_mm 0.3 --out figures/ganymede_shell_pc.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from ganymede.ganymede_shell import ganymede_model


def main(a):
    d = np.load(a.npz)
    nr, nt = d["H"].shape
    span = np.degrees(d["t_f"][-1] - d["t_f"][0])
    g, m, sc, info = ganymede_model(nr=nr, nt=nt, span_deg=span, grain=a.grain_mm * 1e-3)
    th, ph = m.diagnose(d["H"])
    T = sc.T(th)
    D = info["D_km"]
    R, TH = np.meshgrid(g.r_f * D, g.t_f - 0.5 * (g.t_f[0] + g.t_f[-1]), indexing="ij")
    X, Y = R * np.sin(TH), R * np.cos(TH)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 5.6), gridspec_kw=dict(height_ratios=[1.5, 1]))
    pc = ax.pcolormesh(X, Y - g.r_f[-1] * D, T, cmap="RdYlBu_r", shading="flat", rasterized=True)
    ax.set_aspect("equal"); ax.set_ylabel("depth below the\nsurface at the centre (km)")
    ax.set_xlim(X.min(), X.max())
    cb = fig.colorbar(pc, ax=ax, orientation="vertical", fraction=0.025, pad=0.01)
    cb.set_label("temperature (K)")
    ax.set_title(f"Ganymede ice shell, {D:.0f} km, {a.grain_mm} mm grains, no tidal heating, melting/freezing base",
                 fontsize=10)
    if "u_b" in d.files:
        x = (g.t_c - 0.5 * (g.t_f[0] + g.t_f[-1])) * g.r_f[0] * D
        ub = d["u_b"] * info["thickening_unit_km_Myr"]
        bx.axhline(0, color="0.6", lw=0.8)
        bx.fill_between(x, 0, ub, where=ub > 0, color="tab:blue", alpha=0.6, label="ocean freezes onto the shell")
        bx.fill_between(x, 0, ub, where=ub < 0, color="tab:red", alpha=0.6, label="shell melts into the ocean")
        bx.set_xlim(x[0], x[-1]); bx.set_xlabel("distance along the base, from the centre of the sector (km)")
        bx.set_ylabel("ice through base\n(km/Myr)"); bx.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--grain_mm", type=float, default=0.3)
    ap.add_argument("--out", default="figures/ganymede_shell.png")
    main(ap.parse_args())
