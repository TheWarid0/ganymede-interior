"""Figure for Stage 8f: shell thickness and net freezing rate over time for several ocean heat fluxes.

    python scripts/plot_shell_evolution.py results/shell_evo_q4.7.json results/shell_evo_q9.json --out figures/shell_evolution.png
"""
import argparse
import json
import os

import matplotlib.pyplot as plt


def main(a):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8))
    lim = None
    for path, c in zip(a.runs, ["tab:blue", "tab:red", "tab:green", "tab:purple"]):
        d = json.load(open(path))
        h = d["history"]
        q = d["args"]["q_ocean_mW"]
        lim = d.get("ice_Ih_limit_km", lim)
        t = [r["t_myr"] for r in h]
        ax.plot(t, [r["D_km"] for r in h], color=c, lw=2, label=f"ocean heat flux {q:g} mW/m²")
        bx.plot(t, [r["freezing_km_Myr"] for r in h], color=c, lw=2)
    if lim:
        ax.axhline(lim, color="0.4", ls="--", lw=1)
        ax.text(1, lim + 0.2, "ice Ih limit (below: ice III)", fontsize=8, color="0.3")
    ax.set_xlabel("time (Myr)"); ax.set_ylabel("shell thickness (km)"); ax.legend(frameon=False, fontsize=8)
    bx.axhline(0, color="0.6", lw=0.8)
    bx.set_xlabel("time (Myr)"); bx.set_ylabel("net freezing rate (km/Myr)\n(> 0: ocean freezes onto the shell)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figures/shell_evolution.png")
    main(ap.parse_args())
