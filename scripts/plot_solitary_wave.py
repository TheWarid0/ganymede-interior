"""Figure for Stage 8b: solitary porosity wave in the two-phase annulus vs. Barcilon & Richter (1986).

    python scripts/plot_solitary_wave.py --out figures/solitary_wave_annulus.png
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from solitary_wave_annulus import run  # noqa: E402

from ganymede.compaction import solitary_wave  # noqa: E402


def main(a):
    A, z0, travel = 5.0, 75.0, 15.0
    res, (z, f, zp) = run(A=A, dz=0.1, travel=travel, log=None)
    conv = [run(A=A, dz=dz, travel=travel, log=None)[0] for dz in (0.4, 0.2, 0.1, 0.05)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    zz = np.linspace(40, 95, 2000)
    ax.plot(solitary_wave(A, zz, z0), zz, color="0.6", lw=1.5, label="start")
    ax.plot(f, z, color="C0", lw=2.5, label=f"model, t = {res['t']:.2f}")
    ax.plot(solitary_wave(A, zz, z0 - (2 * A + 1) * res["t"]), zz, "k--", lw=1, label="exact (speed 2A + 1)")
    ax.set_ylim(40, 95); ax.set_xlim(0.5, A + 0.5)
    ax.set_xlabel("porosity / background porosity"); ax.set_ylabel("height above the base (compaction lengths)")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("Water-filled porosity wave sinking through ice", fontsize=10)
    dz = [c["dz"] for c in conv]
    bx.loglog(dz, [c["shape_err"] for c in conv], "o-", color="C0", label="shape")
    bx.loglog(dz, [abs(c["amp_err"]) for c in conv], "s-", color="C1", label="amplitude")
    bx.loglog(dz, [abs(c["speed_err"]) for c in conv], "^-", color="C2", label="speed")
    ref = np.array([0.4, 0.05])
    bx.loglog(ref, conv[0]["shape_err"] * (ref / 0.4) ** 2, ":", color="0.5", label="2nd order")
    bx.set_xticks(dz); bx.set_xticklabels([f"{x:g}" for x in dz]); bx.minorticks_off()
    bx.set_xlabel("cell size (compaction lengths)"); bx.set_ylabel("relative error")
    bx.legend(frameon=False, fontsize=8); bx.set_title("Error after travelling 15 compaction lengths", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/solitary_wave_annulus.png")
    main(ap.parse_args())
