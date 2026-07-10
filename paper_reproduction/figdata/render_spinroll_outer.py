#!/usr/bin/env python
"""Regenerate Figure 12(b) from the archived outer spin-to-roll data."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(HERE, "fig10_spinroll.csv")
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.style.use(os.path.join(HERE, "paper.mplstyle"))
data = np.genfromtxt(DATA, delimiter=",", names=True)
t = data["t_ms"]
lo = data["OB_so_lo"]
hi = data["OB_so_hi"]

fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.fill_between(t, lo, hi, color="#0C5DA5", alpha=0.22, linewidth=0)
ax.plot(t, hi, color="#0C5DA5", lw=1.2, label="max (OB)")
ax.plot(t, lo, color="#FF2C00", lw=1.2, label="min (OB)")

# Published ADORE outer-race spin-to-roll reference envelopes.
ax.axhspan(-0.0015, 0.0015, color="#845B97", alpha=0.18, zorder=0)
ax.axhline(0.0, color="#845B97", ls=":", lw=1.1, label="ADORE step 0")
ax.axhspan(-0.057, 0.054, color="#00B945", alpha=0.15, zorder=0)
ax.axhline(-0.057, color="#00B945", ls="--", lw=1.2, label="ADORE step 100")
ax.axhline(0.054, color="#00B945", ls="--", lw=1.2)

ax.set_xlabel("Time (ms)")
ax.set_ylabel("Spin/roll ratio")
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(-0.10, 0.15)
ax.set_yticks([-0.10, -0.05, 0.0, 0.05, 0.10, 0.15])

# Shift the panel label rightward and make the legend a compact 2 x 2 block.
ax.text(0.12, 0.97, "(b)", transform=ax.transAxes,
        ha="left", va="top", fontweight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2,
          frameon=True, fontsize=6.2, columnspacing=1.0, handlelength=1.8)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig10b_spinroll_outer.{ext}"))
print(f"Saved Figure 12(b) to {FIGDIR}")
