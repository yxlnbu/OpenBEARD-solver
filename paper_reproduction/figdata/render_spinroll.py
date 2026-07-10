# Render fig10a/b (spin-to-roll inner/outer) from fig10_spinroll.csv.
# Matplotlib standalone — no OriginPro dependency.
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))

rows = list(csv.reader(open(os.path.join(HERE, "fig10_spinroll.csv"))))
hdr = rows[0]
data = np.array([[float(x) for x in r] for r in rows[1:]])
t = data[:, 0]
si_lo, si_hi = data[:, 1], data[:, 2]
so_lo, so_hi = data[:, 3], data[:, 4]

# ADORE reference envelopes (from adore_case.jl / qs_ballbrg.jl)
AD_S0_I = (0.384, 0.513)     # step-0 inner (race-control IC)
AD_S100_I = (0.408, 0.488)   # step-100 inner (converged)
AD_S0_O = (0.0, 0.0)         # step-0 outer
AD_S100_O = (-0.057, 0.054)  # step-100 outer

from matplotlib.ticker import AutoMinorLocator

# ---- (a) inner spin/roll ----
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.fill_between(t, si_lo, si_hi, color="#0C5DA5", alpha=0.35, lw=0)
ax.plot(t, si_hi, color="#0C5DA5", label="max (OB)")
ax.plot(t, si_lo, color="#FF2C00", label="min (OB)")
ax.axhspan(AD_S0_I[0], AD_S0_I[1], color="#845B97", alpha=0.18, zorder=0)
ax.axhline(AD_S0_I[0], ls=":", color="#845B97", lw=0.7)
ax.axhline(AD_S0_I[1], ls=":", color="#845B97", lw=0.7, label="ADORE step 0")
ax.axhspan(AD_S100_I[0], AD_S100_I[1], color="#00B945", alpha=0.15, zorder=0)
ax.axhline(AD_S100_I[0], ls="--", color="#00B945", lw=0.7)
ax.axhline(AD_S100_I[1], ls="--", color="#00B945", lw=0.7, label="ADORE step 100")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Spin/roll ratio")
ax.text(0.025, 0.965, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(0.3, 0.7); ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.legend(loc="upper right")
fig.tight_layout(pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig10a_spinroll_inner.{ext}"))
print("wrote fig10a_spinroll_inner.pdf")

# ---- (b) outer spin/roll ----
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.fill_between(t, so_lo, so_hi, color="#0C5DA5", alpha=0.35, lw=0)
ax.plot(t, so_hi, color="#0C5DA5", label="max (OB)")
ax.plot(t, so_lo, color="#FF2C00", label="min (OB)")
ax.axhspan(-0.0015, 0.0015, color="#845B97", alpha=0.18, zorder=0)
ax.axhline(0.0, ls=":", color="#845B97", lw=1.1, label="ADORE step 0")
ax.axhspan(AD_S100_O[0], AD_S100_O[1], color="#00B945", alpha=0.15, zorder=0)
ax.axhline(AD_S100_O[0], ls="--", color="#00B945", lw=1.2, label="ADORE step 100")
ax.axhline(AD_S100_O[1], ls="--", color="#00B945", lw=1.2)
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Spin/roll ratio")
ax.text(0.12, 0.97, "(b)", transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_ylim(-0.10, 0.15); ax.set_yticks([-0.10, -0.05, 0, 0.05, 0.10, 0.15])
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
# dense band plot: white-backed legend so text never collides with the reference dashes
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2,
          frameon=True, fontsize=6.2, columnspacing=1.0, handlelength=1.8)
fig.tight_layout(pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig10b_spinroll_outer.{ext}"))
print("wrote fig10b_spinroll_outer.pdf")
