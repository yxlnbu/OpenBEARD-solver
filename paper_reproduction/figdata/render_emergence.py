# Render Fig.11 (race-control emergence) to a vector PDF from fig_emergence.csv.
# Matplotlib placeholder matching the paper's clean style; can be re-plotted in
# OriginLab from the same CSV for full style consistency before final submission.
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
rows = list(csv.reader(open(os.path.join(HERE, "fig_emergence.csv"))))
data = np.array([[float(x) for x in r] for r in rows[1:]])
factors = sorted(set(data[:, 0]))
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.axhspan(77.0, 78.4, color="0.85", zorder=0)               # outer-control steady band
ax.axhline(77.389, ls="--", color="0.35")
ax.axhline(69.436, ls=":",  color="0.35")
ax.text(4.32, 77.5, "outer-race control", ha="right", va="bottom", color="0.25")
ax.text(4.32, 69.6, "inner-race control (repeller)", ha="right", va="bottom", color="0.25")
cmap = plt.cm.viridis(np.linspace(0.05, 0.9, len(factors)))
for f, c in zip(factors, cmap):
    m = data[:, 0] == f
    rev = data[m, 1]; w = data[m, 2] / 1000.0
    o = np.argsort(rev)
    ax.plot(rev[o], w[o], color=c, lw=1.2, label=f"{w[o][0]:.1f}")
ax.set_xlabel("Inner-ring revolutions")
ax.set_ylabel("Ball spin magnitude (krpm)")
from matplotlib.ticker import AutoMinorLocator
ax.set_xlim(0, 5);    ax.set_xticks([0, 1, 2, 3, 4, 5])
ax.set_ylim(65, 90);  ax.set_yticks([65, 70, 75, 80, 85, 90])
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
leg = ax.legend(title="initial spin (krpm)",
                loc="upper right", ncol=2, handlelength=1.4)
fig.tight_layout(pad=0.4)
FIGDIR = os.path.join(HERE, "..", "figures")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig11_emergence.{ext}"))
print("wrote", os.path.abspath(os.path.join(FIGDIR, "fig11_emergence.pdf")))
