# Render 4-panel azimuthal overlay: OpenBEARD (blue) vs ADORE step-100 (grey).
# Produces fig_dyn_overlay.pdf for the paper.
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))

def load(name):
    rows = list(csv.reader(open(os.path.join(HERE, name))))
    h = rows[0]
    a = np.array([[float(x) for x in r] for r in rows[1:]])
    d = {k: a[:, i] for i, k in enumerate(h)}
    o = np.argsort(d["phi"])
    return {k: v[o] for k, v in d.items()}

ad = load("fig_dyn_ad.csv")
ob = load("fig_dyn_ob_aligned.csv")

from matplotlib.ticker import AutoMinorLocator

BLUE, RED, GREY = "#0C5DA5", "#FF2C00", "0.45"
MK_AD = dict(marker="o", mfc="none", mec=GREY, mew=0.8, ls="-", color=GREY)
MK_OB = dict(marker="o", mfc="none", mec=BLUE, mew=0.8, ls="-", color=BLUE)

fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.0))

panels = [
    (ax[0,0], "qo", "(a)", "Contact load (N)",    [2000, 2150, 2300, 2450, 2600]),
    (ax[0,1], "qi", "(b)", "Contact load (N)",    [0, 200, 400, 600, 800]),
    (ax[1,0], "ao", "(c)", "Contact angle (deg)", [3, 4.5, 6, 7.5, 9]),
    (ax[1,1], "ai", "(d)", "Contact angle (deg)", [27, 28, 29, 30, 31]),
]
for a, key, label, ylabel, yticks in panels:
    a.plot(ad["phi"], ad[key], **MK_AD, label="ADORE step 100")
    a.plot(ob["phi"], ob[key], **MK_OB, label="OpenBEARD")
    a.text(0.025, 0.965, label, transform=a.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    a.set_ylabel(ylabel)
    a.set_xlabel("Azimuth from load zone (deg)")
    a.set_xlim(-180, 180)
    a.set_xticks([-180, -90, 0, 90, 180])
    a.set_ylim(yticks[0], yticks[-1])
    a.set_yticks(yticks)
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    a.yaxis.set_minor_locator(AutoMinorLocator(2))

from matplotlib.lines import Line2D
leg = [Line2D([0],[0], **{**MK_AD, 'label': 'ADORE step 100'}),
       Line2D([0],[0], **{**MK_OB, 'label': 'OpenBEARD (transient)'})]
# panel (a) peaks at the load zone -> the lower-centre band is empty; keep clear of the "(a)" label
ax[0,0].legend(handles=leg, loc="lower center")

fig.tight_layout(pad=0.5, h_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig_dyn_overlay.{ext}"))
print("wrote fig_dyn_overlay.pdf")
