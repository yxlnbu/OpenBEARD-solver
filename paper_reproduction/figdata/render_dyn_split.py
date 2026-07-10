"""Render the two continued-page dynamic comparison panels used in the proof."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIGDIR, exist_ok=True)
plt.style.use(os.path.join(HERE, "paper.mplstyle"))


def load(name):
    with open(os.path.join(HERE, name), newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    values = np.array([[float(x) for x in row] for row in rows[1:]])
    data = {key: values[:, i] for i, key in enumerate(header)}
    order = np.argsort(data["phi"])
    return {key: column[order] for key, column in data.items()}


ad = load("fig_dyn_ad.csv")
ob = load("fig_dyn_ob_aligned.csv")
grey, blue = "0.45", "#0C5DA5"
style_ad = dict(marker="o", mfc="none", mec=grey, mew=0.8, ls="-", color=grey)
style_ob = dict(marker="o", mfc="none", mec=blue, mew=0.8, ls="-", color=blue)


def render(stem, specs):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    for ax, (key, label, ylabel, yticks) in zip(axes, specs):
        ax.plot(ad["phi"], ad[key], **style_ad)
        ax.plot(ob["phi"], ob[key], **style_ob)
        ax.text(0.025, 0.965, label, transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top", ha="left")
        ax.set_xlabel("Azimuth from load zone (deg)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_ylim(yticks[0], yticks[-1])
        ax.set_yticks(yticks)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    handles = [Line2D([0], [0], **{**style_ad, "label": "ADORE step 100"}),
               Line2D([0], [0], **{**style_ob, "label": "OpenBEARD (transient)"})]
    axes[0].legend(handles=handles, loc="lower center")
    fig.tight_layout(pad=0.5, w_pad=1.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{stem}.{ext}"))
    plt.close(fig)


render("fig_dyn_overlay - a", [
    ("qo", "(a)", "Contact load (N)", [2000, 2150, 2300, 2450, 2600]),
    ("qi", "(b)", "Contact load (N)", [0, 200, 400, 600, 800]),
])
render("fig_dyn_overlay - b", [
    ("ao", "(c)", "Contact angle (deg)", [3, 4.5, 6, 7.5, 9]),
    ("ai", "(d)", "Contact angle (deg)", [27, 28, 29, 30, 31]),
])
print("wrote fig_dyn_overlay - a/b (PDF and PNG)")
