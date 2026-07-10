#!/usr/bin/env python
"""Regenerate Figure 10 from the archived OpenBEARD quasi-static speed scan."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(HERE, "openbeard_qs_scan.csv")
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.style.use(os.path.join(HERE, "paper.mplstyle"))

data = np.genfromtxt(DATA, delimiter=",", names=True)
rpm_targets = np.array([1909.0, 10000.0, 20000.0])
rows = np.array([data[np.isclose(data["rpm"], speed)][0] for speed in rpm_targets])

def rpm_formatter(value, _position):
    return f"{value:,.0f}" if abs(value) >= 10000 else f"{value:.0f}"

def configure_speed_axis(ax):
    ax.set_xlim(0, 20000)
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.xaxis.set_major_formatter(FuncFormatter(rpm_formatter))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel("Inner-ring speed (rpm)")

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))

# (a) Race-control contact-angle split.
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(rpm_targets, rows["ob_split_mean"], "o-", color="#0C5DA5", label="OpenBEARD")
configure_speed_axis(ax)
ax.set_ylim(0, 24)
ax.set_yticks([0, 6, 12, 18, 24])
ax.set_ylabel(r"Race-control split $\alpha_i-\alpha_o$ (deg)")
ax.legend(loc="lower right")
save(fig, "fig05a_split")

# (b) Per-ball centrifugal force and its quadratic speed scaling.
fig, ax = plt.subplots(figsize=(3.5, 2.8))
speed_line = np.linspace(0, 20000, 300)
quadratic_scale = rows["ob_fc_mean"][-1] / rpm_targets[-1] ** 2
ax.plot(speed_line, quadratic_scale * speed_line ** 2, "--", color="0.45",
        label=r"$\propto \omega^2$")
ax.plot(rpm_targets, rows["ob_fc_mean"], "o", color="#0C5DA5", label="OpenBEARD")
configure_speed_axis(ax)
ax.set_ylim(0, 2000)
ax.set_yticks([0, 500, 1000, 1500, 2000])
ax.set_ylabel("Centrifugal force per ball (N)")
ax.legend(loc="lower right")
save(fig, "fig05b_centrifugal")

print(f"Saved Figure 10 panels to {FIGDIR}")
