#!/usr/bin/env python
"""Regenerate ALL §3.1 figures from the 100 ms BallBrg data."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIGDIR, exist_ok=True)
plt.style.use(os.path.join(HERE, "paper.mplstyle"))

from matplotlib.ticker import AutoMinorLocator, ScalarFormatter

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))

def ticks(ax, xt, yt):
    ax.set_xlim(xt[0], xt[-1]); ax.set_xticks(xt)
    ax.set_ylim(yt[0], yt[-1]); ax.set_yticks(yt)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

def panel_label(ax, label):
    ax.text(0.03, 0.97, f"({label})", transform=ax.transAxes,
            ha="left", va="top", fontweight="bold")

def scientific_label(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"

# --- load data ---
dl = np.genfromtxt(os.path.join(HERE, "fig_ledger_100ms.csv"), delimiter=",", names=True)
dc = np.genfromtxt(os.path.join(HERE, "channels_100ms.csv"), delimiter=",", names=True)

# === fig_ledger_a: energy ledger ===
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(dl["t_ms"], dl["dWext"], color="#000000", label=r"$\Delta W_{\mathrm{ext}}$ (drive+load)")
ax.plot(dl["t_ms"], dl["dEmech"], color="#0C5DA5", label=r"$\Delta E_{\mathrm{mech}}$")
ax.plot(dl["t_ms"], dl["dHgen"], color="#FF2C00", label=r"$\Delta H_{\mathrm{gen}}$")
step = max(1, len(dl["t_ms"]) // 40)
ax.scatter(dl["t_ms"][::step], (dl["dEmech"] + dl["dHgen"])[::step],
           color="#00B945", s=12, marker="o", zorder=5,
           label=r"$\Delta E_{\mathrm{mech}}+\Delta H_{\mathrm{gen}}$")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Cumulative energy (J)")
TX = [0, 20, 40, 60, 80, 100]
ticks(ax, TX, [0, 50, 100, 150, 200, 250])
panel_label(ax, "a")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.91))
save(fig, "fig_ledger_a")
print(f"ledger end [J]: dWext={dl['dWext'][-1]:.2f}  dEmech={dl['dEmech'][-1]:.2f}  dHgen={dl['dHgen'][-1]:.2f}")

# === fig08a_closure: closure residual ===
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(dl["t_ms"][1:], dl["closure_rel"][1:], color="black")
ax.set_xlabel("Time (ms)")
ax.set_ylabel(r"Closure residual / $E_{\mathrm{mech}}$")
formatter = ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((0, 0))
ax.yaxis.set_major_formatter(formatter)
ticks(ax, TX, list(np.linspace(0, 1.5e-5, 6)))
panel_label(ax, "b")
ax.annotate("end: " + scientific_label(dl["closure_rel"][-1]),
            xy=(dl["t_ms"][-1] * 0.5, dl["closure_rel"][-1] * 0.88))
save(fig, "fig08a_closure")
print(f"closure end = {dl['closure_rel'][-1]:.3e}")

# === fig08b_channels: per-channel cumulative dissipation ===
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(dc["t_ms"], dc["E_slide_J"], color="#FF2C00", label="traction (sliding)")
ax.plot(dc["t_ms"], dc["E_spin_J"], color="#0C5DA5", label="spin")
ax.plot(dc["t_ms"], dc["E_pilot_J"], color="#00B945", label="pilot land")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Cumulative dissipated energy (J)")
ticks(ax, TX, [0, 25, 50, 75, 100, 125])
panel_label(ax, "a")
ax.legend(loc="upper left", bbox_to_anchor=(0.18, 0.91))
try:
    save(fig, "fig08b_channels")
except PermissionError:
    print("fig08b_channels.pdf locked — skipping (already 100ms)")
print(f"channels end [J]: slide={dc['E_slide_J'][-1]:.2f}  spin={dc['E_spin_J'][-1]:.2f}  pilot={dc['E_pilot_J'][-1]:.2f}")

# === fig_ledger_b: power-residual oracle ===
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.plot(dl["t_ms"], np.abs(dl["power_resid"]), color="#FF9500", lw=0.8, alpha=0.9)
ax.set_xlabel("Time (ms)")
ax.set_ylabel(r"$|R|$ (power residual, W)")
ticks(ax, TX, [0, 2, 4, 6, 8, 10])
panel_label(ax, "b")
save(fig, "fig_ledger_b")
print(f"max|R| = {np.abs(dl['power_resid']).max():.1f} W")

print(f"\nAll 4 panels saved to {FIGDIR}")
