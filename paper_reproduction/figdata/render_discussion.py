# =====================================================================
# paper/figdata/render_discussion.py
#
# Render the Discussion-section figures (capability showcase + speed
# envelope) directly in matplotlib, matching the clean style used by
# render_spinroll.py / render_emergence.py.  This replaces the OriginLab
# export of make_origin_figures.py for these panels, removing the serif
# overline artefacts and the clipped legends and giving the whole paper
# one consistent figure style.
#
#   julia --project=. paper/figdata/export_showcase.jl   # writes show_*.csv
#   julia --project=. paper/figdata/export_figdata.jl     # writes fig5/fig7 .csv
#   python paper/figdata/render_discussion.py             # -> ../figures/*.pdf
#
# Figures produced:
#   figD1a_traction      figD1b_film        figD1c_film_load
#   figD2a_adfd          figD2b_spy         figD2c_cage
#   fig05a_split         fig05b_centrifugal fig07_pressfit
# =====================================================================
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))

# consistent palette (matches render_spinroll.py / render_emergence.py)
BLUE, RED, GREEN, GREY = "#0C5DA5", "#FF2C00", "#00B945", "0.45"
RPM_FORMATTER = FuncFormatter(lambda value, _pos: f"{value:,.0f}" if abs(value) >= 10000 else f"{value:.0f}")

PANELW, PANELH = 3.5, 2.8      # 3-up panels (figD1*, figD2*) at 0.32\textwidth
WIDEW, WIDEH = 3.5, 2.8        # 2-up panels (fig05*) at 0.49\textwidth


def load(name):
    """Load a numeric CSV into {column_name: np.array}."""
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        raise SystemExit(f"missing {p} -- run the export_*.jl scripts first.")
    rows = list(csv.reader(open(p)))
    hdr = rows[0]
    arr = np.array([[float(x) for x in r] for r in rows[1:]])
    return {h: arr[:, i] for i, h in enumerate(hdr)}


def save(fig, stem):
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{stem}.{ext}"))
    plt.close(fig)
    print("wrote", stem + ".pdf")


def panel_label(ax, txt):
    ax.text(0.025, 0.965, txt[:3], transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------------
# D1a: thermal-EHL traction coefficient vs slip, at increasing pressure
# ---------------------------------------------------------------------
d = load("show_traction.csv")
fig, ax = plt.subplots(figsize=(PANELW, PANELH))
ax.plot(d["u_slip"], d["k_iso"], color="black", label="isothermal")
ax.plot(d["u_slip"], d["k_P10"], color=BLUE,  label="1.0 GPa")
ax.plot(d["u_slip"], d["k_P20"], color=GREEN, label="2.0 GPa")
ax.plot(d["u_slip"], d["k_P30"], color=RED,   label="3.0 GPa")
ax.set_xlabel("Slip velocity (m/s)")
ax.set_ylabel("Traction coefficient")
panel_label(ax, "(a)")
xticks = [0, 0.5, 1.0, 1.5, 2.0, 2.5]
yticks = [0, 0.004, 0.008, 0.012, 0.016, 0.020]
ax.set_xlim(xticks[0], xticks[-1])
ax.set_xticks(xticks)
ax.set_ylim(yticks[0], yticks[-1])
ax.set_yticks(yticks)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.legend(loc="lower right", handlelength=1.6)
save(fig, "figD1a_traction")

# ---------------------------------------------------------------------
# D1b: Hamrock--Dowson central / minimum film vs entrainment speed
# ---------------------------------------------------------------------
d = load("show_film.csv")
fig, ax = plt.subplots(figsize=(PANELW, PANELH))
ax.plot(d["U"], d["hc_nm"],   color=BLUE, label=r"central, $h_\mathrm{c}$")
ax.plot(d["U"], d["hmin_nm"], color=RED,  label=r"minimum, $h_\mathrm{min}$")
ax.set_xlabel("Entrainment speed (m/s)")
ax.set_ylabel("Film thickness (nm)")
panel_label(ax, "(b)")
xticks = [0, 20, 40, 60, 80]
yticks = [100, 200, 300, 400, 500]
ax.set_xlim(xticks[0], xticks[-1])
ax.set_xticks(xticks)
ax.set_ylim(yticks[0], yticks[-1])
ax.set_yticks(yticks)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.legend(loc="lower right", handlelength=1.6)
save(fig, "figD1b_film")

# ---------------------------------------------------------------------
# D1c: film vs contact load (weak ~W^-0.07 EHL load dependence)
# ---------------------------------------------------------------------
d = load("show_film_load.csv")
fig, ax = plt.subplots(figsize=(PANELW, PANELH))
ax.plot(d["Q_N"], d["hc_nm"],   color=BLUE, label=r"central, $h_\mathrm{c}$")
ax.plot(d["Q_N"], d["hmin_nm"], color=RED,  label=r"minimum, $h_\mathrm{min}$")
ax.set_xlabel("Contact load (N)")
ax.set_ylabel("Film thickness (nm)")
panel_label(ax, "(c)")
xticks = [0, 500, 1000, 1500, 2000, 2500]
yticks = [250, 300, 350, 400, 450, 500]
ax.set_xlim(xticks[0], xticks[-1])
ax.set_xticks(xticks)
ax.set_ylim(yticks[0], yticks[-1])
ax.set_yticks(yticks)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.legend(loc="lower right", handlelength=1.6)
save(fig, "figD1c_film_load")

# ---------------------------------------------------------------------
# D2a: AD vs finite-difference Jacobian parity (log-log, |.|)
# ---------------------------------------------------------------------
d = load("show_adfd.csv")
fd, ad = np.abs(d["FD"]), np.abs(d["AD"])
m = (fd > 1e-2) & (ad > 1e-2)            # drop the finite-difference noise floor
fd, ad = fd[m], ad[m]
fig, ax = plt.subplots(figsize=(PANELW, PANELW))
ax.plot([1e-2, 10], [1e-2, 10], color=GREY, lw=1.2, label="$y=x$", zorder=1)
ax.scatter(fd, ad, s=9, color=BLUE, edgecolor="none", alpha=0.8,
           label="Jacobian entries", zorder=2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e-2, 10); ax.set_ylim(1e-2, 10)
ax.set_aspect("equal")
ax.set_xlabel(r"finite difference  $|\mathrm{d}F/\mathrm{d}u|$")
ax.set_ylabel(r"automatic diff.  $|\mathrm{d}F/\mathrm{d}u|$")
panel_label(ax, "(a)")
# scatter sits on the diagonal; lower-right triangle is empty and clears the "(a)" label
ax.legend(loc="lower right")
save(fig, "figD2a_adfd")

# ---------------------------------------------------------------------
# D2b: sparsity pattern of the AD Jacobian (arrowhead + per-ball blocks)
# ---------------------------------------------------------------------
d = load("show_jac_spy.csv")
nnz = len(d["row"])
n = int(max(d["row"].max(), d["col"].max())) + 1
fig, ax = plt.subplots(figsize=(PANELW, PANELW))
ax.scatter(d["col"], d["row"], s=1.8, color=BLUE, edgecolor="none", marker="s")
ax.set_xlim(0, n); ax.set_ylim(n, 0)        # row 0 at top
ax.set_aspect("equal")
ax.set_xlabel("state index (column)")
ax.set_ylabel("RHS index (row)")
panel_label(ax, "(b)")
save(fig, "figD2b_spy")

# ---------------------------------------------------------------------
# D2c: cage mass-centre whirl orbit (0–100 ms, time-gradient colouring)
# ---------------------------------------------------------------------
from matplotlib.collections import LineCollection

d = load("show_cage_orbit.csv")
t, y, z = d["t_ms"], d["y_um"], d["z_um"]
r_settled = np.mean(np.hypot(y[len(y)//2:], z[len(z)//2:])) / 1000.0

fig, ax = plt.subplots(figsize=(PANELW, PANELW))

points = np.column_stack([y, z]).reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
norm = plt.Normalize(t[0], t[-1])
lc = LineCollection(segments, cmap="Blues", norm=norm, linewidths=1.0)
lc.set_array(t[:-1])
ax.add_collection(lc)

ax.set_aspect("equal")
R = 1.08 * np.max(np.hypot(y, z))
ax.set_xlim(-R, R); ax.set_ylim(-R, R)
ax.set_xlabel(r"cage radial-$y$ ($\mu$m)")
ax.set_ylabel(r"cage radial-$z$ ($\mu$m)")
panel_label(ax, "(c)")
ax.text(0.5, 0.5, f"$r \\approx {r_settled:.2f}$ mm", transform=ax.transAxes,
        ha="center", va="center", color="0.3")
cb = fig.colorbar(lc, ax=ax, pad=0.02, fraction=0.046, label="time (ms)")
save(fig, "figD2c_cage")

# ---------------------------------------------------------------------
# fig05a: race-control contact-angle split vs speed
# ---------------------------------------------------------------------
d = load("fig5_split_speed.csv")
o = np.argsort(d["rpm"])
rpm, split, Fc = d["rpm"][o], d["OB_split"][o], d["OB_Fc"][o]
fig, ax = plt.subplots(figsize=(WIDEW, WIDEH))
ax.plot(rpm, split, color=BLUE, marker="o", label="OpenBEARD")
ax.set_xlabel("Inner-ring speed (rpm)")
ax.set_ylabel(r"Race-control split, $\alpha_i-\alpha_o$ (deg)")
panel_label(ax, "(a)")
xticks = [0, 5000, 10000, 15000, 20000]
yticks = [0, 6, 12, 18, 24]
ax.set_xlim(xticks[0], xticks[-1])
ax.set_xticks(xticks)
ax.xaxis.set_major_formatter(RPM_FORMATTER)
ax.set_ylim(yticks[0], yticks[-1])
ax.set_yticks(yticks)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
# curve climbs left->right; lower-right is empty and clears the "(a)" label
ax.legend(loc="lower right")
save(fig, "fig05a_split")

# ---------------------------------------------------------------------
# fig05b: per-ball centrifugal force vs speed, with omega^2 reference
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(WIDEW, WIDEH))
k = np.sum(Fc * rpm**2) / np.sum(rpm**4)          # least-squares Fc = k*rpm^2
rr = np.linspace(0, 20000, 200)
ax.plot(rr, k * rr**2, color=GREY, lw=1.1, ls="--", label=r"$\propto\omega^2$")
ax.plot(rpm, Fc, color=BLUE, lw=0, marker="o", label="OpenBEARD")
ax.set_xlabel("Inner-ring speed (rpm)")
ax.set_ylabel("Centrifugal force per ball (N)")
panel_label(ax, "(b)")
xticks = [0, 5000, 10000, 15000, 20000]
yticks = [0, 500, 1000, 1500, 2000]
ax.set_xlim(xticks[0], xticks[-1])
ax.set_xticks(xticks)
ax.xaxis.set_major_formatter(RPM_FORMATTER)
ax.set_ylim(yticks[0], yticks[-1])
ax.set_yticks(yticks)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
# omega^2 curve climbs left->right; lower-right is empty and clears the "(b)" label
ax.legend(loc="lower right")
save(fig, "fig05b_centrifugal")

# ---------------------------------------------------------------------
# fig07: press-fit clearance model and its high-speed relief
#   (a) inner contact angle vs azimuth, with/without the inner-ring fit, at
#       three speeds -- the fit offset shrinks as speed rises
#   (b) azimuth-mean fit offset vs speed -- a monotonic decay to zero as the
#       centrifugal ring growth (omega^2) overtakes the fixed interference
# ---------------------------------------------------------------------
d = load("fig7_pressfit.csv")
dr = load("fig7b_relief.csv")
TAG = {1909: "1909 rpm", 10000: "10 krpm", 20000: "20 krpm"}
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 2.75))

# (a) azimuthal curves at three representative speeds. At 20 krpm the centrifugal
# ring growth has overtaken the fit, so the no-fit (solid) and with-fit (dashed)
# green curves coincide -- the relief made literal.
for spd, color in ((1909, RED), (10000, BLUE), (20000, GREEN)):
    m = d["rpm"] == spd
    az = d["azimuth_deg"][m]
    o = np.argsort(az)
    az = az[o]
    nofit = d["OB_nofit_ai"][m][o]
    wfit = d["OB_fit_ai"][m][o]
    axA.plot(az, nofit, color=color, ls="-",  label=f"no fit, {TAG[spd]}")
    axA.plot(az, wfit,  color=color, ls="--", label=f"with fit, {TAG[spd]}")
axA.set_xlabel("Ball azimuth (deg)")
axA.set_ylabel("Inner contact angle (deg)")
axA.set_xlim(0, 360)
axA.set_xticks([0, 90, 180, 270, 360])
panel_label(axA, "(a)")
# column-major fill -> row 1 = "no fit", row 2 = "with fit", columns = speeds
# data peaks ~31.3 deg at the load zone; extra headroom keeps the 3x2 legend off the curves
yticks_a = [24, 27, 30, 33, 36]
axA.set_ylim(yticks_a[0], yticks_a[-1])
axA.set_yticks(yticks_a)
axA.xaxis.set_minor_locator(AutoMinorLocator(2))
axA.yaxis.set_minor_locator(AutoMinorLocator(2))
# 2-col legend anchored upper-right (above the centre peak) leaves the top-left free for "(a)"
axA.legend(ncol=2, loc="upper right", columnspacing=0.9, handlelength=1.5)

# (b) the relief curve: azimuth-mean inner-angle offset between fit-free and
# fitted assemblies, decaying from the low-speed fit offset to zero.
o = np.argsort(dr["rpm"])
rpm, gap = dr["rpm"][o], dr["gap_deg"][o]
axB.axhline(0.0, color=GREY, lw=0.9, ls=":")
axB.plot(rpm, gap, color=BLUE, marker="o", markeredgecolor="none")
axB.set_xlabel("Inner-ring speed (rpm)")
axB.set_ylabel(r"Fit angle offset $\Delta\bar\alpha_i$ (deg)")
panel_label(axB, "(b)")
xticks_b = [0, 5000, 10000, 15000, 20000]
yticks_b = [0, 0.6, 1.2, 1.8, 2.4]
axB.set_xlim(xticks_b[0], xticks_b[-1])
axB.set_xticks(xticks_b)
axB.xaxis.set_major_formatter(RPM_FORMATTER)
axB.set_ylim(yticks_b[0], yticks_b[-1])
axB.set_yticks(yticks_b)
axB.xaxis.set_minor_locator(AutoMinorLocator(2))
axB.yaxis.set_minor_locator(AutoMinorLocator(2))
# labels sit in the empty wedges (below the high-speed plateau / above the relieved tail)
axB.annotate("fit-dominated", xy=(4000, 2.29), xytext=(2600, 1.20),
             color="0.3", ha="left", va="center",
             arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
axB.annotate("fit relieved", xy=(17500, 0.10), xytext=(14500, 1.55),
             color="0.3", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
save(fig, "fig07_pressfit")

print("\nall discussion figures regenerated into", FIGDIR)
