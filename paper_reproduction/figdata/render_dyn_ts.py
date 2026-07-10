# Render 4-panel time-history: OpenBEARD first 13 ms (ball #1, blue)
# vs ADORE step-100 per-ball data mapped to ball #1's azimuth (grey).
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))

# ---- load OpenBEARD ball #1 time-history ----
rows = list(csv.reader(open(os.path.join(HERE, "ob_timehistory_irc1.csv"))))
hdr = rows[0]
arr = np.array([[float(x) for x in r] for r in rows[1:]])
ob = {h: arr[:, i] for i, h in enumerate(hdr)}

# ---- x-axis: time 0–13 ms ----
t_ms = ob["time_s"] * 1e3
mask = t_ms <= 13.0
xb = t_ms[mask]
psi_b = ob["psi_deg"][mask]

# ---- ADORE step-100 per-ball data (18 balls) ----
# (orbital_pos_deg, alpha_o, alpha_i, Q_o, Q_i)
AD_BALLS = np.array([
    [ 84.19, 5.745, 29.11, 2234, 459.6],
    [104.10, 6.494, 28.64, 2303, 543.4],
    [124.10, 7.144, 28.23, 2416, 635.4],
    [144.20, 7.735, 27.86, 2490, 717.3],
    [164.30, 8.168, 27.59, 2521, 773.4],
    [184.70, 8.290, 27.51, 2550, 796.0],
    [205.10, 8.118, 27.62, 2549, 776.5],
    [225.40, 7.726, 27.86, 2497, 718.4],
    [245.10, 7.182, 28.21, 2408, 636.9],
    [264.90, 6.517, 28.63, 2310, 547.2],
    [285.10, 5.751, 29.11, 2242, 461.8],
    [305.10, 5.073, 29.54, 2173, 389.8],
    [325.00, 4.577, 29.86, 2095, 335.8],
    [344.80, 4.169, 30.11, 2105, 305.1],
    [  4.43, 4.073, 30.17, 2078, 293.6],
    [ 24.05, 4.208, 30.09, 2071, 303.1],
    [ 43.83, 4.550, 29.87, 2097, 334.1],
    [ 64.02, 5.076, 29.54, 2158, 387.3],
])
ad_psi = AD_BALLS[:, 0]
ad_ao  = AD_BALLS[:, 1]
ad_ai  = AD_BALLS[:, 2]
ad_qo  = AD_BALLS[:, 3]
ad_qi  = AD_BALLS[:, 4]

# ---- periodic interpolation ----
def interp_periodic(psi_query, psi_ref, vals):
    idx = np.argsort(psi_ref)
    p = np.concatenate([psi_ref[idx] - 360, psi_ref[idx], psi_ref[idx] + 360])
    v = np.concatenate([vals[idx], vals[idx], vals[idx]])
    return np.interp(np.mod(psi_query, 360.0), p, v)

# ---- find optimal azimuthal offset (brute-force 1° steps) ----
best_off, best_rms = 0, 1e18
for off in range(360):
    shifted = psi_b - off
    qi_ad = interp_periodic(shifted, ad_psi, ad_qi)
    qi_ob = ob["Qi_N"][mask]
    rms = np.sqrt(np.mean((qi_ob - qi_ad)**2))
    if rms < best_rms:
        best_rms = rms
        best_off = off
print(f"Optimal azimuth offset: {best_off} deg (qi RMS = {best_rms:.1f} N)")

psi_shifted = psi_b - best_off
ad_qo_mapped = interp_periodic(psi_shifted, ad_psi, ad_qo)
ad_qi_mapped = interp_periodic(psi_shifted, ad_psi, ad_qi)
ad_ao_mapped = interp_periodic(psi_shifted, ad_psi, ad_ao)
ad_ai_mapped = interp_periodic(psi_shifted, ad_psi, ad_ai)

# ---- plot 2x2 ----
from matplotlib.ticker import AutoMinorLocator

BLUE, RED, GREY = "#0C5DA5", "#FF2C00", "0.45"
XTICKS = [0, 4, 8, 12]

fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.8))

panels = [
    # (a) carries the legend -> extra top headroom (data peaks ~2614) keeps it off the trace
    (ax[0,0], ob["Qo_N"], ad_qo_mapped, "(a)", "Contact load (N)",    [2000, 2300, 2600, 2900]),
    (ax[0,1], ob["Qi_N"], ad_qi_mapped,  "(b)", "Contact load (N)",    [0, 300, 600, 900]),
    (ax[1,0], ob["ao_deg"], ad_ao_mapped,"(c)", "Contact angle (deg)", [0, 3, 6, 9]),
    (ax[1,1], ob["ai_deg"], ad_ai_mapped,"(d)", "Contact angle (deg)", [26, 28, 30, 32]),
]
for a, ob_y, ad_y, label, ylabel, yticks in panels:
    a.plot(xb, ad_y, color=GREY, label="ADORE step 100")
    a.plot(xb, ob_y[mask], color=BLUE, alpha=0.85, label="OpenBEARD")
    a.text(0.025, 0.965, label, transform=a.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")
    a.set_ylabel(ylabel)
    a.set_xlabel("Time (ms)")
    a.set_xlim(XTICKS[0], XTICKS[-1])
    a.set_xticks(XTICKS)
    a.set_ylim(yticks[0], yticks[-1])
    a.set_yticks(yticks)
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    a.yaxis.set_minor_locator(AutoMinorLocator(2))

from matplotlib.lines import Line2D
leg = [Line2D([0],[0], color=GREY, label="ADORE step 100"),
       Line2D([0],[0], color=BLUE, label="OpenBEARD")]
# label sits upper-left; legend goes upper-right in the headroom band
ax[0,0].legend(handles=leg, loc="upper right")

fig.tight_layout(pad=0.5, h_pad=0.8)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGDIR, f"fig_dyn_timeseries.{ext}"))
print("wrote fig_dyn_timeseries.pdf")

rev_window = ob["rev"][mask]
print(f"Window: 0--13 ms ({rev_window[-1] - rev_window[0]:.1f} rev)")
for name, ob_v, ad_v in [("Qo", ob["Qo_N"][mask], ad_qo_mapped),
                          ("Qi", ob["Qi_N"][mask], ad_qi_mapped),
                          ("ao", ob["ao_deg"][mask], ad_ao_mapped),
                          ("ai", ob["ai_deg"][mask], ad_ai_mapped)]:
    rms = np.sqrt(np.mean((ob_v - ad_v)**2))
    print(f"  {name}: RMS = {rms:.3f}")
