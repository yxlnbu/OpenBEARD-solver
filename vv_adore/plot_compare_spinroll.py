import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(p): return list(csv.DictReader(open(p)))
ob = load("../paper/figdata/fig10_spinroll_long.csv")
ad = load("../paper/figdata/fig_adore_mode0_spinroll.csv")

ot = [float(r['t_ms']) for r in ob]
o_lo = [float(r['OB_si_lo']) for r in ob]; o_hi = [float(r['OB_si_hi']) for r in ob]
o_m = [(a+b)/2 for a, b in zip(o_lo, o_hi)]
at = [float(r['t_ms']) for r in ad]
a_lo = [float(r['ad_si_lo']) for r in ad]; a_hi = [float(r['ad_si_hi']) for r in ad]
a_m = [float(r['ad_si_mean']) for r in ad]

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.fill_between(ot, o_lo, o_hi, color="tab:blue", alpha=0.15)
ax.plot(ot, o_m, color="tab:blue", lw=2, label="OpenBEARD inner s/r (mean)")
ax.plot(ot, o_lo, color="tab:blue", lw=0.6, alpha=0.5)
ax.plot(ot, o_hi, color="tab:blue", lw=0.6, alpha=0.5)
ax.fill_between(at, a_lo, a_hi, color="tab:red", alpha=0.18)
ax.plot(at, a_m, color="tab:red", lw=2, label="ADORE mode 0 inner s/r (mean)")
ax.plot(at, a_lo, color="tab:red", lw=0.6, alpha=0.5)
ax.plot(at, a_hi, color="tab:red", lw=0.6, alpha=0.5)
# publishable ADORE mode-1 step-0 / step-100 reference points (BallBrg.txt)
ax.axhline(0.4480, color="green", ls=":", lw=1.3, label="ADORE step 0 / 100 mean (publishable, ~0.45)")
ax.axhline(0.4466, color="green", ls=":", lw=1.3)
ax.annotate("OB overshoot +33%", (2.8, 0.592), (5, 0.62), color="tab:blue",
            arrowprops=dict(arrowstyle="->", color="tab:blue"))
ax.annotate("ADORE flat ~0.44 (no overshoot)", (6, 0.444), (8, 0.40), color="tab:red",
            arrowprops=dict(arrowstyle="->", color="tab:red"))
ax.set_xlabel("Time (ms)"); ax.set_ylabel("Inner spin/roll ratio")
ax.set_title("INTERNAL verification: OpenBEARD vs ADORE mode 0 (free 6-DOF) — inner spin/roll")
ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3)
ax.set_xlim(0, 35); ax.set_ylim(0.35, 0.66)
fig.tight_layout(); fig.savefig("C:/tmp/spinroll_internal_compare.png", dpi=120)
print("saved C:/tmp/spinroll_internal_compare.png")
