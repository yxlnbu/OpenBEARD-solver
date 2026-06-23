# Plot OpenTBEAD time histories and overlay against the ADORE mode=0 run.
import os, re, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OB_CSV = r"E:\OPENBEARD\vv_adore\ob_timehistory_irc1.csv"  # fixed-kernel rich CSV
AD     = r"E:\OPENBEARD\AdoreRuns\Ball_mode0"
OUT    = r"E:\OPENBEARD\vv_adore\ob_figs"
os.makedirs(OUT, exist_ok=True)

NUM = re.compile(r"[-+]?\d*\.\d+[eE][-+]?\d+|[-+]?\d+\.\d+|[-+]?\d+[eE][-+]?\d+|[-+]?\d+")
def parse_sol(path):
    lines = open(path).read().splitlines()
    nvars = int(NUM.findall(lines[2])[0])
    toks = []
    for ln in lines[4:]:
        toks += NUM.findall(ln)
    rec = 5 + nvars; nrec = len(toks)//rec
    revs = np.array([float(toks[r*rec+1]) for r in range(nrec)])
    data = np.array([[float(x) for x in toks[r*rec+5:r*rec+5+nvars]] for r in range(nrec)])
    return revs, data

rows = list(csv.reader(open(OB_CSV)))
hdr = rows[0]; arr = np.array([[float(x) for x in r] for r in rows[1:]])
raw = {h: arr[:, i] for i, h in enumerate(hdr)}
# remap rich (irc) schema -> names used below; derive spin/roll (DEF-B) from spin components
_th = np.deg2rad(raw["psi_deg"]); _wr = raw["wz"]*np.cos(_th) - raw["wy"]*np.sin(_th); _wx = raw["wx"]
def _sr(ad):
    a = np.deg2rad(ad); return np.abs((_wx*np.sin(a)+_wr*np.cos(a))/(_wx*np.cos(a)-_wr*np.sin(a)+1e-12))
ob = {"rev": raw["rev"], "cage_ratio": raw["cage_ratio"], "power_loss_W": raw["power_loss_W"],
      "Qo_N": raw["Qo_N"], "Qi_N": raw["Qi_N"], "alpha_o_deg": raw["ao_deg"], "alpha_i_deg": raw["ai_deg"],
      "spinroll_i": _sr(raw["ai_deg"]), "spinroll_o": _sr(raw["ao_deg"]),
      "radial_acc": raw["ar_ms2"], "axial_acc": raw["ax_ms2"]}

r1, d1 = parse_sol(os.path.join(AD, "SOL1"))   # ball #1
r7, d7 = parse_sol(os.path.join(AD, "SOL7"))   # performance
r2, d2 = parse_sol(os.path.join(AD, "SOL2"))   # cage

# ---- (1) OpenTBEAD-only highlights ----
xb = ob["rev"]
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
ax[0,0].plot(xb, ob["cage_ratio"], color="tab:red");  ax[0,0].set_title("Cage angular-velocity ratio [-]")
ax[0,1].plot(xb, ob["power_loss_W"], color="tab:blue"); ax[0,1].set_title("Total power loss [W]")
ax[0,2].plot(xb, ob["Qo_N"], label="outer"); ax[0,2].plot(xb, ob["Qi_N"], label="inner"); ax[0,2].set_title("Ball/race contact load [N]"); ax[0,2].legend(fontsize=8)
ax[1,0].plot(xb, ob["alpha_o_deg"], label="outer"); ax[1,0].plot(xb, ob["alpha_i_deg"], label="inner"); ax[1,0].set_title("Ball/race contact angle [deg]"); ax[1,0].legend(fontsize=8)
ax[1,1].plot(xb, ob["spinroll_i"], label="inner"); ax[1,1].plot(xb, ob["spinroll_o"], label="outer"); ax[1,1].set_title("Ball/race spin-to-roll ratio [-]"); ax[1,1].legend(fontsize=8)
ax[1,2].plot(xb, ob["radial_acc"], label="radial"); ax[1,2].plot(xb, ob["axial_acc"], label="axial"); ax[1,2].set_title("Ball radial/axial acceleration [m/s2]"); ax[1,2].legend(fontsize=8)
for a in ax.ravel(): a.set_xlabel("revolutions", fontsize=8); a.grid(alpha=0.3); a.tick_params(labelsize=7)
fig.suptitle("OpenTBEAD (our own program): ball-bearing time histories - full 6-DOF, ADORE mode=0 equivalent", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "OB_highlights.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

# ---- (2) ADORE vs OpenTBEAD overlay ----
def ov(a, yb, xa, ya, ttl):
    a.plot(xa, ya, color="tab:gray", lw=1.1, label="ADORE")
    a.plot(xb, yb, color="tab:red", lw=1.0, alpha=0.85, label="OpenTBEAD")
    a.set_title(ttl); a.grid(alpha=0.3); a.set_xlabel("revolutions", fontsize=8); a.tick_params(labelsize=7); a.legend(fontsize=8)
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
ov(ax[0,0], ob["Qo_N"], r1, d1[:,15], "Contact load OUTER [N]")
ov(ax[0,1], ob["Qi_N"], r1, d1[:,16], "Contact load INNER [N]")
ov(ax[0,2], ob["power_loss_W"], r7, d7[:,0], "Total power loss [W]")
ax[0,2].set_ylim(0, 8000)
ax[0,2].annotate("ADORE startup spike -> 67.5 kW (clipped)", (0.04, 0.92), xycoords="axes fraction", fontsize=7, color="dimgray")
ov(ax[1,0], ob["alpha_o_deg"], r1, d1[:,17], "Contact angle OUTER [deg]")
ov(ax[1,1], ob["alpha_i_deg"], r1, d1[:,18], "Contact angle INNER [deg]")
ov(ax[1,2], ob["spinroll_i"], r1, d1[:,20], "Spin/roll INNER [-]")
fig.suptitle("ADORE (gray) vs OpenTBEAD (red): ball #1, same bearing & operating point (20000 rpm, Fa=4500 N, Fr=2000 N)", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "OB_vs_ADORE.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

print("wrote figures to", OUT)
rng = lambda v: (np.min(v), np.max(v))
print("Q_o  OB %.0f..%.0f | AD %.0f..%.0f" % (*rng(ob["Qo_N"]), *rng(d1[:,15])))
print("Q_i  OB %.0f..%.0f | AD %.0f..%.0f" % (*rng(ob["Qi_N"]), *rng(d1[:,16])))
print("a_o  OB %.2f..%.2f | AD %.2f..%.2f" % (*rng(ob["alpha_o_deg"]), *rng(d1[:,17])))
print("a_i  OB %.2f..%.2f | AD %.2f..%.2f" % (*rng(ob["alpha_i_deg"]), *rng(d1[:,18])))
print("sr_i OB %.3f..%.3f | AD %.3f..%.3f" % (*rng(ob["spinroll_i"]), *rng(d1[:,20])))
print("pow  OB %.0f..%.0f | AD %.0f..%.0f" % (*rng(ob["power_loss_W"]), *rng(d7[:,0])))
print("cage OB mean %.4f | AD mean %.4f" % (np.mean(ob["cage_ratio"]), np.mean(d2[:,21]/20000.0)))
