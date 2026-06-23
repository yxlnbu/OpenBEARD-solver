# Longer head-to-head (~12.6 rev): ADORE mode=1 (constrained, big steps, 1000-step
# eval cap) vs OpenTBEAD full dynamics (fixed kernel). Focus = secular drift.
import os, re, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
AD = r"E:\OPENBEARD\AdoreRuns\Ball_mode1_long"
OB_CSV = r"E:\OPENBEARD\vv_adore\ob_timehistory_irc1.csv"
OUT = r"E:\OPENBEARD\vv_adore\ob_figs\long_compare.png"
W2RPM = 60.0/(2*np.pi)
NUM = re.compile(r"[-+]?\d*\.\d+[eE][-+]?\d+|[-+]?\d+\.\d+|[-+]?\d+[eE][-+]?\d+|[-+]?\d+")
def parse_sol(p):
    L=open(p).read().splitlines(); nv=int(NUM.findall(L[2])[0]); t=[]
    for ln in L[4:]: t+=NUM.findall(ln)
    rc=5+nv; nr=len(t)//rc
    rev=np.array([float(t[r*rc+1]) for r in range(nr)])
    d=np.array([[float(x) for x in t[r*rc+5:r*rc+5+nv]] for r in range(nr)])
    return rev,d
def load_csv(p):
    rows=list(csv.reader(open(p))); h=rows[0]; a=np.array([[float(x) for x in r] for r in rows[1:]])
    return {k:a[:,i] for i,k in enumerate(h)}

r1,d1=parse_sol(os.path.join(AD,"SOL1"))
r2,d2=parse_sol(os.path.join(AD,"SOL2"))
r7,d7=parse_sol(os.path.join(AD,"SOL7"))
ob=load_csv(OB_CSV)
xb=ob["rev"]
th=np.deg2rad(ob["psi_deg"]); wr=ob["wz"]*np.cos(th)-ob["wy"]*np.sin(th); wx=ob["wx"]
sr_i=np.abs((wx*np.sin(np.deg2rad(ob["ai_deg"]))+wr*np.cos(np.deg2rad(ob["ai_deg"])))/(wx*np.cos(np.deg2rad(ob["ai_deg"]))-wr*np.sin(np.deg2rad(ob["ai_deg"]))+1e-12))
ob_wmag=np.sqrt(ob["wx"]**2+ob["wy"]**2+ob["wz"]**2)*W2RPM
ad_cage=d2[:,21]/20000.0

fig,ax=plt.subplots(2,3,figsize=(17,9))
def ov(a,xa,ya,yb,ttl,obx=xb):
    a.plot(xa,ya,color="tab:gray",lw=1.1,label="ADORE mode=1"); a.plot(obx,yb,color="tab:red",lw=0.9,alpha=0.85,label="OpenTBEAD")
    a.set_title(ttl); a.grid(alpha=0.3); a.set_xlabel("revolutions",fontsize=8); a.tick_params(labelsize=7); a.legend(fontsize=8)
ov(ax[0,0],r2,ad_cage,ob["cage_ratio"],"Cage angular-velocity ratio [-]")
ov(ax[0,1],r1,d1[:,12],ob_wmag,"Ball spin |omega| [rpm]")
ov(ax[0,2],r7,d7[:,0],ob["power_loss_W"],"Total power loss [W]"); ax[0,2].set_ylim(0,8000)
ov(ax[1,0],r1,d1[:,15],ob["Qo_N"],"Contact load OUTER [N]")
ov(ax[1,1],r1,d1[:,17],ob["ao_deg"],"Contact angle OUTER [deg]")
ov(ax[1,2],r1,d1[:,20],sr_i,"Spin/roll INNER [-]")
fig.suptitle("Longer head-to-head ~12.6 rev: ADORE mode=1 (eval cap, constrained) vs OpenTBEAD full dynamics (fixed kernel)",fontsize=12)
fig.tight_layout(); fig.savefig(OUT,dpi=120,bbox_inches="tight"); plt.close(fig)
print("wrote",OUT)
# secular drift check: compare means over first vs last third
def thirds(x,y,xa=None):
    xx=xa if xa is not None else xb
    a=y[xx<4.2]; b=y[xx>8.4]; return np.mean(a),np.mean(b)
print("ADORE rev span 0..%.2f ; OB rev span 0..%.2f"%(r1[-1],xb[-1]))
for nm,xa,ya,yb,obx in [("cage",r2,ad_cage,ob["cage_ratio"],xb),("|w|rpm",r1,d1[:,12],ob_wmag,xb),
                        ("Q_o N",r1,d1[:,15],ob["Qo_N"],xb),("a_o deg",r1,d1[:,17],ob["ao_deg"],xb),
                        ("sr_i",r1,d1[:,20],sr_i,xb)]:
    ad0,ad1=thirds(xa,ya,xa); o0,o1=thirds(obx,yb,obx)
    print("%-8s ADORE %.3f->%.3f (drift %+.3f) | OB %.3f->%.3f (drift %+.3f)"%(nm,ad0,ad1,ad1-ad0,o0,o1,o1-o0))
