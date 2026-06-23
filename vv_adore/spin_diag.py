# Diagnose the ~10% ball-spin-magnitude gap: trace |omega|(rev) and compare to
# the inner- vs outer-race-control kinematic limits.
import os, re, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

VV = r"E:\OPENBEARD\vv_adore"; AD = r"E:\OPENBEARD\AdoreRuns\Ball_mode0"
W2RPM = 60.0/(2*np.pi)
def load_csv(p):
    rows=list(csv.reader(open(p))); h=rows[0]; a=np.array([[float(x) for x in r] for r in rows[1:]])
    return {k:a[:,i] for i,k in enumerate(h)}
NUM=re.compile(r"[-+]?\d*\.\d+[eE][-+]?\d+|[-+]?\d+\.\d+|[-+]?\d+[eE][-+]?\d+|[-+]?\d+")
def parse_sol(p):
    L=open(p).read().splitlines(); nv=int(NUM.findall(L[2])[0]); t=[]
    for ln in L[4:]: t+=NUM.findall(ln)
    rc=5+nv; nr=len(t)//rc
    rev=np.array([float(t[r*rc+1]) for r in range(nr)])
    d=np.array([[float(x) for x in t[r*rc+5:r*rc+5+nv]] for r in range(nr)])
    return rev,d

ob=load_csv(os.path.join(VV,"ob_timehistory_irc1.csv"))
rev=ob["rev"]; wmag=np.sqrt(ob["wx"]**2+ob["wy"]**2+ob["wz"]**2)*W2RPM
r1,d1=parse_sol(os.path.join(AD,"SOL1"))
ad_wmag=d1[:,12]   # ADORE ang.vel magnitude [rpm]
ad_orb =d1[:,3]    # ADORE orbital ang vel [rpm]

# --- kinematic race-control limits (geometry of the case) ---
D=19.05e-3; dm=0.140; rb=D/2
omega_i=20000/60*2*np.pi
# use mean contact angles & cage speed from the OB steady window
m=rev>1.0
ai=np.deg2rad(np.mean(ob["ai_deg"][m])); ao=np.deg2rad(np.mean(ob["ao_deg"][m]))
omega_m=np.mean(ob["theta_dot_rads"][m])      # orbital (cage) rate rad/s
Ri=(dm-D*np.cos(ai))/2; Ro=(dm+D*np.cos(ao))/2
v_i=abs(omega_i-omega_m)*Ri; v_o=abs(0-omega_m)*Ro
spin_inner=v_i/rb*W2RPM      # pure roll at inner contact
spin_outer=v_o/rb*W2RPM      # pure roll at outer contact
print("mean alpha_i=%.2f deg  alpha_o=%.2f deg  omega_m=%.1f rad/s (%.0f rpm)"%(np.degrees(ai),np.degrees(ao),omega_m,omega_m*W2RPM))
print("Ri=%.5f m  Ro=%.5f m   v_rel_i=%.2f m/s  v_rel_o=%.2f m/s"%(Ri,Ro,v_i,v_o))
print("kinematic ball-spin limits:  INNER-control=%.0f rpm   OUTER-control=%.0f rpm"%(spin_inner,spin_outer))
print("OpenTBEAD |omega|: IC(rev~0)=%.0f  steady(rev>1 mean)=%.0f rpm"%(wmag[0],np.mean(wmag[m])))
print("ADORE     |omega|: IC=%.0f  steady=%.0f rpm"%(ad_wmag[0],np.mean(ad_wmag[r1>1.0])))
print("ratio OB/ADORE steady = %.3f"%(np.mean(wmag[m])/np.mean(ad_wmag[r1>1.0])))

fig,ax=plt.subplots(1,2,figsize=(15,5.5))
ax[0].plot(rev,wmag,color="tab:red",label="OpenTBEAD |omega|")
ax[0].plot(r1,ad_wmag,color="tab:gray",label="ADORE |omega|")
ax[0].axhline(spin_inner,ls="--",color="tab:blue",lw=1,label="kin. INNER-control %.0f"%spin_inner)
ax[0].axhline(spin_outer,ls="--",color="tab:green",lw=1,label="kin. OUTER-control %.0f"%spin_outer)
ax[0].set_title("Ball spin magnitude [rpm]"); ax[0].set_xlabel("revolutions"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
# components
ax[1].plot(rev,ob["wx"],label="omega_x"); ax[1].plot(rev,ob["wy"],label="omega_y"); ax[1].plot(rev,ob["wz"],label="omega_z")
ax[1].set_title("OpenTBEAD ball spin components [rad/s]"); ax[1].set_xlabel("revolutions"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.suptitle("Ball-spin diagnosis: OpenTBEAD vs ADORE vs race-control kinematic limits",fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(VV,"ob_figs","spin_diag.png"),dpi=120,bbox_inches="tight"); plt.close(fig)
print("wrote spin_diag.png")
