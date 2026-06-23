import os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
VV=r"E:\OPENBEARD\vv_adore"
rows=list(csv.reader(open(os.path.join(VV,"traction_diag.csv")))); h=rows[0]
a=np.array([[float(x) for x in r] for r in rows[1:]]); d={k:a[:,i] for i,k in enumerate(h)}
x=d["rev"]
fig,ax=plt.subplots(2,3,figsize=(17,9))
ax[0,0].plot(x,d["Mtri"],label="inner M_tr_ax"); ax[0,0].plot(x,d["Mtro"],label="outer M_tr_ax")
ax[0,0].set_title("Rolling traction moment [N.m]"); ax[0,0].legend(fontsize=8)
net=d["Mtri"]+d["Mtro"]+d["Mspi"]+d["Mspo"]+d["Mrri"]+d["Mrro"]
for k,l in [("Mtri","tr_i"),("Mtro","tr_o"),("Mspi","sp_i"),("Mspo","sp_o"),("Mrri","rr_i"),("Mrro","rr_o")]:
    ax[0,1].plot(x,d[k],lw=0.9,label=l)
ax[0,1].plot(x,net,"k--",lw=1.2,label="NET"); ax[0,1].set_title("All axial spin moments [N.m]"); ax[0,1].legend(fontsize=7,ncol=2)
ax[0,2].plot(x,d["SRRi"],label="inner SRR"); ax[0,2].plot(x,d["SRRo"],label="outer SRR")
ax[0,2].axhline(0,color="gray",lw=0.6); ax[0,2].set_title("Slide-to-roll ratio = creep (0=pure roll=controlling)"); ax[0,2].legend(fontsize=8)
ax[1,0].plot(x,d["ki"],label="inner kappa"); ax[1,0].plot(x,d["ko"],label="outer kappa")
ax[1,0].set_title("Traction coeff kappa = F_tr/Q"); ax[1,0].legend(fontsize=8)
m=x>3.0
ax[1,1].scatter(d["SRRi"][m],d["ki"][m],s=8,label="inner",color="tab:blue")
ax[1,1].scatter(d["SRRo"][m],d["ko"][m],s=8,label="outer",color="tab:orange")
ax[1,1].axvline(0,color="gray",lw=0.6); ax[1,1].set_title("Operating point on traction curve: kappa vs SRR"); ax[1,1].set_xlabel("SRR (creep)"); ax[1,1].legend(fontsize=8)
ax[1,2].plot(x,d["uent_i"],label="entrain inner"); ax[1,2].plot(x,d["uent_o"],label="entrain outer")
ax[1,2].plot(x,d["uroll_i"],"--",label="slip inner"); ax[1,2].plot(x,d["uroll_o"],"--",label="slip outer")
ax[1,2].set_title("Entrainment & slip velocities [m/s]"); ax[1,2].legend(fontsize=8)
for r_ in ax.ravel(): r_.set_xlabel("revolutions",fontsize=8); r_.grid(alpha=0.3); r_.tick_params(labelsize=7)
fig.suptitle("OpenTBEAD ball #1 per-contact traction diagnostic (why the ball relaxes to inner-race control)",fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(VV,"ob_figs","traction_diag.png"),dpi=120,bbox_inches="tight"); plt.close(fig)
print("wrote traction_diag.png")
