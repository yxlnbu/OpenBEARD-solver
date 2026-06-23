import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=list(csv.reader(open(r"E:\OPENBEARD\vv_adore\emergence_test.csv")))
data=np.array([[float(x) for x in r] for r in rows[1:]])
factors=sorted(set(data[:,0]))
fig,ax=plt.subplots(figsize=(11,6.5))
cmap=plt.cm.viridis(np.linspace(0,0.92,len(factors)))
for f,c in zip(factors,cmap):
    m=data[:,0]==f; rev=data[m,1]; w=data[m,2]
    order=np.argsort(rev); rev,w=rev[order],w[order]
    ax.plot(rev,w,color=c,lw=1.4,label=f"IC x{f:.2f}  (start {w[0]:.0f} rpm)")
ax.axhspan(76800,78200,color="green",alpha=0.10)
ax.axhline(77389,color="green",ls="--",lw=1,label="outer-control kin. 77389")
ax.axhline(69436,color="tab:blue",ls="--",lw=1,label="inner-control kin. 69436")
ax.axhline(76581,color="k",ls=":",lw=1.3,label="ADORE steady 76581")
ax.set_xlabel("revolutions"); ax.set_ylabel("ball #1 spin |omega| [rpm]")
ax.set_title("Race-control EMERGENCE test: ball spin converges to ONE outer-control steady\nvalue regardless of initial spin (warm-start scaled +/-12%) -> control is computed, not assumed")
ax.legend(fontsize=8, loc="center right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(r"E:\OPENBEARD\vv_adore\ob_figs\emergence_test.png",dpi=120,bbox_inches="tight")
print("wrote emergence_test.png")
sp=[]
for f in factors:
    m=(data[:,0]==f)&(data[:,1]>3.0); w=data[m,2]; sp.append(np.mean(w))
    mall=data[:,0]==f
    print("IC x%.2f: start %.0f -> steady %.0f rpm" % (f, data[mall][np.argmin(data[mall][:,1])][2], np.mean(w)))
print("steady spread across all ICs: %.0f..%.0f rpm  (max-min = %.0f rpm, %.2f%%)" %
      (min(sp), max(sp), max(sp)-min(sp), 100*(max(sp)-min(sp))/np.mean(sp)))
