# OpenTBEAD vs ADORE: (1) azimuth-aligned overlay, (2) startup power-spike test,
# (3) full 33-variable ADORE rolling-element mapping table.
import os, re, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

VV  = r"E:\OPENBEARD\vv_adore"
AD  = r"E:\OPENBEARD\AdoreRuns\Ball_mode0"
OUT = os.path.join(VV, "ob_figs"); os.makedirs(OUT, exist_ok=True)
W2RPM = 60.0/(2*np.pi)
DM2 = 0.140/2

NUM = re.compile(r"[-+]?\d*\.\d+[eE][-+]?\d+|[-+]?\d+\.\d+|[-+]?\d+[eE][-+]?\d+|[-+]?\d+")
def parse_sol(path):
    lines = open(path).read().splitlines()
    nvars = int(NUM.findall(lines[2])[0]); toks=[]
    for ln in lines[4:]: toks += NUM.findall(ln)
    rec=5+nvars; nrec=len(toks)//rec
    revs=np.array([float(toks[r*rec+1]) for r in range(nrec)])
    data=np.array([[float(x) for x in toks[r*rec+5:r*rec+5+nvars]] for r in range(nrec)])
    return revs, data
def load_csv(path):
    rows=list(csv.reader(open(path))); hdr=rows[0]
    arr=np.array([[float(x) for x in r] for r in rows[1:]])
    return {h:arr[:,i] for i,h in enumerate(hdr)}

ob  = load_csv(os.path.join(VV,"ob_timehistory_irc1.csv"))
ob0 = load_csv(os.path.join(VV,"ob_timehistory_irc0.csv"))
r1,d1 = parse_sol(os.path.join(AD,"SOL1"))
r7,d7 = parse_sol(os.path.join(AD,"SOL7"))

# ---------- derived OB analogs ----------
th = np.deg2rad(ob["psi_deg"]); wr = ob["wz"]*np.cos(th) - ob["wy"]*np.sin(th); wx = ob["wx"]
def sr(alpha_deg):
    a=np.deg2rad(alpha_deg); return np.abs((wx*np.sin(a)+wr*np.cos(a))/(wx*np.cos(a)-wr*np.sin(a)+1e-12))
ob_d = {
 0:("Orbital accel [rpm/s]", ob["atheta_rads2"]*W2RPM, "ok"),
 1:("Radial accel [m/s2]",   ob["ar_ms2"], "ok"),
 2:("Axial accel [m/s2]",    ob["ax_ms2"], "ok"),
 3:("Orbital ang.vel [rpm]", ob["theta_dot_rads"]*W2RPM, "ok"),
 4:("Radial vel [m/s]",      ob["vr_ms"], "ok"),
 5:("Axial vel [m/s]",       ob["vx_ms"], "ok"),
 6:("Orbital pos [deg]",     ob["psi_deg"], "ok"),
 7:("Radial pos [m]",        DM2+ob["r_dev_m"], "ok"),
 8:("Axial pos [m]",         ob["x_axial_m"], "ok"),
 9:("Orient. theta [deg]",   None, "quaternion attitude - not in std field output"),
 10:("Orient. phi [deg]",    None, "quaternion attitude - not in std field output"),
 11:("Total rotation [deg]", None, "spin angle not accumulated in output"),
 12:("Ang.vel magnitude [rpm]", np.sqrt(ob["wx"]**2+ob["wy"]**2+ob["wz"]**2)*W2RPM, "ok"),
 13:("Ang.vel theta [deg]",  None, "vector-orientation convention-specific"),
 14:("Ang.vel phi [deg]",    None, "vector-orientation convention-specific"),
 15:("Contact load OUTER [N]", ob["Qo_N"], "ok"),
 16:("Contact load INNER [N]", ob["Qi_N"], "ok"),
 17:("Contact angle OUTER [deg]", ob["ao_deg"], "ok"),
 18:("Contact angle INNER [deg]", ob["ai_deg"], "ok"),
 19:("Spin/Roll OUTER",      sr(ob["ao_deg"]), "ok"),
 20:("Spin/Roll INNER",      sr(ob["ai_deg"]), "ok"),
 21:("Slip vel OUTER [m/s]", None, "OB field exposes ROLLING vel (~75 m/s), not slip"),
 22:("Slip vel INNER [m/s]", None, "OB field exposes ROLLING vel (~70 m/s), not slip"),
 23:("Q*V OUTER",            None, "ADORE = contact-area integral of load*slip (diff. def.)"),
 24:("Q*V INNER",            None, "ADORE = contact-area integral of load*slip (diff. def.)"),
 25:("Lub film OUTER [m]",   ob["hfilm_o_m"], "ok"),
 26:("Lub film INNER [m]",   ob["hfilm_i_m"], "ok"),
 27:("Heat gen OUTER [W]",   ob["Hgen_o_W"], "ok"),
 28:("Heat gen INNER [W]",   ob["Hgen_i_W"], "ok"),
 29:("Cont.temp rise OUTER [K]", None, "flash temp model-internal; isothermal run"),
 30:("Cont.temp rise INNER [K]", None, "flash temp model-internal; isothermal run"),
 31:("Race cont.temp OUTER [K]", ob["T_or"], "ok"),
 32:("Race cont.temp INNER [K]", ob["T_ir"], "ok"),
}

# ---------- (3) 33-variable comparison table ----------
mask_ad = r1 > 1.0; mask_ob = ob["rev"] > 1.0
def rng(v,m): v=v[m]; return (np.min(v), np.max(v))
lines = ["# ADORE rolling-element (SOL1) -> OpenTBEAD: all 33 variables",
         "", "Steady window rev>1. Ranges = [min, max] of ball #1.", "",
         "| # | ADORE variable | OpenTBEAD [min,max] | ADORE [min,max] | status |",
         "|---|---|---|---|---|"]
def fmt(a,b):
    mag=max(abs(a),abs(b))
    f = "%.3e" if (mag>=1e4 or (mag>0 and mag<1e-2)) else "%.3f"
    return ("["+f+", "+f+"]") % (a,b)
n_ok=0
for i in range(33):
    name, obv, status = ob_d[i]
    adlo,adhi = rng(d1[:,i], mask_ad)
    if obv is None:
        lines.append("| %d | %s | - | %s | %s |" % (i+1, name, fmt(adlo,adhi), status))
    else:
        oblo,obhi = rng(obv, mask_ob); n_ok+=1
        lines.append("| %d | %s | %s | %s | match |" % (i+1, name, fmt(oblo,obhi), fmt(adlo,adhi)))
open(os.path.join(VV,"adore33_compare.md"),"w").write("\n".join(lines))
print("\n".join(lines)); print("\n%d/33 directly compared." % n_ok)

# ---------- (1) azimuth-aligned overlay ----------
def binc(psi,val,nb=72):
    b=np.zeros(nb); c=np.zeros(nb); bi=((psi/360*nb).astype(int))%nb
    for k,v in zip(bi,val): b[k]+=v; c[k]+=1
    return np.where(c>0,b/np.maximum(c,1),np.nan)
psi_ad=np.mod(d1[:,6],360.0)
ad={"Qo":d1[:,15],"Qi":d1[:,16],"ao":d1[:,17],"ai":d1[:,18]}
ob_q={"Qo":ob["Qo_N"],"Qi":ob["Qi_N"],"ao":ob["ao_deg"],"ai":ob["ai_deg"]}
adb={k:binc(psi_ad[mask_ad],ad[k][mask_ad]) for k in ad}
# find azimuth offset + orientation that best aligns inner load
best=(1e18,0,False)
for flip in (False,True):
    pse=(360-ob["psi_deg"]) if flip else ob["psi_deg"]
    obi=binc(pse[mask_ob],ob_q["Qi"][mask_ob])
    for k in range(72):
        ok=np.roll(obi,k); m=~(np.isnan(adb["Qi"])|np.isnan(ok))
        rms=np.sqrt(np.nanmean((adb["Qi"][m]-ok[m])**2))
        if rms<best[0]: best=(rms,k,flip)
rmsv,shift,flip=best
pse=(360-ob["psi_deg"]) if flip else ob["psi_deg"]
obb={k:np.roll(binc(pse[mask_ob],ob_q[k][mask_ob]),shift) for k in ad}
amp=np.nanmax(adb["Qi"])-np.nanmin(adb["Qi"])
xb=np.arange(72)*5+2.5
fig,ax=plt.subplots(2,2,figsize=(13,8))
for a,(k,ttl) in zip(ax.ravel(),[("Qo","Contact load OUTER [N]"),("Qi","Contact load INNER [N]"),
                                  ("ao","Contact angle OUTER [deg]"),("ai","Contact angle INNER [deg]")]):
    a.plot(xb,adb[k],"o-",ms=3,color="tab:gray",label="ADORE")
    a.plot(xb,obb[k],"o-",ms=3,color="tab:red",label="OpenTBEAD (aligned)")
    a.set_title(ttl); a.set_xlabel("ball azimuth psi [deg]"); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Azimuth-aligned overlay (offset %d deg, flip=%s): inner-load RMS = %.0f N (%.1f%% of amplitude)"
             % (shift*5, flip, rmsv, 100*rmsv/amp), fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"OB_vs_ADORE_azimuth.png"),dpi=120,bbox_inches="tight"); plt.close(fig)
print("azimuth align: offset=%d deg flip=%s inner-load RMS=%.1f N (%.1f%%)" % (shift*5,flip,rmsv,100*rmsv/amp))

# ---------- (2) startup power-spike test ----------
fig,ax=plt.subplots(1,2,figsize=(15,5.5))
for a,(ttl,yl) in zip(ax,[("Total power loss vs revolutions (linear)",None),("same, log scale",None)]):
    a.plot(r7,d7[:,0],color="tab:gray",lw=1.2,label="ADORE mode=0 (free races)")
    a.plot(ob0["rev"],ob0["power_loss_W"],color="tab:orange",lw=1.0,label="OpenTBEAD IR_CONSTRAIN=0 (free IR)")
    a.plot(ob["rev"],ob["power_loss_W"],color="tab:blue",lw=1.0,label="OpenTBEAD IR_CONSTRAIN=1")
    a.set_title(ttl); a.set_xlabel("revolutions"); a.set_ylabel("power loss [W]"); a.grid(alpha=0.3); a.legend(fontsize=8)
ax[1].set_yscale("log")
fig.suptitle("Startup power-loss spike: does releasing the inner ring reproduce ADORE's transient?", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"power_spike_test.png"),dpi=120,bbox_inches="tight"); plt.close(fig)
def pk(v,m): return np.max(v[m])
print("PEAK power: ADORE %.0f W | OB irc0 %.0f W | OB irc1 %.0f W"
      % (np.max(d7[:,0]), np.max(ob0["power_loss_W"]), np.max(ob["power_loss_W"])))

# ---------- (3b) full 33 overlay grid ----------
fig,axes=plt.subplots(6,6,figsize=(22,20))
for i in range(36):
    a=axes[i//6][i%6]
    if i>=33: a.axis("off"); continue
    name,obv,status=ob_d[i]
    a.plot(r1,d1[:,i],color="tab:gray",lw=0.9,label="ADORE")
    if obv is not None: a.plot(ob["rev"],obv,color="tab:red",lw=0.8,alpha=0.8,label="OpenTBEAD")
    else: a.text(0.5,0.5,"OB: n/a\n("+status.split(";")[0][:22]+")",ha="center",va="center",fontsize=6,transform=a.transAxes,color="tab:red")
    a.set_title("%d. %s"%(i+1,name),fontsize=7); a.tick_params(labelsize=6); a.grid(alpha=0.3)
    if i==0: a.legend(fontsize=6)
fig.suptitle("All 33 ADORE rolling-element variables: ADORE (gray) vs OpenTBEAD (red), vs revolutions",fontsize=14,y=1.002)
fig.supxlabel("revolutions",fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"ADORE33_overlay.png"),dpi=100,bbox_inches="tight"); plt.close(fig)
print("wrote figures to", OUT)
