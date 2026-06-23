# Per-contact rolling-traction diagnostic for ball #1: dump M_tr, slip(creep),
# entrainment, SRR, traction coeff kappa, film, spin/rolling-resistance moments.
# Goal: see which contact's kappa(creep) pins the ball roll speed (race control).
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include(joinpath(@__DIR__, "adore_case.jl"))
using Printf, Statistics, ComponentArrays
OpenTBEAD.refresh_runtime_flags!()

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
config=adore_config(t_end=13e-3, n_out=400, drag_mult=0.0)
res = run_simulation(geom,mat,lub,trac,cage,config)
nt=length(res.t); s=res.scales; p=res.params; Z=geom.n_balls
rev = res.t .* (20000.0/60); jb=1; EL=s.Q*s.L

cols=Dict(k=>zeros(nt) for k in (:Qi,:Qo,:Ftri,:Ftro,:Mtri,:Mtro,:Mspi,:Mspo,:Mrri,:Mrro,
    :uroll_i,:uroll_o,:uent_i,:uent_o,:ki,:ko,:hi,:ho))
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...)
    tstar=OpenTBEAD.nondim_time(s,res.t[k])
    ctx=OpenTBEAD.build_kinematic_context(u,p,tstar)
    bp=u.ball[jb].pos; bv=u.ball[jb].vel
    r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u,jb,Z),jb)
    cols[:Qi][k]=r.Q_i_dim; cols[:Qo][k]=r.Q_o_dim
    cols[:Ftri][k]=r.F_trac_i_dim; cols[:Ftro][k]=r.F_trac_o_dim
    cols[:Mtri][k]=r.M_tr_i_ax*EL; cols[:Mtro][k]=r.M_tr_o_ax*EL
    cols[:Mspi][k]=r.M_sp_i_ax*EL; cols[:Mspo][k]=r.M_sp_o_ax*EL
    cols[:Mrri][k]=r.M_roll_i*EL;  cols[:Mrro][k]=r.M_roll_o*EL
    cols[:uroll_i][k]=r.u_roll_i_dim; cols[:uroll_o][k]=r.u_roll_o_dim
    cols[:uent_i][k]=r.u_entrain_i_dim; cols[:uent_o][k]=r.u_entrain_o_dim
    cols[:ki][k]=r.F_trac_i_dim/max(r.Q_i_dim,1e-9); cols[:ko][k]=r.F_trac_o_dim/max(r.Q_o_dim,1e-9)
    cols[:hi][k]=r.h_film_i_dim; cols[:ho][k]=r.h_film_o_dim
end
SRRi = cols[:uroll_i]./cols[:uent_i]; SRRo = cols[:uroll_o]./cols[:uent_o]

hdr=["rev","Qi","Qo","Ftri","Ftro","Mtri","Mtro","Mspi","Mspo","Mrri","Mrro",
     "uroll_i","uroll_o","uent_i","uent_o","SRRi","SRRo","ki","ko","hi","ho"]
out=joinpath(@__DIR__,"traction_diag.csv")
open(out,"w") do io
    println(io,join(hdr,","))
    for k in 1:nt
        println(io,join((rev[k],cols[:Qi][k],cols[:Qo][k],cols[:Ftri][k],cols[:Ftro][k],
            cols[:Mtri][k],cols[:Mtro][k],cols[:Mspi][k],cols[:Mspo][k],cols[:Mrri][k],cols[:Mrro][k],
            cols[:uroll_i][k],cols[:uroll_o][k],cols[:uent_i][k],cols[:uent_o][k],SRRi[k],SRRo[k],
            cols[:ki][k],cols[:ko][k],cols[:hi][k],cols[:ho][k]),","))
    end
end

m = rev .> 3.0; mn(v)=mean(v[m])
@printf("\n=== STEADY (rev>3) ball#1 per-contact ===\n")
@printf("                 INNER        OUTER\n")
@printf("Q [N]          %8.1f     %8.1f\n", mn(cols[:Qi]), mn(cols[:Qo]))
@printf("slip u_roll[m/s]%8.4f     %8.4f   <- rolling creep (0 = pure rolling = controlling)\n", mn(cols[:uroll_i]), mn(cols[:uroll_o]))
@printf("entrain u_e[m/s]%8.3f     %8.3f\n", mn(cols[:uent_i]), mn(cols[:uent_o]))
@printf("SRR = u_roll/u_e%8.4f     %8.4f\n", mn(SRRi), mn(SRRo))
@printf("kappa=Ftr/Q     %8.4f     %8.4f\n", mn(cols[:ki]), mn(cols[:ko]))
@printf("F_tr_tan [N]    %8.2f     %8.2f\n", mn(cols[:Ftri]), mn(cols[:Ftro]))
@printf("M_tr_ax [N.m]   %8.4f     %8.4f   <- rolling traction moment (drives/brakes spin)\n", mn(cols[:Mtri]), mn(cols[:Mtro]))
@printf("M_spin_ax[N.m]  %8.4f     %8.4f\n", mn(cols[:Mspi]), mn(cols[:Mspo]))
@printf("M_roll_ax[N.m]  %8.4f     %8.4f\n", mn(cols[:Mrri]), mn(cols[:Mrro]))
@printf("h_film [nm]     %8.1f     %8.1f\n", mn(cols[:hi])*1e9, mn(cols[:ho])*1e9)
@printf("\nNet axial spin moment (should ~0 at steady): %.4e N.m\n",
        mn(cols[:Mtri])+mn(cols[:Mtro])+mn(cols[:Mspi])+mn(cols[:Mspo])+mn(cols[:Mrri])+mn(cols[:Mrro]))
println("wrote ", out)
