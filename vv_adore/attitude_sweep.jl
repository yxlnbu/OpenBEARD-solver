# Sweep the experimental ball-attitude knobs vs ADORE Mode0 (inner s/r ~0.44, no overshoot).
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage(); Z=geom.n_balls

function run_cfg(label; damp=0.0, scale=1.0, t_end=6e-3)
    ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
    ENV["OPENTBEAD_BALL_ATTITUDE_DAMP"]=string(damp)
    ENV["OPENTBEAD_BALL_SPIN_MOMENT_SCALE"]=string(scale)
    OpenTBEAD.refresh_runtime_flags!()
    res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=t_end,n_out=120))
    nt=length(res.t); s=res.scales; p=res.params
    sri_mean=zeros(nt)
    for k in 1:nt
        u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
        acc=0.0
        for j in 1:Z
            b=u.ball[j].pos; v=u.ball[j].vel
            r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
            wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
            acc+=abs((wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
        end
        sri_mean[k]=acc/Z
    end
    @printf("%-28s | IC=%.3f peak=%.3f end(6ms)=%.3f  (retcode=%s)\n",
            label, sri_mean[1], maximum(sri_mean), sri_mean[end], res.retcode)
    return sri_mean[end], maximum(sri_mean)
end

println("Target (ADORE Mode0): inner s/r ~0.44, minimal overshoot")
println("-"^80)
run_cfg("baseline (damp=0, scale=1)")
run_cfg("attitude damp = 0.1";  damp=0.1)
run_cfg("attitude damp = 0.4";  damp=0.4)
run_cfg("spin-moment scale = 5"; scale=5.0)
run_cfg("spin-moment scale = 15"; scale=15.0)
run_cfg("damp=0.2 + scale=8"; damp=0.2, scale=8.0)
