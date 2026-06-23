# Spin/roll with the ADORE definition: ball ABSOLUTE angular velocity projected
# on contact normal vs tangent. sr = |w_b.n_hat| / |w_b.t_hat|.
# Under outer-race control this -> tan(alpha_i - alpha_o) at inner, ~0 at outer.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

t_end = (length(ARGS)>=1 ? parse(Float64,ARGS[1]) : 1.5)*1e-3
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end=t_end))
nt=length(res.t); Z=geom.n_balls; s=res.scales; p=res.params; to_rpm=30/pi

# ADORE step0 per-ball spin/roll inner (for IC check)
AD0 = [0.3839,0.3877,0.3987,0.4158,0.4368,0.4593,0.4804,0.4975,0.5087,0.5126,
       0.5087,0.4975,0.4804,0.4593,0.4368,0.4158,0.3987,0.3877]

sr_i=fill(NaN,nt,Z); sr_o=fill(NaN,nt,Z)
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...); t_star=nondim_time(s,res.t[k])
    ctx=OpenTBEAD.build_kinematic_context(u,p,t_star)
    for j in 1:Z
        bp=u.ball[j].pos; bv=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u,j,Z),j)
        ai=r.alpha_i; ao=r.alpha_o
        wx=bv.omega_x*s.W; wy=bv.omega_y*s.W; wz=bv.omega_z*s.W
        sθ,cθ=sincos(bp.theta); wr=wz*cθ-wy*sθ
        spin_i=wx*sin(ai)+wr*cos(ai); roll_i=wx*cos(ai)-wr*sin(ai)
        spin_o=wx*sin(ao)+wr*cos(ao); roll_o=wx*cos(ao)-wr*sin(ao)
        sr_i[k,j]=abs(spin_i/roll_i); sr_o[k,j]=abs(spin_o/roll_o)
    end
end

println("=== Spin/roll DEF B (ball-absolute, ADORE convention) ===")
@printf("IC (t=0) per-ball sr_i vs ADORE step0:\n")
@printf("%-3s %8s %8s\n","RE","OB","ADORE")
for j in 1:Z
    @printf("%-3d %8.3f %8.3f\n", j, sr_i[1,j], AD0[j])
end
@printf("IC sr_i envelope OB [%.3f,%.3f]  ADORE step0 [0.384,0.513]\n", minimum(sr_i[1,:]),maximum(sr_i[1,:]))
@printf("IC sr_o mean OB %.4f  (ADORE step0 ~0)\n", mean(sr_o[1,:]))

k0=max(1,round(Int,0.7nt)); win=k0:nt
@printf("\nSteady-window (last 30%%) vs ADORE step100:\n")
@printf("sr_i envelope OB [%.3f,%.3f]  ADORE [0.408,0.488]\n",
        mean(minimum(sr_i[win,:],dims=2)),mean(maximum(sr_i[win,:],dims=2)))
@printf("sr_o mean OB %.4f  ADORE step100 ~0 (|sr_o|<0.057)\n", mean(sr_o[win,:]))
@printf("\nframe sr_i envelope / sr_o mean over time:\n")
for frac in (0.0,0.5,1.0)
    k=max(1,round(Int,frac*(nt-1))+1)
    @printf("  t=%.3fms sr_i[%.3f,%.3f] sr_o %.3f\n",res.t[k]*1e3,minimum(sr_i[k,:]),maximum(sr_i[k,:]),mean(sr_o[k,:]))
end
