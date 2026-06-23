# Measure REAL steady-state spin/roll via DEF A (kernel alpha + raw omega),
# bypassing the buggy extract_rolling_spin_decomposition.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

t_end = (length(ARGS)>=1 ? parse(Float64,ARGS[1]) : 2.0)*1e-3
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end=t_end))
nt=length(res.t); Z=geom.n_balls; s=res.scales; p=res.params
to_rpm=30/pi; omega_ir = p.load.omega_ir*s.W

# DEF A spin/roll per ball per frame, using the kernel's own contact angle
sr_i = fill(NaN,nt,Z); sr_o = fill(NaN,nt,Z); wr_sign = zeros(nt,Z); wmag=zeros(nt,Z)
for k in 1:nt
    u = ComponentArray(res.u[k,:], res.ca_axes...)
    t_star = nondim_time(s, res.t[k])
    ctx = OpenTBEAD.build_kinematic_context(u, p, t_star)
    for j in 1:Z
        bp=u.ball[j].pos; bv=u.ball[j].vel
        r = OpenTBEAD.compute_ball_tehd_kinematics(ctx, bp, bv, OpenTBEAD.ball_omega(u,j,Z), j)
        ai=r.alpha_i; ao=r.alpha_o
        wx=bv.omega_x*s.W; wy=bv.omega_y*s.W; wz=bv.omega_z*s.W
        sθ,cθ=sincos(bp.theta); wr=wz*cθ-wy*sθ
        si=(omega_ir-wx)*sin(ai)-wr*cos(ai); ri=(omega_ir-wx)*cos(ai)+wr*sin(ai)
        so=(0-wx)*sin(ao)-wr*cos(ao);        ro=(0-wx)*cos(ao)+wr*sin(ao)
        sr_i[k,j]=abs(si/ri); sr_o[k,j]=abs(so/ro)
        wr_sign[k,j]=wr; wmag[k,j]=sqrt(wx^2+wy^2+wz^2)*to_rpm
    end
end

k0=max(1,round(Int,0.7nt)); win=k0:nt
@printf("=== Steady-window spin/roll (DEF A, correct alpha) ===\n")
@printf("sr_i: mean envelope [%.3f, %.3f]   ADORE 0.41-0.49\n",
        mean(minimum(sr_i[win,:],dims=2)), mean(maximum(sr_i[win,:],dims=2)))
@printf("sr_o: mean %.3f  (ADORE ~0)\n", mean(sr_o[win,:]))
@printf("ball |w| steady mean = %.0f rpm  (ADORE ~75000)\n", mean(wmag[win,:]))
@printf("ball radial-spin wr sign (mean over balls,steady) = %.0f rpm  (ADORE: POSITIVE for outer control)\n",
        mean(wr_sign[win,:])*to_rpm)
@printf("\nframe-by-frame sr_i envelope:\n")
for frac in (0.0,0.25,0.5,0.75,1.0)
    k=max(1,round(Int,frac*(nt-1))+1)
    @printf("  t=%.3fms  sr_i [%.3f,%.3f]  sr_o mean %.3f  wr_mean %.0f rpm\n",
        res.t[k]*1e3, minimum(sr_i[k,:]),maximum(sr_i[k,:]), mean(sr_o[k,:]), mean(wr_sign[k,:])*to_rpm)
end
