# Diagnose the spin-axis drift: decompose the RADIAL moment on the ball at the
# correct outer-control IC (which drives omega_r), and test drag/churning off.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
Z=geom.n_balls

# ---- (1) Radial-moment decomposition at the IC (ball 1, psi=0 => du(omega_r)=M_ball_rad/J) ----
h_i,h_o=create_bearing_hertz(geom,mat); s=Scales(geom,h_i)
config=adore_config(t_end=1e-3)
qs=solve_quasi_static(geom,mat; F_a=4500.0,F_rz=2000.0,n_rpm=20000.0,
    rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,fit_inner=50e-6,fit_bore_diameter=0.10)
p=build_params(geom,mat,lub,trac,cage,config,s,h_i,h_o; qs=qs)
u0=nondim_state(init_state(geom,qs,config,lub), s, Z)
ctx=OpenTBEAD.build_kinematic_context(u0,p,0.0)
j=1; bp=u0.ball[j].pos; bv=u0.ball[j].vel
r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u0,j,Z),j)
sin_ai=r.n_i_loc[1]; sin_ao=r.n_o_loc[1]
Msc=p.scale.Q*p.scale.L   # moment scale [N.m]
# radial moment components (nondim) as assembled in ball_kernel.jl
comps = [
  ("M_tr_i_rad (inner traction)", r.M_tr_i_rad),
  ("M_tr_o_rad (outer traction)", r.M_tr_o_rad),
  ("M_sp_i_rad (inner spin)",     r.M_sp_i_rad),
  ("M_sp_o_rad (outer spin)",     r.M_sp_o_rad),
  ("M_rr_i_rad (inner roll-res)", -r.M_roll_i*sin_ai),
  ("M_rr_o_rad (outer roll-res)", -r.M_roll_o*sin_ao),
  ("M_ch_r     (churning)",       r.M_ch_r),
]
M_rad = sum(c[2] for c in comps)
omega_r_ic = bv.omega_z*p.scale.W*30/pi   # ball1 psi=0: omega_r=omega_z, in rpm
println("=== Ball-1 radial-moment decomposition at correct-attitude IC ===")
@printf("omega_r (radial spin) at IC = %.0f rpm  (outer control needs this SUSTAINED)\n", omega_r_ic)
@printf("%-30s %14s\n","radial moment channel","value [N.m]")
for c in comps; @printf("%-30s %14.4e\n", c[1], c[2]*Msc); end
@printf("%-30s %14.4e   <- net (drives d(omega_r)/dt = M_rad/J)\n","SUM M_ball_rad", M_rad*Msc)
@printf("=> sign: %s omega_r (negative = drains the radial spin -> beta->0)\n",
        M_rad*omega_r_ic > 0 ? "GROWS" : "DRAINS")

# ---- (2) Transient spin/roll drift with churning/drag ON vs OFF ----
function srdrift(drag)
    cfg = adore_config(t_end=1.5e-3, drag_mult=drag)
    res=run_simulation(geom,mat,lub,trac,cage,cfg)
    nt=length(res.t); ss=res.scales; pp=res.params
    sr_i=fill(NaN,nt,Z)
    for k in 1:nt
        u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(ss,res.t[k]); cx=OpenTBEAD.build_kinematic_context(u,pp,ts)
        for jj in 1:Z
            b=u.ball[jj].pos; v=u.ball[jj].vel
            rr=OpenTBEAD.compute_ball_tehd_kinematics(cx,b,v,OpenTBEAD.ball_omega(u,jj,Z),jj)
            wx=v.omega_x*ss.W;wy=v.omega_y*ss.W;wz=v.omega_z*ss.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
            sr_i[k,jj]=abs((wx*sin(rr.alpha_i)+wr*cos(rr.alpha_i))/(wx*cos(rr.alpha_i)-wr*sin(rr.alpha_i)))
        end
    end
    (mean(sr_i[1,:]), mean(sr_i[nt,:]))
end
println("\n=== Transient spin/roll_i drift: IC -> end (1.5ms) ===")
i0,i1 = srdrift(1.0); @printf("drag/churn ON : sr_i %.3f -> %.3f  (ADORE ~0.45)\n", i0, i1)
o0,o1 = srdrift(0.0); @printf("drag/churn OFF: sr_i %.3f -> %.3f\n", o0, o1)
