# Principled, ADORE-independent test of the omega_spin orbital-carry hypothesis.
# Outer-race control (the IC regime) => spin about the OUTER contact must be ~0.
# Compare current omega_spin_o vs +/- the orbital-carry term wm*sin(alpha).
# Whichever vanishes at the (outer-control) IC is the physically correct form.
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
include(joinpath(@__DIR__,"adore_case.jl"))
using Printf, Statistics, ComponentArrays
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom();mat=adore_mat();lub=adore_lub();trac=adore_trac();cage=adore_cage()
config=adore_config(t_end=13e-3,n_out=200,drag_mult=0.0)
res=run_simulation(geom,mat,lub,trac,cage,config)
nt=length(res.t); s=res.scales; p=res.params; Z=geom.n_balls
rev=res.t.*(20000/60); jb=1
so_cur=zeros(nt); so_m=zeros(nt); so_p=zeros(nt)
si_cur=zeros(nt); si_m=zeros(nt); si_p=zeros(nt)
wmarr=zeros(nt); sao=zeros(nt); sai=zeros(nt)
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...)
    ctx=OpenTBEAD.build_kinematic_context(u,p,OpenTBEAD.nondim_time(s,res.t[k]))
    r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,u.ball[jb].pos,u.ball[jb].vel,OpenTBEAD.ball_omega(u,jb,Z),jb)
    wm=r.omega_m*s.W                      # orbital (precession) rate [rad/s]
    so_cur[k]=r.omega_spin_o_dim; si_cur[k]=r.omega_spin_i_dim
    so_m[k]=r.omega_spin_o_dim - wm*r.n_o_loc[1]   # carry subtracted
    so_p[k]=r.omega_spin_o_dim + wm*r.n_o_loc[1]   # carry added (sign check)
    si_m[k]=r.omega_spin_i_dim - wm*r.n_i_loc[1]
    si_p[k]=r.omega_spin_i_dim + wm*r.n_i_loc[1]
    wmarr[k]=wm; sao[k]=r.n_o_loc[1]; sai[k]=r.n_i_loc[1]
end
@printf("omega_m ~ %.0f rad/s ; sin(alpha_o)=%.3f sin(alpha_i)=%.3f ; carry_o=wm*sinao=%.0f carry_i=%.0f rad/s\n",
        wmarr[1], sao[1], sai[1], wmarr[1]*sao[1], wmarr[1]*sai[1])
@printf("\nOUTER-race control => spin_o should be ~0. Which column vanishes at IC?\n")
@printf("%-14s %12s %12s %12s\n","","current","-carry","+carry")
@printf("IC  spin_o    %12.1f %12.1f %12.1f rad/s\n", so_cur[1], so_m[1], so_p[1])
m=rev.>3
@printf("std spin_o    %12.1f %12.1f %12.1f rad/s\n", mean(so_cur[m]), mean(so_m[m]), mean(so_p[m]))
@printf("\n(inner spin, for reference - large under outer control)\n")
@printf("IC  spin_i    %12.1f %12.1f %12.1f rad/s\n", si_cur[1], si_m[1], si_p[1])
@printf("std spin_i    %12.1f %12.1f %12.1f rad/s\n", mean(si_cur[m]), mean(si_m[m]), mean(si_p[m]))
