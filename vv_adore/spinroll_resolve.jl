# Resolve the spin/roll definition vs ADORE. Build the IC state, dump ball-1
# raw kinematics, and test candidate spin/roll definitions against ADORE (~0.45 inner, ~0 outer).
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, LinearAlgebra
OpenTBEAD.refresh_runtime_flags!()

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
config=adore_config(t_end=1.0e-3)
h_i,h_o=create_bearing_hertz(geom,mat); s=Scales(geom,h_i)
qs=solve_quasi_static(geom,mat,config)
p=build_params(geom,mat,lub,trac,cage,config,s,h_i,h_o; qs=qs)
u0 = nondim_state(init_state(geom,qs,config,lub), s, geom.n_balls)
to_rpm=30/pi
omega_ir = p.load.omega_ir*s.W   # rad/s

println("=== Ball-1 IC kinematics ===")
j=1
bp=u0.ball[j].pos; bv=u0.ball[j].vel
wx=bv.omega_x*s.W; wy=bv.omega_y*s.W; wz=bv.omega_z*s.W; theta=bp.theta
sθ,cθ=sincos(theta)
wr = wz*cθ - wy*sθ      # radial component
wt = -(wy*cθ + wz*sθ)   # tangential component
@printf("omega_ir=%.0f rpm; ball omega: x=%.0f r=%.0f t=%.0f |w|=%.0f rpm\n",
        omega_ir*to_rpm, wx*to_rpm, wr*to_rpm, wt*to_rpm,
        sqrt(wx^2+wy^2+wz^2)*to_rpm)

# contact angles from the kernel field output (authoritative)
ctx = OpenTBEAD.build_kinematic_context(u0, p, 0.0)
res = OpenTBEAD.compute_ball_tehd_kinematics(ctx, bp, bv, OpenTBEAD.ball_omega(u0,j,geom.n_balls), j)
ai = res.alpha_i; ao = res.alpha_o
@printf("kernel alpha_i=%.3f deg  alpha_o=%.3f deg\n", rad2deg(ai), rad2deg(ao))
@printf("kernel omega_spin_i=%.0f  omega_spin_o=%.0f rpm (relative, dim)\n",
        res.omega_spin_i_dim*to_rpm, res.omega_spin_o_dim*to_rpm)
@printf("kernel u_roll_i=%.2f  u_roll_o=%.2f m/s\n", res.u_roll_i_dim, res.u_roll_o_dim)

# Candidate spin/roll definitions
function ratios(ai,ao,wx,wr,omega_ir)
    si=(omega_ir-wx)*sin(ai) - wr*cos(ai); ri=(omega_ir-wx)*cos(ai)+wr*sin(ai)
    so=(0-wx)*sin(ao) - wr*cos(ao);        ro=(0-wx)*cos(ao)+wr*sin(ao)
    return abs(si/ri), abs(so/ro)
end
ri_kin, ro_kin = ratios(ai,ao,wx,wr,omega_ir)
@printf("\nDEF A (rel ang, kinematics conv): sr_i=%.3f  sr_o=%.3f\n", ri_kin, ro_kin)

# DEF B: ball ABSOLUTE angular velocity projected on normal/tangent (ADORE may use ball spin only)
# spin = w_ball . n_hat ; roll = w_ball . t_hat   (n=(sin a,cos a), t=(cos a,-sin a))
si_b = wx*sin(ai)+wr*cos(ai); ri_b = wx*cos(ai)-wr*sin(ai)
so_b = wx*sin(ao)+wr*cos(ao); ro_b = wx*cos(ao)-wr*sin(ao)
@printf("DEF B (ball-abs proj):            sr_i=%.3f  sr_o=%.3f\n", abs(si_b/ri_b), abs(so_b/ro_b))

# DEF C: spin = omega_spin (kernel) ; roll = u_roll/(d/2) angular
wroll_i = res.u_roll_i_dim/(geom.d/2); wroll_o = res.u_roll_o_dim/(geom.d/2)
@printf("DEF C (kernel spin / u_roll-ang): sr_i=%.3f  sr_o=%.3f\n",
        abs(res.omega_spin_i_dim/wroll_i), abs(res.omega_spin_o_dim/wroll_o))

println("\nADORE step0 ball1: spin/roll outer ~0, inner 0.384")
