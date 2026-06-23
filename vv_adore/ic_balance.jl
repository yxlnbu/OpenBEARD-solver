include("adore_case.jl")
using ComponentArrays, Printf, Statistics

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()

# ---- IC RHS net force/moment on inner ring ----
function ic_balance(config, tag)
    h_i,h_o = create_bearing_hertz(geom,mat)
    s = Scales(geom,h_i)
    qs = solve_quasi_static(geom,mat,config)
    p = build_params(geom,mat,lub,trac,cage,config,s,h_i,h_o; qs=qs)
    u0 = nondim_state(init_state(geom,qs,config,lub), s, geom.n_balls)
    du = similar(u0); fill!(du,0.0)
    ode_rhs!(du, u0, (p, getaxes(u0)), 0.0)
    m_ir = inner_race_mass(geom)
    Id   = inner_race_inertia_diametral(geom)
    aV = s.V/s.T
    Fx = m_ir*du.ir.vel.vx*aV
    Fy = m_ir*du.ir.vel.vy*aV
    Fz = m_ir*du.ir.vel.vz*aV
    # tilt: vgam stored in rad, nondim time -> ang accel dim = du.vgam_dot / T^2
    My = Id*du.ir.vel.vgam_y_dot/s.T^2
    Mz = Id*du.ir.vel.vgam_z_dot/s.T^2
    println("\n=== IC net force/moment on inner ring [$tag] ===")
    @printf("applied: F_axial=%.0f  F_radial=%.0f N\n", config.F_axial, config.F_radial)
    @printf("NET on IR at IC:  Fx=%.2f N  Fy=%.2f N  Fz=%.2f N   My=%.3f N.m  Mz=%.3f N.m\n",Fx,Fy,Fz,My,Mz)
    @printf("(at a true equilibrium these should all be ~0)\n")
    # also cage net
    mcg = cage.cage_mass
    @printf("NET on cage: Fx=%.2f Fy=%.2f Fz=%.2f N\n",
        mcg*du.cage.vel.vx*aV, mcg*du.cage.vel.vy*aV, mcg*du.cage.vel.vz*aV)
    return qs
end

ic_balance(adore_config(), "axial+radial")
ic_balance(adore_config(), "axial+radial (repeat)")

# pure axial config (F_radial=0): IR must stay centered by symmetry
function pure_axial_config()
    SimulationConfig(t_end=1.0e-3, dt_output=1.0e-3/120,
        inner_race_speed=OMEGA_IR, outer_race_speed=0.0,
        F_axial=4500.0, F_radial=0.0, gravity=(0.0,0.0,0.0),
        centrifugal_expansion=true, t_ramp_end=0.0,
        churning=ChurningParams(fill_fraction=0.02),
        thermal=ThermalParams(T_ambient=323.0, T_init=323.0, T_ref=323.0))
end

println("\n========== PURE AXIAL (F_r=0, no gravity): IR must stay centered ==========")
res = run_simulation(geom, mat, lub, trac, cage, pure_axial_config())
ir = extract_ir_data(res); nt=length(res.t)
fo = extract_all_balls_field_data(res); Qo=fo.Q_o; ai=rad2deg.(fo.alpha_i)
@printf("%6s | IRrad_um IRtilt_ur | Qo spread(min-max) | ai spread\n","t[ms]")
for frac in (0.0,0.5,1.0)
    k=max(1,round(Int,frac*(nt-1))+1)
    u = ComponentArray(res.u[k,:], res.ca_axes...)
    tilt=hypot(u.ir.pos.vgam_y,u.ir.pos.vgam_z)*1e6
    @printf("%6.3f | %8.2f %9.1f | %5.0f-%5.0f | %5.2f-%5.2f\n",
        res.t[k]*1e3, hypot(ir.y[k],ir.z[k])*1e6, tilt,
        minimum(Qo[k,:]),maximum(Qo[k,:]), minimum(ai[k,:]),maximum(ai[k,:]))
end
@printf("(pure axial: Qo should be UNIFORM across balls, IRrad~0, IRtilt~0)\n")
