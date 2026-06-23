# Parametric experiment: isolate the transient drift driver.
using OpenTBEAD
using ComponentArrays
using Printf
using Statistics

geom = BearingGeometry(d=19.05e-3, n_balls=18, f_i=0.54, f_o=0.52,
        d_m=0.140, alpha_0=deg2rad(25.0), P_d=0.0, rho_ball=7827.0)
mat  = MaterialParams(E=1.9775e11, nu=0.27574)
lub = LubricantParams(mu_0=8.61565e-3, alpha_pv=1.07562e-8, beta_temp=0.04,
        Lambda_LSS=0.04, T_0=323.0, K_th=0.142518, rho_lub=945.429, c_p=1836.10)
trac = TractionParams(kappa_0=0.0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0)
cage = cage_from_bearing(geom)
omega_ir = 20000.0/60*2π
to_rpm = 30/pi

function run_case(label; t_end=1.5e-3, drag_mult=1.0, fill_frac=0.02, zeta=0.03)
    churn = ChurningParams(fill_fraction=fill_frac, drag_multiplier=drag_mult)
    config = SimulationConfig(t_end=t_end, dt_output=t_end/150,
        inner_race_speed=omega_ir, outer_race_speed=0.0,
        F_axial=4500.0, F_radial=2000.0, gravity=(0.0,0.0,-9.81),
        centrifugal_expansion=true, t_ramp_end=0.0, zeta=zeta,
        churning=churn,
        thermal=ThermalParams(T_ambient=323.0, T_init=323.0, T_ref=323.0))
    res = run_simulation(geom, mat, lub, trac, cage, config)
    nt = length(res.t)
    ir = extract_ir_data(res); cg = extract_cage_data(res)
    fo = extract_all_balls_field_data(res)
    ai = rad2deg.(fo.alpha_i); ao = rad2deg.(fo.alpha_o); Qi=fo.Q_i; Qo=fo.Q_o
    println("\n######## $label  (retcode=$(res.retcode)) ########")
    @printf("%6s | IRx_um IRrad_um IRtilt_ur | cageWhirl_um cage_rpm | aiLOADED  Qi_max Qo_max | ai_env\n","t[ms]")
    for frac in (0.0,0.25,0.5,0.75,1.0)
        k = max(1, round(Int, frac*(nt-1))+1)
        u = ComponentArray(res.u[k,:], res.ca_axes...)
        tilt = hypot(u.ir.pos.vgam_y, u.ir.pos.vgam_z)*1e6
        cgw = hypot(cg.x[k],cg.y[k],cg.z[k])*1e6
        # loaded ball = max Qo at this frame
        jload = argmax(Qo[k,:])
        @printf("%6.3f | %6.1f %7.1f %9.1f | %11.1f %8.0f | %7.2f %7.0f %7.0f | %5.1f-%5.1f\n",
            res.t[k]*1e3, ir.x[k]*1e6, hypot(ir.y[k],ir.z[k])*1e6, tilt,
            cgw, cg.胃虈[k]*to_rpm,
            ai[k,jload], maximum(Qi[k,:]), maximum(Qo[k,:]),
            minimum(ai[k,:]), maximum(ai[k,:]))
    end
    # energy
    ec = extract_energy_closure(res)
    mp = extract_metriplectic(res)
    imid = nt÷2
    @printf("Energy: closure final=%.3e%%  P_drag(mid)=%.0f W  P_traction(mid)=%.0f W\n",
            ec.closure_error_pct[end], mp.P_drag[imid], mp.P_traction[imid])
    return res
end

run_case("A: baseline (drag on)"; drag_mult=1.0)
run_case("B: drag OFF"; drag_mult=0.0)
println("\nADORE step100: IR constrained (no float); ai 27.5-30.2; Qi_max~796 Qo_max~2550; cage 9154rpm; churning=0")
