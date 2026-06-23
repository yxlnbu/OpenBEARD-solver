# Energy/metriplectic audit + motion trace to localize the transient drift.
# Usage: julia --project=. vv_adore/audit_ballbrg.jl [t_end_ms]
using OpenTBEAD
using ComponentArrays
using Printf
using Statistics

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 0.6) * 1e-3

geom = BearingGeometry(d=19.05e-3, n_balls=18, f_i=0.54, f_o=0.52,
        d_m=0.140, alpha_0=deg2rad(25.0), P_d=0.0, rho_ball=7827.0)
mat  = MaterialParams(E=1.9775e11, nu=0.27574)
lub = LubricantParams(mu_0=8.61565e-3, alpha_pv=1.07562e-8, beta_temp=0.04,
        Lambda_LSS=0.04, T_0=323.0, K_th=0.142518, rho_lub=945.429, c_p=1836.10)
trac = TractionParams(kappa_0=0.0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0)
cage = cage_from_bearing(geom)
omega_ir = 20000.0/60*2π
config = SimulationConfig(t_end=t_end, dt_output=t_end/120,
    inner_race_speed=omega_ir, outer_race_speed=0.0,
    F_axial=4500.0, F_radial=2000.0, gravity=(0.0,0.0,-9.81),
    centrifugal_expansion=true, t_ramp_end=0.0,
    thermal=ThermalParams(T_ambient=323.0, T_init=323.0, T_ref=323.0))

res = run_simulation(geom, mat, lub, trac, cage, config)
println("retcode=", res.retcode, "  n=", length(res.t))

# ---- Motion trace ----
ir = extract_ir_data(res); cg = extract_cage_data(res)
nt = length(res.t)
b1 = extract_ball_data(res, 1)
to_rpm = 30/pi
println("\n=== Motion trace (IR & ball1 & cage) ===")
@printf("%6s | IR: x_um  rad_um tilt_ur | cage: spin_rpm xy_um | ball1: x_um r_um thdot_rpm |w|_rpm\n","t[ms]")
for frac in (0.0,0.1,0.2,0.4,0.6,0.8,1.0)
    k = max(1, round(Int, frac*(nt-1))+1)
    ir_rad = hypot(ir.y[k], ir.z[k])*1e6
    tilt = 0.0  # tilt stored in pos.vgam — get from state
    u = ComponentArray(res.u[k,:], res.ca_axes...)
    tilt = hypot(u.ir.pos.vgam_y, u.ir.pos.vgam_z)*1e6
    cg_xy = hypot(cg.x[k], cg.y[k], cg.z[k])*1e6
    wmag = sqrt(b1.蠅x[k]^2+b1.蠅y[k]^2+b1.蠅z[k]^2)*to_rpm
    @printf("%6.3f | %7.2f %7.2f %7.1f | %10.1f %7.2f | %7.2f %7.2f %9.0f %8.0f\n",
        res.t[k]*1e3, ir.x[k]*1e6, ir_rad, tilt,
        cg.胃虈[k]*to_rpm, cg_xy,
        b1.x[k]*1e6, b1.r[k]*1e6, b1.胃虈[k]*to_rpm, wmag)
end

# ---- Energy / metriplectic audit ----
run_hamiltonian_audit(res; verbose=true)

# ---- Energy closure time series ----
ec = extract_energy_closure(res)
@printf("\nEnergy closure: max|err| = %.3e J  final rel = %.3e %%\n",
        maximum(abs.(ec.closure_error_J)), ec.closure_error_pct[end])
@printf("E_mech(0)=%.4e  E_mech(end)=%.4e  ΔE_mech=%.4e J\n",
        ec.E_mech[1], ec.E_mech[end], ec.E_mech[end]-ec.E_mech[1])
