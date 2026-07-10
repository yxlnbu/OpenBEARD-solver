# =====================================================================
# vv_adore/make_audit_tables.jl
# Regenerates Tables tab:audit (first-law energy balance) and tab:channels
# (per-channel dissipated energy) of the Verification subsection, by running the
# built-in conservation audit on a 13 ms transient of BOTH benchmark geometries:
#   NASA   — cageless 155mm thrust bearing, 25 krpm, free inner ring.
#            run_simulation needs a CageGeometry, so a non-interacting cage
#            placeholder (loose clearances, frictionless) gives cageless dynamics.
#   BallBrg— caged 140mm bearing, combined load, 20 krpm, IR-constrained.
# Both with ball-windage drag disabled (to match the ADORE frictional accounting).
# Run:  julia --project=. vv_adore/make_audit_tables.jl   (two transients, ~minutes)
# =====================================================================
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))   # BallBrg case
include(joinpath(@__DIR__, "..", "..", "vv_adore", "nasa_case.jl"))     # NASA case
using ComponentArrays, Printf

# --- NASA transient setup: non-interacting cage placeholder (cageless dynamics) ---
function nasa_cage()
    g = nasa_geom(); rb = r_ball(g)
    CageGeometry(pocket_radius = rb * 1.05, pocket_clearance = 2.0e-3, n_pockets = 15,
        cage_inner_radius = 0.070, cage_outer_radius = 0.085, pilot_clearance = 2.0e-3,
        pilot_is_inner = true, cage_mass = 0.7, cage_inertia_xx = 3.5e-3,
        cage_inertia_yy = 1.8e-3, mu_pocket = 0.0, mu_pilot = 0.0)
end
nasa_config(; t_end = 13e-3, n_out = 400, drag_mult = 0.0, rtol = 1e-6) =
    SimulationConfig(t_end = t_end, dt_output = t_end / n_out,
        inner_race_speed = 25000 / 60 * 2π, outer_race_speed = 0.0,
        F_axial = 22240.0, F_radial = 0.0, gravity = (0.0, 0.0, 0.0),
        centrifugal_expansion = true, t_ramp_end = 0.0, zeta = 0.03,
        fit_inner = 0.0, fit_bore_diameter = 0.10, integrator = IntegratorConfig(rtol = rtol),
        churning = ChurningParams(fill_fraction = 0.02, drag_multiplier = drag_mult),
        thermal = ThermalParams(T_ambient = 492.0, T_init = 492.0, T_ref = 492.0))

Eg(M, dt, sel) = begin
    P = [-sel(m) for m in M]; c = 0.0
    for k in 2:length(P); c += 0.5 * (P[k-1] + P[k]) * dt[k-1]; end
    c
end

function audit_case(label, geom, mat, lub, trac, cage, cfg)
    res = run_simulation(geom, mat, lub, trac, cage, cfg)
    a = OpenTBEAD.run_hamiltonian_audit(res)
    e0 = a.energy[1]; e1 = a.energy[end]
    Em1 = OpenTBEAD.total_mechanical(e1)
    dEmech = Em1 - OpenTBEAD.total_mechanical(e0)
    dWext = (e1.W_drive - e0.W_drive) + (e1.W_load - e0.W_load)
    dHgen = e1.H_gen_total - e0.H_gen_total
    closure = dEmech - dWext + dHgen
    M = a.metriplectic; dt = diff(a.t)
    println("\n===== $label  (retcode=$(res.retcode)) =====")
    @printf("tab:audit ->  ΔE_mech=%+.4g J   ΔW_ext=%+.4g J   ΔH_gen=%+.4g J   closure=%.3e of E_mech\n",
            dEmech, dWext, dHgen, abs(closure) / Em1)
    @printf("              2nd-law viol=%d/%d   max|P_gyro|=%.2e W   max power-resid=%.1f W\n",
            count(a.second_law_violated), length(a.t),
            maximum(abs.(a.P_gyroscopic)), maximum(abs.(a.power_residual)))
    @printf("tab:channels-> slide=%.4g spin=%.4g Heath=%.4g squeeze=%.4g pocket=%.4g pilot=%.4g cage-oil=%.4g  | total=%.4g\n",
            Eg(M, dt, m -> m.P_traction_i + m.P_traction_o), Eg(M, dt, m -> m.P_spin_i + m.P_spin_o),
            Eg(M, dt, m -> m.P_ehl_roll), Eg(M, dt, m -> m.P_sq_i + m.P_sq_o),
            Eg(M, dt, m -> m.P_pocket), Eg(M, dt, m -> m.P_diss_pilot),
            Eg(M, dt, m -> m.P_cage_oil), dHgen)
end

ENV["OPENTBEAD_IR_CONSTRAIN"] = "0"; OpenTBEAD.refresh_runtime_flags!()  # NASA: free inner ring
audit_case("NASA (cageless 155mm, 25krpm pure thrust)",
           nasa_geom(), nasa_mat(), nasa_lub(), nasa_trac(), nasa_cage(), nasa_config())

ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"; OpenTBEAD.refresh_runtime_flags!()  # BallBrg: rigid IR mount
audit_case("BallBrg (caged 140mm, 20krpm combined load)",
           adore_geom(), adore_mat(), adore_lub(), adore_trac(), adore_cage(),
           adore_config(t_end = 13e-3, n_out = 400, drag_mult = 0.0))
