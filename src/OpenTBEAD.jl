"""
OpenTBEAD.jl — Angular-contact Deep-groove ball bearing Orbital Rolling Element dynamics.

Julia refactoring of ADORE_V2 Python code.
4-layer DOD architecture:
  1. Config/        — OOP types, validation
  2. Physics/       — Stateless pure functions
  3. QuasiStatic/   — 4Z+5 root-finding
  4. Dynamics/      — SoA state, ODE kernel
  + Transforms/     — Quaternion kinematics, frames
  + Scales/         — Nondimensionalization
  + IO/             — HDF5 persistence, postprocess
"""
module OpenTBEAD

using LinearAlgebra
using StaticArrays
using ComponentArrays
using Printf
using Statistics: mean
using SparseArrays
using ForwardDiff: Dual, Tag, Partials, value, partials, npartials
using JLD2

# ── Layer 1: Configuration ──────────────────────────────────────────
include("Config/validation.jl")
include("Config/types.jl")
include("Config/parser.jl")

export BearingGeometry, MaterialParams, LubricantParams, TractionParams
export CageGeometry, ChurningParams, IntegratorConfig, SimulationConfig
export ThermalParams, LPTNState
export r_ball, ball_mass, ball_inertia, ball_spacing, D_i, D_o
export inner_race_mass, inner_race_inertia_polar, inner_race_inertia_diametral
export centrifugal_ring_growth, press_fit_ring_growth
export sum_rho_inner, sum_rho_outer, F_rho_inner, F_rho_outer
export E_star, composite_modulus

# Convenience constructors
export bearing_custom,
  lubricant_mil_l_23699, traction_params_default
export cage_from_bearing, load_simulation_config

# ── Layer 2: Physics (stateless pure functions) ─────────────────────
# NOTE: ODEParams type definitions must be available before Physics/kinematics.jl
include("Dynamics/params_types.jl")
include("Physics/hertz.jl")
include("Physics/ehl_correction_table.jl")
include("Physics/ehl.jl")
include("Physics/traction.jl")
include("Physics/drag_churning.jl")
include("Physics/rolling_resistance.jl")

include("Physics/thermal_conductance.jl")
include("Physics/kinematics.jl")
include("Physics/pilot.jl")

export hertz_F_of_k, solve_kappa_bisection
export hertz_Y_and_ab, hertz_from_curvatures, hertz_from_curvatures_vec
export hertz_contact_load, hertz_ab, smooth_hertz_delta, smooth_contact_load_with_damping
export smooth_hertz_force, smooth_hertz_potential
export HertzContact, create_bearing_hertz, nondim_stiffness
export viscosity, thermal_correction, film_thickness_hd, film_thickness_hd_min
export thermal_reduction_film
export traction_coefficient, spin_moment, fast_erfc, roelands_viscosity
export drag_coefficient_SN, drag_force, churning_moment, effective_density, palmgren_viscous_drag_force
export palmgren_Mrr, palmgren_power
export setup_thermal_capacitances, lptn_step, μ₀_at_temp, δr_thermal
export compute_cage_pilot_forces

# ── Layer 3: Transforms ─────────────────────────────────────────────
include("Transforms/quaternion.jl")
include("Transforms/frames.jl")

export QUAT_IDENTITY, quat_derivative, rotate_vector, inv_rotate_vector
export quat_to_rotmat, quat_renormalize, quat_from_euler_zyx
export omega_body_from_euler, quat_from_components, kinematics_quat_derivative
export T_azimuth, T_ac, contact_basis_from_displacements
export inertial_from_cylindrical, velocity_inertial_from_cylindrical

# ── Layer 4: Scales ─────────────────────────────────────────────────
include("Scales/nondim.jl")

export Scales
export nondim_force, nondim_length, nondim_time, nondim_vel, nondim_angvel
export nondim_moment, nondim_inertia, nondim_stiff, nondim_mass
export dim_force, dim_length, dim_time, dim_vel, dim_angvel, dim_moment, dim_inertia
export nondim_state

# ── Layer 5: Quasi-Static ───────────────────────────────────────────
include("QuasiStatic/result.jl")
include("QuasiStatic/solver.jl")

export QuasiStaticResult, solve_quasi_static

# ── Layer 6: Dynamics ───────────────────────────────────────────────
include("Dynamics/state.jl")
include("Dynamics/params.jl")
include("Dynamics/ball_kernel.jl")
include("Dynamics/kernel.jl")
include("Physics/field_output.jl")
include("Dynamics/driver.jl")
include("Dynamics/jacobian_sparsity.jl")   # sparse colored Jacobian builder

export n_state, n_pos_dofs, n_vel_dofs
export ir_pos_view, ball_pos_view, ball_quat, ball_omega, cage_pos_view
export ir_vel_view, ball_vel_view, cage_vel_view
export init_state, ode_rhs!
export build_params, ODEParams, N_PARAMS
export field_output_kernel, BallFieldOutput, N_FIELD_PER_BALL, flatten_field_outputs
export SimResult, run_simulation
export build_sparse_jac, greedy_column_color

# ── Layer 7: I/O ────────────────────────────────────────────────────
include("IO/postprocess.jl")
include("IO/persistence.jl")

export OutputBuffer, push_frame!, flush_buffer!, finalize_buffer!
export export_result_hdf5, export_plot_data_hdf5
export extract_ball_data, extract_cage_data, extract_ir_data
export compute_field_outputs, cage_speed_ratio
export extract_thermal_data, extract_heat_budget, extract_contact_loads
export extract_film_thickness, extract_traction, extract_spin_speeds
export extract_heat_generation, extract_cage_whirl, extract_cage_tilt
export extract_ir_orbit, extract_ball_orbit
export extract_rolling_spin_decomposition, extract_all_balls_field_data
export extract_energy_conservation, extract_heat_summary
export extract_contact_diagnostics, extract_mechanical_series, validate_physics_result

include("hamiltonian_audit.jl")
export run_hamiltonian_audit, total_mechanical, total_kinetic, total_potential
export EnergyBudget, HamiltonianAuditResult, AngularMomentumState, MetriplecticBudget
export energy_closure_error, P_conservative, P_dissipative, P_gyroscopic, dissipation_channel_audit
export extract_energy_closure, extract_angular_momentum, extract_metriplectic

"""
    refresh_runtime_flags!()

Resolve all ENV-driven feature flags into module `Ref`s, once. The ODE hot
loop reads only the `Ref`s (zero-allocation); call this again if you mutate
the `OPENTBEAD_*` environment variables after the module has loaded.
"""
function refresh_runtime_flags!()
    env_on(name) = lowercase(strip(get(ENV, name, "false"))) in ("1", "true", "yes", "on")
    CIRCULAR_POCKET_CONTACT[]    = env_on("OPENTBEAD_CIRCULAR_POCKET_CONTACT")
    PILOT_DUAL_GUIDE[]           = env_on("OPENTBEAD_DUAL_PILOT_GUIDE")
    PILOT_DISTRIBUTED_GUIDE[]    = env_on("OPENTBEAD_DISTRIBUTED_PILOT_GUIDE")
    PILOT_DISTRIBUTED_PATCH[]    = env_on("OPENTBEAD_DISTRIBUTED_PILOT_PATCH")
    PILOT_PATCH_HISTORY[]        = env_on("OPENTBEAD_DISTRIBUTED_PILOT_PATCH_HISTORY")
    PILOT_FORCE_EVOLUTION[]      = env_on("OPENTBEAD_PILOT_FORCE_EVOLUTION")
    PILOT_HOTSPOT_HISTORY_PATH[] = String(strip(get(ENV, "OPENTBEAD_PILOT_HOTSPOT_HISTORY_CSV", "")))
    IR_SPEED_HISTORY_PATH[]      = get(ENV, "OPENTBEAD_IR_SPEED_HISTORY_CSV", "")
    RHS_SANITY_CHECKS[]          = env_on("OPENTBEAD_RHS_SANITY")
    IR_CONSTRAIN[]               = env_on("OPENTBEAD_IR_CONSTRAIN")
    ENERGY_MONITOR_PATH[]        = String(strip(get(ENV, "OPENTBEAD_ENERGY_MONITOR_CSV", "")))
    ISOUTOFDOMAIN_GUARD[]        = env_on("OPENTBEAD_ISOUTOFDOMAIN")
    MONITOR_STREAM[]             = env_on("OPENTBEAD_MONITOR_STREAM")
    MONITOR_STREAM_HZ[]          = try
        parse(Float64, get(ENV, "OPENTBEAD_MONITOR_STREAM_HZ", "8.0"))
    catch
        8.0
    end
    return nothing
end
export refresh_runtime_flags!

function __init__()
    # Defaults align with the empirical v_ref sweep
    # (see Physics/traction.jl header): enabled, v_ref = 3e-4.  Env vars can
    # still force-disable or override the value at process startup.
    TRACTION_ULTRALOW_REG_ENABLED[] =
        get(ENV, "OPENTBEAD_TRACTION_ULTRALOW_REG", "1") == "1"
    TRACTION_ULTRALOW_REG_VREF[] = try
        parse(Float64, get(ENV, "OPENTBEAD_TRACTION_ULTRALOW_REG_VREF", "3e-4"))
    catch
        3e-4
    end
    # Feature flags read by the ODE hot loop — resolved once here so that
    # precompiled child processes (run_sequence.jl) still honor ENV settings.
    refresh_runtime_flags!()
end

# ── Precompile workload ─────────────────────────────────────────────
# Bakes the QS solver, parameter builder, and the full RHS kernel chain into
# the package image (the dominant interactive-startup cost). A tiny Z=8 case;
# the OrdinaryDiffEq solve path is left to that package's own precompilation.
using PrecompileTools: @setup_workload, @compile_workload
@setup_workload begin
    @compile_workload begin
        let
            geom, mat = bearing_custom(bore=30e-3, outer=55e-3, d_ball=6.0e-3,
                                       n_balls=8, alpha_deg=15.0)
            lub = lubricant_mil_l_23699()
            trac = traction_params_default()
            cage = cage_from_bearing(geom)
            config = SimulationConfig(t_end=1e-4, dt_output=1e-5,
                inner_race_speed=500.0, F_axial=100.0, F_radial=50.0, t_ramp_end=0.0)
            h_i, h_o = create_bearing_hertz(geom, mat)
            s = Scales(geom, h_i)
            qs = solve_quasi_static(geom, mat; F_a=100.0, F_rz=50.0, n_rpm=500.0 * 30 / pi)
            p = build_params(geom, mat, lub, trac, cage, config, s, h_i, h_o; qs=qs)
            u0 = nondim_state(init_state(geom, qs, config, lub), s, geom.n_balls)
            du = similar(u0)
            pt = (p, getaxes(u0))
            ode_rhs!(du, u0, pt, 0.0)
            ode_rhs!(du, u0, pt, 1e-5)
        end
    end
end

end # module OpenTBEAD
