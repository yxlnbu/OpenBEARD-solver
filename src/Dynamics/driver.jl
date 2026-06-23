# =====================================================================
# Dynamics/driver.jl — Simulation orchestrator
# # Port of dynamics.py::BearingDynamics.run.
# Wires together: config → Hertz precompute → scales → params → IC →
# ODE problem → solve → result.
# =====================================================================

using OrdinaryDiffEq: ODEProblem, ODEFunction, solve, FBDF, QNDF, ReturnCode, Tsit5, Vern7, Rodas4, Rodas5, Rosenbrock23, TRBDF2, NoInit
using LinearAlgebra
using DiffEqCallbacks
using Statistics: mean, std
using Printf

# Opt-in per-step energy-closure monitor. Resolved once from ENV
# ("OPENTBEAD_ENERGY_MONITOR_CSV") in refresh_runtime_flags!(); empty string =
# off (the common case pays nothing — no callback is attached). When set,
# `run_simulation` records the conserved combination C = E_mech − W_load −
# W_drive + H_gen and the step size `dt` at EVERY accepted integrator step, then
# writes the time series to the CSV path. Because the closure is the exact,
# coordinate-robust accumulator identity (not an analytic dT/dt), its per-step
# increment ΔC localizes both a physics-bookkeeping bug (ΔC jumps where a force
# does work outside the accounted power channels) and a non-converged step (the
# reconstructed E_mech stops tracking the integrated W/H) at solver-step
# resolution, which the coarse `saveat` audit grid would alias away.
const ENERGY_MONITOR_PATH = Ref{String}("")

# Live job monitor (opt-in via OPENTBEAD_MONITOR_STREAM=1). When on, run_simulation
# attaches a throttled DiscreteCallback that prints one `DATA …` line of cheap,
# state-derived quantities (IR motion, cage speed, ball spin, temperatures) per
# accepted step. Consumed by the OpenBEARD/CAE GUI's Job Monitor for a live plot.
# Default off → byte-identical behavior to before.
const MONITOR_STREAM = Ref(false)
const MONITOR_STREAM_HZ = Ref(8.0)

# Opt-in graceful domain guard (OPENTBEAD_ISOUTOFDOMAIN=1). When on, `run_simulation`
# passes `_state_out_of_domain` as the integrator's `isoutofdomain` hook, so a HARD
# non-physical proposed state (non-finite, |r|≥¼D, quaternion-norm drift) makes the
# adaptive solver REJECT the step and retry with a smaller dt — instead of marching
# into garbage or hard-`error()`-ing like OPENTBEAD_RHS_SANITY. Default off →
# byte-identical solve. Soft regime exits (thin film, contact-angle bounds) are
# deliberately NOT included here (they are physical; rejecting them would
# manufacture false non-convergence).
const ISOUTOFDOMAIN_GUARD = Ref(false)

"""
    SimResult — Output of transient dynamic simulation.
"""
struct SimResult
    t::Vector{Float64}          # time samples [s] (dimensional)
    u::Matrix{Float64}          # state matrix (n_samples × n_state)
    scales::Scales
    params::ODEParams
    ca_axes::Any                # ComponentArray axes for state vector reconstruction
    retcode::Any
end

"""
    dedupe_time_series(t, u; atol=1e-12)

Drop duplicate or non-increasing time samples while preserving the latest
state written at a given physical time. This keeps `result.t` strictly
monotone so downstream finite-difference audits never see zero or negative
timesteps from solver callback/saveat interactions.
"""
function dedupe_time_series(t::Vector{Float64}, u::AbstractMatrix{<:Real}; atol::Float64=1e-12)
    n_t = length(t)
    n_t == size(u, 1) || error("Time/state length mismatch: $(n_t) vs $(size(u, 1))")
    n_t <= 1 && return copy(t), Matrix(u)

    keep = trues(n_t)
    last_kept = 1

    for i in 2:n_t
        dt = t[i] - t[last_kept]
        if dt <= atol
            keep[last_kept] = false
            last_kept = i
        else
            last_kept = i
        end
    end

    return t[keep], Matrix(u[keep, :])
end


"""
    _write_energy_monitor_csv(path, saved, scales; verbose=false)

Flush the per-accepted-step energy-closure history collected by the opt-in
`SavingCallback` (see `ENERGY_MONITOR_PATH`) to `path`, and print a headline that
localizes the worst step-to-step closure jump and the dt collapse.

`saved.saveval[k]` is the 6-tuple `(dt★, E_mech, C, H_gen, Q_amb, therm_resid)`
recorded at accepted step `k` (`dt★` nondimensional; energies in Joules). The CSV
adds two derived columns: `error_J = C − C(0)` (cumulative drift from the start)
and `dC_step_J = C[k] − C[k−1]` (the instantaneous per-step closure violation).
"""
function _write_energy_monitor_csv(path::String, saved, scales::Scales; verbose::Bool=false)
    n = length(saved.t)
    if n == 0
        @warn "energy monitor active but no steps were recorded; CSV not written" path
        return nothing
    end
    t_s   = [dim_time(scales, saved.t[k]) for k in 1:n]
    dt_s  = [saved.saveval[k][1] * scales.T for k in 1:n]
    Emech = [saved.saveval[k][2] for k in 1:n]
    C     = [saved.saveval[k][3] for k in 1:n]
    Hgen  = [saved.saveval[k][4] for k in 1:n]
    Qamb  = [saved.saveval[k][5] for k in 1:n]
    tres  = [saved.saveval[k][6] for k in 1:n]
    Rres  = [saved.saveval[k][7] for k in 1:n]

    errJ = C .- C[1]
    dC = zeros(n)
    @inbounds for k in 2:n
        dC[k] = C[k] - C[k-1]
    end

    open(path, "w") do io
        println(io, "t_s,dt_s,E_mech_J,C_J,error_J,dC_step_J,H_gen_J,Q_amb_J,therm_resid_J,power_residual_W")
        @inbounds for k in 1:n
            @printf(io, "%.10e,%.6e,%.10e,%.10e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n",
                    t_s[k], dt_s[k], Emech[k], C[k], errJ[k], dC[k], Hgen[k], Qamb[k], tres[k], Rres[k])
        end
    end

    # Headline — the whole point of per-step sampling is time localization, so
    # report WHERE the worst single-step closure jump and the dt minimum occur.
    # The save_start sample at t0 carries no real step (dt = 0); exclude it from
    # the dt-minimum so the headline reports the true smallest integrator step.
    pos = findall(>(0.0), dt_s)
    imin = isempty(pos) ? 1 : pos[argmin(@view dt_s[pos])]
    idC  = argmax(abs.(dC))
    ith  = argmax(abs.(tres))
    iR   = argmax(abs.(Rres))
    @printf("[energy-monitor] %d accepted steps → %s\n", n, path)
    @printf("  min dt          = %.3e s   @ t = %.4e s\n", dt_s[imin], t_s[imin])
    @printf("  max |ΔC|/step   = %.3e J   @ t = %.4e s  (instantaneous closure violation)\n", abs(dC[idC]), t_s[idC])
    @printf("  closure drift   = %.3e J   (|C(end) − C(0)|, cumulative)\n", abs(errJ[n]))
    @printf("  max |therm res| = %.3e J   @ t = %.4e s  (H_gen − Q_amb − Cp_stored)\n", abs(tres[ith]), t_s[ith])
    @printf("  max |power res| = %.3e W   @ t = %.4e s  (item #1b: dT/dt|du vs forces, per step)\n", abs(Rres[iR]), t_s[iR])
    return nothing
end


"""
    run_simulation(geom, mat, lub, trac, cage, config; verbose=false) → SimResult

Run full 6-DOF transient bearing dynamics simulation.

Steps:
1. Hertz precomputation
2. Nondimensionalization scales
3. Quasi-static initial conditions
4. Build ODE problem
5. Integrate with OrdinaryDiffEq.jl
6. Return dimensional results
"""
function run_simulation(geom::BearingGeometry, mat::MaterialParams,
    lub::LubricantParams, trac::TractionParams,
    cage::CageGeometry, config::SimulationConfig;
    u_start::Union{Nothing, Vector{Float64}}=nothing,
    alg=QNDF(autodiff=false),
    jac_prototype=nothing, colorvec=nothing,
    verbose::Bool=false,
    diagnostics::Bool=false)
    # Default solver: QNDF (quasi-constant-step BDF, autodiff=false). It reuses the
    # Jacobian across many steps, whereas Rosenbrock (Rodas5) re-evaluates the dense
    # finite-difference Jacobian every step — the dominant cost (~167 RHS/step).
    # Measured ~7-9x faster than Rodas5 here at matched accuracy (reldiff ~1e-6),
    # on both warm-start and ramp cases. Pass `alg=Rodas5(autodiff=false)` to revert.
    # Optional `jac_prototype`/`colorvec` (see build_sparse_jac) enable sparse
    # colored FD Jacobians for a further ~1.3-1.7x (arrowhead structure limits it).

    Z = geom.n_balls

    # 1. Hertz precompute
    h_inner, h_outer = create_bearing_hertz(geom, mat)
    verbose && println("Hertz inner Υ = $(h_inner.Upsilon) N/m^1.5")
    verbose && println("Hertz outer Υ = $(h_outer.Upsilon) N/m^1.5")

    # 2. Scales
    scales = Scales(geom, h_inner)
    verbose && println("Scales: Q=$(scales.Q) N, L=$(scales.L) m, T=$(scales.T) s")

    # 3. Quasi-static IC at full speed (for parameter calibration).
    # Config-aware method forwards delta_r_thermal + centrifugal_expansion so
    # the IC is consistent with the dynamic kernel's clearance model.
    verbose && println("Solving quasi-static equilibrium...")
    qs_full = solve_quasi_static(geom, mat, config; verbose=verbose)
    verbose && println("  QS converged: $(qs_full.converged)")
    verbose && println("  QS α_inner mean: $(mean(qs_full.alpha_inner))°")

    # 4. Build parameters (use full-speed QS for K_hertz, damping, conductances)
    params = build_params(geom, mat, lub, trac, cage, config, scales, h_inner, h_outer; qs=qs_full, verbose=verbose)

    # 5. Initial state
    if u_start !== nothing
        # Warm start from provided state
        if length(u_start) != n_state(geom)
            error("u_start length ($(length(u_start))) does not match n_state ($(n_state(geom)))")
        end
        u0_flat = copy(u_start)
        # We still need ca_axes for the wrapper, compute it from a dummy state
        dummy_state = init_state(geom, qs_full, config, lub)
        ca_axes = getaxes(nondim_state(dummy_state, scales, Z))
        verbose && println("  Warm start: state restored from provided vector")
    else
        # Cold start: compute IC from quasi-static equilibrium
        if config.t_ramp_end > 0.0
            qs_ic = solve_quasi_static(geom, mat, config;
                n_rpm=0.0, x0=qs_full.sol_vec, verbose=verbose)
            verbose && println("  IC computed at 0 RPM (ramp active)")
        else
            qs_ic = qs_full
        end
        u0 = init_state(geom, qs_ic, config, lub)
        u0_star = nondim_state(u0, scales, Z)

        # --- FLATTEN WORKAROUND: feed raw Vector{Float64} to bypass ComponentVector+sparse cache bug ---
        ca_axes = getaxes(u0_star)
        u0_flat = copy(getdata(u0_star))
    end

    # 6. ODE Problem
    t_end_star = nondim_time(scales, config.t_end)
    tspan = (0.0, t_end_star)

    # Output times
    dt_star = nondim_time(scales, config.dt_output)
    saveat = dt_star

    params_tuple = (params, ca_axes)  # wrap params AND ca_axes to avoid closure capture

    # Zero-allocation wrapper: reconstruct ComponentArray views without capturing local variables
    function rhs_wrapper!(du, u, p, t)
        du_ca = ComponentArray(du, p[2])
        u_ca  = ComponentArray(u, p[2])
        ode_rhs!(du_ca, u_ca, p, t)
        return nothing
    end

    f = jac_prototype === nothing ? ODEFunction(rhs_wrapper!) :
        ODEFunction(rhs_wrapper!; jac_prototype=jac_prototype, colorvec=colorvec)
    prob = ODEProblem(f, u0_flat, tspan, params_tuple)

    # ACCEL DIAGNOSTIC (only when verbose or diagnostics enabled)
    if verbose || diagnostics
    du0_flat = similar(u0_flat)
    prob.f(du0_flat, u0_flat, prob.p, 0.0)
    println("Checking initial du0...")
    println("Total NaNs in du0 = ", sum(isnan.(du0_flat)))
    if sum(isnan.(du0_flat)) > 0
        println("Variables with NaN in du0:")
        # We need a quick var_name def here to avoid scope issues
        function var_name_du(ca, idx)
            ks = collect(keys(ca))
            offset = 1
            for k in ks
                val = getproperty(ca, k)
                len = length(val)
                if idx < offset + len
                    if typeof(val) <: ComponentVector
                        sub_offset = idx - offset + 1
                        return string(k, ".", var_name_du(val, sub_offset))
                    else
                        return string(k, "[", idx - offset + 1, "]")
                    end
                end
                offset += len
            end
            return "Unknown"
        end
        u0_ca_du = ComponentArray(u0_flat, ca_axes)
        nan_indices = findall(isnan.(du0_flat))
        for i in nan_indices
            println("  - ", var_name_du(u0_ca_du, i))
        end
    end
    du_test = zeros(length(u0_flat))
    f(du_test, u0_flat, params_tuple, 0.0)
    du_ca = ComponentArray(du_test, ca_axes)
    println("MAX x_b accel = ", maximum(abs.(du_ca.ball.vel.vx)))
    println("MAX r_b accel = ", maximum(abs.(du_ca.ball.vel.vr)))
    println("MAX theta_dot accel = ", maximum(abs.(du_ca.ball.vel.theta_dot)))
    println("IR x accel = ", du_ca.ir.vel.vx)
    println("IR vgam_y accel = ", du_ca.ir.vel.vgam_y_dot)
    end  # if verbose || diagnostics

    # Callbacks: progress only
    # Quaternion normalization is handled by Baumgarte stabilization in the RHS,
    # eliminating discrete callbacks that destroy FBDF Nordsieck history matrix.
    # Progress bar callback (only when verbose)
    if verbose
    t_last_wall = Ref(0.0)
    function update_progress_bar!(integrator)
        wall_now = time()
        if wall_now - t_last_wall[] > 0.1  # 10 Hz throttling
            t_dim = integrator.t * scales.T
            perc = clamp(t_dim / config.t_end * 100, 0.0, 100.0)
            n_bars = Int(floor(perc / 2))
            bar_str = "█"^n_bars * "░"^(50 - n_bars)
            @printf("\r  [ODE] |%s| %5.1f%%  t=%.4e s  dt=%.2e s",
                    bar_str, perc, t_dim, integrator.dt * scales.T)
            flush(stdout)
            t_last_wall[] = wall_now
        end
        return nothing
    end
    cb_prog = DiscreteCallback(
        (u, t, integrator) -> true,
        update_progress_bar!;
        save_positions = (false, false),
    )
    end  # if verbose

    # Optional dt-collapse diagnostic (opt-in: OPENTBEAD_DEBUG_DT_COLLAPSE=1).
    # ENV is read ONCE here at solve setup, never in the integration loop.
    # The previous version was always attached and gated on a leftover
    # case-specific magic time (t > 258.4) — removed.
    debug_dt_collapse = lowercase(strip(get(ENV, "OPENTBEAD_DEBUG_DT_COLLAPSE", ""))) in ("1", "true", "yes", "on")
    function step_diagnostic_cb(integrator)
        u_ca = ComponentArray(integrator.u, ca_axes)
        dx_pk = u_ca.ball[1].pos.x - u_ca.cage.pos.x
        r_abs_b = params_tuple[1].geom.d_m/2 + u_ca.ball[1].pos.r
        dth_pk_rad = u_ca.ball[1].pos.theta - u_ca.cage.pos.theta
        dth_pk = atan(sin(dth_pk_rad), cos(dth_pk_rad)) * r_abs_b
        @printf("\n  ⚠ [dt COLLAPSE at t=%.6e, dt=%.2e s] ball[1] dx_pk=%.3e, dth_pk=%.3e\n",
                integrator.t * scales.T, integrator.dt * scales.T, dx_pk, dth_pk)
    end
    cb_diag = debug_dt_collapse ? DiscreteCallback(
        (u, t, integrator) -> integrator.dt < 1e-9,
        step_diagnostic_cb;
        save_positions=(false, false)
    ) : nothing
    # Assemble the active callbacks. The energy monitor (opt-in via
    # OPENTBEAD_ENERGY_MONITOR_CSV) is a SavingCallback that records, at every
    # accepted step, the conserved closure combination C and the dt telemetry —
    # localizing physics drift / dt collapse below the coarse `saveat` grid.
    saved_em = nothing
    cb_list = Any[]
    verbose && push!(cb_list, cb_prog)
    cb_diag !== nothing && push!(cb_list, cb_diag)
    if !isempty(ENERGY_MONITOR_PATH[])
        saved_em = SavedValues(Float64, NTuple{7, Float64})
        function save_energy_monitor(u, t, integrator)
            u_ca = ComponentArray(u, ca_axes)
            eb = compute_energy_budget(u_ca, params, t, scales)
            E_mech = total_mechanical(eb)
            C = E_mech - eb.W_load - eb.W_drive + eb.H_gen_total
            therm_resid = eb.H_gen_total - eb.Q_amb_total - eb.Cp_stored
            # Item #1b at per-step resolution: instantaneous power residual from du.
            R = compute_metriplectic_budget(u_ca, params, t, scales).power_residual
            return (integrator.dt, E_mech, C, eb.H_gen_total, eb.Q_amb_total, therm_resid, R)
        end
        push!(cb_list, SavingCallback(save_energy_monitor, saved_em))
    end
    # Live job-monitor stream (opt-in via OPENTBEAD_MONITOR_STREAM): one throttled
    # `DATA …` line of cheap state-derived quantities per accepted step, to stdout.
    if MONITOR_STREAM[]
        t_last_mon = Ref(0.0)
        function stream_monitor!(integrator)
            wall = time()
            if wall - t_last_mon[] > (1.0 / MONITOR_STREAM_HZ[])
                u_ca = ComponentArray(integrator.u, ca_axes)
                t_dim = integrator.t * scales.T
                pct = clamp(t_dim / config.t_end * 100, 0.0, 100.0)
                irp = u_ca.ir.pos
                ir_ax = dim_length(scales, irp.x) * 1e6
                ir_rad = hypot(dim_length(scales, irp.y), dim_length(scales, irp.z)) * 1e6
                ir_tilt = hypot(irp.vgam_y, irp.vgam_z) * 1e6
                cv = cage_vel_view(u_ca, Z)
                cage_spin = dim_angvel(scales, cv[4])
                omega_ir_dim = params.load.omega_ir * scales.W
                gamma = params.geom.D / params.geom.d_m
                omega_cage_kin = 0.5 * omega_ir_dim * (1 - gamma * cos(params.geom.alpha_0))
                cage_ratio = omega_cage_kin != 0 ? cage_spin / omega_cage_kin : 0.0
                bv = ball_vel_view(u_ca, 1, Z)
                b1 = sqrt(dim_angvel(scales, bv.omega_x)^2 +
                          dim_angvel(scales, bv.omega_y)^2 +
                          dim_angvel(scales, bv.omega_z)^2)
                T = u_ca.thermal
                @printf("DATA t=%.6e pct=%.2f dt=%.3e ir_rad_um=%.4f ir_ax_um=%.4f ir_tilt_urad=%.3f cage_spin=%.4f cage_ratio=%.5f ball1_spin=%.3f T_ir=%.3f T_or=%.3f T_ball=%.3f\n",
                        t_dim, pct, integrator.dt * scales.T, ir_rad, ir_ax, ir_tilt,
                        cage_spin, cage_ratio, b1, T[1], T[2], T[3])
                flush(stdout)
                t_last_mon[] = wall
            end
            return nothing
        end
        push!(cb_list, DiscreteCallback((u, t, integrator) -> true, stream_monitor!;
                                        save_positions=(false, false)))
    end
    cb_all = isempty(cb_list) ? nothing : CallbackSet(cb_list...)


    # Block-wise absolute tolerances (opt-in via IntegratorConfig.blockwise_atol):
    # the state mixes O(1) positions, ~350 K temperatures and unboundedly
    # growing accumulators — a scalar atol makes the controller chase noise on
    # blocks where it buys no accuracy. Built ONCE here (not in the hot loop).
    ic_run = config.integrator
    abstol_arg = if ic_run.blockwise_atol
        atv = fill(ic_run.atol, length(u0_flat))
        at_ca = ComponentArray(atv, ca_axes)
        at_ca.thermal .= ic_run.atol_thermal
        at_ca.heat .= ic_run.atol_accum
        # Quaternion atol factor (× ic_run.atol). The unit quaternions track ball
        # SPIN (fast), so a tight factor makes them the dt-limiter at full speed
        # (profiling: |du/(atol+rtol|u|)| ~4500, dominating the error norm). For a
        # SPHERE the orientation only feeds slip via R(q)·ω, so resolving it tighter
        # than the mechanical DOF buys little accuracy but costs steps. Default kept
        # at 0.1 (legacy); set OPENTBEAD_QUAT_ATOL_FACTOR=1 (or larger) to relieve
        # the dt suppression for long full-speed runs.
        quat_atol_factor = try
            parse(Float64, get(ENV, "OPENTBEAD_QUAT_ATOL_FACTOR", "0.1"))
        catch
            0.1
        end
        for j in 1:Z
            at_ca.ball[j].pos.q0 = quat_atol_factor * ic_run.atol
            at_ca.ball[j].pos.q1 = quat_atol_factor * ic_run.atol
            at_ca.ball[j].pos.q2 = quat_atol_factor * ic_run.atol
            at_ca.ball[j].pos.q3 = quat_atol_factor * ic_run.atol
        end
        atv
    else
        ic_run.atol
    end

    # Optional graceful domain guard (opt-in via OPENTBEAD_ISOUTOFDOMAIN): on a HARD
    # non-physical proposed state, reject + shrink dt instead of marching into
    # garbage. Off by default → identical kwargs/behavior as before.
    solve_kw = (; reltol=config.integrator.rtol, abstol=abstol_arg,
        dtmax=config.integrator.h_max / scales.T,
        saveat=saveat, maxiters=config.integrator.max_steps,
        callback=cb_all, progress=verbose)
    sol = if ISOUTOFDOMAIN_GUARD[]
        solve(prob, alg; solve_kw...,
            isoutofdomain = (u, p, t) -> _state_out_of_domain(ComponentArray(u, p[2]), p[1]))
    else
        solve(prob, alg; solve_kw...)
    end

    verbose && println() # Clear progress bar
    verbose && println("  ODE retcode: $(sol.retcode)")
    verbose && println("  $(length(sol.t)) time points saved")

    # Flush the per-step energy-closure monitor (no-op unless opt-in).
    if saved_em !== nothing
        _write_energy_monitor_csv(ENERGY_MONITOR_PATH[], saved_em, scales; verbose=verbose)
    end

    # 8. Package results
    t_dim = dim_time.(Ref(scales), sol.t)
    u_mat = hcat(sol.u...)'  # (n_time × n_state)
    t_dim, u_mat = dedupe_time_series(t_dim, u_mat)

    return SimResult(t_dim, u_mat, scales, params, ca_axes, sol.retcode)
end

"""
    run_convergence_scan(geom, mat, lub, trac, cage, config;
        h_max_values=[2e-6, 1e-6, 5e-7, 2e-7, 1e-7],
        symmetry_threshold=1e-3) → DataFrame-like output

Run the same simulation with different `h_max` values and report symmetry metrics.
Returns a vector of NamedTuples with convergence diagnostics.

Used for TC-PHY-006 numerical robustness validation.
"""
function run_convergence_scan(geom::BearingGeometry, mat::MaterialParams,
    lub::LubricantParams, trac::TractionParams,
    cage::CageGeometry, config::SimulationConfig;
    h_max_values::Vector{Float64}=[2e-6, 1e-6, 5e-7, 2e-7, 1e-7],
    symmetry_threshold::Float64=1e-3)

    Z = geom.n_balls
    results = []

    for hm in h_max_values
        ic_mod = IntegratorConfig(
            rtol=config.integrator.rtol,
            atol=config.integrator.atol,
            h_max=hm,
            max_steps=config.integrator.max_steps,
            eps_contact=config.integrator.eps_contact
        )
        config_mod = SimulationConfig(
            t_end=config.t_end,
            dt_output=config.dt_output,
            inner_race_speed=config.inner_race_speed,
            outer_race_speed=config.outer_race_speed,
            F_axial=config.F_axial,
            F_radial=config.F_radial,
            t_ramp_end=config.t_ramp_end,
            mu_spin=config.mu_spin,
            c_structural=config.c_structural,
            zeta=config.zeta,
            alpha2_relax_time=config.alpha2_relax_time,
            delta_r_thermal=config.delta_r_thermal,
            integrator=ic_mod,
            churning=config.churning,
            thermal=config.thermal
        )

        @printf("  h_max = %.1e ... ", hm)
        flush(stdout)

        sim = run_simulation(geom, mat, lub, trac, cage, config_mod)

        # Compute per-ball Q_i symmetry at each saved time
        n_t = length(sim.t)
        first_qi_gt = NaN
        first_qo_gt = NaN
        peak_qi_std = 0.0
        peak_qo_std = 0.0
        peak_qi_time = 0.0
        peak_qo_time = 0.0

        for k in 1:n_t
            t_star = nondim_time(sim.scales, sim.t[k])
            u_ca = ComponentArray(sim.u[k, :], sim.ca_axes)
            fo = field_output_kernel(t_star, u_ca, sim.params)
            qi_vals = [fo[j].Q_i for j in 1:Z]
            qo_vals = [fo[j].Q_o for j in 1:Z]
            qi_std = std(qi_vals)
            qo_std = std(qo_vals)

            if qi_std > symmetry_threshold && isnan(first_qi_gt)
                first_qi_gt = sim.t[k]
            end
            if qo_std > symmetry_threshold && isnan(first_qo_gt)
                first_qo_gt = sim.t[k]
            end
            if qi_std > peak_qi_std
                peak_qi_std = qi_std
                peak_qi_time = sim.t[k]
            end
            if qo_std > peak_qo_std
                peak_qo_std = qo_std
                peak_qo_time = sim.t[k]
            end
        end

        @printf("PEAK_QI_STD=%.4e  FIRST_GT=%.4e s\n", peak_qi_std,
            isnan(first_qi_gt) ? NaN : first_qi_gt)

        push!(results, (
            h_max=hm,
            retcode=sim.retcode,
            n_steps=n_t,
            first_qi_gt=first_qi_gt,
            first_qo_gt=first_qo_gt,
            peak_qi_std=peak_qi_std,
            peak_qo_std=peak_qo_std,
            peak_qi_time=peak_qi_time,
            peak_qo_time=peak_qo_time,
        ))
    end

    # Print summary table
    println("\n  ── Convergence Scan Summary ──")
    @printf("  %-10s  %-14s  %-14s  %-12s  %-12s\n",
        "h_max", "FIRST_QI_GT", "FIRST_QO_GT", "PEAK_QI_STD", "PEAK_QO_STD")
    for r in results
        @printf("  %-10.1e  %-14s  %-14s  %-12.4e  %-12.4e\n",
            r.h_max,
            isnan(r.first_qi_gt) ? "NaN" : @sprintf("%.4e s", r.first_qi_gt),
            isnan(r.first_qo_gt) ? "NaN" : @sprintf("%.4e s", r.first_qo_gt),
            r.peak_qi_std, r.peak_qo_std)
    end

    return results
end
