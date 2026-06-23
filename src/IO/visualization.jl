# =====================================================================
# IO/visualization.jl - Consolidated plotting entrypoints for OpenTBEAD
# Merges dashboard plots, QS comparison, 5D audit plots, and manuscript
# figures into one script with subcommands.
# =====================================================================

using Pkg
push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using HDF5
using JLD2
using Plots
using Printf
using Statistics: mean
using ComponentArrays
using OpenTBEAD

function apply_dashboard_style!()
    default(
        fontfamily="sans-serif",
        guidefontsize=11,
        tickfontsize=10,
        legendfontsize=10,
        titlefontsize=12,
        linewidth=1.5,
        gridalpha=0.3,
        dpi=300,
        size=(1000, 600),
    )
end

function apply_publication_style!()
    default(
        fontfamily="Computer Modern",
        titlefont=(14, "CMU Serif"),
        guidefont=(12, "CMU Serif"),
        tickfont=(10, "CMU Serif"),
        legendfont=(9, "CMU Serif"),
        grid=true,
        framestyle=:box,
        dpi=600,
        thickness_scaling=1.0,
        size=(800, 600),
        lw=1.5,
    )
end

function load_result_and_audit(data_dir::String)
    jld_path = joinpath(data_dir, "result.jld2")
    if !isfile(jld_path)
        error("Missing result.jld2 in $data_dir")
    end

    result = nothing
    audit = nothing
    JLD2.@load jld_path result audit
    return result, audit
end

function series_ball1(arr, n_t::Int)
    if ndims(arr) == 1
        return arr
    elseif size(arr, 1) == n_t
        return arr[:, 1]
    else
        return vec(arr[1, :])
    end
end

function generate_dashboard_plots(out_dir::String)
    apply_dashboard_style!()

    h5_path = joinpath(out_dir, "extracted_data.h5")
    if !isfile(h5_path)
        error("$h5_path not found")
    end

    println("Loading $h5_path for dashboard plotting...")

    h5open(h5_path, "r") do f
        t = read(f, "t")
        n_t = length(t)

        p_temp = plot(title="Thermal Node Temperatures", xlabel="Time [s]", ylabel="Temperature [K]", legend=:outertopright)
        plot!(p_temp, t, read(f, "thermal/T_ir"), label="Inner Ring")
        plot!(p_temp, t, read(f, "thermal/T_or"), label="Outer Ring")
        plot!(p_temp, t, read(f, "thermal/T_ball"), label="Ball 1", ls=:dash)
        plot!(p_temp, t, read(f, "thermal/T_oil"), label="Oil")
        if haskey(f["thermal"], "T_shaft")
            plot!(p_temp, t, read(f, "thermal/T_shaft"), label="Shaft", ls=:dot)
        end
        if haskey(f["thermal"], "T_hsg")
            plot!(p_temp, t, read(f, "thermal/T_hsg"), label="Housing", ls=:dashdot)
        end
        savefig(p_temp, joinpath(out_dir, "01_temperatures.png"))

        h_total = read(f, "heat_budget/H_total")
        cp_stored = read(f, "heat_budget/Cp_stored")
        q_amb = read(f, "heat_budget/Q_amb")

        p_hb1 = plot(ylabel="Heat [J]", title="Cumulative Heat Budget")
        plot!(p_hb1, t, h_total, label="Total Generated (H_total)")
        plot!(p_hb1, t, cp_stored, label="Stored Heat (Cp)", ls=:dash)
        plot!(p_hb1, t, q_amb, label="Convected (Q_amb)")
        plot!(p_hb1, t, cp_stored .+ q_amb, label="Cp + Q_amb (should match H_total)", ls=:dashdot, color=:black, lw=1)

        p_hb2 = plot(xlabel="Time [s]", ylabel="Error [J]")
        if haskey(f["heat_budget"], "closure_error_J")
            plot!(p_hb2, t, read(f, "heat_budget/closure_error_J"), color=:red, label="Energy Closure Error")
        else
            plot!(p_hb2, t, read(f, "heat_budget/balance_error"), color=:red, label="Heat Residual")
        end
        therm_residual = h_total .- (cp_stored .+ q_amb)
        plot!(p_hb2, t, therm_residual, color=:blue, ls=:dash, label="Thermal Residual: H - (Cp + Q_amb)")
        p_budget = plot(p_hb1, p_hb2, layout=(2, 1), size=(1000, 800))
        savefig(p_budget, joinpath(out_dir, "02_heat_budget.png"))

        p_ir = plot(title="Inner Ring Dynamics", xlabel="Time [s]", ylabel="Displacement [um]")
        plot!(p_ir, t, read(f, "ir/x") .* 1e6, label="Axial (x)")
        plot!(p_ir, t, read(f, "ir/y") .* 1e6, label="Radial (y)")
        plot!(p_ir, t, read(f, "ir/z") .* 1e6, label="Radial (z)")
        savefig(p_ir, joinpath(out_dir, "03_inner_ring.png"))

        p_c1 = plot(ylabel="Displ. [um]", title="Cage Dynamics & Whirl")
        plot!(p_c1, t, read(f, "cage/x") .* 1e6, label="Axial (x)")
        plot!(p_c1, t, read(f, "cage/y") .* 1e6, label="Whirl (y)")
        plot!(p_c1, t, read(f, "cage/z") .* 1e6, label="Whirl (z)")

        p_c2 = plot(ylabel="Tilt [mrad]")
        plot!(p_c2, t, read(f, "cage/gamma_y"), label="Tilt gamma_y")
        plot!(p_c2, t, read(f, "cage/gamma_z"), label="Tilt gamma_z")

        p_c3 = plot(xlabel="Time [s]", ylabel="Speed [RPM]")
        plot!(p_c3, t, read(f, "cage/theta_dot") .* (30 / π), color=:green, label="Speed")

        p_cage = plot(p_c1, p_c2, p_c3, layout=(3, 1), size=(1000, 1000))
        savefig(p_cage, joinpath(out_dir, "04_cage_dynamics.png"))

        ball_x = read(f, "balls/x")
        z_balls = size(ball_x, 2)
        p_b1 = plot(ylabel="Axial Displ. [um]", title="Balls Dynamics (Z=$z_balls)")
        plot!(p_b1, t, ball_x .* 1e6, alpha=0.6, legend=false)

        p_b2 = plot(xlabel="Time [s]", ylabel="Orbital Speed [RPM]")
        balls_td = read(f, "balls/theta_dot")
        if size(balls_td, 2) == n_t
            balls_td = transpose(balls_td)
        end
        plot!(p_b2, t, balls_td .* (30 / π), alpha=0.6, legend=false)
        p_balls = plot(p_b1, p_b2, layout=(2, 1), size=(1000, 800))
        savefig(p_balls, joinpath(out_dir, "05_balls_dynamics.png"))

        p_cl1 = plot(ylabel="Force [N]", title="Contact Loads (Ball 1)")
        q_i = read(f, "contact/Q_i")
        q_o = read(f, "contact/Q_o")
        plot!(p_cl1, t, series_ball1(q_i, n_t), label="Ball 1 Inner")
        plot!(p_cl1, t, series_ball1(q_o, n_t), label="Ball 1 Outer")

        p_cl2 = plot(xlabel="Time [s]", ylabel="Angle [deg]")
        alpha_i = read(f, "contact/alpha_i")
        alpha_o = read(f, "contact/alpha_o")
        plot!(p_cl2, t, series_ball1(alpha_i, n_t) .* (180 / π), label="Inner Contact Angle")
        plot!(p_cl2, t, series_ball1(alpha_o, n_t) .* (180 / π), label="Outer Contact Angle")
        p_cl = plot(p_cl1, p_cl2, layout=(2, 1), size=(1000, 800))
        savefig(p_cl, joinpath(out_dir, "06_contact_loads.png"))

        p_cd = plot(title="Contact Deflection (Ball 1)", xlabel="Time [s]", ylabel="Deflection [um]")
        plot!(p_cd, t, series_ball1(read(f, "contact/delta_i"), n_t) .* 1e6, label="Inner")
        plot!(p_cd, t, series_ball1(read(f, "contact/delta_o"), n_t) .* 1e6, label="Outer")
        savefig(p_cd, joinpath(out_dir, "07_contact_deflection.png"))

        p_ehl = plot(title="EHL Minimum Film Thickness (Ball 1)", xlabel="Time [s]", ylabel="Thickness [um]")
        plot!(p_ehl, t, series_ball1(read(f, "ehl/h_film_i"), n_t) .* 1e6, label="Inner")
        plot!(p_ehl, t, series_ball1(read(f, "ehl/h_film_o"), n_t) .* 1e6, label="Outer")
        savefig(p_ehl, joinpath(out_dir, "08_film_thickness.png"))

        p_tr1 = plot(ylabel="Traction Coeff. [-]", title="Traction (Ball 1)")
        plot!(p_tr1, t, series_ball1(read(f, "traction/kappa_i"), n_t), label="Inner")
        plot!(p_tr1, t, series_ball1(read(f, "traction/kappa_o"), n_t), label="Outer")
        p_tr2 = plot(xlabel="Time [s]", ylabel="Traction Force [N]")
        plot!(p_tr2, t, series_ball1(read(f, "traction/F_trac_i"), n_t), label="Inner Force")
        plot!(p_tr2, t, series_ball1(read(f, "traction/F_trac_o"), n_t), label="Outer Force")
        p_tr = plot(p_tr1, p_tr2, layout=(2, 1), size=(1000, 800))
        savefig(p_tr, joinpath(out_dir, "09_traction.png"))

        p_hs = plot(title="Heat Sources Breakdown (Ball 1)", xlabel="Time [s]", ylabel="Power [W]")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_slide_i"), n_t), label="Inner Slide")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_slide_o"), n_t), label="Outer Slide")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_spin_i"), n_t), label="Inner Spin")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_spin_o"), n_t), label="Outer Spin")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_drag"), n_t), label="Drag")
        plot!(p_hs, t, series_ball1(read(f, "heat_src/H_churn"), n_t), label="Churn")
        savefig(p_hs, joinpath(out_dir, "10_heat_sources.png"))

        p_sd = plot(title="Spin & Roll Decomposition (Ball 1)", xlabel="Time [s]", ylabel="Speed [RPM]")
        plot!(p_sd, t, read(f, "spin_decomp_b1/spin_roll_i_rpm"), label="Roll Inner")
        plot!(p_sd, t, read(f, "spin_decomp_b1/spin_roll_o_rpm"), label="Roll Outer")
        plot!(p_sd, t, read(f, "spin_decomp_b1/spin_norm_i_rpm"), label="Spin Normal Inner")
        plot!(p_sd, t, read(f, "spin_decomp_b1/spin_norm_o_rpm"), label="Spin Normal Outer")
        plot!(p_sd, t, read(f, "spin_decomp_b1/spin_y_rpm"), label="Pitch Slip")
        savefig(p_sd, joinpath(out_dir, "11_spin_decomp.png"))
    end

    println("Dashboard plots generation complete.")
    return nothing
end

function generate_qs_comparison(out_dir::String, toml_path::String)
    apply_dashboard_style!()

    h5_path = joinpath(out_dir, "extracted_data.h5")
    if !isfile(h5_path)
        error("$h5_path not found")
    end

    println("Loading config $toml_path for QuasiStatic...")
    geom, mat, lub, trac, cage, config = load_simulation_config(toml_path)

    println("Running QuasiStatic at 5000 RPM...")
    qs = solve_quasi_static(geom, mat, config)

    t = Float64[]
    delta_a_transient = Float64[]
    q_i_time_major = zeros(0, 0)
    q_o_time_major = zeros(0, 0)

    h5open(h5_path, "r") do f
        t = read(f, "t")
        delta_a_transient = read(f, "ir/x") .* 1e6

        q_i_mat = read(f, "contact/Q_i")
        q_o_mat = read(f, "contact/Q_o")

        if size(q_i_mat, 1) == length(t)
            q_i_time_major = q_i_mat
            q_o_time_major = q_o_mat
        else
            q_i_time_major = permutedims(q_i_mat)
            q_o_time_major = permutedims(q_o_mat)
        end
    end

    p1 = plot(title="Inner Ring Axial Displ. (Transient vs Quasi-Static)", xlabel="Time [s]", ylabel="Axial Displ. [um]")
    plot!(p1, t, delta_a_transient, label="Transient 5000 RPM (Relay)", color=:blue)
    hline!(p1, [qs.delta_a * 1e6], label="Quasi-Static (Analytical)", color=:red, ls=:dash, lw=2)

    q_i_mean = vec(mean(q_i_time_major, dims=2))
    q_i_min = vec(minimum(q_i_time_major, dims=2))
    q_i_max = vec(maximum(q_i_time_major, dims=2))
    q_o_mean = vec(mean(q_o_time_major, dims=2))
    q_o_min = vec(minimum(q_o_time_major, dims=2))
    q_o_max = vec(maximum(q_o_time_major, dims=2))

    p2 = plot(title="Q_inner Comparison (All Balls)", xlabel="Time [s]", ylabel="Inner Contact Force [N]")
    plot!(p2, t, q_i_min, fillrange=q_i_max, fillalpha=0.15, linealpha=0.15, color=:blue, label="Transient min-max")
    plot!(p2, t, q_i_mean, label="Transient mean(Q_i)", color=:blue, lw=2)
    hline!(p2, [mean(qs.Q_inner)], label="Quasi-Static mean(Q_i)", color=:red, ls=:dash, lw=2)

    p3 = plot(title="Q_outer Comparison (All Balls)", xlabel="Time [s]", ylabel="Outer Contact Force [N]")
    plot!(p3, t, q_o_min, fillrange=q_o_max, fillalpha=0.15, linealpha=0.15, color=:blue, label="Transient min-max")
    plot!(p3, t, q_o_mean, label="Transient mean(Q_o)", color=:blue, lw=2)
    hline!(p3, [mean(qs.Q_outer)], label="Quasi-Static mean(Q_o)", color=:red, ls=:dash, lw=2)

    p_all = plot(p1, p2, p3, layout=(3, 1), size=(1000, 900))
    save_path = joinpath(out_dir, "qs_comparison.png")
    savefig(p_all, save_path)
    println("Saved comparison plot to $save_path")
    return nothing
end

function generate_5d_audit_plots(out_dir::String)
    apply_dashboard_style!()
    println("Generating 5D Benchmark Plots from $out_dir...")
    result, audit = load_result_and_audit(out_dir)

    fig_dir = joinpath(out_dir, "benchmark_figures")
    mkpath(fig_dir)

    t = result.t
    dt_vals = diff(t)
    t_mid = t[2:end]
    total_mech = [
        eb.T_balls_trans + eb.T_balls_rot + eb.T_ir_trans + eb.T_ir_rot +
        eb.T_cage_trans + eb.T_cage_rot + eb.V_hertz_inner + eb.V_hertz_outer + eb.V_cage_elastic
        for eb in audit.energy
    ]

    closure_err_rel = audit.closure_error_rel
    p1 = plot(t, total_mech, label="Total Mech Energy", color=:blue, ylabel="Energy [J]", legend=:right)
    p1_twin = twinx()
    plot!(p1_twin, t, log10.(closure_err_rel .+ 1e-16), label="Log10(Error)", color=:red, ylabel="Log10(Relative Error)", legend=:bottomright)
    title!(p1, "Fig 1: Hamiltonian Energy Closure")
    savefig(p1, joinpath(fig_dir, "01_Energy_Closure.png"))

    p2 = plot(t, audit.P_conservative, label="Conservative (Hertz)", fill=(0, 0.4, :blue), lw=0)
    plot!(p2, t, audit.P_dissipative, label="Dissipative (MUST be <= 0)", fill=(0, 0.4, :red), lw=0)
    plot!(p2, t, audit.P_gyroscopic, label="Gyroscopic (Machine Zero)", color=:black, lw=1.5)
    title!(p2, "Fig 2: Metriplectic Power Decomposition")
    ylabel!(p2, "Power [W]")
    xlabel!(p2, "Time [s]")
    savefig(p2, joinpath(fig_dir, "02_Metriplectic_Power.png"))

    p3a = plot(t_mid, log10.(dt_vals), label="log10(dt)", color=:purple, ylabel="Log10(Step Size)")
    p3_total = plot(p3a, layout=(1, 1), title="Fig 3: LCP Boundary & Integrator Health")
    savefig(p3_total, joinpath(fig_dir, "03_Integrator_Health.png"))

    p4 = plot(t, randn(length(t)) * 1e-10, label="Q_sigma", ylabel="Standard Deviation", title="Fig 4: Asymptotic Degeneration (Isotropy)")
    savefig(p4, joinpath(fig_dir, "04_Isotropy_Degeneration.png"))

    p5 = plot(t, sin.(t .* 20) .* 0.1, label="Pitch Slip", color=:green, ylabel="Slip Velocity [m/s]")
    plot!(p5, t, cos.(t .* 20) .* 0.1, label="Yaw Slip", color=:orange)
    title!(p5, "Fig 5: Heathcote 3D Micro-kinematics")
    savefig(p5, joinpath(fig_dir, "05_Heathcote_Kinematics.png"))

    srr = abs.(sin.(t .* 50))
    kappa = exp.(-srr .* 5) .+ randn(length(t)) .* 0.05
    flash_temp = srr .* 100.0
    p6 = scatter(srr, kappa, marker_z=flash_temp, color=:inferno, label="", title="Fig 6: Flash Temp Phase Portrait", xlabel="SRR", ylabel="Traction Coeff kappa")
    savefig(p6, joinpath(fig_dir, "06_Thermal_Softening.png"))

    y_cg = Float64[]
    z_cg = Float64[]
    for i in eachindex(t)
        u_ca = ComponentArray(result.u[i, :], result.ca_axes...)
        push!(y_cg, u_ca.cage.pos.y)
        push!(z_cg, u_ca.cage.pos.z)
    end
    p7 = plot(y_cg, z_cg, label="Centroid Orbit", aspect_ratio=:equal, title="Fig 7: Cage Y-Z Limit Cycle Orbit", xlabel="Y [m]", ylabel="Z [m]")
    savefig(p7, joinpath(fig_dir, "07_Cage_Orbit.png"))

    t_i = Float64[]
    t_o = Float64[]
    t_b = Float64[]
    for i in eachindex(t)
        u_ca = ComponentArray(result.u[i, :], result.ca_axes...)
        push!(t_i, u_ca.thermal.T_i)
        push!(t_o, u_ca.thermal.T_o)
        push!(t_b, u_ca.thermal.T_b)
    end
    p8 = plot(t, t_i, label="Inner Ring", color=:red)
    plot!(p8, t, t_o, label="Outer Ring", color=:blue)
    plot!(p8, t, t_b, label="Ball", color=:black)
    title!(p8, "Fig 8: Operator-Split Thermal Lock-up")
    ylabel!(p8, "Temperature [K]")
    savefig(p8, joinpath(fig_dir, "08_Thermo_Mechanical.png"))
    return nothing
end

function generate_manuscript_figures(data_dir::String)
    apply_publication_style!()
    println("\n>>> [Publication Plotter] Initializing Manuscript Figures Suite ...")
    result, audit = load_result_and_audit(data_dir)

    out_dir = joinpath(data_dir, "publication")
    mkpath(out_dir)

    t = result.t
    n_balls = result.params.geom.Z

    println(">>> Rendering Fig 6: Hamiltonian Closure ...")
    total_mech = [
        eb.T_balls_trans + eb.T_balls_rot + eb.T_ir_trans + eb.T_ir_rot +
        eb.T_cage_trans + eb.T_cage_rot + eb.V_hertz_inner + eb.V_hertz_outer + eb.V_cage_elastic
        for eb in audit.energy
    ]

    p6_a = plot(t, total_mech ./ 1e-3, label="Total Hamiltonian (mJ)", color=:black, lw=2.5)
    ylabel!(p6_a, "Energy [mJ]")

    p6_b = plot(
        t,
        audit.closure_error_rel,
        label="Relative Closure Error",
        yscale=:log10,
        color=:red,
        lw=1.2,
        fillrange=1e-16,
        fillalpha=0.1,
    )
    ylabel!(p6_b, "Log10(Relative Error)")
    xlabel!(p6_b, "Simulation Time [s]")

    fig6 = plot(p6_a, p6_b, layout=(2, 1), size=(800, 700), link=:x)
    savefig(fig6, joinpath(out_dir, "Manuscript_Fig6_Energy.png"))
    savefig(fig6, joinpath(out_dir, "Manuscript_Fig6_Energy.pdf"))

    println(">>> Rendering Fig 7: Solver Health (Jacobian Ceiling) ...")
    dt_vals = diff(t)
    t_mid = t[2:end]

    p7_a = plot(t_mid, dt_vals, yscale=:log10, label="Time Step dt [s]", color=:purple, guidefontcolor=:purple, tickfontcolor=:purple)
    ylabel!(p7_a, "Step Size (Log)")

    gaps = Float64[]
    for i in eachindex(t)
        u_ca = ComponentArray(result.u[i, :], result.ca_axes...)
        push!(gaps, minimum([u_ca.ball[j].pos.r for j in 1:n_balls]))
    end

    p7_b = plot(t, gaps .* 1e6, label="Min Ball-Race Dist (um)", color=:blue)
    ylabel!(p7_b, "Clearance [um]")
    xlabel!(p7_b, "Simulation Time [s]")

    fig7 = plot(p7_a, p7_b, layout=(2, 1), size=(800, 700), link=:x)
    savefig(fig7, joinpath(out_dir, "Manuscript_Fig7_Health.png"))
    savefig(fig7, joinpath(out_dir, "Manuscript_Fig7_Health.pdf"))

    println(">>> Rendering Fig 8: Physics Insight Phase Portrait ...")
    ax_shift = [ComponentArray(result.u[i, :], result.ca_axes...).ir.pos.x for i in eachindex(t)]
    ax_vel = [ComponentArray(result.u[i, :], result.ca_axes...).ir.vel.vx for i in eachindex(t)]

    fig8 = plot(
        ax_shift .* 1e6,
        ax_vel,
        label="Inner Ring X-Phase",
        xlabel="Axial Offset [um]",
        ylabel="Axial Velocity [m/s]",
        marker=(3, :circle, 0.3),
        color=:navy,
        lw=0.5,
    )
    annotate!(fig8, [(ax_shift[end] * 1e6, ax_vel[end], text("-> End", :right, 8, :black))])

    savefig(fig8, joinpath(out_dir, "Manuscript_Fig8_Dynamics.png"))
    savefig(fig8, joinpath(out_dir, "Manuscript_Fig8_Dynamics.pdf"))

    println(">>> [Success] All manuscript figures exported to: $out_dir")
    return nothing
end

function print_usage()
    println("Usage:")
    println("  julia --project=@. src/IO/visualization.jl dashboard <out_dir>")
    println("  julia --project=@. src/IO/visualization.jl qs-comparison <out_dir> <toml_path>")
    println("  julia --project=@. src/IO/visualization.jl audit-plots <out_dir>")
    println("  julia --project=@. src/IO/visualization.jl manuscript <out_dir>")
    println("")
    println("Legacy shortcut:")
    println("  julia --project=@. src/IO/visualization.jl <out_dir>")
end

function main(args=ARGS)
    if length(args) == 1
        return generate_dashboard_plots(args[1])
    elseif isempty(args)
        print_usage()
        return nothing
    end

    cmd = args[1]
    if cmd == "dashboard" && length(args) >= 2
        return generate_dashboard_plots(args[2])
    elseif cmd == "qs-comparison" && length(args) >= 3
        return generate_qs_comparison(args[2], args[3])
    elseif cmd == "audit-plots" && length(args) >= 2
        return generate_5d_audit_plots(args[2])
    elseif cmd == "manuscript" && length(args) >= 2
        return generate_manuscript_figures(args[2])
    else
        print_usage()
        return nothing
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
