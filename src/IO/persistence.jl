# =====================================================================
# IO/persistence.jl - HDF5 persistence utilities for OpenTBEAD
# Merges the former ring buffer and HDF5 export helpers into one place.
# =====================================================================

using HDF5

"""
    OutputBuffer

Accumulates field-output frames and flushes them to HDF5 incrementally.
"""
mutable struct OutputBuffer
    data::Matrix{Float64}
    write_idx::Int
    total_written::Int
    filepath::String
    dataset_name::String
    n_fields::Int
    capacity::Int
end

"""
    OutputBuffer(filepath, n_fields; capacity=1000, dataset_name="field_output")
"""
function OutputBuffer(
    filepath::String,
    n_fields::Int;
    capacity::Int=1000,
    dataset_name::String="field_output",
)
    OutputBuffer(
        zeros(n_fields, capacity),
        1,
        0,
        filepath,
        dataset_name,
        n_fields,
        capacity,
    )
end

"""
    push_frame!(buf, frame)

Add one field-output frame. Auto-flushes when the buffer is full.
"""
function push_frame!(buf::OutputBuffer, frame::AbstractVector{Float64})
    @assert length(frame) == buf.n_fields "Frame length mismatch"

    buf.data[:, buf.write_idx] .= frame
    buf.write_idx += 1

    if buf.write_idx > buf.capacity
        flush_buffer!(buf)
    end

    return nothing
end

"""
    flush_buffer!(buf)

Append buffered frames to HDF5, creating a chunked resizable dataset on demand.
"""
function flush_buffer!(buf::OutputBuffer)
    n_frames = buf.write_idx - 1
    n_frames <= 0 && return nothing

    chunk = buf.data[:, 1:n_frames]

    h5open(buf.filepath, isfile(buf.filepath) ? "r+" : "w") do fid
        ds_name = buf.dataset_name

        if haskey(fid, ds_name)
            ds = fid[ds_name]
            existing_size = size(ds, 2)
            new_size = existing_size + n_frames
            HDF5.set_extent_dims(ds, (buf.n_fields, new_size))
            ds[:, existing_size+1:new_size] = chunk
        else
            ds = create_dataset(
                fid,
                ds_name,
                Float64,
                (buf.n_fields, n_frames),
                max_dims=(buf.n_fields, -1),
                chunk=(buf.n_fields, min(n_frames, 100)),
            )
            ds[:, :] = chunk
        end
    end

    buf.total_written += n_frames
    buf.write_idx = 1
    return nothing
end

"""
    finalize_buffer!(buf)

Flush remaining frames and return the total number written.
"""
function finalize_buffer!(buf::OutputBuffer)
    flush_buffer!(buf)
    return buf.total_written
end

"""
    export_result_hdf5(result, geom, config, fo, spin_data, all_ball_spin, energy;
                       filepath, case_name)

Export a rich structured HDF5 archive for one simulation result.
"""
function export_result_hdf5(
    result,
    geom,
    config,
    fo,
    spin_data,
    all_ball_spin,
    energy;
    filepath::String,
    case_name::String,
)
    n_t = length(result.t)
    Z = geom.n_balls
    scales = result.scales
    t_ms = result.t .* 1e3
    n_rpm = config.inner_race_speed * 30 / π

    u_ca_vec = [ComponentArray(result.u[i, :], result.ca_axes...) for i in 1:n_t]

    x_ir_um = [u.ir.pos.x for u in u_ca_vec] .* scales.L .* 1e6
    y_ir_um = [u.ir.pos.y for u in u_ca_vec] .* scales.L .* 1e6
    z_ir_um = [u.ir.pos.z for u in u_ca_vec] .* scales.L .* 1e6
    cage_rpm = [u.cage.vel.theta_dot_cage for u in u_ca_vec] .* scales.W .* (30.0 / π)
    cage_y_um = [u.cage.pos.y for u in u_ca_vec] .* scales.L .* 1e6
    cage_z_um = [u.cage.pos.z for u in u_ca_vec] .* scales.L .* 1e6

    gamma_cos = (geom.D / geom.d_m) * cos(geom.alpha_0)
    cage_theory_rpm = n_rpm * 0.5 * (1 - gamma_cos)

    orbit_rpm = zeros(n_t, Z)
    for j in 1:Z
        orbit_rpm[:, j] .= [u_ca_vec[i].ball[j].vel.theta_dot for i in 1:n_t] .* scales.W .* (30.0 / π)
    end

    theta_deg = zeros(n_t, Z)
    for j in 1:Z
        theta_deg[:, j] .= mod.(rad2deg.([u_ca_vec[i].ball[j].pos.theta for i in 1:n_t]), 360.0)
    end

    r_b = geom.D / 2.0
    m_b = 7800.0 * (4.0 / 3.0) * π * r_b^3
    i_ball = 0.4 * m_b * r_b^2
    omega_transverse = sqrt.(fo.omega_y .^ 2 .+ fo.omega_z .^ 2)
    m_gyro = i_ball .* omega_transverse .* abs.(fo.theta_dot)
    mg_over_d = m_gyro ./ geom.D

    h5open(filepath, "w") do fid
        attributes(fid)["case_name"] = case_name
        attributes(fid)["n_balls"] = Z
        attributes(fid)["n_timesteps"] = n_t
        attributes(fid)["pitch_dia_mm"] = geom.d_m * 1000
        attributes(fid)["ball_dia_mm"] = geom.D * 1000
        attributes(fid)["inner_race_speed_rpm"] = n_rpm
        attributes(fid)["F_axial_N"] = config.F_axial
        attributes(fid)["t_end_s"] = result.t[end]
        attributes(fid)["retcode"] = string(result.retcode)
        attributes(fid)["L_scale"] = scales.L
        attributes(fid)["V_scale"] = scales.V
        attributes(fid)["W_scale"] = scales.W
        attributes(fid)["Q_scale"] = scales.Q
        attributes(fid)["T_scale"] = scales.T

        fid["time_s"] = result.t
        fid["time_ms"] = t_ms
        fid["state_nondim"] = result.u

        g_ir = create_group(fid, "inner_race")
        g_ir["x_um"] = x_ir_um
        g_ir["y_um"] = y_ir_um
        g_ir["z_um"] = z_ir_um

        g_cg = create_group(fid, "cage")
        g_cg["speed_rpm"] = cage_rpm
        g_cg["y_um"] = cage_y_um
        g_cg["z_um"] = cage_z_um
        g_cg["tilt_gamma_y_rad"] = [u.cage.pos.vgam_y for u in u_ca_vec]
        g_cg["tilt_gamma_z_rad"] = [u.cage.pos.vgam_z for u in u_ca_vec]
        attributes(g_cg)["theory_rpm"] = cage_theory_rpm

        g_ball = create_group(fid, "ball_kinematics")
        g_ball["orbit_rpm"] = orbit_rpm
        spin_total = zeros(n_t, Z)
        for j in 1:Z
            spin_total[:, j] .= sqrt.(fo.omega_x[:, j] .^ 2 .+ fo.omega_y[:, j] .^ 2) .* (30.0 / π)
        end
        g_ball["spin_total_rpm"] = spin_total
        g_ball["spin_roll_inner_rpm"] = spin_data.spin_roll_i_rpm
        g_ball["spin_roll_outer_rpm"] = spin_data.spin_roll_o_rpm
        g_ball["spin_normal_inner_rpm"] = spin_data.spin_norm_i_rpm
        g_ball["spin_normal_outer_rpm"] = spin_data.spin_norm_o_rpm
        g_ball["pitch_slip_rpm"] = spin_data.spin_y_rpm
        g_ball["theta_deg"] = theta_deg

        g_contact = create_group(fid, "contact")
        g_contact["Q_inner_N"] = fo.Q_i
        g_contact["Q_outer_N"] = fo.Q_o
        g_contact["alpha_inner_rad"] = fo.alpha_i
        g_contact["alpha_outer_rad"] = fo.alpha_o
        g_contact["delta_inner_m"] = getproperty(fo, Symbol("未_i"))
        g_contact["delta_outer_m"] = getproperty(fo, Symbol("未_o"))
        g_contact["F_traction_inner_N"] = fo.F_trac_i
        g_contact["F_traction_outer_N"] = fo.F_trac_o
        g_contact["F_drag_N"] = fo.F_drag
        g_contact["F_pocket_N"] = fo.F_pocket

        g_ehl = create_group(fid, "ehl")
        g_ehl["h_film_inner_m"] = fo.h_film_i
        g_ehl["h_film_outer_m"] = fo.h_film_o
        g_ehl["kappa_inner"] = getproperty(fo, Symbol("魏_i"))
        g_ehl["kappa_outer"] = getproperty(fo, Symbol("魏_o"))

        g_mom = create_group(fid, "moments")
        g_mom["M_spin_inner_Nm"] = fo.M_spin_i
        g_mom["M_spin_outer_Nm"] = fo.M_spin_o
        g_mom["M_gyro_Nm"] = m_gyro
        g_mom["MgD_N"] = mg_over_d

        g_heat = create_group(fid, "heat_generation")
        g_heat["H_slide_inner_W"] = fo.H_slide_i
        g_heat["H_slide_outer_W"] = fo.H_slide_o
        g_heat["H_spin_inner_W"] = fo.H_spin_i
        g_heat["H_spin_outer_W"] = fo.H_spin_o
        g_heat["H_ehl_roll_inner_W"] = fo.H_ehl_roll_i
        g_heat["H_ehl_roll_outer_W"] = fo.H_ehl_roll_o
        g_heat["H_drag_W"] = fo.H_drag
        g_heat["H_churn_W"] = fo.H_churn
        g_heat["H_total_per_ball_W"] = fo.H_total
        g_heat["H_bearing_total_W"] = vec(sum(fo.H_total, dims=2))

        g_th = create_group(fid, "thermal")
        g_th["T_inner_race_K"] = [u.thermal.T_i for u in u_ca_vec]
        g_th["T_outer_race_K"] = [u.thermal.T_o for u in u_ca_vec]
        g_th["T_ball_K"] = [u.thermal.T_b for u in u_ca_vec]
        g_th["T_oil_K"] = [u.thermal.T_oil for u in u_ca_vec]
        g_th["T_shaft_K"] = [u.thermal.T_shaft for u in u_ca_vec]
        g_th["T_housing_K"] = [u.thermal.T_hsg for u in u_ca_vec]

        g_spin = create_group(fid, "spin_decomposition")
        g_spin["spin_roll_inner_rpm"] = all_ball_spin.roll_i
        g_spin["spin_roll_outer_rpm"] = all_ball_spin.roll_o
        g_spin["spin_normal_inner_rpm"] = all_ball_spin.norm_i
        g_spin["spin_normal_outer_rpm"] = all_ball_spin.norm_o
        g_spin["pitch_slip_rpm"] = all_ball_spin.pitch

        g_energy = create_group(fid, "energy_balance")
        g_energy["E_kernel_J"] = energy.E_kernel
        g_energy["E_stored_ode_J"] = energy.E_stored_ode
        g_energy["E_convected_J"] = energy.E_conv
        g_energy["E_balance_J"] = energy.E_balance
        attributes(g_energy)["conservation_error_pct"] = energy.relative_error_pct

        g_omega = create_group(fid, "ball_omega")
        g_omega["omega_x_rads"] = fo.omega_x
        g_omega["omega_y_rads"] = fo.omega_y
        g_omega["omega_z_rads"] = fo.omega_z
        g_omega["omega_spin_inner_rads"] = fo.omega_spin_i
        g_omega["omega_spin_outer_rads"] = fo.omega_spin_o
        g_omega["theta_dot_rads"] = fo.theta_dot
    end

    @printf("  HDF5 exported: %s (%.1f MB)\n", filepath, filesize(filepath) / 1e6)
    return nothing
end

"""
    export_plot_data_hdf5(result, h5_path; audit=nothing)

Export a streamlined HDF5 file used by plotting dashboards and comparisons.
"""
function export_plot_data_hdf5(result, h5_path::String; audit=nothing)
    Z = result.params.geom.Z
    n_t = length(result.t)
    println("Extracting comprehensive dashboard data for $Z balls over $n_t timesteps...")

    th = extract_thermal_data(result)
    hb = extract_heat_budget(result)
    audit_result = audit === nothing ? run_hamiltonian_audit(result) : audit
    cg = extract_cage_data(result)
    cg_tilt = extract_cage_tilt(result)
    ir = extract_ir_data(result)
    fo = extract_all_balls_field_data(result)
    spin_decomp = extract_rolling_spin_decomposition(result, 1)
    eng = extract_energy_conservation(result)

    ball_x = zeros(n_t, Z)
    for j in 1:Z
        b = extract_ball_data(result, j)
        ball_x[:, j] .= b.x
    end

    h5open(h5_path, "w") do file
        write(file, "t", result.t)

        g_th = create_group(file, "thermal")
        write(g_th, "T_ir", th.T_ir)
        write(g_th, "T_or", th.T_or)
        write(g_th, "T_ball", th.T_ball)
        write(g_th, "T_oil", th.T_oil)
        write(g_th, "T_shaft", th.T_shaft)
        write(g_th, "T_hsg", th.T_hsg)

        g_hb = create_group(file, "heat_budget")
        write(g_hb, "H_ir", hb.H_ir)
        write(g_hb, "H_or", hb.H_or)
        write(g_hb, "H_ball", hb.H_ball)
        write(g_hb, "H_oil", hb.H_oil)
        write(g_hb, "Q_amb", hb.Q_amb)
        write(g_hb, "Cp_stored", hb.Cp_stored)
        write(g_hb, "H_total", hb.H_total)
        write(g_hb, "balance_error", hb.balance_error)
        write(g_hb, "closure_error_J", audit_result.closure_error_J)

        g_ir = create_group(file, "ir")
        write(g_ir, "x", ir.x)
        write(g_ir, "y", ir.y)
        write(g_ir, "z", ir.z)

        g_cage = create_group(file, "cage")
        write(g_cage, "x", cg.x)
        write(g_cage, "y", cg.y)
        write(g_cage, "z", cg.z)
        write(g_cage, "theta_dot", getproperty(cg, Symbol("胃虈")))
        write(g_cage, "gamma_y", getproperty(cg_tilt, Symbol("纬y_mrad")))
        write(g_cage, "gamma_z", getproperty(cg_tilt, Symbol("纬z_mrad")))

        g_balls = create_group(file, "balls")
        write(g_balls, "x", ball_x)
        write(g_balls, "theta_dot", fo.theta_dot)

        g_contact = create_group(file, "contact")
        write(g_contact, "Q_i", fo.Q_i)
        write(g_contact, "Q_o", fo.Q_o)
        write(g_contact, "alpha_i", fo.alpha_i)
        write(g_contact, "alpha_o", fo.alpha_o)
        write(g_contact, "delta_i", getproperty(fo, Symbol("未_i")))
        write(g_contact, "delta_o", getproperty(fo, Symbol("未_o")))

        g_ehl = create_group(file, "ehl")
        write(g_ehl, "h_film_i", fo.h_film_i)
        write(g_ehl, "h_film_o", fo.h_film_o)

        g_trac = create_group(file, "traction")
        write(g_trac, "kappa_i", getproperty(fo, Symbol("魏_i")))
        write(g_trac, "kappa_o", getproperty(fo, Symbol("魏_o")))
        write(g_trac, "F_trac_i", fo.F_trac_i)
        write(g_trac, "F_trac_o", fo.F_trac_o)

        g_hsrc = create_group(file, "heat_src")
        write(g_hsrc, "H_slide_i", fo.H_slide_i)
        write(g_hsrc, "H_slide_o", fo.H_slide_o)
        write(g_hsrc, "H_spin_i", fo.H_spin_i)
        write(g_hsrc, "H_spin_o", fo.H_spin_o)
        write(g_hsrc, "H_ehl_roll_i", fo.H_ehl_roll_i)
        write(g_hsrc, "H_ehl_roll_o", fo.H_ehl_roll_o)
        write(g_hsrc, "H_drag", fo.H_drag)
        write(g_hsrc, "H_churn", fo.H_churn)
        write(g_hsrc, "H_total", fo.H_total)

        g_spin1 = create_group(file, "spin_decomp_b1")
        write(g_spin1, "orbit_rpm", spin_decomp.orbit_rpm)
        write(g_spin1, "spin_total_rpm", spin_decomp.spin_total_rpm)
        write(g_spin1, "spin_roll_i_rpm", spin_decomp.spin_roll_i_rpm)
        write(g_spin1, "spin_roll_o_rpm", spin_decomp.spin_roll_o_rpm)
        write(g_spin1, "spin_norm_i_rpm", spin_decomp.spin_norm_i_rpm)
        write(g_spin1, "spin_norm_o_rpm", spin_decomp.spin_norm_o_rpm)
        write(g_spin1, "spin_y_rpm", spin_decomp.spin_y_rpm)

        g_eng = create_group(file, "energy")
        write(g_eng, "E_kernel", eng.E_kernel)
        write(g_eng, "E_stored", eng.E_stored)
        write(g_eng, "E_stored_ode", eng.E_stored_ode)
        write(g_eng, "E_conv", eng.E_conv)
        write(g_eng, "E_balance", eng.E_balance)

        # ── Hamiltonian Audit: Metriplectic power decomposition & angular momentum ──
        if audit !== nothing
            g_audit = create_group(file, "audit")
            write(g_audit, "closure_error_J", audit.closure_error_J)
            write(g_audit, "closure_error_rel", audit.closure_error_rel)
            write(g_audit, "P_conservative", audit.P_conservative)
            write(g_audit, "P_dissipative", audit.P_dissipative)
            write(g_audit, "P_gyroscopic", audit.P_gyroscopic)
            write(g_audit, "second_law_violated", Int.(audit.second_law_violated))
            write(g_audit, "M_drive_equiv", audit.M_drive_equiv)
            # Angular momentum components [N·m·s]
            write(g_audit, "L_x", [a.L_x for a in audit.ang_mom])
            write(g_audit, "L_y", [a.L_y for a in audit.ang_mom])
            write(g_audit, "L_z", [a.L_z for a in audit.ang_mom])
        end
    end

    println("  -> Comprehensive plotting data exported to $h5_path")
    return nothing
end
