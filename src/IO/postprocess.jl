# =====================================================================
# IO/postprocess.jl - Result extraction and dimensional conversion
# Port of the core post-processing routines from the Python workflow.
# =====================================================================

# =====================================================================
# Internal Helpers
# =====================================================================

@inline _state_at(result::SimResult, i::Int) = ComponentArray(result.u[i, :], result.ca_axes...)
@inline _ball_field_base(ball_idx::Int) = (ball_idx - 1) * N_FIELD_PER_BALL
@inline _fo_field(fo::AbstractMatrix, base::Int, offset::Int) = fo[:, base + offset]

function _single_ball_field_output(result::SimResult, ball_idx::Int)
    return compute_field_outputs(result), _ball_field_base(ball_idx)
end

# =====================================================================
# Basic State Extraction
# =====================================================================

"""
    extract_ball_data(result, ball_idx) -> NamedTuple

Extract dimensional kinematics for one ball from `SimResult`.
Legacy Unicode field names are preserved for compatibility.
"""
function extract_ball_data(result::SimResult, ball_idx::Int)
    s = result.scales
    z_balls = result.params.geom.Z
    n_t = length(result.t)

    x = zeros(n_t)
    r = zeros(n_t)
    theta = zeros(n_t)
    theta_dot = zeros(n_t)
    omega_x = zeros(n_t)
    omega_y = zeros(n_t)
    omega_z = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        bp = ball_pos_view(u, ball_idx, z_balls)
        bv = ball_vel_view(u, ball_idx, z_balls)

        x[i] = dim_length(s, bp[1])
        r[i] = dim_length(s, bp[2])
        theta[i] = bp[3]
        theta_dot[i] = dim_angvel(s, bv[3])
        omega_x[i] = dim_angvel(s, bv[4])
        omega_y[i] = dim_angvel(s, bv[5])
        omega_z[i] = dim_angvel(s, bv[6])
    end

    return (t=result.t, x=x, r=r, 胃=theta, 胃虈=theta_dot, 蠅x=omega_x, 蠅y=omega_y, 蠅z=omega_z)
end

"""
    extract_cage_data(result) -> NamedTuple

Extract cage translational and spin coordinates in dimensional units.
Legacy Unicode field names are preserved for compatibility.
"""
function extract_cage_data(result::SimResult)
    s = result.scales
    z_balls = result.params.geom.Z
    n_t = length(result.t)

    x = zeros(n_t)
    y = zeros(n_t)
    z = zeros(n_t)
    theta = zeros(n_t)
    theta_dot = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        cp = cage_pos_view(u, z_balls)
        cv = cage_vel_view(u, z_balls)
        x[i] = dim_length(s, cp[1])
        y[i] = dim_length(s, cp[2])
        z[i] = dim_length(s, cp[3])
        theta[i] = cp[4]
        theta_dot[i] = dim_angvel(s, cv[4])
    end

    return (t=result.t, x=x, y=y, z=z, 胃=theta, 胃虈=theta_dot)
end

"""
    extract_ir_data(result) -> NamedTuple

Extract inner-ring center motion in dimensional units.
"""
function extract_ir_data(result::SimResult)
    s = result.scales
    z_balls = result.params.geom.Z
    n_t = length(result.t)

    x = zeros(n_t)
    y = zeros(n_t)
    z = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        ip = ir_pos_view(u, z_balls)
        x[i] = dim_length(s, ip[1])
        y[i] = dim_length(s, ip[2])
        z[i] = dim_length(s, ip[3])
    end

    return (t=result.t, x=x, y=y, z=z)
end

# =====================================================================
# Field-Output Reconstruction
# =====================================================================

"""
    compute_field_outputs(result) -> Matrix

Recompute field outputs for all saved timesteps.
Returns a matrix with shape `(n_t, Z * N_FIELD_PER_BALL)`.
"""
function compute_field_outputs(result::SimResult)
    z_balls = result.params.geom.Z
    n_t = length(result.t)
    n_fields = z_balls * N_FIELD_PER_BALL

    fo_matrix = zeros(n_t, n_fields)

    for i in 1:n_t
        t_star = nondim_time(result.scales, result.t[i])
        u_ca = _state_at(result, i)
        outputs = field_output_kernel(t_star, u_ca, result.params)
        fo_matrix[i, :] .= flatten_field_outputs(outputs)
    end

    return fo_matrix
end

"""
    cage_speed_ratio(result) -> Vector{Float64}

Compute the cage speed divided by the kinematic-theory cage speed.
"""
function cage_speed_ratio(result::SimResult)
    cage = extract_cage_data(result)
    omega_ir = result.params.load.omega_ir * result.scales.W
    gamma = result.params.geom.D / result.params.geom.d_m
    cos_alpha0 = cos(result.params.geom.alpha_0)
    omega_cage_kin = 0.5 * omega_ir * (1 - gamma * cos_alpha0)

    return cage.胃虈 ./ omega_cage_kin
end

# =====================================================================
# Thermal and Heat-Accumulator Pipelines
# =====================================================================

"""
    extract_thermal_data(result) -> NamedTuple

Pipeline 1: thermal-node temperatures [K] vs time.
"""
function extract_thermal_data(result::SimResult)
    n_t = length(result.t)
    T_ir = zeros(n_t)
    T_or = zeros(n_t)
    T_ball = zeros(n_t)
    T_oil = zeros(n_t)
    T_shaft = zeros(n_t)
    T_hsg = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        T_ir[i] = u.thermal.T_i
        T_or[i] = u.thermal.T_o
        T_ball[i] = u.thermal.T_b
        T_oil[i] = u.thermal.T_oil
        T_shaft[i] = u.thermal.T_shaft
        T_hsg[i] = u.thermal.T_hsg
    end

    return (t=result.t, T_ir=T_ir, T_or=T_or, T_ball=T_ball, T_oil=T_oil, T_shaft=T_shaft, T_hsg=T_hsg)
end

"""
    extract_heat_budget(result) -> NamedTuple

Pipeline 2: cumulative heat generation and dissipation [J] vs time.
"""
function extract_heat_budget(result::SimResult)
    n_t = length(result.t)
    s = result.scales
    e_scale = s.Q * s.L

    H_ir = zeros(n_t)
    H_or = zeros(n_t)
    H_ball = zeros(n_t)
    H_oil = zeros(n_t)
    Q_amb = zeros(n_t)
    Cp = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        H_ir[i] = u.heat.ir * e_scale
        H_or[i] = u.heat.or_ * e_scale
        H_ball[i] = u.heat.b * e_scale
        H_oil[i] = u.heat.oil * e_scale
        Q_amb[i] = u.heat.Q_amb * e_scale
        Cp[i] = u.heat.Cp * e_scale
    end

    H_total = H_ir .+ H_or .+ H_ball .+ H_oil
    balance = H_total .- Q_amb .- Cp

    return (
        t=result.t,
        H_ir=H_ir,
        H_or=H_or,
        H_ball=H_ball,
        H_oil=H_oil,
        Q_amb=Q_amb,
        Cp_stored=Cp,
        H_total=H_total,
        balance_error=balance,
    )
end

# =====================================================================
# Single-Ball Contact / EHL / Traction Pipelines
# =====================================================================

"""
    extract_contact_loads(result, ball_idx) -> NamedTuple

Pipeline 3-4: contact loads `Q_i`, `Q_o` [N] and angles [deg].
"""
function extract_contact_loads(result::SimResult, ball_idx::Int)
    fo, base = _single_ball_field_output(result, ball_idx)

    q_i = _fo_field(fo, base, 1)
    q_o = _fo_field(fo, base, 2)
    alpha_i_deg = rad2deg.(_fo_field(fo, base, 3))
    alpha_o_deg = rad2deg.(_fo_field(fo, base, 4))
    delta_i_um = _fo_field(fo, base, 5) * 1e6
    delta_o_um = _fo_field(fo, base, 6) * 1e6

    return (t=result.t, Q_i=q_i, Q_o=q_o, 伪_i=alpha_i_deg, 伪_o=alpha_o_deg, 未_i_渭m=delta_i_um, 未_o_渭m=delta_o_um)
end

"""
    extract_film_thickness(result, ball_idx) -> NamedTuple

Pipeline 5: EHL film thickness [um] vs time.
"""
function extract_film_thickness(result::SimResult, ball_idx::Int)
    fo, base = _single_ball_field_output(result, ball_idx)

    h_i = _fo_field(fo, base, 15) * 1e6
    h_o = _fo_field(fo, base, 16) * 1e6

    return (t=result.t, h_film_i_渭m=h_i, h_film_o_渭m=h_o)
end

"""
    extract_traction(result, ball_idx) -> NamedTuple

Pipeline 6: traction coefficients and traction forces.
"""
function extract_traction(result::SimResult, ball_idx::Int)
    fo, base = _single_ball_field_output(result, ball_idx)

    kappa_i = _fo_field(fo, base, 17)
    kappa_o = _fo_field(fo, base, 18)
    f_i = _fo_field(fo, base, 19)
    f_o = _fo_field(fo, base, 20)

    return (t=result.t, 魏_i=kappa_i, 魏_o=kappa_o, F_trac_i=f_i, F_trac_o=f_o)
end

"""
    extract_spin_speeds(result, ball_idx) -> NamedTuple

Pipeline 7-8: ball spin components [rad/s] and spin-normal speeds.
"""
function extract_spin_speeds(result::SimResult, ball_idx::Int)
    fo, base = _single_ball_field_output(result, ball_idx)

    omega_x = _fo_field(fo, base, 25)
    omega_y = _fo_field(fo, base, 26)
    omega_z = _fo_field(fo, base, 27)
    omega_spin_i = _fo_field(fo, base, 41)
    omega_spin_o = _fo_field(fo, base, 42)

    return (t=result.t, 蠅x=omega_x, 蠅y=omega_y, 蠅z=omega_z, 蠅_spin_i=omega_spin_i, 蠅_spin_o=omega_spin_o)
end

"""
    extract_heat_generation(result, ball_idx) -> NamedTuple

Pipeline 9: per-ball heat-generation breakdown [W].
"""
function extract_heat_generation(result::SimResult, ball_idx::Int)
    fo, base = _single_ball_field_output(result, ball_idx)

    H_slide_i = _fo_field(fo, base, 34)
    H_slide_o = _fo_field(fo, base, 35)
    H_spin_i = _fo_field(fo, base, 36)
    H_spin_o = _fo_field(fo, base, 37)
    H_drag = _fo_field(fo, base, 38)
    H_churn = _fo_field(fo, base, 39)

    return (t=result.t, H_slide_i=H_slide_i, H_slide_o=H_slide_o, H_spin_i=H_spin_i, H_spin_o=H_spin_o, H_drag=H_drag, H_churn=H_churn)
end

# =====================================================================
# Orbit, Whirl, and Tilt Pipelines
# =====================================================================

"""
    extract_cage_whirl(result) -> NamedTuple

Pipeline 10: cage-center orbit [um].
"""
function extract_cage_whirl(result::SimResult)
    cage = extract_cage_data(result)
    return (t=result.t, x_渭m=cage.x * 1e6, y_渭m=cage.y * 1e6, z_渭m=cage.z * 1e6)
end

"""
    extract_cage_tilt(result) -> NamedTuple

Pipeline 11: cage tilt angles [mrad] vs time.
"""
function extract_cage_tilt(result::SimResult)
    n_t = length(result.t)
    gamma_y = zeros(n_t)
    gamma_z = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        gamma_y[i] = u.cage.pos.vgam_y * 1e3
        gamma_z[i] = u.cage.pos.vgam_z * 1e3
    end

    return (t=result.t, 纬y_mrad=gamma_y, 纬z_mrad=gamma_z)
end

"""
    extract_ir_orbit(result) -> NamedTuple

Pipeline 12: inner-ring orbit [um].
"""
function extract_ir_orbit(result::SimResult)
    ir = extract_ir_data(result)
    return (t=result.t, x_渭m=ir.x * 1e6, y_渭m=ir.y * 1e6, z_渭m=ir.z * 1e6)
end

"""
    extract_ball_orbit(result, ball_idx) -> NamedTuple

Pipeline 13: ball azimuthal position [deg] and radial excursion [um].
"""
function extract_ball_orbit(result::SimResult, ball_idx::Int)
    ball = extract_ball_data(result, ball_idx)
    return (t=result.t, 胃_deg=rad2deg.(ball.胃), r_渭m=ball.r * 1e6, x_渭m=ball.x * 1e6)
end

# =====================================================================
# Derived Spin Decomposition
# =====================================================================

"""
    extract_rolling_spin_decomposition(result, ball_idx) -> NamedTuple

Decompose ball angular velocity into rolling, normal-spin, and pitch components
relative to the inner and outer contact normals. Outputs are in RPM.
"""
function extract_rolling_spin_decomposition(result::SimResult, ball_idx::Int)
    s = result.scales
    p = result.params
    n_t = length(result.t)
    to_rpm = 30.0 / pi

    orbit_rpm = zeros(n_t)
    spin_total_rpm = zeros(n_t)
    spin_y_rpm = zeros(n_t)
    spin_roll_i = zeros(n_t)
    spin_roll_o = zeros(n_t)
    spin_norm_i = zeros(n_t)
    spin_norm_o = zeros(n_t)

    for i in 1:n_t
        u = _state_at(result, i)
        bv = u.ball[ball_idx].vel
        bp = u.ball[ball_idx].pos

        omega_x_d = bv.omega_x * s.W
        omega_y_d = bv.omega_y * s.W
        omega_z_d = bv.omega_z * s.W
        theta_dot_d = bv.theta_dot * s.W

        x_b, r_b, theta_b = bp.x, bp.r, bp.theta
        s_theta, c_theta = sincos(theta_b)

        omega_r_d = omega_z_d * c_theta - omega_y_d * s_theta
        omega_t_d = -(omega_y_d * c_theta + omega_z_d * s_theta)

        orbit_rpm[i] = theta_dot_d * to_rpm
        spin_total_rpm[i] = sqrt(omega_x_d^2 + omega_r_d^2) * to_rpm
        spin_y_rpm[i] = omega_t_d * to_rpm

        T_ir_k = u.thermal.T_i
        T_or_k = u.thermal.T_o
        cte_k = p.thermal.CTE
        T_ref_k = p.thermal.T_ref
        delta_r_ir_k = cte_k * (T_ir_k - T_ref_k) * (p.geom.D_i / 2)
        delta_r_or_k = cte_k * (T_or_k - T_ref_k) * (p.geom.D_o / 2)

        tilt_k = c_theta * u.ir.pos.vgam_y + s_theta * u.ir.pos.vgam_z
        R_pi_k = p.geom.D_i / 2 + delta_r_ir_k
        r_gc_i = R_pi_k + u.ir.pos.y * (-s_theta) + u.ir.pos.z * c_theta - p.geom.x_gi0 * tilt_k
        x_gc_i = p.geom.x_gi0 + u.ir.pos.x + R_pi_k * tilt_k

        dx_i = x_gc_i - x_b
        dr_i = r_gc_i - r_b
        D_i = hypot(dx_i, dr_i)
        sin_ai = dx_i / (D_i + 1e-30)
        cos_ai = dr_i / (D_i + 1e-30)

        r_gc_o = p.geom.D_o / 2 + delta_r_or_k
        x_gc_o = p.geom.x_go0
        dx_o = x_gc_o - x_b
        dr_o = r_gc_o - r_b
        D_o = hypot(dx_o, dr_o)
        sin_ao = dx_o / (D_o + 1e-30)
        cos_ao = dr_o / (D_o + 1e-30)

        t_phys = result.t[i]
        t_ramp = p.load.t_ramp * s.T
        ramp_val = 1.0
        if t_ramp > 0.0
            s_val = clamp(t_phys / t_ramp, 0.0, 1.0)
            s2 = s_val * s_val
            s4 = s2 * s2
            ramp_val = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
        end
        omega_ir_d = p.load.omega_ir * ramp_val * s.W

        spin_roll_i[i] = ((omega_ir_d - omega_x_d) * cos_ai + omega_r_d * sin_ai) * to_rpm
        spin_roll_o[i] = ((0.0 - omega_x_d) * cos_ao + omega_r_d * sin_ao) * to_rpm
        spin_norm_i[i] = ((omega_ir_d - omega_x_d) * sin_ai - omega_r_d * cos_ai) * to_rpm
        spin_norm_o[i] = ((0.0 - omega_x_d) * sin_ao - omega_r_d * cos_ao) * to_rpm
    end

    return (
        t=result.t,
        orbit_rpm=orbit_rpm,
        spin_total_rpm=spin_total_rpm,
        spin_roll_i_rpm=spin_roll_i,
        spin_roll_o_rpm=spin_roll_o,
        spin_norm_i_rpm=spin_norm_i,
        spin_norm_o_rpm=spin_norm_o,
        spin_y_rpm=spin_y_rpm,
    )
end

# =====================================================================
# Batch Field-Output Views
# =====================================================================

"""
    extract_all_balls_field_data(result) -> NamedTuple

Batch compute field outputs and reshape them into `(n_t, Z)` matrices keyed by
semantic field names. Returns the raw 3D tensor as well.
"""
function extract_all_balls_field_data(result::SimResult)
    z_balls = result.params.geom.Z
    n_t = length(result.t)

    fo_matrix = compute_field_outputs(result)
    n_fpb = N_FIELD_PER_BALL
    fo_names = fieldnames(BallFieldOutput)

    fo_ball = zeros(n_t, z_balls, n_fpb)
    for j in 1:z_balls
        base = (j - 1) * n_fpb
        for f in 1:n_fpb
            fo_ball[:, j, f] .= fo_matrix[:, base + f]
        end
    end

    fo_idx = Dict(fn => i for (i, fn) in enumerate(fo_names))

    Q_i = fo_ball[:, :, fo_idx[:Q_i]]
    Q_o = fo_ball[:, :, fo_idx[:Q_o]]
    alpha_i = fo_ball[:, :, fo_idx[:alpha_i]]
    alpha_o = fo_ball[:, :, fo_idx[:alpha_o]]
    F_trac_i = fo_ball[:, :, fo_idx[:F_trac_i]]
    F_trac_o = fo_ball[:, :, fo_idx[:F_trac_o]]
    F_drag = fo_ball[:, :, fo_idx[:F_drag]]
    F_pocket = fo_ball[:, :, fo_idx[:F_pocket]]
    M_spin_i = fo_ball[:, :, fo_idx[:M_spin_i]]
    M_spin_o = fo_ball[:, :, fo_idx[:M_spin_o]]
    H_slide_i = fo_ball[:, :, fo_idx[:H_slide_i]]
    H_slide_o = fo_ball[:, :, fo_idx[:H_slide_o]]
    H_spin_i = fo_ball[:, :, fo_idx[:H_spin_i]]
    H_spin_o = fo_ball[:, :, fo_idx[:H_spin_o]]
    H_drag = fo_ball[:, :, fo_idx[:H_drag]]
    H_churn = fo_ball[:, :, fo_idx[:H_churn]]
    H_ehl_roll_i = fo_ball[:, :, fo_idx[:H_ehl_roll_i]]
    H_ehl_roll_o = fo_ball[:, :, fo_idx[:H_ehl_roll_o]]
    H_total = H_slide_i .+ H_slide_o .+ H_spin_i .+ H_spin_o .+ H_drag .+ H_churn
    omega_x = fo_ball[:, :, fo_idx[:omega_x]]
    omega_y = fo_ball[:, :, fo_idx[:omega_y]]
    omega_z = fo_ball[:, :, fo_idx[:omega_z]]
    omega_spin_i = fo_ball[:, :, fo_idx[:omega_spin_i]]
    omega_spin_o = fo_ball[:, :, fo_idx[:omega_spin_o]]
    theta_dot = fo_ball[:, :, fo_idx[:theta_dot]]
    h_film_i = fo_ball[:, :, fo_idx[:h_film_i]]
    h_film_o = fo_ball[:, :, fo_idx[:h_film_o]]
    kappa_i = fo_ball[:, :, fo_idx[:kappa_i]]
    kappa_o = fo_ball[:, :, fo_idx[:kappa_o]]
    delta_i = fo_ball[:, :, fo_idx[:delta_i]]
    delta_o = fo_ball[:, :, fo_idx[:delta_o]]

    return (
        t=result.t,
        Z=z_balls,
        fo_ball=fo_ball,
        fo_idx=fo_idx,
        Q_i=Q_i,
        Q_o=Q_o,
        alpha_i=alpha_i,
        alpha_o=alpha_o,
        F_trac_i=F_trac_i,
        F_trac_o=F_trac_o,
        F_drag=F_drag,
        F_pocket=F_pocket,
        M_spin_i=M_spin_i,
        M_spin_o=M_spin_o,
        H_slide_i=H_slide_i,
        H_slide_o=H_slide_o,
        H_spin_i=H_spin_i,
        H_spin_o=H_spin_o,
        H_ehl_roll_i=H_ehl_roll_i,
        H_ehl_roll_o=H_ehl_roll_o,
        H_drag=H_drag,
        H_churn=H_churn,
        H_total=H_total,
        omega_x=omega_x,
        omega_y=omega_y,
        omega_z=omega_z,
        omega_spin_i=omega_spin_i,
        omega_spin_o=omega_spin_o,
        theta_dot=theta_dot,
        h_film_i=h_film_i,
        h_film_o=h_film_o,
        魏_i=kappa_i,
        魏_o=kappa_o,
        未_i=delta_i,
        未_o=delta_o,
    )
end

# =====================================================================
# Energy and Summary Pipelines
# =====================================================================

"""
    extract_energy_conservation(result) -> NamedTuple

Complete ODE energy-conservation audit using accumulator DOFs.
All values returned in SI (J, K, percent).
"""
function extract_energy_conservation(result::SimResult)
    s = result.scales
    p = result.params

    u_start = _state_at(result, 1)
    u_end = _state_at(result, length(result.t))

    p_scale = s.Q * s.L / s.T
    ndim_to_J = p_scale * s.T

    C_ir = p.thermal.mcp_i
    C_or = p.thermal.mcp_o
    C_ball = p.thermal.mcp_ball
    C_oil = p.thermal.mcp_oil
    C_shaft = p.thermal.mcp_shaft
    C_hsg = p.thermal.mcp_hsg

    T_start = (
        u_start.thermal.T_i,
        u_start.thermal.T_o,
        u_start.thermal.T_b,
        u_start.thermal.T_oil,
        u_start.thermal.T_shaft,
        u_start.thermal.T_hsg,
    )
    T_end = (
        u_end.thermal.T_i,
        u_end.thermal.T_o,
        u_end.thermal.T_b,
        u_end.thermal.T_oil,
        u_end.thermal.T_shaft,
        u_end.thermal.T_hsg,
    )

    delta_T = T_end .- T_start
    E_stored = C_ir * delta_T[1] + C_or * delta_T[2] + C_ball * delta_T[3] +
               C_oil * delta_T[4] + C_shaft * delta_T[5] + C_hsg * delta_T[6]

    E_ir_dim = u_end.heat.ir * ndim_to_J
    E_or_dim = u_end.heat.or_ * ndim_to_J
    E_ball_dim = u_end.heat.b * ndim_to_J
    E_oil_dim = u_end.heat.oil * ndim_to_J
    E_conv_dim = u_end.heat.Q_amb * ndim_to_J
    E_stored_ode = u_end.heat.Cp * ndim_to_J

    E_kernel_dim = E_ir_dim + E_or_dim + E_ball_dim + E_oil_dim
    E_balance = E_kernel_dim - E_stored_ode - E_conv_dim
    relative_err = E_kernel_dim > 0 ? abs(E_balance) / E_kernel_dim * 100 : 0.0

    fo = extract_all_balls_field_data(result)
    H_bearing = vec(sum(fo.H_total, dims=2))
    dt_vec = diff(result.t)
    E_fo = sum(0.5 .* (H_bearing[1:end-1] .+ H_bearing[2:end]) .* dt_vec)

    return (
        t_end=result.t[end],
        T_start=T_start,
        T_end=T_end,
        螖T=delta_T,
        C_ir=C_ir,
        C_or=C_or,
        C_ball=C_ball,
        C_oil=C_oil,
        E_ir=E_ir_dim,
        E_or=E_or_dim,
        E_ball=E_ball_dim,
        E_oil=E_oil_dim,
        E_kernel=E_kernel_dim,
        E_stored=E_stored,
        E_stored_ode=E_stored_ode,
        E_conv=E_conv_dim,
        E_balance=E_balance,
        relative_error_pct=relative_err,
        E_field_output=E_fo,
        H_bearing_total=H_bearing,
    )
end

"""
    extract_heat_summary(result; n_steady_frac=0.2) -> NamedTuple

Average the heat-source breakdown over the final `n_steady_frac` of samples.
"""
function extract_heat_summary(result::SimResult; n_steady_frac::Float64=0.2)
    fo = extract_all_balls_field_data(result)
    z_balls = fo.Z
    n_t = length(result.t)
    n_steady = max(1, round(Int, n_t * n_steady_frac))
    ss_range = max(1, n_t - n_steady + 1):n_t

    source_data = [
        ("Inner Sliding", fo.H_slide_i, "#1f77b4"),
        ("Outer Sliding", fo.H_slide_o, "#d62728"),
        ("Inner Spin", fo.H_spin_i, "#2ca02c"),
        ("Outer Spin", fo.H_spin_o, "#ff7f0e"),
        ("Churning Drag", fo.H_drag, "#9467bd"),
        ("Churning Rot.", fo.H_churn, "#8c564b"),
    ]

    ss_means = Float64[]
    ss_labels = String[]
    ss_colors = String[]
    for (label, data, color) in source_data
        val = mean(sum(data[ss_range, :], dims=2))
        push!(ss_means, val)
        push!(ss_labels, label)
        push!(ss_colors, color)
    end

    total_heat = sum(ss_means)
    ss_per_ball = vec(mean(fo.H_total[ss_range, :], dims=1))

    return (
        n_steady=n_steady,
        ss_range=ss_range,
        labels=ss_labels,
        means=ss_means,
        colors=ss_colors,
        total=total_heat,
        per_ball=ss_per_ball,
        per_ball_mean=total_heat / z_balls,
        per_ball_max=maximum(ss_per_ball),
        per_ball_min=minimum(ss_per_ball),
        source_data=source_data,
    )
end

# =====================================================================
# Physics Validation Diagnostics
# =====================================================================

_finite_count(x) = count(isfinite, vec(x))
_nonfinite_count(x) = count(!isfinite, vec(x))

function _abs_percentile(values, p::Float64)
    isempty(values) && return 0.0
    vals = sort!(abs.(collect(values)))
    idx = clamp(ceil(Int, p * length(vals)), 1, length(vals))
    return vals[idx]
end

function _jump_stats(mat::AbstractMatrix, t::AbstractVector)
    if size(mat, 1) < 2 || size(mat, 2) == 0
        return (max_step=0.0, p95_step=0.0, ratio=0.0, row=0, col=0, t0=NaN, t1=NaN)
    end
    d = abs.(diff(mat, dims=1))
    idx = argmax(vec(d))
    I = CartesianIndices(d)[idx]
    p95 = _abs_percentile(vec(d), 0.95)
    return (
        max_step=d[I],
        p95_step=p95,
        ratio=d[I] / (p95 + 1e-300),
        row=I[1],
        col=I[2],
        t0=t[I[1]],
        t1=t[I[1] + 1],
    )
end

"""
    extract_contact_diagnostics(result) -> NamedTuple

Recompute per-ball contact diagnostics at saved time samples. Values are
dimensional unless the name ends in `_nondim`.
"""
function extract_contact_diagnostics(result::SimResult)
    p = result.params
    s = result.scales
    Z = p.geom.Z
    n_t = length(result.t)

    Q_i = zeros(n_t, Z); Q_o = zeros(n_t, Z)
    delta_i = zeros(n_t, Z); delta_o = zeros(n_t, Z)
    delta_i_sm = zeros(n_t, Z); delta_o_sm = zeros(n_t, Z)
    F_hertz_i = zeros(n_t, Z); F_hertz_o = zeros(n_t, Z)
    F_damp_i = zeros(n_t, Z); F_damp_o = zeros(n_t, Z)
    P_squeeze_i = zeros(n_t, Z); P_squeeze_o = zeros(n_t, Z)
    h_film_i = zeros(n_t, Z); h_film_o = zeros(n_t, Z)

    for i in 1:n_t
        u = _state_at(result, i)
        t_star = nondim_time(s, result.t[i])
        ctx = build_kinematic_context(u, p, t_star)
        for j in 1:Z
            bp = u.ball[j].pos
            bv = u.ball[j].vel
            omega_body = ball_omega(u, j, Z)
            res = compute_ball_tehd_kinematics(ctx, bp, bv, omega_body, j)

            Q_i[i, j] = res.Q_i_dim
            Q_o[i, j] = res.Q_o_dim
            delta_i[i, j] = res.delta_i * s.L
            delta_o[i, j] = res.delta_o * s.L
            delta_i_sm[i, j] = res.delta_i_sm * s.L
            delta_o_sm[i, j] = res.delta_o_sm * s.L
            F_hertz_i[i, j] = res.F_hertz_i_nd * s.Q
            F_hertz_o[i, j] = res.F_hertz_o_nd * s.Q
            F_damp_i[i, j] = Q_i[i, j] - F_hertz_i[i, j]
            F_damp_o[i, j] = Q_o[i, j] - F_hertz_o[i, j]
            P_squeeze_i[i, j] = res.P_sq_i * s.Q * s.V
            P_squeeze_o[i, j] = res.P_sq_o * s.Q * s.V
            h_film_i[i, j] = res.h_film_i_dim
            h_film_o[i, j] = res.h_film_o_dim
        end
    end

    return (
        t=result.t,
        Q_i_N=Q_i,
        Q_o_N=Q_o,
        delta_i_m=delta_i,
        delta_o_m=delta_o,
        delta_i_sm_m=delta_i_sm,
        delta_o_sm_m=delta_o_sm,
        F_hertz_i_N=F_hertz_i,
        F_hertz_o_N=F_hertz_o,
        F_damp_i_N=F_damp_i,
        F_damp_o_N=F_damp_o,
        P_squeeze_i_W=P_squeeze_i,
        P_squeeze_o_W=P_squeeze_o,
        h_film_i_m=h_film_i,
        h_film_o_m=h_film_o,
    )
end

"""
    extract_mechanical_series(result) -> NamedTuple

Dimensional saved-state position, velocity, and RHS acceleration matrices used
for output-health checks. Columns are named in the returned `*_names` vectors.
"""
function extract_mechanical_series(result::SimResult)
    p = result.params
    s = result.scales
    Z = p.geom.Z
    n_t = length(result.t)

    pos_names = vcat(["ir_x", "ir_y", "ir_z", "cage_x", "cage_y", "cage_z"],
        ["ball$(j)_x" for j in 1:Z], ["ball$(j)_r" for j in 1:Z])
    vel_names = vcat(["ir_vx", "ir_vy", "ir_vz", "cage_vx", "cage_vy", "cage_vz", "cage_omega"],
        ["ball$(j)_vx" for j in 1:Z], ["ball$(j)_vr" for j in 1:Z], ["ball$(j)_theta_dot" for j in 1:Z])
    acc_names = vcat(["ir_ax", "ir_ay", "ir_az", "cage_ax", "cage_ay", "cage_az", "cage_alpha"],
        ["ball$(j)_ax" for j in 1:Z], ["ball$(j)_ar" for j in 1:Z], ["ball$(j)_atheta" for j in 1:Z])

    pos = zeros(n_t, length(pos_names))
    vel = zeros(n_t, length(vel_names))
    acc = zeros(n_t, length(acc_names))
    quat_norm_dev = zeros(n_t, Z)
    rhs_nonfinite_count = 0

    for i in 1:n_t
        u = _state_at(result, i)
        du = similar(u)
        t_star = nondim_time(s, result.t[i])
        ode_rhs!(du, u, (p,), t_star)
        rhs_nonfinite_count += _nonfinite_count(getdata(du))

        pos[i, 1:6] .= [u.ir.pos.x, u.ir.pos.y, u.ir.pos.z,
            u.cage.pos.x, u.cage.pos.y, u.cage.pos.z] .* s.L
        vel[i, 1:7] .= [u.ir.vel.vx * s.V, u.ir.vel.vy * s.V, u.ir.vel.vz * s.V,
            u.cage.vel.vx * s.V, u.cage.vel.vy * s.V, u.cage.vel.vz * s.V,
            u.cage.vel.theta_dot_cage * s.W]
        acc[i, 1:7] .= [du.ir.vel.vx * s.V / s.T, du.ir.vel.vy * s.V / s.T, du.ir.vel.vz * s.V / s.T,
            du.cage.vel.vx * s.V / s.T, du.cage.vel.vy * s.V / s.T, du.cage.vel.vz * s.V / s.T,
            du.cage.vel.theta_dot_cage * s.W / s.T]

        for j in 1:Z
            bp = u.ball[j].pos
            bv = u.ball[j].vel
            bd = du.ball[j].vel
            pos[i, 6 + j] = bp.x * s.L
            pos[i, 6 + Z + j] = bp.r * s.L
            vel[i, 7 + j] = bv.vx * s.V
            vel[i, 7 + Z + j] = bv.vr * s.V
            vel[i, 7 + 2Z + j] = bv.theta_dot * s.W
            acc[i, 7 + j] = bd.vx * s.V / s.T
            acc[i, 7 + Z + j] = bd.vr * s.V / s.T
            acc[i, 7 + 2Z + j] = bd.theta_dot * s.W / s.T
            quat_norm_dev[i, j] = abs(sqrt(bp.q0^2 + bp.q1^2 + bp.q2^2 + bp.q3^2) - 1.0)
        end
    end

    return (
        t=result.t,
        pos=pos,
        vel=vel,
        acc=acc,
        pos_names=pos_names,
        vel_names=vel_names,
        acc_names=acc_names,
        quat_norm_dev=quat_norm_dev,
        rhs_nonfinite_count=rhs_nonfinite_count,
    )
end

"""
    validate_physics_result(result; run_audit=true) -> NamedTuple

Return a compact physical consistency health summary for an existing result.
This is intended for tests and CI: it only reads/recomputes diagnostics.
"""
function validate_physics_result(result::SimResult; run_audit::Bool=true)
    mech = extract_mechanical_series(result)
    contact = extract_contact_diagnostics(result)
    fo = extract_all_balls_field_data(result)

    dt = diff(result.t)
    state_nonfinite_count = _nonfinite_count(result.u)
    time_nonmonotone_count = count(x -> x <= 0.0, dt)
    pos_jump = _jump_stats(mech.pos, result.t)
    vel_jump = _jump_stats(mech.vel, result.t)
    acc_jump = _jump_stats(mech.acc, result.t)

    Q_i = contact.Q_i_N
    Q_o = contact.Q_o_N
    delta_i = contact.delta_i_m
    delta_o = contact.delta_o_m

    contact_violation_count =
        count(((Q_i .> 1e-8) .& (delta_i .<= 0.0))) +
        count(((Q_o .> 1e-8) .& (delta_o .<= 0.0)))

    stiff_values = [result.params.hertz.Y_i, result.params.hertz.Y_o,
        result.params.cage.k_pocket, result.params.cage.k_pilot]
    damp_values = [result.params.damp.c_ball_trans, result.params.damp.c_ball_orbit,
        result.params.damp.c_ball_spin, result.params.cage.chi_hc]

    audit_summary = if run_audit
        audit = run_hamiltonian_audit(result; verbose=false)
        (
            closure_end_J=audit.closure_error_J[end],
            closure_end_rel=audit.closure_error_rel[end],
            closure_max_rel=maximum(abs.(audit.closure_error_rel)),
            dissipative_positive_count=count(x -> x > 1e-9, audit.P_dissipative),
            dissipative_power_max=maximum(audit.P_dissipative),
            gyroscopic_power_abs_max=maximum(abs.(audit.P_gyroscopic)),
        )
    else
        (
            closure_end_J=NaN,
            closure_end_rel=NaN,
            closure_max_rel=NaN,
            dissipative_positive_count=-1,
            dissipative_power_max=NaN,
            gyroscopic_power_abs_max=NaN,
        )
    end

    return (
        n_t=length(result.t),
        n_state=size(result.u, 2),
        retcode=result.retcode,
        state_nonfinite_count=state_nonfinite_count,
        rhs_nonfinite_count=mech.rhs_nonfinite_count,
        time_nonmonotone_count=time_nonmonotone_count,
        dt_min=isempty(dt) ? NaN : minimum(dt),
        dt_max=isempty(dt) ? NaN : maximum(dt),
        quat_norm_dev_max=maximum(mech.quat_norm_dev),
        pos_jump=pos_jump,
        vel_jump=vel_jump,
        acc_jump=acc_jump,
        negative_Q_count=count(x -> x < -1e-10, Q_i) + count(x -> x < -1e-10, Q_o),
        contact_violation_count=contact_violation_count,
        negative_film_count=count(x -> x < 0.0, contact.h_film_i_m) + count(x -> x < 0.0, contact.h_film_o_m),
        heat_negative_count=count(x -> x < -1e-9, fo.H_total),
        negative_stiffness_count=count(x -> x < 0.0, stiff_values),
        zero_or_negative_stiffness_count=count(x -> x <= 0.0, stiff_values),
        negative_damping_count=count(x -> x < 0.0, damp_values),
        zero_or_negative_damping_count=count(x -> x <= 0.0, damp_values),
        audit=audit_summary,
    )
end
