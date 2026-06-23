# =====================================================================
# Physics/field_output.jl — Field output extraction (ASCII Pure)
# =====================================================================

struct BallFieldOutput
    # Contact loads [N]
    Q_i::Float64;       Q_o::Float64
    # Contact angles [rad]
    alpha_i::Float64;   alpha_o::Float64
    # Contact deflections [m]
    delta_i::Float64;   delta_o::Float64
    # Contact semi-axes [m]
    a_i::Float64;       b_i::Float64
    a_o::Float64;       b_o::Float64
    # Sliding velocities [m/s]
    u_slide_i::Float64; u_slide_o::Float64
    # EHL entrainment speeds [m/s]
    u_mean_i::Float64;  u_mean_o::Float64
    # Film thicknesses [m]
    h_film_i::Float64;  h_film_o::Float64
    # Traction coefficients [-]
    kappa_i::Float64;   kappa_o::Float64
    # Traction forces [N]
    F_trac_i::Float64;  F_trac_o::Float64
    # Spin moments [N·m]
    M_spin_i::Float64;  M_spin_o::Float64
    # Drag force [N] and churning moment [N·m]
    F_drag::Float64;    M_churn::Float64
    # Ball spin components [rad/s]
    omega_x::Float64;   omega_y::Float64;   omega_z::Float64
    # Ball orbital position [m] and speed [rad/s]
    r_ball::Float64;    theta_dot::Float64
    # Ball quaternion
    q0::Float64; q1::Float64; q2::Float64; q3::Float64
    # Heat generation [W]
    H_slide_i::Float64; H_slide_o::Float64
    H_spin_i::Float64;  H_spin_o::Float64
    H_drag::Float64;    H_churn::Float64
    # Pocket force [N]
    F_pocket::Float64
    # Spin speeds [rad/s]
    omega_spin_i::Float64;  omega_spin_o::Float64
    # Heathcote differential-rolling dissipation [W] — subset of H_spin.
    H_ehl_roll_i::Float64;  H_ehl_roll_o::Float64
end

const N_FIELD_PER_BALL = fieldcount(BallFieldOutput)

function field_output_kernel(t::Float64, u::AbstractVector, p::Any)
    Z = p.geom.Z
    outputs = Vector{BallFieldOutput}(undef, Z)

    ctx = build_kinematic_context(u, p, t)

    @inbounds for j in 1:Z
        bp = u.ball[j].pos
        bv = u.ball[j].vel
        omega_body = ball_omega(u, j, p.geom.Z)
        res = compute_ball_tehd_kinematics(ctx, bp, bv, omega_body, j)

        # FIXED ACCESSORS: .theta instead of .theta_dot or Unicode
        x_b, r_b, theta_b = bp.x, bp.r, bp.theta
        vx_b, vr_b, vtheta_b = bv.vx, bv.vr, bv.theta_dot
        q = ball_quat(u, j, Z)

        alpha_i = res.alpha_i
        alpha_o = res.alpha_o

        # Relative coordinates to cage for F_pocket output
        R_abs_b = p.geom.d_m/2.0 + r_b
        rx_pk = x_b - ctx.x_cg
        ry_pk = R_abs_b * (-sin(theta_b)) - ctx.y_cg
        rz_pk = R_abs_b * cos(theta_b) - ctx.z_cg
        
        psi_nominal = (j - 1) * 2.0 * 3.141592653589793 / Z
        dtheta_pk = theta_b - (ctx.theta_cg + psi_nominal)
        dtheta_pk = atan(sin(dtheta_pk), cos(dtheta_pk))
        
        dist_theta_pk = dtheta_pk * R_abs_b + ctx.y_cg * cos(theta_b) + ctx.z_cg * sin(theta_b) + ctx.vgam_z_cg * rx_pk * cos(theta_b) - ctx.vgam_y_cg * rx_pk * sin(theta_b)
        
        # eps_c_nd sourced from Config (default 1e-4 preserves legacy behavior).
        eps_c_nd = p.cage.eps_pocket
        smooth_pen_R(x) = x > eps_c_nd ? x : (x < -eps_c_nd ? 0.0 : (x + eps_c_nd)^2 / (4 * eps_c_nd))
        cl_pk = p.cage.pocket_clr
        pen_theta_R = smooth_pen_R(dist_theta_pk - cl_pk)
        pen_theta_L = smooth_pen_R(-dist_theta_pk - cl_pk)
        
        F_norm_th_R = p.cage.k_pocket * pen_theta_R^1.5
        F_norm_th_L = p.cage.k_pocket * pen_theta_L^1.5
        F_pocket_val = (-F_norm_th_R + F_norm_th_L) * ctx.Q_scale

        outputs[j] = BallFieldOutput(
            res.Q_i_dim, res.Q_o_dim,                   
            alpha_i, alpha_o,                                     
            res.delta_i_sm * ctx.L_scale, res.delta_o_sm * ctx.L_scale,  
            res.a_i_dim, res.b_i_dim, res.a_o_dim, res.b_o_dim,  
            res.u_roll_i_dim, res.u_roll_o_dim,           
            res.u_entrain_i_dim,
            res.u_entrain_o_dim,
            res.h_film_i_dim, res.h_film_o_dim, # h_film unsealed
            res.F_trac_i_dim / (res.Q_i_dim + 1e-24), res.F_trac_o_dim / (res.Q_o_dim + 1e-24),
            res.F_trac_i_dim, res.F_trac_o_dim,           
            res.M_sp_i_dim, res.M_sp_o_dim,               
            res.F_drag_dim, res.M_ch_dim,                 
            res.omega_ball_x_dim, res.omega_ball_y_dim, res.omega_ball_z_dim,  
            r_b * ctx.L_scale, vtheta_b * ctx.W_scale,        
            q[1], q[2], q[3], q[4], # assuming quat components
            res.H_slide_i_dim, res.H_slide_o_dim,         
            res.H_spin_i_dim, res.H_spin_o_dim,           
            res.P_drag_b * ctx.P_scale, res.P_churn * ctx.P_scale, # <--- 替换 0.0, 0.0 placeholders
            F_pocket_val, # formerly F_pocket placeholder
            res.omega_spin_i_dim, res.omega_spin_o_dim,
            res.H_ehl_roll_i_dim, res.H_ehl_roll_o_dim
        )
    end

    return outputs
end

function flatten_field_outputs(outputs::Vector{BallFieldOutput})
    Z = length(outputs)
    fo = zeros(Z * N_FIELD_PER_BALL)
    for j in 1:Z
        base = (j - 1) * N_FIELD_PER_BALL
        o = outputs[j]
        for (k, fname) in enumerate(fieldnames(BallFieldOutput))
            fo[base + k] = Float64(getfield(o, fname))
        end
    end
    return fo
end
