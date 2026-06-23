# =====================================================================
# Dynamics/ball_kernel.jl — Ball dynamics physics (ASCII Pure)
# # Injected with Jones-Harris ORC constraint logic for Benchmarking.
# =====================================================================

# Resolved once from ENV ("OPENTBEAD_CIRCULAR_POCKET_CONTACT") in
# refresh_runtime_flags!(). The previous per-ball-per-RHS ENV string parse
# allocated ~3 strings × Z balls × every f-eval in the hot loop.
const CIRCULAR_POCKET_CONTACT = Ref(false)


"""
    evaluate_single_ball(bp, bv, omega_body, ctx, j)
"""
@inline function evaluate_single_ball(bp, bv, omega_body, ctx::KinematicContext{T_ctx}, j::Int) where {T_ctx}
    p = ctx.p
    geom = p.geom
    Z = geom.Z
    T_u = typeof(bp[1] * bv[1] * omega_body[1] * ctx.x_cg)

    mu_pocket = p.cage.mu_pocket
    c_ball_t = p.damp.c_ball_trans 
    J_ball = p.mass.J_ball
    m_ball = p.mass.m_ball
    V_scale = p.scale.V
    d_m_star = geom.d_m
    D_star = geom.D

    # Coordinates
    x_b, r_b, theta_b = bp.x, bp.r, bp.theta
    vx_b, vr_b, vtheta_b = bv.vx, bv.vr, bv.theta_dot

    res = compute_ball_tehd_kinematics(ctx, bp, bv, omega_body, j)

    s_theta, c_theta = sincos(theta_b)
    s_psi, c_psi = s_theta, c_theta  # psi is the orbital angle (theta_b)


    # Contact-heat partition: fraction η_b to the ball, (1−η_b) to the race.
    # Default η_b = 0.5 reproduces the legacy 50/50 split; set ThermalParams
    # eta_ball from an effusivity ratio e_ball/(e_ball+e_race) for asymmetric
    # material pairs (hybrid bearings).
    η_b = p.thermal.eta_ball
    H_ir_add = (1.0 - η_b) * (res.H_i_tot + res.P_sq_i)
    H_or_add = (1.0 - η_b) * (res.H_o_tot + res.P_sq_o)
    H_ball_add = η_b * (res.H_i_tot + res.H_o_tot + res.P_sq_i + res.P_sq_o)
    H_oil_add = res.P_churn + res.P_drag_b   # Oil internal heating strictly receives churning and drag, bypassing H_or to prevent duplication.
    
    # Absolute orbital radius (needed by pocket collision AND centrifugal force)
    R_abs_b = d_m_star/2.0 + r_b    # absolute orbital radius (NOT r_b alone)

    # Hertz forces (Inner/Outer)
    F_i_x = res.Q_i * res.n_i_loc[1]
    F_i_r = res.Q_i * res.n_i_loc[2]
    F_o_x = res.Q_o * res.n_o_loc[1]
    F_o_r = res.Q_o * res.n_o_loc[2]
    
    # Traction forces
    F_tr_i_x = res.F_tr_i_ax; F_tr_i_theta = res.F_tr_i_tan; F_tr_i_rad = res.F_tr_i_rad  # New radial field implementation.
    F_tr_o_x = res.F_tr_o_ax; F_tr_o_theta = res.F_tr_o_tan; F_tr_o_rad = res.F_tr_o_rad  # New radial field implementation.

    # --- Pocket Collision (Axial & Tangential) ---
    # Absolute coordinates of cage center and velocity
    x_cg, y_cg, z_cg = ctx.x_cg, ctx.y_cg, ctx.z_cg
    cl_pk = p.cage.pocket_clr
    k_pk = p.cage.k_pocket
    chi_hc_nd = p.cage.chi_hc * V_scale

    # eps_c_nd sourced from Config (default 1e-4 preserves legacy behavior)
    eps_c_nd = typeof(cl_pk)(p.cage.eps_pocket)
    smooth_pen_R(x) = x > eps_c_nd ? x : (x < -eps_c_nd ? zero(x) : (x + eps_c_nd)^2 / (4 * eps_c_nd))

    # ── 1. 距离函数与严格解析雅可比 (Strict Jacobian Mapping) ──
    rx_pk = x_b - x_cg
    ry_pk = R_abs_b * (-s_psi) - y_cg
    rz_pk = R_abs_b * c_psi - z_cg

    dx_pk = rx_pk - ctx.vgam_y_cg * rz_pk + ctx.vgam_z_cg * ry_pk

    psi_nominal = (j - 1) * 2.0 * 3.141592653589793 / Z
    dtheta_pk_raw = theta_b - (ctx.theta_cg + psi_nominal)
    dtheta_pk = atan(sin(dtheta_pk_raw), cos(dtheta_pk_raw))
    dist_theta_pk = dtheta_pk * R_abs_b + y_cg * c_psi + z_cg * s_psi + ctx.vgam_z_cg * rx_pk * c_psi - ctx.vgam_y_cg * rx_pk * s_psi

    # 雅可比偏导数阵列 (∂D / ∂q)
    dDx_dxb   = 1.0
    dDx_drb   = -ctx.vgam_y_cg * c_psi - ctx.vgam_z_cg * s_psi
    dDx_dthb  = ctx.vgam_y_cg * R_abs_b * s_psi - ctx.vgam_z_cg * R_abs_b * c_psi
    dDx_dxcg  = -1.0
    dDx_dycg  = -ctx.vgam_z_cg
    dDx_dzcg  = ctx.vgam_y_cg
    dDx_dthcg = 0.0
    dDx_dgycg = -rz_pk
    dDx_dgzcg = ry_pk

    dDth_dxb   = ctx.vgam_z_cg * c_psi - ctx.vgam_y_cg * s_psi
    dDth_drb   = dtheta_pk
    dDth_dthb  = R_abs_b - y_cg * s_psi + z_cg * c_psi - ctx.vgam_z_cg * rx_pk * s_psi - ctx.vgam_y_cg * rx_pk * c_psi
    dDth_dxcg  = -dDth_dxb
    dDth_dycg  = c_psi
    dDth_dzcg  = s_psi
    dDth_dthcg = -R_abs_b
    dDth_dgycg = -rx_pk * s_psi
    dDth_dgzcg = rx_pk * c_psi

    dDr_dxb   = ctx.vgam_y_cg * c_psi + ctx.vgam_z_cg * s_psi
    dDr_drb   = 1.0
    dDr_dthb  = y_cg * c_psi + z_cg * s_psi - ctx.vgam_y_cg * rx_pk * s_psi + ctx.vgam_z_cg * rx_pk * c_psi
    dDr_dxcg  = -dDr_dxb
    dDr_dycg  = s_psi
    dDr_dzcg  = -c_psi
    dDr_dthcg = 0.0
    dDr_dgycg = rx_pk * c_psi
    dDr_dgzcg = rx_pk * s_psi

    # ── 2. 完美的做功共轭相对速度 (v_rel = J * q_dot) ──
    v_rel_x  = dDx_dxb * vx_b + dDx_drb * vr_b + dDx_dthb * vtheta_b + dDx_dxcg * ctx.vx_cg + dDx_dycg * ctx.vy_cg + dDx_dzcg * ctx.vz_cg + dDx_dthcg * ctx.theta_dot_cg + dDx_dgycg * ctx.vgam_y_dot_cg + dDx_dgzcg * ctx.vgam_z_dot_cg
    v_rel_th = dDth_dxb * vx_b + dDth_drb * vr_b + dDth_dthb * vtheta_b + dDth_dxcg * ctx.vx_cg + dDth_dycg * ctx.vy_cg + dDth_dzcg * ctx.vz_cg + dDth_dthcg * ctx.theta_dot_cg + dDth_dgycg * ctx.vgam_y_dot_cg + dDth_dgzcg * ctx.vgam_z_dot_cg
    v_rel_r  = dDr_dxb * vx_b + dDr_drb * vr_b + dDr_dthb * vtheta_b + dDr_dxcg * ctx.vx_cg + dDr_dycg * ctx.vy_cg + dDr_dzcg * ctx.vz_cg + dDr_dthcg * ctx.theta_dot_cg + dDr_dgycg * ctx.vgam_y_dot_cg + dDr_dgzcg * ctx.vgam_z_dot_cg

    # ── 3. 广义力求和 (Penalty + Damping + Friction) ──
    pen_x_R = smooth_pen_R(dx_pk - cl_pk)
    pen_x_L = smooth_pen_R(-dx_pk - cl_pk)
    F_norm_x_R = k_pk * pen_x_R^1.5
    F_norm_x_L = k_pk * pen_x_L^1.5

    pen_th_R = smooth_pen_R(dist_theta_pk - cl_pk)
    pen_th_L = smooth_pen_R(-dist_theta_pk - cl_pk)
    F_norm_th_R = k_pk * pen_th_R^1.5
    F_norm_th_L = k_pk * pen_th_L^1.5

    # # Replace hard `max(0,x)` with smooth_max_zero (C¹ cubic Hermite). The raw
    # form jumps 0→1 in its derivative exactly when F_norm+F_damp crosses zero,
    # which happens routinely in pocket collisions and poisons the implicit
    # Jacobian for FBDF. eps_F_nd = 1e-5 matches `eps_c_nd` and keeps Hessian
    # bounded at O(1e5) instead of the earlier O(1e12) spike.
    eps_F_nd = typeof(cl_pk)(1e-5)
    gate_x_R = pen_x_R / (pen_x_R + eps_c_nd)
    gate_x_L = pen_x_L / (pen_x_L + eps_c_nd)
    gate_th_R = pen_th_R / (pen_th_R + eps_c_nd)
    gate_th_L = pen_th_L / (pen_th_L + eps_c_nd)

    F_damp_x_R = F_norm_x_R * chi_hc_nd * v_rel_x + p.cage.c_cage * gate_x_R * v_rel_x
    F_damp_x_L = F_norm_x_L * chi_hc_nd * (-v_rel_x) + p.cage.c_cage * gate_x_L * (-v_rel_x)
    F_tot_x_R = hunt_crossley_total_force(F_norm_x_R, F_damp_x_R, v_rel_x, eps_F_nd)
    F_tot_x_L = hunt_crossley_total_force(F_norm_x_L, F_damp_x_L, -v_rel_x, eps_F_nd)
    Q_x = -(F_tot_x_R - F_tot_x_L)
    F_N_x = F_tot_x_R + F_tot_x_L

    F_damp_th_R = F_norm_th_R * chi_hc_nd * v_rel_th + p.cage.c_cage * gate_th_R * v_rel_th
    F_damp_th_L = F_norm_th_L * chi_hc_nd * (-v_rel_th) + p.cage.c_cage * gate_th_L * (-v_rel_th)
    F_tot_th_R = hunt_crossley_total_force(F_norm_th_R, F_damp_th_R, v_rel_th, eps_F_nd)
    F_tot_th_L = hunt_crossley_total_force(F_norm_th_L, F_damp_th_L, -v_rel_th, eps_F_nd)
    Q_th = -(F_tot_th_R - F_tot_th_L)
    F_N_th = F_tot_th_R + F_tot_th_L

    if CIRCULAR_POCKET_CONTACT[]
        dist_pk_raw = hypot(dx_pk, dist_theta_pk)
        dist_pk_safe = sqrt(dx_pk^2 + dist_theta_pk^2 + eps_c_nd^2)
        nx_pk = dx_pk / dist_pk_safe
        nth_pk = dist_theta_pk / dist_pk_safe
        v_norm_pk = nx_pk * v_rel_x + nth_pk * v_rel_th
        pen_pk = smooth_pen_R(dist_pk_raw - cl_pk)
        F_norm_pk = k_pk * pen_pk^1.5
        gate_pk = pen_pk / (pen_pk + eps_c_nd)
        F_damp_pk = F_norm_pk * chi_hc_nd * v_norm_pk + p.cage.c_cage * gate_pk * v_norm_pk
        F_tot_pk = hunt_crossley_total_force(F_norm_pk, F_damp_pk, v_norm_pk, eps_F_nd)
        Q_x = -F_tot_pk * nx_pk
        Q_th = -F_tot_pk * nth_pk
        F_N_x = F_tot_pk
        F_N_th = F_tot_pk
        F_tot_x_R = F_tot_pk
        F_tot_x_L = zero(F_tot_pk)
        F_norm_x_R = F_norm_pk
        F_norm_x_L = zero(F_norm_pk)
        F_tot_th_R = zero(F_tot_pk)
        F_tot_th_L = zero(F_tot_pk)
        F_norm_th_R = zero(F_norm_pk)
        F_norm_th_L = zero(F_norm_pk)
    end

    # # Old form:  mu_eff · v_i / (|v| + 1e-12)  has bounded value and bounded
    # first derivative near |v|=0 thanks to tanh(|v|·1e3) prefactor, BUT its
    # second derivative spikes to ~1/eps² = 1e24 in the transition band. That
    # poisons FBDF's predictor-corrector Jacobian.
    # New form:  mu_pocket · tanh(|v|·k) / sqrt(v² + v_reg²) · v_i
    #   - |v|→0  : ≈ mu_pocket·k·v_i / v_reg (linear viscous, finite slope)
    #   - |v|≫v_reg : ≈ mu_pocket · v_i/|v| (pure Coulomb)
    #   - C^∞ everywhere (rational combination of analytic functions).
    # v_reg_nd is aligned with the traction ultra-low-speed regularization
    # v_ref = 3e-4 (validated sweet spot from the v_ref sweep).  Using the
    # same scale in every friction/traction smoother keeps the Jacobian
    # stiffness budget coherent across the kernel and prevents mismatched
    # 1/eps spikes from dominating dt selection.
    v_reg_nd = typeof(cl_pk)(3e-4)
    k_tanh   = typeof(cl_pk)(1.0 / 3e-4)  # ≈ 3333 : viscous slope saturates tanh near |v| = v_reg
    v_slide_mag_ax = hypot(v_rel_th, v_rel_r)
    v_slide_mag_th = hypot(v_rel_x, v_rel_r)
    mu_factor_ax = mu_pocket * tanh(v_slide_mag_ax * k_tanh) / sqrt(v_slide_mag_ax^2 + v_reg_nd^2)
    mu_factor_th = mu_pocket * tanh(v_slide_mag_th * k_tanh) / sqrt(v_slide_mag_th^2 + v_reg_nd^2)

    Q_r = zero(T_u)
    Q_th += -mu_factor_ax * F_N_x * v_rel_th
    Q_r  += -mu_factor_ax * F_N_x * v_rel_r
    Q_x  += -mu_factor_th * F_N_th * v_rel_x
    Q_r  += -mu_factor_th * F_N_th * v_rel_r

    # 混入油浴拖拽阻尼，沿同一组共轭坐标回推，避免额外非共轭通道。
    c_drag_eff = c_ball_t * 0.001 * p.lub.drag_multiplier
    Q_x  += -c_drag_eff * v_rel_x
    Q_th += -c_drag_eff * v_rel_th
    Q_r  += -c_drag_eff * v_rel_r

    # ── 4. 转置雅可比力分配 (F = J^T * Q) ──
    F_ball_x_pocket = Q_x * dDx_dxb + Q_th * dDth_dxb + Q_r * dDr_dxb
    F_ball_r_pocket = Q_x * dDx_drb + Q_th * dDth_drb + Q_r * dDr_drb
    F_ball_theta_pocket = (Q_x * dDx_dthb + Q_th * dDth_dthb + Q_r * dDr_dthb) / R_abs_b

    F_cg_x_add = Q_x * dDx_dxcg + Q_th * dDth_dxcg + Q_r * dDr_dxcg
    F_cg_y_add = Q_x * dDx_dycg + Q_th * dDth_dycg + Q_r * dDr_dycg
    F_cg_z_add = Q_x * dDx_dzcg + Q_th * dDth_dzcg + Q_r * dDr_dzcg
    M_cg_x_add = Q_x * dDx_dthcg + Q_th * dDth_dthcg + Q_r * dDr_dthcg
    M_cg_y_add = Q_x * dDx_dgycg + Q_th * dDth_dgycg + Q_r * dDr_dgycg
    M_cg_z_add = Q_x * dDx_dgzcg + Q_th * dDth_dgzcg + Q_r * dDr_dgzcg

    # ── 5. 热力学闭环与总力组装 ──
    P_drag_nd = c_drag_eff * (v_rel_x^2 + v_rel_r^2 + v_rel_th^2)
    # Energy audit consistency: the heat source must be the work of the
    # non-conservative force that is actually applied to the mechanical system.
    # F_tot is smoothed/truncated to prevent tensile pocket contact, so using the
    # untruncated analytic Hunt-Crossley F_norm*chi*v^2 over-counts heat whenever
    # smooth_max_zero(F_norm + F_damp) clips the damping branch.
    P_pk_x_damp_diss =
        hunt_crossley_dissipated_power(F_tot_x_R, F_norm_x_R, v_rel_x) +
        hunt_crossley_dissipated_power(F_tot_x_L, F_norm_x_L, -v_rel_x)
    P_pk_th_damp_diss =
        hunt_crossley_dissipated_power(F_tot_th_R, F_norm_th_R, v_rel_th) +
        hunt_crossley_dissipated_power(F_tot_th_L, F_norm_th_L, -v_rel_th)
    # Friction power uses same smooth ratio as the force (consistent with Q_x/Q_th above).
    P_pk_x_wall = mu_factor_ax * F_N_x * v_slide_mag_ax^2
    P_pk_theta_wall = mu_factor_th * F_N_th * v_slide_mag_th^2
    P_pocket_nd = P_pk_x_damp_diss + P_pk_th_damp_diss + P_pk_x_wall + P_pk_theta_wall

    H_oil_add += P_drag_nd

    # Gravity in the local (x, r, θ) basis at azimuth ψ:
    # ê_r = (0,−sinψ,cosψ), ê_θ = (0,−cosψ,−sinψ); zero when g = 0 (default).
    g_loc_x = p.load.g_x
    g_loc_r = -p.load.g_y * s_psi + p.load.g_z * c_psi
    g_loc_t = -p.load.g_y * c_psi - p.load.g_z * s_psi

    F_ball_x = F_i_x + F_o_x + F_tr_i_x + F_tr_o_x + F_ball_x_pocket + m_ball * g_loc_x
    F_ball_r = F_i_r + F_o_r + F_tr_i_rad + F_tr_o_rad + m_ball * R_abs_b * vtheta_b^2 + F_ball_r_pocket + m_ball * g_loc_r
    F_ball_theta = F_tr_i_theta + F_tr_o_theta - 2.0 * m_ball * vr_b * vtheta_b + F_ball_theta_pocket + res.F_drag_b_tan + m_ball * g_loc_t

    # 旋转投影保持原样...
    cos_alpha_i = res.n_i_loc[2]
    cos_alpha_o = res.n_o_loc[2]
    sin_alpha_i = res.n_i_loc[1]
    sin_alpha_o = res.n_o_loc[1]

    M_rr_i_ax = res.M_roll_i * cos_alpha_i
    M_rr_i_rad = -res.M_roll_i * sin_alpha_i
    M_rr_o_ax = res.M_roll_o * cos_alpha_o
    M_rr_o_rad = -res.M_roll_o * sin_alpha_o

    M_ball_ax = res.M_tr_i_ax + res.M_tr_o_ax + res.M_sp_i_ax + res.M_sp_o_ax + M_rr_i_ax + M_rr_o_ax + res.M_ch_x
    M_ball_rad = res.M_tr_i_rad + res.M_tr_o_rad + res.M_sp_i_rad + res.M_sp_o_rad + M_rr_i_rad + M_rr_o_rad + res.M_ch_r
    M_ball_tan = res.M_tr_i_tan + res.M_tr_o_tan + res.M_sp_i_tan + res.M_sp_o_tan + res.M_yaw_i + res.M_yaw_o + res.M_ch_t

    M_ball_world_x = M_ball_ax
    M_ball_world_y = -M_ball_rad * s_psi - M_ball_tan * c_psi
    M_ball_world_z = M_ball_rad * c_psi - M_ball_tan * s_psi

    wx, wy, wz = omega_body[1], omega_body[2], omega_body[3]
    du_b_vx = F_ball_x / m_ball
    du_b_vr = F_ball_r / m_ball
    du_b_vtheta = F_ball_theta / (m_ball * R_abs_b)

    du_b_wx = M_ball_world_x / J_ball
    du_b_wy = M_ball_world_y / J_ball
    du_b_wz = M_ball_world_z / J_ball
    dq_1, dq_2, dq_3, dq_4 = kinematics_quat_derivative(bp.q0, bp.q1, bp.q2, bp.q3, wx, wy, wz)

    du_ball = (vx_b, vr_b, vtheta_b, dq_1, dq_2, dq_3, dq_4, du_b_vx, du_b_vr, du_b_vtheta, du_b_wx, du_b_wy, du_b_wz)

    F_ir_rad_total = F_i_r + F_tr_i_rad
    F_ir_X_total = -(F_i_x + F_tr_i_x)
    F_ir_Y_total =  F_ir_rad_total * s_psi + F_tr_i_theta * c_psi
    F_ir_Z_total = -F_ir_rad_total * c_psi + F_tr_i_theta * s_psi

    R_cp_lv_r = R_abs_b + res.cp_i_loc[2]
    R_cp_world_X = x_b + res.cp_i_loc[1] - ctx.x_ir
    R_cp_world_Y = R_cp_lv_r * (-s_psi) - ctx.y_ir
    R_cp_world_Z = R_cp_lv_r * c_psi - ctx.z_ir

    M_react_X = -res.M_sp_i_ax - M_rr_i_ax
    M_react_Y = (res.M_sp_i_rad + M_rr_i_rad) * s_psi + (res.M_sp_i_tan + res.M_yaw_i) * c_psi
    M_react_Z = -(res.M_sp_i_rad + M_rr_i_rad) * c_psi + (res.M_sp_i_tan + res.M_yaw_i) * s_psi

    M_ir_x_total = M_react_X + R_cp_world_Y * F_ir_Z_total - R_cp_world_Z * F_ir_Y_total
    M_ir_y_total = M_react_Y + R_cp_world_Z * F_ir_X_total - R_cp_world_X * F_ir_Z_total
    M_ir_z_total = M_react_Z + R_cp_world_X * F_ir_Y_total - R_cp_world_Y * F_ir_X_total
    P_damp_ball_nd = P_drag_nd

    dF_ir = (F_ir_X_total, F_ir_Y_total, F_ir_Z_total, M_ir_y_total, M_ir_z_total)
    # Dimensional Alignment
    dF_cg = (F_cg_x_add, F_cg_y_add, F_cg_z_add, M_cg_x_add, M_cg_y_add, M_cg_z_add)
    dH = (H_ir_add, H_or_add, H_ball_add, H_oil_add, F_ir_Z_total, M_ir_x_total, P_damp_ball_nd,
        F_cg_x_add, F_cg_y_add, F_cg_z_add, M_cg_x_add, M_cg_y_add, M_cg_z_add, P_pocket_nd)

    return (du_ball, dF_ir, dF_cg, dH)
end
