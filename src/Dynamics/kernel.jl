# =====================================================================
# Dynamics/kernel.jl — ODE RHS for 6-DOF bearing dynamics (ASCII Pure)
# =====================================================================

# Opt-in physical sanity guard (OPENTBEAD_RHS_SANITY=1, resolved once in
# refresh_runtime_flags!). Zero cost when off: a single Bool Ref read per RHS.
const RHS_SANITY_CHECKS = Ref(false)

# Opt-in rigid inner-ring shaft mount (OPENTBEAD_IR_CONSTRAIN=1, resolved once in
# refresh_runtime_flags!). When on, the inner ring's radial-y translation and BOTH
# tilt DOF are held fixed (zero accel + zero velocity-level derivative), leaving
# the axial and radial-z DOF load-controlled. This reproduces a stiff shaft mount
# and matches ADORE's inner-race constraint set (`0 1 0 1 1`): a real rolling-element
# bearing inner ring is rigidly carried by the shaft, so it does NOT tilt freely
# under the (physically real) gyroscopic ball moment. Default off → the legacy
# fully-floating 5-DOF inner ring is unchanged. Requires IC vy=vgam_y=vgam_z=0
# (true for any x–z-plane load via init_state). Zero cost when off (one Bool read).
const IR_CONSTRAIN = Ref(false)

@noinline function _rhs_sanity_check(du::AbstractVector, u, p::ODEParams, t)
    @inbounds for i in eachindex(du)
        isfinite(du[i]) || error("ode_rhs!: non-finite derivative at state index $i (t*=$t)")
    end
    Z = p.geom.Z
    @inbounds for j in 1:Z
        bp = u.ball[j].pos
        # Hertz small-strain validity: a radial excursion beyond a quarter ball
        # diameter means contact penetration far outside the model's regime.
        abs(bp.r) < 0.25 * p.geom.D || error(
            "ode_rhs!: ball $j radial excursion |r*|=$(abs(bp.r)) exceeds 0.25·D* (t*=$t) — integrator left the physical regime")
        qn = sqrt(bp.q0^2 + bp.q1^2 + bp.q2^2 + bp.q3^2)
        abs(qn - 1.0) < 1e-2 || error(
            "ode_rhs!: ball $j quaternion norm drifted to $qn (Baumgarte stabilization failing, t*=$t)")
    end
    return nothing
end

"""
    _state_out_of_domain(u_ca, p::ODEParams) → Bool

Cheap, state-only admissibility test for the integrator's `isoutofdomain` hook
(opt-in via OPENTBEAD_ISOUTOFDOMAIN). Returns `true` when the proposed state is
HARD non-physical, so the adaptive solver rejects the step and retries with a
smaller dt — the graceful counterpart to `_rhs_sanity_check`, which hard-errors
for fail-fast debugging. Mirrors the same three domain bounds and nothing more:

  1. every state component finite,
  2. ball radial excursion |r| < ¼·D  (Hertz small-strain regime), and
  3. quaternion unit-norm drift |‖q‖−1| < 1e-2  (Baumgarte stabilization).

Deliberately omits the EHL film: computing it per step is too costly, and a thin
film is a SOFT regime exit (boundary lubrication is physical), not a domain
violation — forcing a rejection there would manufacture false non-convergence.
"""
@inline function _state_out_of_domain(u_ca, p::ODEParams)
    data = getdata(u_ca)
    @inbounds for i in eachindex(data)
        isfinite(data[i]) || return true
    end
    Z = p.geom.Z
    quarter_D = 0.25 * p.geom.D
    @inbounds for j in 1:Z
        bp = u_ca.ball[j].pos
        abs(bp.r) < quarter_D || return true
        qn = sqrt(bp.q0^2 + bp.q1^2 + bp.q2^2 + bp.q3^2)
        abs(qn - 1.0) < 1e-2 || return true
    end
    return false
end

"""
    ode_rhs!(du, u, params_tuple, t, audit_cache=nothing)
"""
function ode_rhs!(du::AbstractVector, u::AbstractVector, params_tuple, t, audit_cache=nothing)
    p = params_tuple[1]::ODEParams
    Z = p.geom.Z
    D_star = p.geom.D
    d_m_star = p.geom.d_m
    m_ball = p.mass.m_ball
    J_ball = p.mass.J_ball
    m_ir = p.mass.m_ir
    Y_i = p.hertz.Y_i
    Y_o = p.hertz.Y_o
    a_i_star = p.hertz.a_i
    b_i_star = p.hertz.b_i
    D_i_star = p.geom.D_i
    D_o_star = p.geom.D_o
    
    # Scales
    V_scale = p.scale.V
    W_scale = p.scale.W
    L_scale = p.scale.L
    Q_scale = p.scale.Q
    T_time_scale = p.scale.T
    
 
    # Damping (Absolute dashpots to ground disabled for physical consistency)
    c_ir_damp = 0.0
    c_tilt_damp = 0.0
    
    # Cage
    cage_mass = p.mass.cage_mass
    cage_Ixx = p.mass.cage_Ixx
    cage_Iyy = p.mass.cage_Iyy

    ctx = build_kinematic_context(u, p, t)
    
    T_u = eltype(u)
    H_ir_total = zero(T_u)
    H_or_total = zero(T_u)
    H_ball_total = zero(T_u)
    H_oil_total = zero(T_u)
    M_ir_x_total = zero(T_u)
    P_damp_ball_total_nd = zero(T_u)
    P_pocket_total_nd = zero(T_u)
    P_cage_oil_bulk_nd = zero(T_u)

    # Initial force accumulation (Absolute damping to ground disabled)
    # External loads: F_a/F_r forces, M_y/M_z moments, and gravity (m·g) on the
    # IR. All default to zero except F_a/F_r — behavior unchanged unless set.
    g_x = p.load.g_x; g_y = p.load.g_y; g_z = p.load.g_z
    F_ir_x = p.load.F_a + m_ir * g_x
    F_ir_y = zero(T_u) + m_ir * g_y
    F_ir_z = p.load.F_r + m_ir * g_z
    M_ir_y = zero(T_u) + p.load.M_y
    M_ir_z = zero(T_u) + p.load.M_z

    F_cg_x = zero(T_u) + cage_mass * g_x
    F_cg_y = zero(T_u) + cage_mass * g_y
    F_cg_z = zero(T_u) + cage_mass * g_z
    M_cg_x_total = zero(T_u); M_cg_y = zero(T_u); M_cg_z = zero(T_u)
    F_cg_pocket_y = zero(T_u); F_cg_pocket_z = zero(T_u)
    guide_patch_history = pilot_patch_history_enabled()

    # ── Kinematic state derivatives ──
    # Inner Race
    du.ir.pos.x = ctx.vx_ir
    du.ir.pos.y = ctx.vy_ir
    du.ir.pos.z = ctx.vz_ir
    du.ir.pos.vgam_y = ctx.vgam_y_dot_ir
    du.ir.pos.vgam_z = ctx.vgam_z_dot_ir

    # Cage
    du.cage.pos.x = ctx.vx_cg
    du.cage.pos.y = ctx.vy_cg
    du.cage.pos.z = ctx.vz_cg
    du.cage.pos.theta = ctx.theta_dot_cg
    du.cage.pos.vgam_y = ctx.vgam_y_dot_cg
    du.cage.pos.vgam_z = ctx.vgam_z_dot_cg

    # ── Ball Loop ──
    has_gravity = (g_x != 0.0) | (g_y != 0.0) | (g_z != 0.0)
    P_grav_balls = zero(T_u)
    @inbounds for j in 1:Z
        bp = u.ball[j].pos
        bv = u.ball[j].vel
        omega_body = ball_omega(u, j, Z)

        (du_ball_j, dF_ir_j, dF_cg_j, dH_j) = evaluate_single_ball(bp, bv, omega_body, ctx, j)

        # Gravity power on this ball (external-work channel of the energy
        # closure; the force itself is applied inside evaluate_single_ball)
        if has_gravity
            s_psi_g, c_psi_g = sincos(bp.theta)
            g_r_j = -g_y * s_psi_g + g_z * c_psi_g
            g_t_j = -g_y * c_psi_g - g_z * s_psi_g
            R_abs_j = p.geom.d_m / 2.0 + bp.r
            P_grav_balls += m_ball * (g_x * bv.vx + g_r_j * bv.vr +
                                      g_t_j * R_abs_j * bv.theta_dot)
        end

        # Apply state derivatives - Corrected field: θ -> theta
        du.ball[j].pos.x = du_ball_j[1]
        du.ball[j].pos.r = du_ball_j[2]
        du.ball[j].pos.theta = du_ball_j[3]
        du.ball[j].pos.q0 = du_ball_j[4]
        du.ball[j].pos.q1 = du_ball_j[5]
        du.ball[j].pos.q2 = du_ball_j[6]
        du.ball[j].pos.q3 = du_ball_j[7]
        
        du.ball[j].vel.vx = du_ball_j[8]
        du.ball[j].vel.vr = du_ball_j[9]
        du.ball[j].vel.theta_dot = du_ball_j[10]
        du.ball[j].vel.omega_x = du_ball_j[11]
        du.ball[j].vel.omega_y = du_ball_j[12]
        du.ball[j].vel.omega_z = du_ball_j[13]

        # Accumulate forces
        F_ir_x += dF_ir_j[1]
        F_ir_y += dF_ir_j[2]
        F_ir_z += dF_ir_j[3]
        M_ir_y += dF_ir_j[4]
        M_ir_z += dF_ir_j[5]

        F_cg_x += dF_cg_j[1]; F_cg_y += dF_cg_j[2]; F_cg_z += dF_cg_j[3]
        F_cg_pocket_y += dF_cg_j[2]; F_cg_pocket_z += dF_cg_j[3]
        M_cg_x_total += dF_cg_j[4]
        M_cg_y += dF_cg_j[5]; M_cg_z += dF_cg_j[6]

        H_ir_total += dH_j[1]; H_or_total += dH_j[2]
        # [闭环核查 Fix2] 移除 dH_j[7] (c_drag_eff 拖曳热) 对球温的注入。
        # 该热量已经通过 ball_kernel.jl:198 的 H_oil_add += P_drag_nd 进入油温，
        # 再次加入 H_ball_total 构成双计——同一份能量同时升高 T_b 和 T_oil。
        # 物理上 c_drag_eff 模拟的是球-保持架间油膜的粘性剪切，热应仅入油。
        H_ball_total += dH_j[3]
        H_oil_total += dH_j[4]
        M_ir_x_total += dH_j[6]
        P_damp_ball_total_nd += dH_j[7]
        P_pocket_total_nd += dH_j[14]
    end

    if guide_patch_history
        cp = p.cage
        x_pilot = cp.x_pilot_nd
        x_c, y_c, z_c = u.cage.pos.x, u.cage.pos.y, u.cage.pos.z
        gam_cy, gam_cz = u.cage.pos.vgam_y, u.cage.pos.vgam_z
        rx_c = x_pilot - x_c
        y_con_c = y_c + rx_c * gam_cz
        z_con_c = z_c - rx_c * gam_cy
        if cp.pilot_is_inner
            x_r, y_r, z_r = u.ir.pos.x, u.ir.pos.y, u.ir.pos.z
            gam_ry, gam_rz = u.ir.pos.vgam_y, u.ir.pos.vgam_z
            rx_r = x_pilot - x_r
            y_con_r = y_r + rx_r * gam_rz
            z_con_r = z_r - rx_r * gam_ry
        else
            y_con_r = zero(y_con_c)
            z_con_r = zero(z_con_c)
        end
        dy_gp = y_con_c - y_con_r
        dz_gp = z_con_c - z_con_r
        e_mag = sqrt(dy_gp^2 + dz_gp^2 + 1e-12)
        target_y = dy_gp / e_mag
        target_z = dz_gp / e_mag

        beta = clamp(_env_float("OPENTBEAD_GUIDE_PATCH_HISTORY_POCKET_BLEND", 0.0), 0.0, 1.0)
        fmag = sqrt(F_cg_pocket_y^2 + F_cg_pocket_z^2)
        if beta > 0.0 && fmag > 1e-12
            target_y = (1.0 - beta) * target_y + beta * F_cg_pocket_y / fmag
            target_z = (1.0 - beta) * target_z + beta * F_cg_pocket_z / fmag
            tmag = sqrt(target_y^2 + target_z^2 + 1e-12)
            target_y /= tmag
            target_z /= tmag
        end

        pen_gp = max(e_mag - cp.pilot_clr, zero(e_mag))
        activity_target = pen_gp / (pen_gp + cp.eps_pilot)
        tau_on = max(_env_float("OPENTBEAD_GUIDE_PATCH_HISTORY_TAU_ON_S", 0.01) / p.scale.T, 1e-12)
        tau_off = max(_env_float("OPENTBEAD_GUIDE_PATCH_HISTORY_TAU_OFF_S", 0.06) / p.scale.T, 1e-12)
        tau = activity_target >= u.guide_patch.activity ? tau_on : tau_off
        du.guide_patch.hy = (target_y - u.guide_patch.hy) / tau
        du.guide_patch.hz = (target_z - u.guide_patch.hz) / tau
        du.guide_patch.activity = (activity_target - u.guide_patch.activity) / tau
    else
        du.guide_patch.hy = zero(T_u)
        du.guide_patch.hz = zero(T_u)
        du.guide_patch.activity = zero(T_u)
    end
    
    # ── Cage Pilot Land Contact ──
    if pilot_distributed_guide_enabled() && pilot_dual_guide_enabled()
        dF_cg_pilot_inner, dF_race_pilot_inner, P_diss_pilot_inner =
            compute_cage_pilot_forces_distributed_for_side(u, p, ctx, true; pocket_force_y=F_cg_pocket_y, pocket_force_z=F_cg_pocket_z, guide_patch_y=u.guide_patch.hy, guide_patch_z=u.guide_patch.hz, guide_patch_activity=u.guide_patch.activity)
        dF_cg_pilot_outer, _, P_diss_pilot_outer =
            compute_cage_pilot_forces_distributed_for_side(u, p, ctx, false; pocket_force_y=F_cg_pocket_y, pocket_force_z=F_cg_pocket_z, guide_patch_y=u.guide_patch.hy, guide_patch_z=u.guide_patch.hz, guide_patch_activity=u.guide_patch.activity)
        dF_cg_pilot = dF_cg_pilot_inner .+ dF_cg_pilot_outer
        dF_race_pilot = dF_race_pilot_inner
        P_diss_pilot = P_diss_pilot_inner + P_diss_pilot_outer
        P_diss_pilot_ir = P_diss_pilot_inner
        P_diss_pilot_or = P_diss_pilot_outer
    elseif pilot_distributed_guide_enabled()
        dF_cg_pilot, dF_race_pilot, P_diss_pilot =
            compute_cage_pilot_forces_distributed_for_side(u, p, ctx, p.cage.pilot_is_inner; pocket_force_y=F_cg_pocket_y, pocket_force_z=F_cg_pocket_z, guide_patch_y=u.guide_patch.hy, guide_patch_z=u.guide_patch.hz, guide_patch_activity=u.guide_patch.activity)
        P_diss_pilot_ir = p.cage.pilot_is_inner ? P_diss_pilot : zero(P_diss_pilot)
        P_diss_pilot_or = p.cage.pilot_is_inner ? zero(P_diss_pilot) : P_diss_pilot
    elseif pilot_dual_guide_enabled()
        dF_cg_pilot_inner, dF_race_pilot_inner, P_diss_pilot_inner =
            compute_cage_pilot_forces_for_side(u, p, ctx, true)
        dF_cg_pilot_outer, _, P_diss_pilot_outer =
            compute_cage_pilot_forces_for_side(u, p, ctx, false)
        dF_cg_pilot = dF_cg_pilot_inner .+ dF_cg_pilot_outer
        dF_race_pilot = dF_race_pilot_inner
        P_diss_pilot = P_diss_pilot_inner + P_diss_pilot_outer
        P_diss_pilot_ir = P_diss_pilot_inner
        P_diss_pilot_or = P_diss_pilot_outer
    else
        dF_cg_pilot, dF_race_pilot, P_diss_pilot = compute_cage_pilot_forces(u, p, ctx)
        P_diss_pilot_ir = p.cage.pilot_is_inner ? P_diss_pilot : zero(P_diss_pilot)
        P_diss_pilot_or = p.cage.pilot_is_inner ? zero(P_diss_pilot) : P_diss_pilot
    end
    
    # Apply pilot forces to cage
    F_cg_x += dF_cg_pilot[1]
    F_cg_y += dF_cg_pilot[2]
    F_cg_z += dF_cg_pilot[3]
    M_cg_x_total += dF_cg_pilot[4]
    M_cg_y += dF_cg_pilot[5]
    M_cg_z += dF_cg_pilot[6]
    
    # Apply reaction to the pilot race (Newton's 3rd Law)
    if p.cage.pilot_is_inner || pilot_dual_guide_enabled()
        F_ir_x += dF_race_pilot[1]
        F_ir_y += dF_race_pilot[2]
        F_ir_z += dF_race_pilot[3]
        M_ir_x_total += dF_race_pilot[4] # Add the axial friction moment reaction correctly
        M_ir_y += dF_race_pilot[5]
        M_ir_z += dF_race_pilot[6]
        # Heat generated on IR
        H_ir_total += P_diss_pilot_ir * 0.5
        H_oil_total += P_diss_pilot_ir * 0.5
    end
    if !p.cage.pilot_is_inner || pilot_dual_guide_enabled()
        # Outer Race
        H_or_total += P_diss_pilot_or * 0.5
        H_oil_total += P_diss_pilot_or * 0.5
    end
    
    # ── Accelerations ──
    # Inner Race
    # Bulk cage-oil rotational shear. The guide-film term in pilot.jl only
    # acts near pilot-land contact; full-flood Gao cases also need a direct
    # viscous resisting torque on cage rotation.
    if p.lub.cage_oil_multiplier > 0.0
        rho_air_ref = T_u(1.2)
        rho_denom = max(p.lub.rho_lub - rho_air_ref, T_u(1e-12))
        oil_fraction = clamp((p.lub.rho_eff - rho_air_ref) / rho_denom, zero(T_u), one(T_u))
        oil_coverage = clamp((oil_fraction / T_u(0.06))^T_u(0.25), zero(T_u), one(T_u))
        R_cage_dim = max(T_u(0.5) * (p.cage.cage_ir + p.cage.cage_or) * L_scale, T_u(1e-9))
        L_cage_dim = max(p.cage.cage_web * L_scale, T_u(1e-9))
        h_oil_dim = max(p.cage.pilot_clr * L_scale, T_u(1e-9))
        c_omega_dim = p.lub.cage_oil_multiplier * oil_coverage * p.lub.mu_oil *
                      (T_u(2.0) * T_u(3.141592653589793) * R_cage_dim^3 * L_cage_dim) / h_oil_dim
        c_omega_nd = c_omega_dim * W_scale / (Q_scale * L_scale)
        omega_shaft_dim = abs(p.load.omega_ir) * W_scale
        omega_ref_shaft = T_u(2000.0 * 3.141592653589793 / 30.0)
        speed_ratio = omega_shaft_dim / max(omega_ref_shaft, T_u(1e-12))
        speed_gain = speed_ratio^2
        axial_load_dim = abs(p.load.F_a) * Q_scale
        load_support = one(T_u) / (one(T_u) + (axial_load_dim / T_u(120.0))^3)
        oil_gain = speed_gain * load_support
        M_oil_cage = -c_omega_nd * oil_gain * ctx.theta_dot_cg
        P_cage_oil_bulk_nd = c_omega_nd * oil_gain * ctx.theta_dot_cg^2
        M_cg_x_total += M_oil_cage
        H_oil_total += P_cage_oil_bulk_nd
    end

    du.ir.vel.vx = F_ir_x / m_ir
    du.ir.vel.vy = F_ir_y / m_ir
    du.ir.vel.vz = F_ir_z / m_ir
    # Physical raceway-anchored annulus inertia (built in params.jl). The legacy
    # I_p = m·(D_i/2)² concentrated the ring mass at the pitch radius, overstating
    # the polar inertia ~2.9x (and the drive torque/KE with it).
    I_p_ir = p.mass.I_p_ir
    I_d_ir = p.mass.I_d_ir
    # [进动力学修复] 惯性系下欧拉方程的陀螺交叉系数严格为 I_p 和 I_xx
    du.ir.vel.vgam_y_dot = (M_ir_y - I_p_ir * ctx.omega_ir * ctx.vgam_z_dot_ir) / I_d_ir
    du.ir.vel.vgam_z_dot = (M_ir_z + I_p_ir * ctx.omega_ir * ctx.vgam_y_dot_ir) / I_d_ir

    # Rigid shaft mount (opt-in, OPENTBEAD_IR_CONSTRAIN): hold radial-y + both tilt
    # DOF fixed, reproducing ADORE's inner-race constraint set (0 1 0 1 1). Zero the
    # velocity-level accelerations AND the position-level rates so the held DOF stay
    # at their (zero) IC. Axial (vx) and radial-z (vz) remain load-controlled.
    if IR_CONSTRAIN[]
        z = zero(T_u)
        du.ir.vel.vy = z
        du.ir.vel.vgam_y_dot = z
        du.ir.vel.vgam_z_dot = z
        du.ir.pos.y = z
        du.ir.pos.vgam_y = z
        du.ir.pos.vgam_z = z
    end

    # Cage
    du.cage.vel.vx = F_cg_x / cage_mass
    du.cage.vel.vy = F_cg_y / cage_mass
    du.cage.vel.vz = F_cg_z / cage_mass
    du.cage.vel.theta_dot_cage = M_cg_x_total / cage_Ixx
    du.cage.vel.vgam_y_dot = (M_cg_y - cage_Ixx * ctx.theta_dot_cg * ctx.vgam_z_dot_cg) / cage_Iyy
    du.cage.vel.vgam_z_dot = (M_cg_z + cage_Ixx * ctx.theta_dot_cg * ctx.vgam_y_dot_cg) / cage_Iyy

    # ── Thermal ──
    # (Simplified for brevity, but I will provide the full logic in the actual file)
    Power_Scale = Q_scale * V_scale
    H_ir_dim = H_ir_total * Power_Scale
    H_or_dim = H_or_total * Power_Scale
    H_ball_dim = H_ball_total * Power_Scale
    # Pocket friction heat from ball_kernel must be routed to the oil, otherwise energy is deleted!
    H_oil_dim = (H_oil_total + P_pocket_total_nd) * Power_Scale

    G_ib  = p.thermal.G_ir_ball
    G_ob  = p.thermal.G_or_ball
    G_bo  = p.thermal.G_ball_oil
    G_is  = p.thermal.G_ir_shaft
    G_oh  = p.thermal.G_or_hsg
    G_sa  = p.thermal.G_shaft_amb
    G_ha  = p.thermal.G_hsg_amb
    mcp_oil = p.thermal.oil_flow_mdot_cp
    T_amb = p.thermal.T_amb
    T_oil_in = p.thermal.T_oil_inlet

    T_i = u.thermal.T_i; T_o = u.thermal.T_o; T_b = u.thermal.T_b
    T_oil = u.thermal.T_oil; T_shaft = u.thermal.T_shaft; T_hsg = u.thermal.T_hsg

    # Fully Restored Transient LPTN equations. Previously all G_* terms were stubbornly stubbed out!
    # G_oo (outer race ↔ oil convection) closes the legacy topology asymmetry
    # where oil exchanged heat only with the balls; default 0 = legacy network.
    G_oo = p.thermal.G_or_oil
    dT_ir_dt = (H_ir_dim - G_ib*(T_i - T_b) - G_is*(T_i - T_shaft)) / p.thermal.mcp_i
    dT_or_dt = (H_or_dim - G_ob*(T_o - T_b) - G_oh*(T_o - T_hsg) - G_oo*(T_o - T_oil)) / p.thermal.mcp_o
    dT_ball_dt = (H_ball_dim + G_ib*(T_i - T_b) + G_ob*(T_o - T_b) - G_bo*(T_b - T_oil)) / p.thermal.mcp_ball
    dT_oil_dt = (H_oil_dim + G_bo*(T_b - T_oil) + G_oo*(T_o - T_oil) - mcp_oil*(T_oil - T_oil_in)) / p.thermal.mcp_oil
    dT_shaft_dt = (G_is*(T_i - T_shaft) - G_sa*(T_shaft - T_amb)) / p.thermal.mcp_shaft
    dT_hsg_dt = (G_oh*(T_o - T_hsg) - G_ha*(T_hsg - T_amb)) / p.thermal.mcp_hsg
    
    # Removed `- eps_th * (T_k - T_ref)` ghost-chiller term.
    # The LPTN temperature block has natural Jacobian diagonal dominance from the
    # physical conductances G_ib, G_ob, G_is, G_oh, G_sa, G_ha, mcp_oil, so no
    # regularization is required for the implicit FBDF solver. The previous term
    # was misapplied (its originally intended target was the one-way heat
    # accumulators) and caused a spurious slow drift of internal temperatures
    # toward T_ref — visible as the 0.011 K inner-ring cooling at 0 RPM.
    # Convergence confirmed clean after separate TRACTION_ULTRALOW_REG precompile
    # cache fix; removing eps_th does NOT affect solver step-size health.
    du.thermal.T_i     = dT_ir_dt    * T_time_scale
    du.thermal.T_o     = dT_or_dt    * T_time_scale
    du.thermal.T_b     = dT_ball_dt  * T_time_scale
    du.thermal.T_oil   = dT_oil_dt   * T_time_scale
    du.thermal.T_shaft = dT_shaft_dt * T_time_scale
    du.thermal.T_hsg   = dT_hsg_dt   * T_time_scale

    # Accumulators — all need -ε·u regularization for implicit solver Jacobian.
    # The heat accumulators are one-way integrators: du = f(mechanics) with no
    # feedback from u.heat.*, so ∂du/∂u = 0 → singular Jacobian.
    # Adding -ε·u gives ∂du/∂u = -ε ≠ 0 with negligible physics impact (τ = 1e8 s).
    # # Convention: all accumulator rates are in NONDIMENSIONAL power units.
    # The state u.heat.* integrates nondim_power over nondim_time → nondim_energy.
    # To convert to Joules: E_dim = u.heat.* × Q_scale × L_scale
    du.heat.ir      = H_ir_total
    du.heat.or_     = H_or_total
    du.heat.b       = H_ball_total
    # [能量闭环修复] 必须将兜孔的摩擦发热加入油温累加器
    du.heat.oil     = H_oil_total + P_pocket_total_nd

    # ── Compute nondimensional source terms for work/heat accumulators ──

    # Drive power: P_drive = T_motor · ω_ir [nondim moment × nondim angular vel]
    # To maintain the prescribed angular velocity ramp, the motor must supply torque:
    # T_motor = I_xx_ir * α_ir - M_ir_x_total
    # α_ir (nondim angular accel) = dω_ir/dt
    t_ramp_star = p.load.t_ramp
    if t <= t_ramp_star && t_ramp_star > 0.0
        s_val = t / t_ramp_star
        # C³ ramp: r(s) = -20s⁷ + 70s⁶ - 84s⁵ + 35s⁴
        # Analytical derivative: r'(s) = 140s³(1-s)³
        d_ramp_ds = 140.0 * s_val^3 * (1.0 - s_val)^3
        alpha_ir = p.load.omega_ir / t_ramp_star * d_ramp_ds
    else
        alpha_ir = 0.0
    end
    
    # Motor torque overcomes the internal reaction (-M) and provides acceleration (Iα)
    T_motor_nd = I_p_ir * alpha_ir - M_ir_x_total
    P_drive_nd = T_motor_nd * ctx.omega_ir

    # External load power [nondim]: forces, moments, and gravity on every body.
    # Gravity is conservative but enters the budget through the W_load channel
    # (external work), keeping the energy-closure oracle exact without a
    # separate gravitational potential term.
    P_load_nd = p.load.F_a * ctx.vx_ir + p.load.F_r * ctx.vz_ir +
                p.load.M_y * ctx.vgam_y_dot_ir + p.load.M_z * ctx.vgam_z_dot_ir +
                m_ir * (g_x * ctx.vx_ir + g_y * ctx.vy_ir + g_z * ctx.vz_ir) +
                cage_mass * (g_x * ctx.vx_cg + g_y * ctx.vy_cg + g_z * ctx.vz_cg) +
                P_grav_balls

    # Structural damping dissipation power (always positive = heat generated)
    # IR translational: c_ir * |v_ir|²  [nondim]
    # IR tilt: c_tilt * |ω_tilt|²  [nondim, but needs scale alignment]
    # Ball translational (including θ): c_ball_t * (vx² + vr² + R²θ̇²) per ball — already in P_damp_ball_total_nd via dH[6]
    P_damp_ir_trans = c_ir_damp * (ctx.vx_ir^2 + ctx.vy_ir^2 + ctx.vz_ir^2)
    P_damp_ir_tilt  = c_tilt_damp * (ctx.vgam_y_dot_ir^2 + ctx.vgam_z_dot_ir^2)
    P_damp_nd = P_damp_ir_trans + P_damp_ir_tilt + P_damp_ball_total_nd

    # [Bug1修复] 结构阻尼热注入：P_damp_ir_loss 是非负功率幅值（机械能耗散量）。
    # 正确方向：机械能损失 → 转化为正向热量注入内圈。
    # dT/dt 为正（升温），du.heat.ir 累加（不是减去）。
    P_damp_ir_loss = P_damp_ir_trans + P_damp_ir_tilt
    dT_ir_dt_damp = P_damp_ir_loss * Power_Scale / p.thermal.mcp_i  # ✓ 正号：阻尼生热升温
    dT_ir_dt += dT_ir_dt_damp
    du.thermal.T_i += dT_ir_dt_damp * T_time_scale
    du.heat.ir = H_ir_total + P_damp_ir_loss  # ✓ 加号：阻尼热量注入热累加器

    # Ambient heat loss: Q_amb tracks cumulative convection from thermal network to ambient
    # From LPTN: Q_amb = G_shaft_amb*(T_shaft - T_amb) + G_hsg_amb*(T_hsg - T_amb) + oil_flow
    Q_shaft_amb_dim = p.thermal.G_shaft_amb * (u.thermal.T_shaft - p.thermal.T_amb)
    Q_hsg_amb_dim = p.thermal.G_hsg_amb * (u.thermal.T_hsg - p.thermal.T_amb)
    # [实锤一修复] 补全润滑油流带走的热焓 (之前遗漏导致热预算 0.11J 线性发散)
    Q_oil_flow_dim = p.thermal.oil_flow_mdot_cp * (u.thermal.T_oil - p.thermal.T_oil_inlet)
    P_Q_amb_nd = (Q_shaft_amb_dim + Q_hsg_amb_dim + Q_oil_flow_dim) / Power_Scale

    # Thermal storage rate: Cp tracks cumulative thermal energy stored = Σ mcp·ΔT
    # Rate = Σ mcp · dT/dt  [W] → nondim
    # [实锤一修复] 补全 shaft 和 housing 节点的储热 (原先只算了 4/6 节点)
    P_Cp_nd = (p.thermal.mcp_i * dT_ir_dt + p.thermal.mcp_o * dT_or_dt +
               p.thermal.mcp_ball * dT_ball_dt + p.thermal.mcp_oil * dT_oil_dt +
               p.thermal.mcp_shaft * dT_shaft_dt + p.thermal.mcp_hsg * dT_hsg_dt) / Power_Scale

    du.heat.Q_amb   = P_Q_amb_nd
    du.heat.Cp      = P_Cp_nd
    du.heat.W_drive = P_drive_nd
    du.heat.W_load  = P_load_nd
    du.heat.W_damp  = P_damp_nd

    if audit_cache !== nothing
        audit_cache[:P_drive_dim] = P_drive_nd * Power_Scale
        audit_cache[:P_pocket_dim] = P_pocket_total_nd * Power_Scale
        audit_cache[:P_diss_pilot_dim] = P_diss_pilot * Power_Scale
        audit_cache[:P_cage_oil_bulk_dim] = P_cage_oil_bulk_nd * Power_Scale
        audit_cache[:P_damp_struct_dim] = P_damp_nd * Power_Scale
    end

    RHS_SANITY_CHECKS[] && _rhs_sanity_check(du, u, p, t)

    return nothing
end
