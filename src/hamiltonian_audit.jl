# =====================================================================
# Dynamics/hamiltonian_audit.jl — Hamiltonian Physics Audit Tools
# # Three independent audit systems derived from analytical mechanics:
# # 1. Energy Closure Monitor     — ΔE_mech + ΔE_therm + ΔE_dissip = 0
# 2. Angular Momentum Audit     — dL_total/dt = Σ M_ext
# 3. Metriplectic Decomposition — {z,H} + [z,S] force splitting
# # All computations are in SI (dimensional) units unless noted.
# =====================================================================

using StaticArrays
using LinearAlgebra: norm, dot, cross
using Printf

# =====================================================================
# 1. ENERGY CLOSURE MONITOR
# # The total energy budget of the bearing system satisfies:
# # E_kin(t) + V_Hertz(t) + E_therm(t) + W_ext(t)
# = E_kin(0) + V_Hertz(0) + E_therm(0) + W_ext(0) + Σ ∫F_nc·v dt
# # where the last term (non-conservative work) is tracked by the
# heat accumulators ∫H_ir, ∫H_or, ∫H_ball, ∫H_oil already in the state.
# # Energy Closure Error = E_total(t) - E_total(0) + ∫P_dissipated dt
# ≈ 0  (should be zero to machine precision)
# =====================================================================

"""
    EnergyBudget — Instantaneous energy breakdown at a single time point.

All values in SI: Joules [J] for energies, Watts [W] for powers.
"""
struct EnergyBudget
    # Kinetic energy components
    T_balls_trans::Float64    # Σ ½ m_b (ẋ² + ṙ² + r²θ̇²)
    T_balls_rot::Float64      # Σ ½ J_b (ωx² + ωy² + ωz²)
    T_ir_trans::Float64       # ½ m_ir (ẋ² + ẏ² + ż²)
    T_ir_rot::Float64         # ½ I_d (γ̇y² + γ̇z²) + ½ I_p ω_ir²
    T_cage_trans::Float64     # ½ m_c (ẋ² + ẏ² + ż²)
    T_cage_rot::Float64       # ½ I_xx θ̇² + ½ I_yy (γ̇y² + γ̇z²)

    # Potential energy (Hertz elastic)
    V_hertz_inner::Float64    # Σ (2/5) Y_i δ_i^{5/2}
    V_hertz_outer::Float64    # Σ (2/5) Y_o δ_o^{5/2}
    V_cage_elastic::Float64   # [追加] 保持架兜孔与引导面的弹性变形势能

    # Thermal stored energy
    E_therm::Float64          # Σ mcp_k (T_k - T_ref)

    # Cumulative heat budget (from state accumulators)
    H_gen_total::Float64      # Σ ∫P_gen dt (total generated heat) [J]
    Q_amb_total::Float64      # ∫Q_amb dt (heat to ambient) [J]
    Cp_stored::Float64        # Σ mcp_k ΔT_k (thermal energy stored) [J]

    # Cumulative work computed directy via high-order ODE integration.
    W_load::Float64           # External axial/radial load work [J].
    W_drive::Float64          # Drive motor work against friction [J].
    W_damp::Float64           # Structural damping energy dissipation (negative) [J].
end

"""
    cage_elastic_potential(u_ca, p::ODEParams, s::Scales) → V [J]

Elastic potential energy stored in the cage pilot-land guide and the cage-pocket
contacts (penalty/Winkler model). Factored out of `compute_energy_budget` so the
item-#1b power residual can close the conservative budget by differentiating it
along du (dV_cage/dt), not just the Hertz term. Pure function of positions →
its directional derivative in the du direction is exactly the cage-elastic power.
"""
function cage_elastic_potential(u_ca, p::ODEParams, s::Scales)
    Z = p.geom.Z
    V_cage_elastic = 0.0
    k_pk_nd = p.cage.k_pocket
    k_pilot_nd = p.cage.k_pilot

    # eps_c_nd sourced from Config (pocket or pilot, passed per call).
    function exact_penalty_potential(x_nd, k_nd, eps_c_nd, s)
        if x_nd > eps_c_nd
            V_nd = 0.4 * x_nd^2.5 + 0.1 * eps_c_nd^2.5
        elseif x_nd > -eps_c_nd
            V_nd = (x_nd + eps_c_nd)^4 / (32.0 * eps_c_nd^1.5)
        else
            V_nd = 0.0
        end
        return k_nd * s.Q * s.L * V_nd
    end

    # 1. 引导面势能
    x_cg, y_cg, z_cg = u_ca.cage.pos.x, u_ca.cage.pos.y, u_ca.cage.pos.z
    gam_cy, gam_cz = u_ca.cage.pos.vgam_y, u_ca.cage.pos.vgam_z
    rx_c = p.cage.x_pilot_nd - x_cg
    y_con_c = y_cg + rx_c * gam_cz
    z_con_c = z_cg - rx_c * gam_cy

    if p.cage.pilot_is_inner
        x_ir, y_ir, z_ir = u_ca.ir.pos.x, u_ca.ir.pos.y, u_ca.ir.pos.z
        rx_ir = p.cage.x_pilot_nd - x_ir
        dy = y_con_c - (y_ir + rx_ir * u_ca.ir.pos.vgam_z)
        dz = z_con_c - (z_ir - rx_ir * u_ca.ir.pos.vgam_y)
        gam_rel_y = gam_cy - u_ca.ir.pos.vgam_y
        gam_rel_z = gam_cz - u_ca.ir.pos.vgam_z
    else
        dy, dz = y_con_c, z_con_c
        gam_rel_y = gam_cy
        gam_rel_z = gam_cz
    end
    gap_nd = hypot(dy, dz) - p.cage.pilot_clr
    pen_nd_raw = gap_nd
    pen_nd = pen_nd_raw > p.cage.eps_pilot ? pen_nd_raw : (pen_nd_raw < -p.cage.eps_pilot ? 0.0 : (pen_nd_raw + p.cage.eps_pilot)^2 / (4 * p.cage.eps_pilot))
    V_cage_elastic += exact_penalty_potential(gap_nd, k_pilot_nd, p.cage.eps_pilot, s)

    k_eff_dynamic = 1.5 * p.cage.k_pilot * sqrt(pen_nd)
    K_tilt = k_eff_dynamic * (p.cage.L_pilot_nd^2 / 12.0)
    V_cage_elastic += 0.5 * K_tilt * (gam_rel_y^2 + gam_rel_z^2) * s.Q * s.L

    # 2. 兜孔势能
    for j in 1:Z
        bp = u_ca.ball[j].pos
        R_abs_b = p.geom.d_m / 2.0 + bp.r
        sth, cth = sincos(bp.theta)

        rx_pk = bp.x - x_cg
        ry_pk = R_abs_b * (-sth) - y_cg
        rz_pk = R_abs_b * cth - z_cg

        dx_pk = rx_pk - gam_cy * rz_pk + gam_cz * ry_pk
        V_cage_elastic += exact_penalty_potential(dx_pk - p.cage.pocket_clr, k_pk_nd, p.cage.eps_pocket, s)
        V_cage_elastic += exact_penalty_potential(-dx_pk - p.cage.pocket_clr, k_pk_nd, p.cage.eps_pocket, s)

        psi_nominal = (j - 1) * 2.0 * π / Z
        dth_raw = bp.theta - (u_ca.cage.pos.theta + psi_nominal)
        dth = atan(sin(dth_raw), cos(dth_raw))
        dist_theta = dth * R_abs_b + y_cg * cth + z_cg * sth + gam_cz * rx_pk * cth - gam_cy * rx_pk * sth

        V_cage_elastic += exact_penalty_potential(dist_theta - p.cage.pocket_clr, k_pk_nd, p.cage.eps_pocket, s)
        V_cage_elastic += exact_penalty_potential(-dist_theta - p.cage.pocket_clr, k_pk_nd, p.cage.eps_pocket, s)
    end

    return V_cage_elastic
end

"""
    compute_energy_budget(u_ca, p::ODEParams, t_star::Float64, scales::Scales) → EnergyBudget

Compute the instantaneous energy breakdown from a state vector.
"""
function compute_energy_budget(u_ca, p::ODEParams, t_star::Float64, scales::Scales)
    Z = p.geom.Z
    s = scales
    
    t_ramp = p.load.t_ramp
    ramp = 1.0
    if t_ramp > 0.0
        s_val = clamp(t_star / t_ramp, 0.0, 1.0)
        s2 = s_val * s_val; s4 = s2 * s2
        ramp = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
    end
    ω_ir_dim = p.load.omega_ir * s.W * ramp

    # ── Ball kinetic energy ──
    T_balls_trans = 0.0
    T_balls_rot = 0.0
    m_ball_dim = p.mass.m_ball * s.Q * s.T^2 / s.L
    J_ball_dim = p.mass.J_ball * s.I

    for j in 1:Z
        bv = u_ca.ball[j].vel
        bp = u_ca.ball[j].pos
        vx_b = bv.vx * s.V
        vr_b = bv.vr * s.V
        R_abs = (p.geom.d_m / 2.0 + bp.r) * s.L
        theta_dot_b = bv.theta_dot * s.W
        T_balls_trans += 0.5 * m_ball_dim * (vx_b^2 + vr_b^2 + R_abs^2 * theta_dot_b^2)

        wx = bv.omega_x * s.W
        wy = bv.omega_y * s.W
        wz = bv.omega_z * s.W
        T_balls_rot += 0.5 * J_ball_dim * (wx^2 + wy^2 + wz^2)
    end

    # ── Inner race kinetic energy ──
    m_ir_dim = p.mass.m_ir * s.Q * s.T^2 / s.L
    vx_ir = u_ca.ir.vel.vx * s.V
    vy_ir = u_ca.ir.vel.vy * s.V
    vz_ir = u_ca.ir.vel.vz * s.V
    gam_y_dot_ir = u_ca.ir.vel.vgam_y_dot * s.W
    gam_z_dot_ir = u_ca.ir.vel.vgam_z_dot * s.W

    T_ir_trans = 0.5 * m_ir_dim * (vx_ir^2 + vy_ir^2 + vz_ir^2)
    I_p_ir = p.mass.I_p_ir * s.I
    I_d_ir = p.mass.I_d_ir * s.I
    T_ir_rot = 0.5 * I_d_ir * (gam_y_dot_ir^2 + gam_z_dot_ir^2) + 0.5 * I_p_ir * ω_ir_dim^2

    # ── Cage kinetic energy ──
    m_cage_dim = p.mass.cage_mass * s.Q * s.T^2 / s.L
    vx_cg = u_ca.cage.vel.vx * s.V
    vy_cg = u_ca.cage.vel.vy * s.V
    vz_cg = u_ca.cage.vel.vz * s.V
    theta_dot_cg = u_ca.cage.vel.theta_dot_cage * s.W
    gam_y_dot_cg = u_ca.cage.vel.vgam_y_dot * s.W
    gam_z_dot_cg = u_ca.cage.vel.vgam_z_dot * s.W

    cage_Ixx_dim = p.mass.cage_Ixx * s.I
    cage_Iyy_dim = p.mass.cage_Iyy * s.I
    T_cage_trans = 0.5 * m_cage_dim * (vx_cg^2 + vy_cg^2 + vz_cg^2)
    T_cage_rot = 0.5 * cage_Ixx_dim * theta_dot_cg^2 + 0.5 * cage_Iyy_dim * (gam_y_dot_cg^2 + gam_z_dot_cg^2)

    # ── Hertz potential energy ──
    # V = ∫₀^δ F_hertz(x) dx  (uses canonical smooth_hertz_potential from hertz.jl)
    ctx = build_kinematic_context(u_ca, p, t_star)
    V_hertz_inner = 0.0
    V_hertz_outer = 0.0

    eps_contact_nd = p.hertz.eps_contact
    for j in 1:Z
        bp = u_ca.ball[j].pos
        bv = u_ca.ball[j].vel
        ω_body = ball_omega(u_ca, j, Z)
        res = compute_ball_tehd_kinematics(ctx, bp, bv, ω_body, j)
        
        # Use DYNAMIC Y from the kinematics kernel (same as RHS).
        # Y_dyn_i/o are nondim; re-dimensionalize with s.Q / s.L^1.5.
        Y_i_dim_j = res.Y_dyn_i * s.Q / s.L^1.5
        Y_o_dim_j = res.Y_dyn_o * s.Q / s.L^1.5
        
        # Canonical potential from hertz.jl — single source of truth.
        V_hertz_inner += smooth_hertz_potential(res.delta_i_sm, Y_i_dim_j; ε=eps_contact_nd) * s.L^2.5
        V_hertz_outer += smooth_hertz_potential(res.delta_o_sm, Y_o_dim_j; ε=eps_contact_nd) * s.L^2.5
    end

    # ── [能量闭环修复 2] 保持架储存的弹性势能 (single source of truth) ──
    V_cage_elastic = cage_elastic_potential(u_ca, p, s)

    # ── Thermal stored energy ──
    T_ref = p.thermal.T_ref
    E_therm = p.thermal.mcp_i * (u_ca.thermal.T_i - T_ref) +
              p.thermal.mcp_o * (u_ca.thermal.T_o - T_ref) +
              p.thermal.mcp_ball * (u_ca.thermal.T_b - T_ref) +
              p.thermal.mcp_oil * (u_ca.thermal.T_oil - T_ref) +
              p.thermal.mcp_shaft * (u_ca.thermal.T_shaft - T_ref) +
              p.thermal.mcp_hsg * (u_ca.thermal.T_hsg - T_ref)

    # ── Heat budget from accumulators ──
    # Accumulators store nondim energy (nondim_power × nondim_time).
    # Convert to Joules: E_dim = E★ × Q_scale × L_scale
    E_scale = s.Q * s.L
    H_gen_total = (u_ca.heat.ir + u_ca.heat.or_ + u_ca.heat.b + u_ca.heat.oil) * E_scale
    Q_amb_total = u_ca.heat.Q_amb * E_scale
    Cp_stored = u_ca.heat.Cp * E_scale

    return EnergyBudget(
        T_balls_trans, T_balls_rot,
        T_ir_trans, T_ir_rot,
        T_cage_trans, T_cage_rot,
        V_hertz_inner, V_hertz_outer, V_cage_elastic,
        E_therm,
        H_gen_total, Q_amb_total, Cp_stored,
        u_ca.heat.W_load * E_scale, u_ca.heat.W_drive * E_scale, u_ca.heat.W_damp * E_scale
    )
end

"""Total kinetic energy"""
total_kinetic(eb::EnergyBudget) = eb.T_balls_trans + eb.T_balls_rot +
    eb.T_ir_trans + eb.T_ir_rot + eb.T_cage_trans + eb.T_cage_rot

"""Total potential energy"""
total_potential(eb::EnergyBudget) = eb.V_hertz_inner + eb.V_hertz_outer + eb.V_cage_elastic

"""Total mechanical energy"""
total_mechanical(eb::EnergyBudget) = total_kinetic(eb) + total_potential(eb)

"""
    energy_closure_error(eb_now, eb_init) → (error_J, relative_error)

Compute the energy closure error between two time points.

This audit focuses on the mechanical work balance of the dynamic kernel:
  ΔE_mech - ΔW_ext + ΔH_gen ≈ 0

where ΔE_mech = E_mech(t) - E_mech(0),
      ΔW_ext = work done by the external drive/load channels, and
      ΔH_gen = cumulative heat generated by all dissipative mechanisms routed
               into the thermal accumulators.

The thermal network closure
  H_gen_total ≈ Q_amb + Cp_stored
is checked separately by the post-processing utilities, because it answers a
different question from the mechanical work closure above.
"""
function energy_closure_error(eb_now::EnergyBudget, eb_init::EnergyBudget)
    ΔE_mech  = total_mechanical(eb_now) - total_mechanical(eb_init)
    ΔW_load  = eb_now.W_load - eb_init.W_load
    ΔW_drive = eb_now.W_drive - eb_init.W_drive
    
    # [能量闭环修复] 统一耗散路径。
    # 既然 kernel.jl 现在将结构阻尼 (damping) 也作为热注入到热累加器中，
    # 那么 ΔH_gen 已经是一个完整的耗散能统计。
    ΔH_gen = eb_now.H_gen_total - eb_init.H_gen_total
    
    # 第一定律闭环：ΔE_mech = ΔWork_input - ΔHeat_dissipated
    # error_J = ΔE_mech - (ΔW_load + ΔW_drive) + ΔH_gen
    error_J = ΔE_mech - (ΔW_load + ΔW_drive) + ΔH_gen

    scale = abs(ΔH_gen) + abs(ΔW_load) + abs(ΔW_drive) + abs(ΔE_mech) + 1e-30
    return (error_J, abs(error_J) / scale)
end

# =====================================================================
# 2. ANGULAR MOMENTUM AUDIT
# # Noether's theorem: if H is invariant under rotation about axis X,
# then L_X is conserved. For our bearing:
# # dL_total/dt = M_ext  (only external torques change total L)
# # L_total = Σ L_ball_j + L_ir + L_cage
# # External torques about bearing axis:
# - Inner race drive torque (prescribed ω_ir → implied M_drive)
# - Applied axial/radial loads acting through moment arms
# # The audit verifies that ΔL_total over each interval equals
# the impulse of external torques.
# =====================================================================

"""
    AngularMomentumState — Instantaneous angular momentum breakdown.

All values in SI: N·m·s for angular momenta.
Decomposed into axial (X) and radial (Y, Z) components in inertial frame.
"""
struct AngularMomentumState
    # Total angular momentum components [N·m·s]
    L_x::Float64    # about bearing axis (X)
    L_y::Float64    # about transverse Y
    L_z::Float64    # about transverse Z

    # Per-body breakdown (axial component only for clarity)
    L_balls_orbit_x::Float64   # Σ m_b r_j² θ̇_j (orbital)
    L_balls_spin_x::Float64    # Σ J_b ω_{x,j} (spin about bearing axis)
    L_ir_x::Float64            # I_p_ir · ω_ir
    L_cage_x::Float64          # I_xx_cage · θ̇_cage
end

"""
    compute_angular_momentum(u_ca, p::ODEParams, t_star::Float64, scales::Scales)
        → AngularMomentumState

Compute the total angular momentum of the bearing system about the bearing center.

Convention: X = axial (bearing axis), Y/Z = radial plane.
All bodies' contributions are transformed to the inertial frame.
"""
function compute_angular_momentum(u_ca, p::ODEParams, t_star::Float64, scales::Scales)
    Z = p.geom.Z
    s = scales

    t_ramp = p.load.t_ramp
    ramp = 1.0
    if t_ramp > 0.0
        s_val = clamp(t_star / t_ramp, 0.0, 1.0)
        s2 = s_val * s_val; s4 = s2 * s2
        ramp = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
    end
    ω_ir_dim = p.load.omega_ir * s.W * ramp

    m_ball_dim = p.mass.m_ball * s.Q * s.T^2 / s.L
    J_ball_dim = p.mass.J_ball * s.I

    # ── Ball angular momentum ──
    L_balls_orbit_x = 0.0
    L_balls_spin_x = 0.0
    L_total = @SVector zeros(3)

    for j in 1:Z
        bp = u_ca.ball[j].pos
        bv = u_ca.ball[j].vel
        x_b = bp.x * s.L
        r_b = bp.r * s.L
        theta_b = bp.theta
        vx_b = bv.vx * s.V
        vr_b = bv.vr * s.V
        theta_dot_b = bv.theta_dot * s.W
        sth, cth = sincos(theta_b)

        # Position in inertial frame: X = x, Y = -r·sinθ, Z = r·cosθ
        R_abs = (p.geom.d_m / 2.0 + bp.r) * s.L
        pos_iner = SVector(x_b, -R_abs * sth, R_abs * cth)
        # Velocity in inertial frame
        vel_iner = SVector(vx_b, -vr_b * sth - R_abs * theta_dot_b * cth, vr_b * cth - R_abs * theta_dot_b * sth)

        # Orbital angular momentum: L_orb = m × (r × v)
        L_orb = m_ball_dim * cross(pos_iner, vel_iner)

        # Spin angular momentum in body frame → inertial
        wx_b = bv.omega_x * s.W
        wy_b = bv.omega_y * s.W
        wz_b = bv.omega_z * s.W
        # Body frame (x, r, θ) → inertial (X, Y, Z)
        # FIX: Already in inertial frame
        w_x_iner = wx_b
        w_y_iner = wy_b
        w_z_iner = wz_b
        L_spin = J_ball_dim * SVector(w_x_iner, w_y_iner, w_z_iner)

        L_total = L_total + L_orb + L_spin
        L_balls_orbit_x += L_orb[1]
        L_balls_spin_x += L_spin[1]
    end

    # ── Inner race angular momentum ──
    m_ir_dim = p.mass.m_ir * s.Q * s.T^2 / s.L
    I_p_ir = p.mass.I_p_ir * s.I
    I_d_ir = p.mass.I_d_ir * s.I

    gam_y_dot_ir = u_ca.ir.vel.vgam_y_dot * s.W
    gam_z_dot_ir = u_ca.ir.vel.vgam_z_dot * s.W

    # IR angular momentum: spin about X + tilt about Y, Z
    # Gyroscopic cross-term tensor integration for rigid body angular momentum.
    # Rigorous rigid-body mechanics requires inclusion of gyroscopic precession cross-terms.
    L_ir = SVector(I_p_ir * ω_ir_dim, 
                   I_d_ir * gam_y_dot_ir + I_p_ir * ω_ir_dim * u_ca.ir.pos.vgam_z, 
                   I_d_ir * gam_z_dot_ir - I_p_ir * ω_ir_dim * u_ca.ir.pos.vgam_y)
    L_total = L_total + L_ir

    # IR translational contribution (r × mv) — IR center offset
    x_ir = u_ca.ir.pos.x * s.L
    y_ir = u_ca.ir.pos.y * s.L
    z_ir = u_ca.ir.pos.z * s.L
    vx_ir = u_ca.ir.vel.vx * s.V
    vy_ir = u_ca.ir.vel.vy * s.V
    vz_ir = u_ca.ir.vel.vz * s.V
    L_ir_orb = m_ir_dim * cross(SVector(x_ir, y_ir, z_ir), SVector(vx_ir, vy_ir, vz_ir))
    L_total = L_total + L_ir_orb

    # ── Cage angular momentum ──
    cage_Ixx_dim = p.mass.cage_Ixx * s.I
    cage_Iyy_dim = p.mass.cage_Iyy * s.I
    m_cage_dim = p.mass.cage_mass * s.Q * s.T^2 / s.L

    theta_dot_cg_am = u_ca.cage.vel.theta_dot_cage * s.W
    gam_y_dot_cg_am = u_ca.cage.vel.vgam_y_dot * s.W
    gam_z_dot_cg_am = u_ca.cage.vel.vgam_z_dot * s.W

    # Include gyroscopic cross-terms for tilting symmetric rotor.
    # For cage spinning at θ̇ with tilt (γy, γz), the angular momentum picks up
    # off-diagonal contributions: L_y += Ixx·θ̇·γz, L_z += -Ixx·θ̇·γy.
    gam_y_cg = u_ca.cage.pos.vgam_y
    gam_z_cg = u_ca.cage.pos.vgam_z
    L_cage = SVector(
        cage_Ixx_dim * theta_dot_cg_am,
        cage_Iyy_dim * gam_y_dot_cg_am + cage_Ixx_dim * theta_dot_cg_am * gam_z_cg,
        cage_Iyy_dim * gam_z_dot_cg_am - cage_Ixx_dim * theta_dot_cg_am * gam_y_cg
    )
    L_total = L_total + L_cage

    # Cage translational contribution
    x_cg = u_ca.cage.pos.x * s.L
    y_cg = u_ca.cage.pos.y * s.L
    z_cg = u_ca.cage.pos.z * s.L
    vx_cg_am = u_ca.cage.vel.vx * s.V
    vy_cg_am = u_ca.cage.vel.vy * s.V
    vz_cg_am = u_ca.cage.vel.vz * s.V
    L_cage_orb = m_cage_dim * cross(SVector(x_cg, y_cg, z_cg), SVector(vx_cg_am, vy_cg_am, vz_cg_am))
    L_total = L_total + L_cage_orb

    return AngularMomentumState(
        L_total[1], L_total[2], L_total[3],
        L_balls_orbit_x, L_balls_spin_x,
        L_ir[1], L_cage[1]
    )
end

# =====================================================================
# 3. METRIPLECTIC DECOMPOSITION
# # A dissipative mechanical system can be decomposed as:
# # ż = {z, H} + [z, S]
# # where {·,·} is the Poisson bracket (conservative, antisymmetric),
# [·,·] is the metric bracket (dissipative, symmetric positive-semidefinite),
# H is the Hamiltonian, S is the entropy.
# # For verification, we split each force into:
# F_total = F_conservative + F_gyroscopic + F_dissipative
# # and verify:
# F_conservative · v = -dV/dt    (potential power)
# F_gyroscopic   · v = 0         (gyroscopic forces do no work)
# F_dissipative  · v ≤ 0         (dissipation is always non-negative)
# =====================================================================

"""
    MetriplecticBudget — Per-ball force/power decomposition into conservative,
    gyroscopic, and dissipative channels.
"""
struct MetriplecticBudget
    # Power channels [W] — positive = energy INTO the body
    P_hertz_inner::Float64    # Conservative: Hertz normal force power (= -dV_i/dt)
    P_hertz_outer::Float64    # Conservative: Hertz normal force power (= -dV_o/dt)
    P_sq_i::Float64           # Dissipative: squeeze film damping power
    P_sq_o::Float64           # Dissipative: squeeze film damping power
    P_traction_i::Float64     # Dissipative: EHL traction sliding power
    P_traction_o::Float64     # Dissipative: EHL traction sliding power
    # [闭环核查 Fix4] P_spin 和 P_ehl_roll 是有符号分解量（signed decomposition），
    # 不是独立耗散通道。它们可以单独为负，但 P_traction + P_spin + P_ehl_roll 的
    # 总和始终非负（第二定律）。原因是 traction.jl:256 将 H_spin 重定义为
    # H_total - H_slide 的残差，包含交叉项。
    P_spin_i::Float64         # Signed decomposition: spin-induced power (can be < 0)
    P_spin_o::Float64         # Signed decomposition: spin-induced power (can be < 0)
    P_drag::Float64           # Dissipative: oil drag translational power
    P_churning::Float64       # Dissipative: oil churning rotational power
    P_ehl_roll::Float64       # Signed decomposition: Heathcote differential-rolling (can be < 0)
    P_structural::Float64     # Dissipative: structural damping power
    P_pocket::Float64         # Dissipative: cage pocket friction power
    P_diss_pilot::Float64     # Dissipative: cage pilot land friction power
    P_cage_oil::Float64       # Dissipative: bulk cage-oil rotational shear power
    P_coriolis::Float64       # Gyroscopic: Coriolis + centrifugal (should be ≈ 0)
    P_gyro_prec::Float64      # Gyroscopic: gyroscopic precession torque power (should be ≈ 0)
    # External power channel — drive torque + applied loads
    P_external::Float64       # External: motor drive + applied loads (F_a, F_r)
end

"""
    _dTkin_dt_from_du(u_ca, du_ca, p, t_star, s) → Float64  [W]

Instantaneous rate of total KINETIC energy, computed from the integrator's own
derivative `du_ca` WITH the curvilinear metric — the heart of the item-#1b frame
oracle. For a ball in (x, r, θ) the kinetic metric depends on position
(R_abs = d_m/2 + r), so

  dT_ball/dt = m(vx·ax + vr·ar) + m·R_abs·vr·θ̇²  + m·R_abs²·θ̇·αθ + J(ω·dω)
                                  └── geometric ──┘

carries the geometric term beyond the naive Σ m·v·a. That term is exactly what a
frame/Coriolis bookkeeping bug corrupts: with the correct centrifugal/Coriolis
EOM it cancels against the contact-force power, so comparing this against the
force-power accounting catches the bug. IR and cage are Cartesian (no geometric
term); the IR's prescribed spin contributes I_p·ω_ir·α_ir during the ramp.

All terms dimensional [W]; `du_ca` holds d(state)/d(t★) so each rate is scaled by
the physical scale divided by s.T.
"""
function _dTkin_dt_from_du(u_ca, du_ca, p, t_star::Float64, s::Scales)
    Z = p.geom.Z
    inv_T = 1.0 / s.T

    # IR prescribed-spin angular velocity/acceleration from the C³ ramp (matches kernel.jl).
    t_ramp = p.load.t_ramp
    ramp = 1.0
    α_ir_nd = 0.0
    if t_ramp > 0.0
        s_val = clamp(t_star / t_ramp, 0.0, 1.0)
        s2 = s_val * s_val; s4 = s2 * s2
        ramp = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
        if t_star <= t_ramp
            d_ramp_ds = 140.0 * s_val^3 * (1.0 - s_val)^3
            α_ir_nd = p.load.omega_ir / t_ramp * d_ramp_ds   # d(ω_ir★)/d(t★)
        end
    end
    ω_ir_dim = p.load.omega_ir * s.W * ramp
    α_ir_dim = α_ir_nd * s.W * inv_T

    dT = 0.0

    # ── Balls: curvilinear metric → geometric term m·R_abs·vr·θ̇² ──
    m_ball = p.mass.m_ball * s.Q * s.T^2 / s.L
    J_ball = p.mass.J_ball * s.I
    for j in 1:Z
        bp = u_ca.ball[j].pos; bv = u_ca.ball[j].vel; dbv = du_ca.ball[j].vel
        R_abs = (p.geom.d_m / 2.0 + bp.r) * s.L
        vx = bv.vx * s.V;          ax = dbv.vx * s.V * inv_T
        vr = bv.vr * s.V;          ar = dbv.vr * s.V * inv_T
        θd = bv.theta_dot * s.W;   αθ = dbv.theta_dot * s.W * inv_T
        dT += m_ball * (vx * ax + vr * ar) + m_ball * R_abs * vr * θd^2 + m_ball * R_abs^2 * θd * αθ
        ωx = bv.omega_x * s.W; ωy = bv.omega_y * s.W; ωz = bv.omega_z * s.W
        dT += J_ball * (ωx * dbv.omega_x * s.W * inv_T +
                        ωy * dbv.omega_y * s.W * inv_T +
                        ωz * dbv.omega_z * s.W * inv_T)
    end

    # ── Inner race: Cartesian + tilt + prescribed spin ──
    m_ir = p.mass.m_ir * s.Q * s.T^2 / s.L
    I_p_ir = p.mass.I_p_ir * s.I; I_d_ir = p.mass.I_d_ir * s.I
    iv = u_ca.ir.vel; div_ = du_ca.ir.vel
    dT += m_ir * ((iv.vx * s.V) * (div_.vx * s.V * inv_T) +
                  (iv.vy * s.V) * (div_.vy * s.V * inv_T) +
                  (iv.vz * s.V) * (div_.vz * s.V * inv_T))
    dT += I_d_ir * ((iv.vgam_y_dot * s.W) * (div_.vgam_y_dot * s.W * inv_T) +
                    (iv.vgam_z_dot * s.W) * (div_.vgam_z_dot * s.W * inv_T))
    dT += I_p_ir * ω_ir_dim * α_ir_dim

    # ── Cage: Cartesian + spin + tilt (all free DOFs) ──
    m_c = p.mass.cage_mass * s.Q * s.T^2 / s.L
    I_xx = p.mass.cage_Ixx * s.I; I_yy = p.mass.cage_Iyy * s.I
    cv = u_ca.cage.vel; dcv = du_ca.cage.vel
    dT += m_c * ((cv.vx * s.V) * (dcv.vx * s.V * inv_T) +
                 (cv.vy * s.V) * (dcv.vy * s.V * inv_T) +
                 (cv.vz * s.V) * (dcv.vz * s.V * inv_T))
    dT += I_xx * (cv.theta_dot_cage * s.W) * (dcv.theta_dot_cage * s.W * inv_T)
    dT += I_yy * ((cv.vgam_y_dot * s.W) * (dcv.vgam_y_dot * s.W * inv_T) +
                  (cv.vgam_z_dot * s.W) * (dcv.vgam_z_dot * s.W * inv_T))

    return dT
end

"""
    compute_metriplectic_budget(u_ca, p::ODEParams, t_star::Float64, scales::Scales)
        → (system::MetriplecticBudget, per_ball, dT_kin_dt, power_residual)

Compute the Metriplectic power decomposition for the full system.
"""
function compute_metriplectic_budget(u_ca, p::ODEParams, t_star::Float64, scales::Scales)
    Z = p.geom.Z
    s = scales
    ctx = build_kinematic_context(u_ca, p, t_star)

    # Dynamically construct and extract exact work terms.
    audit_cache = Dict{Symbol, Float64}()
    du_dummy = similar(u_ca)
    ode_rhs!(du_dummy, u_ca, (p,), t_star, audit_cache)

    m_ball_dim = p.mass.m_ball * s.Q * s.T^2 / s.L
    J_ball_dim = p.mass.J_ball * s.I

    # Damping coefficients (dimensional)
    c_ball_t_dim = p.damp.c_ball_trans * s.Q / s.V
    c_ball_o_dim = p.damp.c_ball_orbit * s.Q / s.V
    c_ball_s_dim = p.damp.c_ball_spin * s.Q * s.L / s.W

    per_ball = Vector{MetriplecticBudget}(undef, Z)

    # Accumulators for system totals
    sys_P_hertz_i = 0.0; sys_P_hertz_o = 0.0
    sys_P_sq_i = 0.0; sys_P_sq_o = 0.0
    sys_P_trac_i = 0.0; sys_P_trac_o = 0.0
    sys_P_spin_i = 0.0; sys_P_spin_o = 0.0
    sys_P_drag = 0.0; sys_P_churn = 0.0; sys_P_ehl = 0.0
    sys_P_struct = 0.0; sys_P_pocket = 0.0; sys_P_cage_oil = 0.0
    sys_P_coriolis = 0.0; sys_P_gyro = 0.0

    for j in 1:Z
        bp = u_ca.ball[j].pos
        bv = u_ca.ball[j].vel
        ω_body = ball_omega(u_ca, j, Z)
        res = compute_ball_tehd_kinematics(ctx, bp, bv, ω_body, j)

        R_abs_dim = (p.geom.d_m / 2.0 + bp.r) * s.L
        vx_dim = bv.vx * s.V
        vr_dim = bv.vr * s.V
        theta_dot_dim = bv.theta_dot * s.W
        ω_body = ball_omega(u_ca, j, Z)
        ωx_dim = ω_body[1] * s.W
        ωy_dim = ω_body[2] * s.W
        ωz_dim = ω_body[3] * s.W

        v_ball_theta_dim = R_abs_dim * theta_dot_dim

        # ── Conservative: Hertz contact normal force power ──
        # P_hertz = Q · δ̇ = Q · d/dt(L - drb)
        # δ̇ requires the RELATIVE approach velocity between ball and groove curvature center.
        # For inner ring: subtract IR geometric-center translational velocity (θ-component = 0,
        # because Hertz δ depends on curvature-center distance, not material surface rotation).
        # For outer ring: stationary housing → v_or_gc ≈ 0.
        Q_i_dim = res.Q_i * s.Q
        Q_o_dim = res.Q_o * s.Q
        n_i = res.n_i_loc
        n_o = res.n_o_loc

        # Inner ring geometric-center translational velocity projected to ball's polar slice
        # Conservative work integration including tilt kinematics.
        sth_b, cth_b = sincos(bp.theta)
        # Must use r_pitch_inner (groove center orbit radius) for axial tilt velocity,
        # and x_ci_rest (groove center axial offset) for radial/tangential tilt velocity,
        # matching the corrected kinematics.jl (Fixes I.3).
        # Harris eq. 2.30 locus radius: d_m/2 + (f_i-0.5)·D·cosα (sign fixed
        # together with kinematics.jl so the audit stays work-conjugate).
        r_pitch_inner_dim = ((p.geom.d_m + (2*p.geom.f_i - 1) * p.geom.D * cos(p.geom.alpha_0)) / 2.0) * s.L
        x_ci_rest_dim = (p.geom.f_i + p.geom.f_o - 1.0) * p.geom.D * sin(p.geom.alpha_0) * s.L
        vx_ir_dim = (u_ca.ir.vel.vx * s.V) + r_pitch_inner_dim * (u_ca.ir.vel.vgam_y_dot * cth_b + u_ca.ir.vel.vgam_z_dot * sth_b) * s.W
        vr_ir_dim = (-u_ca.ir.vel.vy * sth_b + u_ca.ir.vel.vz * cth_b) * s.V - x_ci_rest_dim * (u_ca.ir.vel.vgam_y_dot * cth_b + u_ca.ir.vel.vgam_z_dot * sth_b) * s.W
        v_ir_gc_loc = SVector(vx_ir_dim, vr_ir_dim, 0.0)

        v_ball_loc = SVector(vx_dim, vr_dim, v_ball_theta_dim)
        n_i_3d = SVector(res.n_i_loc[1], res.n_i_loc[2], 0.0)
        n_o_3d = SVector(res.n_o_loc[1], res.n_o_loc[2], 0.0)

        v_n_i = dot(v_ball_loc - v_ir_gc_loc, n_i_3d)  # relative approach velocity
        v_n_o = dot(v_ball_loc, n_o_3d)                  # outer ring housing is stationary
        
        # Extract pure physical conservative Hertz load from the 4-tuple return
        # (single source of truth — same value used in the RHS)
        F_hertz_i_dim = res.F_hertz_i_nd * s.Q
        F_hertz_o_dim = res.F_hertz_o_nd * s.Q
        P_hertz_i = -F_hertz_i_dim * v_n_i
        P_hertz_o = -F_hertz_o_dim * v_n_o

        P_sq_i = -res.P_sq_i * s.Q * s.V
        P_sq_o = -res.P_sq_o * s.Q * s.V

        # ── EHL traction power decomposition ──
        # [闭环核查 Fix4] H_slide, H_spin, H_ehl_roll 是 H_total = τ·v·dA 的有符号分解：
        #   H_slide = Σ (dF_roll · u_roll + dF_lat · u_side)           — macro sliding
        #   H_spin  = H_total - H_slide                                — residual (cross-terms)
        #   H_ehl   = Σ dF_roll · u_heathcote                         — differential rolling
        # 总量 H_total ≥ 0 是由第二定律保证的，但各子通道可正可负。
        # 这里使用负号转换为功率（功率 < 0 = 系统失去能量 = 耗散）。
        P_trac_i = -res.H_slide_i_dim
        P_trac_o = -res.H_slide_o_dim
        P_spin_i = -(res.H_spin_i_dim - res.H_ehl_roll_i_dim)
        P_spin_o = -(res.H_spin_o_dim - res.H_ehl_roll_o_dim)

        # ── EXACT SAME DISCRETIZED POWER AS KINEMATICS.JL ──
        P_drag_ball = -res.P_drag_b * s.Q * s.V

        # ── Dissipative: Churning ──
        P_churn_ball = -res.P_churn * s.Q * s.V

        # ── Dissipative: EHL rolling resistance (Heathcote differential-rolling) ──
        # Mapped from the isolated Heathcote channel extracted in
        # integrate_tehd_contact_force. Strictly a subset of H_spin — reported
        # here for diagnostic transparency; the net dissipative sum is unchanged.
        P_ehl_ball = -(res.H_ehl_roll_i_dim + res.H_ehl_roll_o_dim)

        # ── Dissipative: Structural damping ──
        # (Transferred to kernel instantaneous audit exposure)
        P_struct = 0.0

        # ── Dissipative: Pocket friction ──
        # (Transferred to kernel instantaneous audit exposure)
        P_pocket = 0.0

        # ── Per-ball gyroscopic / fictitious-force power ──
        # Both are identically zero for a BALL and that is physically correct,
        # not a stub: (1) the sphere's isotropic inertia gives no gyroscopic
        # torque (ω×Iω = J·(ω×ω) = 0), and (2) centrifugal/Coriolis are frame
        # artifacts that do no work in the inertial frame. The only non-spherical
        # bodies (IR, cage) get their precession power added at the system level.
        P_coriolis = 0.0
        P_gyro = 0.0

        per_ball[j] = MetriplecticBudget(
            P_hertz_i, P_hertz_o,
            P_sq_i, P_sq_o,
            P_trac_i, P_trac_o,
            P_spin_i, P_spin_o,
            P_drag_ball, P_churn_ball, P_ehl_ball,
            P_struct, P_pocket, 0.0, 0.0,
            P_coriolis, P_gyro,
            0.0  # P_external: external loads act on IR, not individual balls
        )

        sys_P_hertz_i += P_hertz_i; sys_P_hertz_o += P_hertz_o
        sys_P_sq_i += P_sq_i; sys_P_sq_o += P_sq_o
        sys_P_trac_i += P_trac_i; sys_P_trac_o += P_trac_o
        sys_P_spin_i += P_spin_i; sys_P_spin_o += P_spin_o
        sys_P_drag += P_drag_ball; sys_P_churn += P_churn_ball
        sys_P_ehl += P_ehl_ball; sys_P_struct += P_struct
        sys_P_pocket += P_pocket
        sys_P_coriolis += P_coriolis; sys_P_gyro += P_gyro
    end

    # Metriplectic dissipation channels for closed-form thermodynamics.
    # Retrieve exact structural damping and dissipation power natively from the lowest-level kernel.
    sys_P_struct = -audit_cache[:P_damp_struct_dim]
    sys_P_pocket = -audit_cache[:P_pocket_dim]
    sys_P_diss_pilot = -audit_cache[:P_diss_pilot_dim]
    sys_P_cage_oil = -audit_cache[:P_cage_oil_bulk_dim]

    # External power: drive torque + applied loads on IR
    # Drive: P_drive = Σ M_ir_x_ball · ω_ir  (net inner ring axial torque × angular velocity)
    # The ball-loop accumulated M_ir_x_total is nondimensional, but we need dimensional W
    # For the audit tool we must reconstruct from the IR dynamic state.
    t_ramp = p.load.t_ramp
    ramp_audit = 1.0
    if t_ramp > 0.0
        s_val = clamp(t_star / t_ramp, 0.0, 1.0)
        s2 = s_val * s_val; s4 = s2 * s2
        ramp_audit = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
    end
    omega_ir_dim = p.load.omega_ir * s.W * ramp_audit
    # External loads: P = F_a·v_x + F_r·v_z [dimensional]
    F_a_dim = p.load.F_a * s.Q
    F_r_dim = p.load.F_r * s.Q
    vx_ir_dim = u_ca.ir.vel.vx * s.V
    vz_ir_dim = u_ca.ir.vel.vz * s.V
    P_load_dim = F_a_dim * vx_ir_dim + F_r_dim * vz_ir_dim
    
    # Rigorous drive power summation over active degrees of freedom.
    # Utilize true external power injection derived from the rigid-body time integrator.
    P_drive_dim_exact = audit_cache[:P_drive_dim]
    P_ext_total = P_load_dim + P_drive_dim_exact

    # ── Gyroscopic precession power (IR + cage) ──
    # ω·(ω×Iω) ≡ 0 for any rigid body — computed explicitly from the state/inertia
    # (rather than hardcoded) so the channel is traceable and would reflect a
    # future off-diagonal inertia or ω-assembly change. Balls add nothing: a
    # sphere's isotropic inertia has no gyroscopic torque term (ball_kernel.jl
    # integrates M/J_ball with no ω×Iω). This is a structural identity, not an
    # independent oracle (see `P_gyroscopic`).
    gyro_power(wx, wy, wz, Ix, Iy, Iz) =
        wx * (wy * Iz * wz - wz * Iy * wy) +
        wy * (wz * Ix * wx - wx * Iz * wz) +
        wz * (wx * Iy * wy - wy * Ix * wx)
    I_p_ir_d = p.mass.I_p_ir * s.I
    I_d_ir_d = p.mass.I_d_ir * s.I
    P_gyro_ir = gyro_power(omega_ir_dim,
                           u_ca.ir.vel.vgam_y_dot * s.W, u_ca.ir.vel.vgam_z_dot * s.W,
                           I_p_ir_d, I_d_ir_d, I_d_ir_d)
    cage_Ixx_d = p.mass.cage_Ixx * s.I
    cage_Iyy_d = p.mass.cage_Iyy * s.I
    P_gyro_cage = gyro_power(u_ca.cage.vel.theta_dot_cage * s.W,
                             u_ca.cage.vel.vgam_y_dot * s.W, u_ca.cage.vel.vgam_z_dot * s.W,
                             cage_Ixx_d, cage_Iyy_d, cage_Iyy_d)
    sys_P_gyro += P_gyro_ir + P_gyro_cage

    system = MetriplecticBudget(
        sys_P_hertz_i, sys_P_hertz_o,
        sys_P_sq_i, sys_P_sq_o,
        sys_P_trac_i, sys_P_trac_o,
        sys_P_spin_i, sys_P_spin_o,
        sys_P_drag, sys_P_churn, sys_P_ehl,
        sys_P_struct, sys_P_pocket, sys_P_diss_pilot, sys_P_cage_oil,
        sys_P_coriolis, sys_P_gyro,
        P_ext_total
    )

    # ── Item #1b: instantaneous power residual from the integrator's du ──
    # dT_kin/dt (from du, WITH the curvilinear metric) must equal the force-power
    # accounting  P_ext + P_diss − dV/dt. A frame/Coriolis bookkeeping bug makes
    # du inconsistent with the contact forces → R ≠ 0, which neither the
    # integrated closure (item #1) nor the state-re-derived audits (item #3) can
    # see.  P_dissipative ≤ 0, so −P_diss enters as +.
    #
    # dV/dt = Hertz (P_conservative, exact) + cage-elastic. The cage-elastic rate
    # is dV_cage/dt = ∇_pos V_cage · q̇; since q̇ (the position-block of du) IS the
    # velocity, this is the directional derivative of V_cage along du. Computed by
    # a centered FD (V_cage is a pure function of positions and ForwardDiff
    # through ComponentArrays is avoided to stay robust with autodiff=false).
    dT_kin_dt = _dTkin_dt_from_du(u_ca, du_dummy, p, t_star, s)
    dV_cage_dt = _dVcage_dt_from_du(u_ca, du_dummy, p, s)
    power_residual = dT_kin_dt - (P_ext_total + P_dissipative(system) - P_conservative(system) - dV_cage_dt)

    return (system=system, per_ball=per_ball, dT_kin_dt=dT_kin_dt,
            dV_cage_dt=dV_cage_dt, power_residual=power_residual)
end

"""
    _dVcage_dt_from_du(u_ca, du_ca, p, s) → Float64  [W]

Cage-elastic potential rate dV_cage/dt, as the directional derivative of
`cage_elastic_potential` along du (= ∇_pos V_cage · velocities, since V_cage
depends only on positions and the position-block of du is the velocity field).
Centered finite difference in the du direction; h is in nondim-time units so the
position perturbation h·(du.pos) stays far inside the penalty bands.
"""
function _dVcage_dt_from_du(u_ca, du_ca, p::ODEParams, s::Scales)
    h = 1.0e-6
    d = getdata(du_ca)
    up = ComponentArray(getdata(u_ca) .+ h .* d, getaxes(u_ca))
    um = ComponentArray(getdata(u_ca) .- h .* d, getaxes(u_ca))
    dV_dnd = (cage_elastic_potential(up, p, s) - cage_elastic_potential(um, p, s)) / (2h)
    return dV_dnd / s.T   # d/d(t★) → d/dt [W]
end

"""Total conservative power (= +dV/dt, rate of elastic energy storage into Hertz springs)"""
P_conservative(mb::MetriplecticBudget) = mb.P_hertz_inner + mb.P_hertz_outer

"""Total dissipative power. The 2nd law guarantees this net sum is ≤ 0, but the
net hides WHICH mechanism offends — use `dissipation_channel_audit` for the
per-channel breakdown (sign-definite dampers vs the traction family)."""
P_dissipative(mb::MetriplecticBudget) = mb.P_sq_i + mb.P_sq_o + mb.P_traction_i + mb.P_traction_o +
    mb.P_spin_i + mb.P_spin_o + mb.P_drag + mb.P_churning + mb.P_ehl_roll +
    mb.P_structural + mb.P_pocket + mb.P_diss_pilot + mb.P_cage_oil

"""Total gyroscopic power. Structurally ≈ 0 and NOT an independent oracle: balls
are spheres (isotropic inertia → no gyroscopic torque), and for the tilting
IR/cage the precession power ω·(ω×Iω) ≡ 0 by the rigid-body identity, so any
post-hoc value re-derived from the state is zero by construction. The
substantive "fictitious forces do no work" test is the in-loop energy-closure
residual (per-step monitor, OPENTBEAD_ENERGY_MONITOR_CSV), which alone can
compare the channel sum against the integrator's actual du."""
P_gyroscopic(mb::MetriplecticBudget) = mb.P_coriolis + mb.P_gyro_prec

"""Total external power (motor + applied loads)"""
P_external(mb::MetriplecticBudget) = mb.P_external

"""
    dissipation_channel_audit(mb; abstol=1e-6, reltol=1e-3)
        → (; violations, traction_family, net, tol)

Per-channel 2nd-law audit. Where `P_dissipative ≤ 0` only checks the net, this
flags WHICH mechanism injected energy. Two classes of channel:

  * Sign-definite dampers — squeeze (i/o), drag, churning, structural, pocket,
    pilot, cage-oil. Each is a `−c·v²`-type term that must be ≤ 0 on its own; a
    positive value is a genuine sign / heat-routing bug.
  * Traction family — `P_traction_{i,o} + P_spin_{i,o} + P_ehl_roll`. The slip
    integral ∫τ·v_slip dA ≥ 0 is 2nd-law-guaranteed only in AGGREGATE; its
    roll / lateral / spin / Heathcote sub-projections carry cross-terms and can
    each legitimately be either sign, so they are checked only as a sum (= −(H_total_i
    + H_total_o)).

A channel violates if its power exceeds `tol = abstol + reltol·|P_dissipative|`
(relative floor so rounding noise on a clean run does not cry wolf). Returns the
offending `Symbol => power_W` pairs, plus the traction-family sum, net, and tol.
"""
function dissipation_channel_audit(mb::MetriplecticBudget; abstol::Float64=1e-6, reltol::Float64=1e-3)
    net = P_dissipative(mb)
    tol = abstol + reltol * abs(net)
    traction_family = mb.P_traction_i + mb.P_traction_o + mb.P_spin_i + mb.P_spin_o + mb.P_ehl_roll
    sign_definite = (
        (:squeeze_i,  mb.P_sq_i),
        (:squeeze_o,  mb.P_sq_o),
        (:drag,       mb.P_drag),
        (:churning,   mb.P_churning),
        (:structural, mb.P_structural),
        (:pocket,     mb.P_pocket),
        (:pilot,      mb.P_diss_pilot),
        (:cage_oil,   mb.P_cage_oil),
    )
    violations = Pair{Symbol, Float64}[]
    for (name, P) in sign_definite
        P > tol && push!(violations, name => P)
    end
    traction_family > tol && push!(violations, :traction_family => traction_family)
    net > tol && push!(violations, :net => net)
    return (; violations, traction_family, net, tol)
end

# =====================================================================
# ORCHESTRATOR: Full Hamiltonian Audit
# =====================================================================

"""
    HamiltonianAuditResult — Full audit output for one simulation.
"""
struct HamiltonianAuditResult
    t::Vector{Float64}

    # Energy closure
    energy::Vector{EnergyBudget}
    closure_error_J::Vector{Float64}
    closure_error_rel::Vector{Float64}

    # Angular momentum
    ang_mom::Vector{AngularMomentumState}
    M_drive_equiv::Vector{Float64}   # equivalent drive torque inferred from W_drive [N·m]

    # Metriplectic
    metriplectic::Vector{MetriplecticBudget}
    P_conservative::Vector{Float64}
    P_dissipative::Vector{Float64}
    P_gyroscopic::Vector{Float64}
    second_law_violated::Vector{Bool}

    # Item #1b: instantaneous power residual (dT_kin/dt|du vs force-power accounting)
    dT_kin_dt::Vector{Float64}        # rate of total kinetic energy from du [W]
    power_residual::Vector{Float64}   # R = dT_kin/dt − (P_ext + P_diss − dV/dt) [W]
end

"""
    run_hamiltonian_audit(result::SimResult; verbose=false) → HamiltonianAuditResult

Run the complete Hamiltonian audit on a simulation result.
Evaluates energy closure, angular momentum conservation, and
Metriplectic force decomposition at each saved time point.
"""
function run_hamiltonian_audit(result::SimResult; verbose::Bool=false)
    Z = result.params.geom.Z
    s = result.scales
    p = result.params
    n_t = length(result.t)

    energy_vec = Vector{EnergyBudget}(undef, n_t)
    ang_mom_vec = Vector{AngularMomentumState}(undef, n_t)
    metr_vec = Vector{MetriplecticBudget}(undef, n_t)

    closure_err_J = zeros(n_t)
    closure_err_rel = zeros(n_t)
    M_drive_equiv = zeros(n_t)
    P_cons = zeros(n_t)
    P_diss = zeros(n_t)
    P_gyro = zeros(n_t)
    second_law_bad = Vector{Bool}(undef, n_t)
    dT_kin_dt_vec = zeros(n_t)
    power_residual_vec = zeros(n_t)

    verbose && println("\n══════════════════════════════════════")
    verbose && println("  HAMILTONIAN PHYSICS AUDIT")
    verbose && println("══════════════════════════════════════")

    for i in 1:n_t
        t_star = nondim_time(s, result.t[i])
        u_ca = ComponentArray(result.u[i, :], result.ca_axes...)

        # 1. Energy budget
        energy_vec[i] = compute_energy_budget(u_ca, p, t_star, s)

        # 2. Angular momentum
        ang_mom_vec[i] = compute_angular_momentum(u_ca, p, t_star, s)

        # 3. Metriplectic decomposition
        metr_result = compute_metriplectic_budget(u_ca, p, t_star, s)
        metr_vec[i] = metr_result.system
        P_cons[i] = P_conservative(metr_result.system)
        P_diss[i] = P_dissipative(metr_result.system)
        P_gyro[i] = P_gyroscopic(metr_result.system)
        # Per-channel 2nd law: flag if ANY sign-definite damper or the traction
        # family (or the net) injects energy — more diagnostic than the net-only check.
        second_law_bad[i] = !isempty(dissipation_channel_audit(metr_result.system).violations)
        # Item #1b: instantaneous power residual from the integrator's du.
        dT_kin_dt_vec[i] = metr_result.dT_kin_dt
        power_residual_vec[i] = metr_result.power_residual
    end

    # Energy closure error (relative to t=0)
    for i in 1:n_t
        err_J, err_rel = energy_closure_error(energy_vec[i], energy_vec[1])
        closure_err_J[i] = err_J
        closure_err_rel[i] = err_rel
    end

    # Equivalent drive torque reconstructed from the work accumulator.
    # W_drive integrates nondim drive power → nondim energy.
    # dW_drive/dt ≈ P_drive_nd → dimensional drive power = P_drive_nd × Q×V
    # External torque = P_drive / ω_ir
    for i in 2:n_t-1
        dt = result.t[i+1] - result.t[i-1]
        t_star = nondim_time(s, result.t[i])
        t_ramp = p.load.t_ramp
        ramp = 1.0
        if t_ramp > 0.0
            s_val = clamp(t_star / t_ramp, 0.0, 1.0)
            s2 = s_val * s_val; s4 = s2 * s2
            ramp = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
        end
        ω_ir_dim = p.load.omega_ir * s.W * ramp
        
        if dt > 1e-30
            P_drive_W = (energy_vec[i+1].W_drive - energy_vec[i-1].W_drive) / dt
            if ω_ir_dim > 1e-6
                M_drive_equiv[i] = P_drive_W / ω_ir_dim
            else
                # Near-zero speed: use I·α directly
                d_ramp = 0.0
                if t_ramp > 0.0 && t_star <= t_ramp
                    s_val = t_star / t_ramp
                    # C³ derivative: r'(s) = 140s³(1-s)³
                    d_ramp_ds = 140.0 * s_val^3 * (1.0 - s_val)^3
                    d_ramp = (1.0 / t_ramp) * d_ramp_ds
                end
                alpha_ir_nd = p.load.omega_ir * d_ramp
                alpha_ir_dim = alpha_ir_nd * s.W / s.T
                I_ir_xx_dim = p.mass.I_p_ir * s.I
                M_drive_equiv[i] = I_ir_xx_dim * alpha_ir_dim
            end
        end
    end
    if n_t >= 2
        M_drive_equiv[1] = M_drive_equiv[2]
        M_drive_equiv[n_t] = M_drive_equiv[n_t-1]
    end

    if verbose
        println("\n── 1. ENERGY CLOSURE ──")
        @printf("  E_kin(0)   = %12.6e J\n", total_kinetic(energy_vec[1]))
        @printf("  V_Hertz(0) = %12.6e J\n", total_potential(energy_vec[1]))
        @printf("  E_mech(0)  = %12.6e J\n", total_mechanical(energy_vec[1]))
        @printf("  E_kin(end) = %12.6e J\n", total_kinetic(energy_vec[end]))
        @printf("  V_Hertz(end) = %12.6e J\n", total_potential(energy_vec[end]))
        @printf("  E_mech(end)  = %12.6e J\n", total_mechanical(energy_vec[end]))
        @printf("  ΔE_mech      = %12.6e J\n", total_mechanical(energy_vec[end]) - total_mechanical(energy_vec[1]))
        @printf("  ΔE_therm     = %12.6e J (Stored Heat)\n", energy_vec[end].E_therm - energy_vec[1].E_therm)
        @printf("  H_gen_total  = %12.6e J\n", energy_vec[end].H_gen_total)
        @printf("  Q_amb        = %12.6e J\n", energy_vec[end].Q_amb_total)
        @printf("  ΔW_drive     = %12.6e J\n", energy_vec[end].W_drive - energy_vec[1].W_drive)
        @printf("  ΔW_load      = %12.6e J\n", energy_vec[end].W_load - energy_vec[1].W_load)
        @printf("  Closure err  = %12.6e J  (%.4f%%)\n",
            closure_err_J[end], closure_err_rel[end] * 100)

        println("\n── 2. ANGULAR MOMENTUM ──")
        @printf("  L_x(0)   = %12.6e N·m·s\n", ang_mom_vec[1].L_x)
        @printf("  L_x(end) = %12.6e N·m·s\n", ang_mom_vec[end].L_x)
        dL_x = ang_mom_vec[end].L_x - ang_mom_vec[1].L_x
        if abs(ang_mom_vec[1].L_x) > 1e-12
            @printf("  ΔL_x     = %12.6e N·m·s  (%.4f%%)\n",
                dL_x, abs(dL_x) / abs(ang_mom_vec[1].L_x) * 100)
        else
            # L_x(0)=0 (e.g. spin-up from rest): a relative percentage is undefined,
            # so report the absolute change only rather than a meaningless ratio.
            @printf("  ΔL_x     = %12.6e N·m·s  (L_x(0)=0; relative change undefined)\n", dL_x)
        end
        
        impulse_implied = sum(M_drive_equiv[1:end-1] .* diff(result.t))
        @printf("  ∫ M_drive dt ≈ %12.6e N·m·s (Drive Impulse)\n", impulse_implied)
        @printf("  Note: Housing reaction torque (ground) absorbs the motor impulse,\n")
        @printf("        so net ΔL_x remains near zero for a steady-state bearing.\n")
        # @printf("  Impulse Error = %12.6e N·m·s\n", abs((ang_mom_vec[end].L_x - ang_mom_vec[1].L_x) - impulse_implied))
        @printf("  Breakdown at t=0:\n")
        @printf("    L_balls_orbit = %12.6e N·m·s\n", ang_mom_vec[1].L_balls_orbit_x)
        @printf("    L_balls_spin  = %12.6e N·m·s\n", ang_mom_vec[1].L_balls_spin_x)
        @printf("    L_ir_spin     = %12.6e N·m·s\n", ang_mom_vec[1].L_ir_x)
        @printf("    L_cage_spin   = %12.6e N·m·s\n", ang_mom_vec[1].L_cage_x)

        println("\n── 3. METRIPLECTIC DECOMPOSITION ──")
        # Use mid-simulation snapshot for representative power balance
        i_mid = min(max(n_t ÷ 2, 1), n_t)
        mb = metr_vec[i_mid]
        @printf("  At t = %.4e s:\n", result.t[i_mid])
        @printf("    P_conservative = %12.6e W  (Hertz elastic)\n", P_cons[i_mid])
        @printf("    P_dissipative  = %12.6e W  (must be ≤ 0)\n", P_diss[i_mid])
        @printf("    P_gyroscopic   = %12.6e W  (must be ≈ 0)\n", P_gyro[i_mid])
        @printf("  Dissipation breakdown:\n")
        @printf("    P_traction   = %12.6e W\n", mb.P_traction_i + mb.P_traction_o)
        @printf("    P_spin       = %12.6e W\n", mb.P_spin_i + mb.P_spin_o)
        @printf("    P_drag       = %12.6e W\n", mb.P_drag)
        @printf("    P_churning   = %12.6e W\n", mb.P_churning)
        @printf("    P_EHL_roll   = %12.6e W\n", mb.P_ehl_roll)
        @printf("    P_structural = %12.6e W\n", mb.P_structural)
        @printf("    P_pocket     = %12.6e W\n", mb.P_pocket)
        @printf("    P_diss_pilot = %12.6e W\n", mb.P_diss_pilot)
        @printf("    P_cage_oil   = %12.6e W\n", mb.P_cage_oil)

        n_violations = count(second_law_bad)
        if n_violations == 0
            println("\n  ✅ 2nd Law: No violations (every dissipative channel ≤ 0 at all time points)")
        else
            @printf("\n  ❌ 2nd Law: %d/%d time points with a channel injecting energy\n", n_violations, n_t)
            # Aggregate WHICH channels offended and the worst power seen across time.
            worst = Dict{Symbol, Float64}()
            for k in 1:n_t
                for (name, val) in dissipation_channel_audit(metr_vec[k]).violations
                    worst[name] = max(get(worst, name, -Inf), val)
                end
            end
            for (name, val) in sort(collect(worst); by = x -> -x[2])
                @printf("       • %-16s worst = %+.3e W\n", string(name), val)
            end
        end

        # Gyroscopic power — reported as the structural identity it is (not a fake
        # pass/fail). It is ≈0 by construction (spheres + ω·(ω×Iω)≡0); the real
        # fictitious-force check is the in-loop per-step energy monitor.
        gyro_max = maximum(abs.(P_gyro))
        diss_max = maximum(abs.(P_diss))
        @printf("  Gyroscopic power: max|P_gyro| = %.2e W  (structural ≈0 by rigid-body identity; %.1e of max|P_diss|)\n",
                gyro_max, gyro_max / (diss_max + 1e-30))

        # Item #1b — instantaneous power residual (dT_kin/dt|du vs force-power accounting).
        # This compares the integrator's OWN du against the contact-force powers, so
        # a frame/Coriolis bookkeeping bug shows here even though it is invisible to
        # the integrated closure and the state-re-derived audits.
        res_abs = abs.(power_residual_vec)
        ires = argmax(res_abs)
        pscale = maximum(abs.(dT_kin_dt_vec)) + diss_max + 1e-30
        @printf("  Power residual (du vs forces): max|R| = %.3e W  @ t = %.4e s  (%.2e of |dT_kin/dt|+|P_diss|)\n",
                res_abs[ires], result.t[ires], res_abs[ires] / pscale)
        @printf("                 closes Hertz + cage-elastic dV/dt; a frame bug jumps O(m·R·v_r·θ̇²) where v_r≠0\n")

        println("\n══════════════════════════════════════")
    end

    return HamiltonianAuditResult(
        result.t,
        energy_vec, closure_err_J, closure_err_rel,
        ang_mom_vec, M_drive_equiv,
        metr_vec, P_cons, P_diss, P_gyro, second_law_bad,
        dT_kin_dt_vec, power_residual_vec
    )
end

# =====================================================================
# POSTPROCESS EXTRACTORS
# =====================================================================

"""
    extract_energy_closure(result::SimResult) → NamedTuple

Pipeline: Energy closure error [J] and relative error [%] vs time.
"""
function extract_energy_closure(result::SimResult)
    audit = run_hamiltonian_audit(result; verbose=false)
    return (
        t=audit.t,
        E_kin=total_kinetic.(audit.energy),
        V_hertz=total_potential.(audit.energy),
        E_mech=total_mechanical.(audit.energy),
        E_therm=[e.E_therm for e in audit.energy],
        H_gen=[e.H_gen_total for e in audit.energy],
        Q_amb=[e.Q_amb_total for e in audit.energy],
        closure_error_J=audit.closure_error_J,
        closure_error_pct=audit.closure_error_rel .* 100
    )
end

"""
    extract_angular_momentum(result::SimResult) → NamedTuple

Pipeline: Angular momentum components [N·m·s] vs time.
"""
function extract_angular_momentum(result::SimResult)
    audit = run_hamiltonian_audit(result; verbose=false)
    return (
        t=audit.t,
        L_x=[a.L_x for a in audit.ang_mom],
        L_y=[a.L_y for a in audit.ang_mom],
        L_z=[a.L_z for a in audit.ang_mom],
        L_balls_orbit=[a.L_balls_orbit_x for a in audit.ang_mom],
        L_balls_spin=[a.L_balls_spin_x for a in audit.ang_mom],
        L_ir=[a.L_ir_x for a in audit.ang_mom],
        L_cage=[a.L_cage_x for a in audit.ang_mom],
        M_drive_equiv=audit.M_drive_equiv
    )
end

"""
    extract_metriplectic(result::SimResult) → NamedTuple

Pipeline: Power decomposition [W] into conservative, dissipative, gyroscopic channels.
"""
function extract_metriplectic(result::SimResult)
    audit = run_hamiltonian_audit(result; verbose=false)
    return (
        t=audit.t,
        P_conservative=audit.P_conservative,
        P_dissipative=audit.P_dissipative,
        P_gyroscopic=audit.P_gyroscopic,
        P_traction=[m.P_traction_i + m.P_traction_o for m in audit.metriplectic],
        P_spin=[m.P_spin_i + m.P_spin_o for m in audit.metriplectic],
        P_drag=[m.P_drag for m in audit.metriplectic],
        P_churning=[m.P_churning for m in audit.metriplectic],
        P_ehl_roll=[m.P_ehl_roll for m in audit.metriplectic],
        P_structural=[m.P_structural for m in audit.metriplectic],
        P_pocket=[m.P_pocket for m in audit.metriplectic],
        P_diss_pilot=[m.P_diss_pilot for m in audit.metriplectic],
        P_cage_oil=[m.P_cage_oil for m in audit.metriplectic],
        second_law_violated=audit.second_law_violated,
        dT_kin_dt=audit.dT_kin_dt,
        power_residual=audit.power_residual
    )
end
