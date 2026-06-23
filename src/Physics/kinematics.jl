# =====================================================================
# Physics/kinematics.jl — Kinematic context and coordinate transforms
# =====================================================================

using LinearAlgebra
using Statistics: mean

const IR_SPEED_HISTORY_CACHE = Ref{Tuple{String,Vector{Float64},Vector{Float64}}}(("", Float64[], Float64[]))

# Resolved once from ENV ("OPENTBEAD_IR_SPEED_HISTORY_CSV") in
# refresh_runtime_flags!(); empty string = feature off (the common case must
# not pay an ENV hash lookup per RHS evaluation).
const IR_SPEED_HISTORY_PATH = Ref{String}("")

function _load_ir_speed_history(path::String)
    cached_path, cached_t, cached_omega = IR_SPEED_HISTORY_CACHE[]
    cached_path == path && return cached_t, cached_omega

    times = Float64[]
    omega = Float64[]
    for (i, line) in enumerate(eachline(path))
        parts = split(line, ',')
        if i == 1
            continue
        end
        length(parts) >= 18 || continue
        push!(times, parse(Float64, parts[4]))
        push!(omega, parse(Float64, parts[18]))
    end
    IR_SPEED_HISTORY_CACHE[] = (path, times, omega)
    return times, omega
end

function _interp_history(times::Vector{Float64}, values::Vector{Float64}, t::Float64)
    isempty(times) && return nothing
    t <= times[1] && return values[1]
    t >= times[end] && return values[end]
    hi = searchsortedfirst(times, t)
    lo = hi - 1
    a = (t - times[lo]) / (times[hi] - times[lo])
    return values[lo] + a * (values[hi] - values[lo])
end

function _external_ir_omega_nd(p::ODEParams, t::Float64)
    path = IR_SPEED_HISTORY_PATH[]
    isempty(path) && return nothing
    isfile(path) || error("OPENTBEAD_IR_SPEED_HISTORY_CSV not found: $path")
    times, omega_dim = _load_ir_speed_history(path)
    value_dim = _interp_history(times, omega_dim, t * p.scale.T)
    return value_dim / p.scale.W
end

"""
    KinematicContext{T}

A struct to pass kinematic information between the main RHS kernel and individual
physical component evaluation functions (e.g. ball-race contacts).
"""
struct KinematicContext{T}
    u::AbstractVector{T}
    p::ODEParams
    ramp::Float64
    omega_ir::Float64
    omega_or::Float64
    
    # Scales
    V_scale::Float64
    W_scale::Float64
    L_scale::Float64
    Q_scale::Float64
    E_prime_dim::Float64
    omega_ir_dim::Float64
    d_m_star::Float64
    
    # Ring states
    x_ir::T; y_ir::T; z_ir::T; vgam_y_ir::T; vgam_z_ir::T
    vx_ir::T; vy_ir::T; vz_ir::T; vgam_y_dot_ir::T; vgam_z_dot_ir::T
    x_cg::T; y_cg::T; z_cg::T; theta_cg::T; vgam_y_cg::T; vgam_z_cg::T
    vx_cg::T; vy_cg::T; vz_cg::T; theta_dot_cg::T; vgam_y_dot_cg::T; vgam_z_dot_cg::T
    
    # Thermal states
    T_ir_node::T; T_or_node::T; T_ball_node::T; T_oil_node::T
    
    # Derived EHL & Thermo properties
    mu_oil_dyn::T    # Air-oil mist dynamic viscosity (for external drag)
    mu_liq_dyn::T    # Pure base oil liquid dynamic viscosity (for EHL fields)
    nu_cst_064::T
    G_val::Float64
    eps_c::Float64
    entrain_factor::T
    P_scale::Float64      # Power scale [W] = Q_scale * V_scale
    t::Float64            # Instantaneous integration time
end

@inline function build_kinematic_context(u::AbstractVector, p::ODEParams, t::Float64)
    T_u = eltype(u)
    Z = p.geom.Z
    
    t_ramp = p.load.t_ramp
    ramp = 1.0
    if t_ramp > 0.0
        s_val = clamp(t / t_ramp, 0.0, 1.0)
        # C³ smooth ramp: ramp(s) = -20s⁷ + 70s⁶ - 84s⁵ + 35s⁴
        # Guarantees ramp(0)=0, ramp(1)=1
        #   ramp'(0)=ramp'(1)=0    (angular velocity zero at endpoints)
        #   ramp''(0)=ramp''(1)=0   (angular acceleration zero at endpoints)
        #   ramp'''(0)=ramp'''(1)=0  (jerk zero at endpoints)
        s2 = s_val * s_val
        s4 = s2 * s2
        ramp = s4 * (35.0 + s_val * (-84.0 + s_val * (70.0 - 20.0 * s_val)))
    end
    omega_ir_override = _external_ir_omega_nd(p, t)
    omega_ir = omega_ir_override === nothing ? p.load.omega_ir * ramp : omega_ir_override
    if omega_ir_override !== nothing && abs(p.load.omega_ir) > eps(Float64)
        ramp = omega_ir / p.load.omega_ir
    end
    omega_or = p.load.omega_or * ramp
    
    V_scale = p.scale.V
    W_scale = p.scale.W
    L_scale = p.scale.L
    Q_scale = p.scale.Q
    d_m_star = p.geom.d_m
    E_prime_dim = p.hertz.E_prime * Q_scale / L_scale^2
    
    ir_p = ir_pos_view(u, Z)
    ir_v = ir_vel_view(u, Z)
    x_ir, y_ir, z_ir, vgam_y_ir, vgam_z_ir = ir_p.x, ir_p.y, ir_p.z, ir_p.vgam_y, ir_p.vgam_z
    vx_ir, vy_ir, vz_ir, vgam_y_dot_ir, vgam_z_dot_ir = ir_v.vx, ir_v.vy, ir_v.vz, ir_v.vgam_y_dot, ir_v.vgam_z_dot
    
    cg_p = cage_pos_view(u, Z)
    cg_v = cage_vel_view(u, Z)
    x_cg, y_cg, z_cg, theta_cg, vgam_y_cg, vgam_z_cg = cg_p.x, cg_p.y, cg_p.z, cg_p.theta, cg_p.vgam_y, cg_p.vgam_z
    vx_cg, vy_cg, vz_cg, theta_dot_cg, vgam_y_dot_cg, vgam_z_dot_cg = cg_v.vx, cg_v.vy, cg_v.vz, cg_v.theta_dot_cage, cg_v.vgam_y_dot, cg_v.vgam_z_dot
    
    tv = thermal_view(u, Z)
    T_ir_node, T_or_node, T_ball_node, T_oil_node = tv.T_i, tv.T_o, tv.T_b, tv.T_oil
    
    T_ref_oil = p.lub.T_0
    
    mu_oil_dyn = p.lub.mu_oil * exp(clamp(-p.lub.beta_temp * (T_oil_node - T_ref_oil), -30.0, 30.0))
    mu_liq_dyn = p.lub.mu_0 * exp(clamp(-p.lub.beta_temp * (T_oil_node - T_ref_oil), -30.0, 30.0))
    
    nu_cst_liq = (p.lub.rho_lub > 0.0) ? (mu_liq_dyn / p.lub.rho_lub) * 1e6 : T_u(10.0)
    nu_cst_064 = nu_cst_liq^0.64
    
    G_val = p.lub.alpha_pv * E_prime_dim
    omega_ir_dim = omega_ir * W_scale
    entrain_factor = T_u(1.0)
    P_scale = Q_scale * V_scale   # Power scale [W]
    return KinematicContext{T_u}(
        u, p, ramp, omega_ir, omega_or,
        V_scale, W_scale, L_scale, Q_scale, E_prime_dim, omega_ir_dim, d_m_star,
        x_ir, y_ir, z_ir, vgam_y_ir, vgam_z_ir,
        vx_ir, vy_ir, vz_ir, vgam_y_dot_ir, vgam_z_dot_ir,
        x_cg, y_cg, z_cg, theta_cg, vgam_y_cg, vgam_z_cg,
        vx_cg, vy_cg, vz_cg, theta_dot_cg, vgam_y_dot_cg, vgam_z_dot_cg,
        T_ir_node, T_or_node, T_ball_node, T_oil_node,
        mu_oil_dyn, mu_liq_dyn, nu_cst_064, G_val, p.hertz.eps_contact, entrain_factor,
        P_scale, t
    )
end

# ── Ball Kinematics Kernel ──────────────────────────────────────────

"""
    compute_ball_tehd_kinematics(ctx, bp, bv, omega_body, j) → res

The main physics kernel for evaluating a single ball's instantaneous contact state.
Returns a NamedTuple containing all forces, moments, and slips.
"""
function compute_ball_tehd_kinematics(ctx::KinematicContext, bp, bv, omega_body, j)
    p = ctx.p
    geom = p.geom   
    Z = geom.Z
    d = geom.D
    d_m = geom.d_m
    f_i = geom.f_i
    f_o = geom.f_o
    
    x_b, r_b, theta_b = bp.x, bp.r, bp.theta
    vx_b, vr_b, theta_dot_b = bv.vx, bv.vr, bv.theta_dot
    
    s_psi, c_psi = sincos(theta_b)
    
    # 1. Ring relative positions at azimuth psi
    alpha_f = geom.alpha_0
    # Inner groove-curvature-center locus radius (Harris eq. 2.30):
    # d_m/2 + (f_i-0.5)·D·cosα — the center sits radially OUTBOARD of the
    # ball center for a conforming groove (consistent with r_ci_rest below).
    r_pitch_inner = (geom.d_m + (2 * geom.f_i - 1) * geom.D * cos(alpha_f)) / 2.0
    delta_x_ir = ctx.x_ir + r_pitch_inner * (ctx.vgam_y_ir * c_psi + ctx.vgam_z_ir * s_psi)   # fixed positive feedback
    
    B = (f_i + f_o - 1.0) * d
    R_i = (f_i - 0.5) * d
    R_o = (f_o - 0.5) * d
    
    # Base groove centers at unloaded rest state relative to world origin
    # Outer groove stays at x=0. Radial offset is R_o * cos(alpha_f) OUTWARD from pitch circle.
    x_co_rest = 0.0
    r_co_rest = -R_o * cos(alpha_f) # Outer ring radial offset (negative inward)
    
    # 2. Inner race groove center (located at bearing inner radius + B*sin(alpha), R_i*cos(alpha))
    x_ci_rest = B * sin(alpha_f)
    r_ci_rest =  R_i * cos(alpha_f) # Inner ring radial offset (positive outward)
    
    # Correct kinematic space-time tear: offset radial swing from tilt around CG
    delta_r_ir = (-ctx.y_ir * s_psi + ctx.z_ir * c_psi) - x_ci_rest * (ctx.vgam_y_ir * c_psi + ctx.vgam_z_ir * s_psi)
    
    # 2. Curvature center displacements (Dimensionless)
    # Raceway radial expansion = static thermal (config.delta_r_thermal)
    # + max(press-fit, centrifugal). The press fit (u_fit_star) and the centrifugal
    # growth δr★ = c★·ω★² (rotating IR annulus) are RELIEVED into one another as the
    # spinning ring grows off the shaft, so they combine through a smooth maximum
    # (C¹, half-width ~1 µm), NOT a sum — fit dominates at low speed, centrifugal at
    # high speed. Consistent with the QS solver's delta_r_op so warm-start ICs match
    # the dynamic kernel. Quasi-static in ω: the ∂/∂t term during a ramp is neglected.
    cf_term = p.geom.cf_exp_coeff * ctx.omega_ir^2
    fit_term = p.geom.u_fit_star
    # Guard: no fit (u_fit_star=0) → exact legacy behavior (static + centrifugal).
    delta_r_cf = p.geom.delta_r_static + (fit_term > 0.0 ?
                 0.5 * (fit_term + cf_term + sqrt((fit_term - cf_term)^2 + 1.0e-8)) : cf_term)
    dx_ci = x_ci_rest + delta_x_ir
    dr_ci = r_ci_rest + delta_r_ir + delta_r_cf
    dx_co = x_co_rest
    dr_co = r_co_rest
    
    # Ball position relative to groove centers
    # Must use strictly C - B vector (from ball to curvature center)
    # because contact from concave raceway pushes ball TOWARDS curvature center.
    dx_i = dx_ci - x_b
    dr_i = dr_ci - r_b
    D_i = hypot(dx_i, dr_i)
    
    dx_o = dx_co - x_b
    dr_o = dr_co - r_b
    D_o = hypot(dx_o, dr_o)
    
    # 3. Hertz Contact
    delta_i = D_i - R_i
    delta_o = D_o - R_o

    # 4. Localized Defect Injection (Spall)
    # The bump B(τ) = depth·(1−τ²)² is C¹ at |τ|=1 (B = B' = 0), so both the
    # penetration and its rate are continuous at the spall edges.
    # δ̇ must include the defect sweep rate ∂δ_defect/∂t — otherwise the
    # squeeze-film damper is blind to the edge impact (the dominant approach
    # rate when a ball enters/exits the spall):
    #   d/dt[−depth·(1−τ²)²] = +4·depth·τ(1−τ²)·τ̇,  τ̇ = (θ̇_b − θ̇_fault)/hw
    defect_rate_i = zero(delta_i)
    defect_rate_o = zero(delta_o)
    if p.defect.active
        hw = p.defect.width_rad / 2.0
        if p.defect.is_inner
            # Inner race fault tracks rotating ring
            theta_fault = ctx.omega_ir * ctx.t + p.defect.theta_0
            d_theta = mod2pi(theta_b - theta_fault + pi) - pi
            tau = d_theta / hw
            if abs(tau) < 1.0
                delta_i -= p.defect.depth * (1.0 - tau^2)^2
                defect_rate_i = 4.0 * p.defect.depth * tau * (1.0 - tau^2) *
                                (theta_dot_b - ctx.omega_ir) / hw
            end
        else
            # Outer race fault is nominally stationary
            theta_fault = p.defect.theta_0
            d_theta = mod2pi(theta_b - theta_fault + pi) - pi
            tau = d_theta / hw
            if abs(tau) < 1.0
                delta_o -= p.defect.depth * (1.0 - tau^2)^2
                defect_rate_o = 4.0 * p.defect.depth * tau * (1.0 - tau^2) *
                                theta_dot_b / hw
            end
        end
    end

    # compute squeeze-film velocity (approach rate δ̇) in dimensional [m/s]
    # Contact angle direction cosines (used for δ̇ projection AND dynamic Hertz)
    cos_alpha_i = dr_i / (D_i + 1e-30)
    cos_alpha_o = dr_o / (D_o + 1e-30)
    sin_alpha_i = dx_i / (D_i + 1e-30)
    sin_alpha_o = dx_o / (D_o + 1e-30)

    alpha_i = atan(abs(sin_alpha_i), abs(cos_alpha_i))
    alpha_o = atan(abs(sin_alpha_o), abs(cos_alpha_o))

    # Dynamic Hertz stiffness at the instantaneous contact angle.
    # Y_dyn varies with α through the curvature sum Σρ(α) and elliptic integrals.
    Y_dyn_i, a_s_i, b_s_i, Σρ_i, E2_i = hertz_runtime_contact(abs(cos_alpha_i), d, d_m, f_i, p.hertz.E_prime, true)
    Y_dyn_o, a_s_o, b_s_o, Σρ_o, E2_o = hertz_runtime_contact(abs(cos_alpha_o), d, d_m, f_o, p.hertz.E_prime, false)

    # Inner ring radial velocity projected to ê_r: formula
    vr_ir_at_psi = -ctx.vy_ir * s_psi + ctx.vz_ir * c_psi
    # v_tilt_x must use r_pitch_inner (groove center orbit radius)
    # to match the displacement field at L139: delta_x_ir = ... + r_pitch_inner * (...).
    # Using r_pitch here breaks d/dt consistency (v ≠ dδ/dt).
    v_tilt_x =  r_pitch_inner * (ctx.vgam_y_dot_ir * c_psi + ctx.vgam_z_dot_ir * s_psi)
    v_tilt_r = -x_ci_rest * (ctx.vgam_y_dot_ir * c_psi + ctx.vgam_z_dot_ir * s_psi)
    v_tilt_theta = x_ci_rest * (ctx.vgam_y_dot_ir * s_psi - ctx.vgam_z_dot_ir * c_psi)
    
    vx_rel_i_nd = (ctx.vx_ir + v_tilt_x) - vx_b
    vr_rel_i_nd = (vr_ir_at_psi + v_tilt_r) - vr_b
    # Approach rate = geometric center-approach + defect sweep rate (∂δ_def/∂t)
    delta_i_dot = sin_alpha_i * vx_rel_i_nd + cos_alpha_i * vr_rel_i_nd + defect_rate_i
    vx_rel_o_nd = -vx_b
    vr_rel_o_nd = -vr_b
    delta_o_dot = sin_alpha_o * vx_rel_o_nd + cos_alpha_o * vr_rel_o_nd + defect_rate_o

    c_sq_nd = p.hertz.c_sq
    eps_c_nd = ctx.eps_c
    
    # Use dynamic Y from hertz_runtime_contact (not static p.hertz.Y_i/Y_o)
    Q_i, P_diss_i, F_hertz_i_nd, delta_i_sm = smooth_contact_load_with_damping(
        delta_i, delta_i_dot, Y_dyn_i, c_sq_nd;
        ε_c=eps_c_nd, ε_gap=eps_c_nd, ε_F=eps_c_nd)
    Q_o, P_diss_o, F_hertz_o_nd, delta_o_sm = smooth_contact_load_with_damping(
        delta_o, delta_o_dot, Y_dyn_o, c_sq_nd;
        ε_c=eps_c_nd, ε_gap=eps_c_nd, ε_F=eps_c_nd)
    
    # Σρ is nondimensional (computed from nondim d, d_m). hertz_ab needs Σρ in [1/m].
    a_i_dim, b_i_dim = hertz_ab(Q_i * ctx.Q_scale, a_s_i, b_s_i, ctx.E_prime_dim, Σρ_i / ctx.L_scale)
    a_o_dim, b_o_dim = hertz_ab(Q_o * ctx.Q_scale, a_s_o, b_s_o, ctx.E_prime_dim, Σρ_o / ctx.L_scale)
    r_cp_i_ball = (-d/2 * sin_alpha_i, -d/2 * cos_alpha_i, 0.0)
    r_cp_o_ball = (-d/2 * sin_alpha_o, -d/2 * cos_alpha_o, 0.0)

    R_abs_b = geom.d_m/2 + r_b                          # absolute orbital radius (nondim)
    R_cp_i_abs = R_abs_b + r_cp_i_ball[2]
    R_cp_o_abs = R_abs_b + r_cp_o_ball[2]
    v_ball_theta_dim = R_abs_b * theta_dot_b * ctx.V_scale
    # [实锤五修复] 补全内圈质心平动在接触点上的切向绝对投影
    # 当内圈因偏载发生径向振动时 (vy_ir, vz_ir ≠ 0)，质心速度在局部
    # 切向基 ê_θ=(0,-cosψ,-sinψ) 上有非零投影。遗漏导致虚假微观打滑触发EHL尖峰。
    v_ir_cg_theta_nd = -ctx.vy_ir * c_psi - ctx.vz_ir * s_psi
    v_ir_theta_dim = (ctx.omega_ir * R_cp_i_abs + v_tilt_theta + v_ir_cg_theta_nd) * ctx.V_scale
    v_or_theta_dim = (ctx.omega_or * R_cp_o_abs) * ctx.V_scale
    
    omega_ball_x_nd = bv.omega_x
    omega_ball_y_nd = bv.omega_y
    omega_ball_z_nd = bv.omega_z
    
    omega_ball_r_nd = omega_ball_z_nd * c_psi - omega_ball_y_nd * s_psi
    
    v_surf_i_theta_dim = (r_cp_i_ball[2] * omega_ball_x_nd - r_cp_i_ball[1] * omega_ball_r_nd) * ctx.V_scale
    v_surf_o_theta_dim = (r_cp_o_ball[2] * omega_ball_x_nd - r_cp_o_ball[1] * omega_ball_r_nd) * ctx.V_scale
    
    # [contact-radius orbital-carry fix] The ball MATERIAL point at the contact
    # orbits at R_cp (= R_abs_b + r_cp[2]), NOT the ball-center radius R_abs_b.
    # Using R_abs_b dropped the orbital-carry term theta_dot*r_cp[2] (= omega_orb x r_cp),
    # injecting a spurious ~theta_dot*(d/2)*cos(alpha) slip (~8-9 m/s) that pushed the
    # ball off the Jones-Harris outer-control rolling point and ~10% low on |omega|.
    v_ball_theta_i_dim = R_cp_i_abs * theta_dot_b * ctx.V_scale
    v_ball_theta_o_dim = R_cp_o_abs * theta_dot_b * ctx.V_scale
    u_roll_i_dim = v_ir_theta_dim - v_ball_theta_i_dim - v_surf_i_theta_dim
    u_roll_o_dim = v_or_theta_dim - v_ball_theta_o_dim - v_surf_o_theta_dim
    
    # Absolute sliding velocity vector at contact center (lateral/axial direction)
    # 1. Extract ball angular velocity about the tangential (Theta) axis.
    omega_ball_t_nd  = -(bv.omega_y * c_psi + bv.omega_z * s_psi)
    
    # 2. Surface linear velocity generated by absolute spin via cross product (v = ω × r).
    v_surf_lat_i_x = -omega_ball_t_nd * r_cp_i_ball[2] * ctx.V_scale
    v_surf_lat_i_r =  omega_ball_t_nd * r_cp_i_ball[1] * ctx.V_scale
    v_surf_lat_o_x = -omega_ball_t_nd * r_cp_o_ball[2] * ctx.V_scale
    v_surf_lat_o_r =  omega_ball_t_nd * r_cp_o_ball[1] * ctx.V_scale
    
    # 3. Overlay rotational effect onto the absolute translational slip velocity.
    v_slide_i_x_dim = ((ctx.vx_ir + v_tilt_x) - vx_b) * ctx.V_scale - v_surf_lat_i_x
    v_slide_i_r_dim = (((-ctx.vy_ir * s_psi + ctx.vz_ir * c_psi) + v_tilt_r) - vr_b) * ctx.V_scale - v_surf_lat_i_r
    v_slide_o_x_dim = -vx_b * ctx.V_scale - v_surf_lat_o_x
    v_slide_o_r_dim = -vr_b * ctx.V_scale - v_surf_lat_o_r
    
    # lateral sliding ∥ contact tangent t̂=(cosα,-sinα) ⟹ v_lat = v_x·cosα - v_r·sinα
    v_slide_i_ax_dim = v_slide_i_x_dim * cos_alpha_i - v_slide_i_r_dim * sin_alpha_i
    v_slide_o_ax_dim = v_slide_o_x_dim * cos_alpha_o - v_slide_o_r_dim * sin_alpha_o
    
    # EHL entrainment speed is the mean surface speed magnitude at the contact,
    # measured in the frame of the MOVING CONJUNCTION. The conjunction sweeps
    # tangentially at theta_dot_b on the CONTACT radius (R ∓ (d/2)cosα), not the
    # ball-center radius — subtracting the ball-center velocity under-read the
    # entrainment by exactly theta_dot·(d/2)·cosα (−10.5 % outer / −13 % inner
    # vs ADORE-QS's rolling velocity, and −7 % on film thickness). Slip is a
    # surface-velocity difference, so it never saw this frame term.
    # The conjunction radii are exactly R_cp_i_abs / R_cp_o_abs: the signed
    # convention cos_alpha_o < 0 already places the outer contact outboard
    # (R + (d/2)|cosα_o|) and the inner contact inboard of the ball center.
    v_ball_surface_i_theta_dim = v_ball_theta_dim + v_surf_i_theta_dim
    v_ball_surface_o_theta_dim = v_ball_theta_dim + v_surf_o_theta_dim
    v_conj_i_theta_dim = theta_dot_b * R_cp_i_abs * ctx.V_scale
    v_conj_o_theta_dim = theta_dot_b * R_cp_o_abs * ctx.V_scale
    u_entrain_i_mean = 0.5 * (v_ir_theta_dim + v_ball_surface_i_theta_dim) - v_conj_i_theta_dim
    u_entrain_o_mean = 0.5 * (v_or_theta_dim + v_ball_surface_o_theta_dim) - v_conj_o_theta_dim
    u_entrain_i_dim = sqrt(u_entrain_i_mean^2 + 1e-12)
    u_entrain_o_dim = sqrt(u_entrain_o_mean^2 + 1e-12)
    
    # spin = contact normal n̂=(sinα,cosα) -> ω_spin = ω_rel·n̂
    # Must use relative angular velocity: ω_raceway - ω_ball to match macro slip!
    # [符号修复] 接触点相对法向自旋 (点乘中负径向速度的符号应为加号)
    vgam_r_ir = -ctx.vgam_y_dot_ir * s_psi + ctx.vgam_z_dot_ir * c_psi
    # [orbital-carry fix, same class as u_roll] The ball spin state omega excludes the
    # orbital-precession carry (its spin-axis frame precesses about the bearing axis at
    # theta_dot_b); true inertial x-spin = omega_x + theta_dot_b. Verified: this makes the
    # spin about the OUTER contact vanish at the outer-control IC (was +omega_m*sin(alpha_o)
    # ~ -108 rad/s). Applies to both spin (.n_hat) and roll (.t_hat) projections.
    omega_ball_x_inert = omega_ball_x_nd + theta_dot_b
    omega_spin_i_dim = ((ctx.omega_ir - omega_ball_x_inert) * sin_alpha_i + (vgam_r_ir - omega_ball_r_nd) * cos_alpha_i) * ctx.W_scale
    omega_spin_o_dim = ((ctx.omega_or - omega_ball_x_inert) * sin_alpha_o + (0.0 - omega_ball_r_nd) * cos_alpha_o) * ctx.W_scale
    
    # [符号修复] 接触点相对切向翻滚 
    omega_roll_rel_i_dim = ((ctx.omega_ir - omega_ball_x_inert) * cos_alpha_i + (vgam_r_ir - omega_ball_r_nd) * (-sin_alpha_i)) * ctx.W_scale
    omega_roll_rel_o_dim = ((ctx.omega_or - omega_ball_x_inert) * cos_alpha_o + (0.0 - omega_ball_r_nd) * (-sin_alpha_o)) * ctx.W_scale

    omega_ball_t_nd  = -(omega_ball_y_nd * c_psi + omega_ball_z_nd * s_psi) 
    
    # ==========================================
    # Jones-Harris Specific: omega_R components (Nondimensional)
    # 严格复用上文已验证的右手定则极坐标基底投影，杜绝手性(Chirality)反转引发阻尼正反馈
    # ==========================================
    omega_R_x = bv.omega_x
    omega_R_r = (bv.omega_z * c_psi - bv.omega_y * s_psi) # wr in the (x, r) plane
    omega_R_t = omega_ball_t_nd                           # 直接复用正确的切向投影
    omega_R = sqrt(omega_R_x^2 + omega_R_r^2 + omega_R_t^2)
    
    # ==========================================
    # 激活 3D 真实空气动力学与油气混合物搅油物理
    # ==========================================
    rho_eff_mix = p.lub.rho_eff
    mu_oil_mix = ctx.mu_oil_dyn
    
    d_dim = d * ctx.L_scale
    cage_web_dim = p.cage.cage_web * ctx.L_scale
    drag_scale = p.lub.drag_multiplier

    # 1. 轨道平动风阻 (Aerodynamic Drag)
    v_orb_abs = R_abs_b * abs(theta_dot_b) * ctx.V_scale
    F_drag_aero_dim = drag_scale * drag_force(v_orb_abs, d_dim, rho_eff_mix, mu_oil_mix, cage_web_dim)
    P_drag_aero_dim = F_drag_aero_dim * v_orb_abs

    # 1b. Palmgren 粘性 EHL 拖曳力 (Viscous Film Shear Resistance)
    # Converts Palmgren M_v total torque to per-ball tangential force.
    # Uses bearing/shaft speed because Palmgren torque is an operating-speed correlation.
    ω_bearing_dim = abs(ctx.omega_ir_dim)
    ν_cSt_val = (p.lub.rho_lub > 1e-6) ? (mu_oil_mix / p.lub.rho_lub) * 1e6 : 10.0
    d_m_dim = d_m * ctx.L_scale
    F_drag_palmgren_dim = drag_scale * palmgren_viscous_drag_force(ω_bearing_dim, d_m_dim, Z, ν_cSt_val, p.lub.f_v_palmgren)

    # Combined drag force and power
    F_drag_total_dim = F_drag_aero_dim + F_drag_palmgren_dim
    F_drag_b_tan_nd = -sign(theta_dot_b) * F_drag_total_dim / ctx.Q_scale
    P_drag_total_dim = F_drag_total_dim * v_orb_abs

    # 2. 3D 旋转搅油阻力矩 (3D Viscous Churning)
    omega_spin_abs = omega_R * ctx.W_scale
    M_churn_mag_dim = drag_scale * churning_moment(omega_spin_abs, d_dim / 2.0, rho_eff_mix, mu_oil_mix)
    
    inv_omega = omega_R > 1e-12 ? 1.0 / omega_R : 0.0
    M_ch_x_nd = -M_churn_mag_dim * (omega_R_x * inv_omega) / (ctx.Q_scale * ctx.L_scale)
    M_ch_r_nd = -M_churn_mag_dim * (omega_R_r * inv_omega) / (ctx.Q_scale * ctx.L_scale)
    M_ch_t_nd = -M_churn_mag_dim * (omega_R_t * inv_omega) / (ctx.Q_scale * ctx.L_scale)
    
    P_churn_aero_dim = M_churn_mag_dim * omega_spin_abs
    
    # 5. EHL Film Thickness (computed BEFORE traction: the mixed-lubrication
    # Λ-ratio weighting and the Ree–Eyring shear-rate branch both need the film)
    R_eff_i = 1.0 / (2.0/d + 2.0 * abs(cos_alpha_i)/(d_m - d*abs(cos_alpha_i) + 1e-30))
    R_eff_o = 1.0 / (2.0/d - 2.0 * abs(cos_alpha_o)/(d_m + d*abs(cos_alpha_o) + 1e-30))

    Q_i_dyn = Q_i * ctx.Q_scale
    Q_o_dyn = Q_o * ctx.Q_scale

    # Thermal film-reduction model selector: kthermal_film == 1 disables the
    # inline Cheng-style ϕ_T (beta_temp → 0 inside the H-D call) and applies
    # the Harris–Kotzalas/ADORE factor (needs p_max + slide/roll) instead.
    kT_harris = p.lub.kthermal_film == 1
    beta_film = kT_harris ? 0.0 : p.lub.beta_temp

    h_film_i_dim = film_thickness_2d_multigrid(
        u_entrain_i_dim, Q_i_dyn, ctx.E_prime_dim,
        R_eff_i * ctx.L_scale,   # R_eff was nondimensional, must restore to [m]
        a_i_dim/(b_i_dim+1e-30),
        ctx.mu_liq_dyn, p.lub.alpha_pv, p.lub.K_th, beta_film
    )

    h_film_o_dim = film_thickness_2d_multigrid(
        u_entrain_o_dim, Q_o_dyn, ctx.E_prime_dim,
        R_eff_o * ctx.L_scale,   # R_eff was nondimensional, must restore to [m]
        a_o_dim/(b_o_dim+1e-30),
        ctx.mu_liq_dyn, p.lub.alpha_pv, p.lub.K_th, beta_film
    )

    # Hamrock–Dowson MINIMUM film + film parameter Λ = h_min/σ (mixed-lube gauge)
    h_min_i_dim = film_thickness_hd_min(
        u_entrain_i_dim, Q_i_dyn, ctx.E_prime_dim, R_eff_i * ctx.L_scale,
        a_i_dim/(b_i_dim+1e-30), ctx.mu_liq_dyn, p.lub.alpha_pv, p.lub.K_th, beta_film)
    h_min_o_dim = film_thickness_hd_min(
        u_entrain_o_dim, Q_o_dyn, ctx.E_prime_dim, R_eff_o * ctx.L_scale,
        a_o_dim/(b_o_dim+1e-30), ctx.mu_liq_dyn, p.lub.alpha_pv, p.lub.K_th, beta_film)

    if kT_harris
        pi_film = 3.141592653589793
        p_max_i = 1.5 * Q_i_dyn / (pi_film * a_i_dim * b_i_dim + 1e-24)
        p_max_o = 1.5 * Q_o_dyn / (pi_film * a_o_dim * b_o_dim + 1e-24)
        S_film_i = abs(u_roll_i_dim) / u_entrain_i_dim   # u_entrain floored ≥ 1e-6
        S_film_o = abs(u_roll_o_dim) / u_entrain_o_dim
        # ctx.E_prime_dim is the COMPOSITE modulus E*; the reduction formula
        # uses the plane-strain modulus E′ = 2E* (same convention the H-D
        # film functions apply internally).
        phiT_i = thermal_reduction_film(ctx.mu_liq_dyn, p.lub.beta_temp,
            u_entrain_i_dim, p.lub.K_th, p_max_i, 2.0 * ctx.E_prime_dim, S_film_i)
        phiT_o = thermal_reduction_film(ctx.mu_liq_dyn, p.lub.beta_temp,
            u_entrain_o_dim, p.lub.K_th, p_max_o, 2.0 * ctx.E_prime_dim, S_film_o)
        h_film_i_dim *= phiT_i;  h_min_i_dim *= phiT_i
        h_film_o_dim *= phiT_o;  h_min_o_dim *= phiT_o
    end
    σ_rms = p.lub.sigma_rms
    Lambda_i = σ_rms > 0.0 ? h_min_i_dim / σ_rms : oftype(h_min_i_dim, Inf)
    Lambda_o = σ_rms > 0.0 ? h_min_o_dim / σ_rms : oftype(h_min_o_dim, Inf)

    # 6. Traction Forces & Power
    pi_val = 3.141592653589793
    r_ball_dim = d / 2.0 * ctx.L_scale

    F_tr_i_tan, F_tr_i_rad_lat, H_slide_i, H_spin_i, M_sp_i_n, M_rr_i_n, M_yaw_i_n, H_heath_i = integrate_tehd_contact_force(
        u_roll_i_dim, v_slide_i_ax_dim, Q_i*ctx.Q_scale/(pi_val*a_i_dim*b_i_dim+1e-24), a_i_dim, b_i_dim,
        u_entrain_i_dim, omega_spin_i_dim, omega_roll_rel_i_dim, r_ball_dim, f_i,
        p.trac.A, p.trac.B, p.trac.C, p.trac.D, p.lub.Lambda_LSS, p.lub.beta_temp, p.lub.effusivity;
        h_c=h_film_i_dim, Lambda=Lambda_i, tau_0=p.lub.tau_0_eyring,
        eta_base=ctx.mu_liq_dyn, alpha_pv=p.lub.alpha_pv, mu_bdry=p.lub.mu_boundary,
        G_ct=p.lub.G_carreau, n_ct=p.lub.n_carreau, a_ct=p.lub.a_carreau
    )

    F_tr_o_tan, F_tr_o_rad_lat, H_slide_o, H_spin_o, M_sp_o_n, M_rr_o_n, M_yaw_o_n, H_heath_o = integrate_tehd_contact_force(
        u_roll_o_dim, v_slide_o_ax_dim, Q_o*ctx.Q_scale/(pi_val*a_o_dim*b_o_dim+1e-24), a_o_dim, b_o_dim,
        u_entrain_o_dim, omega_spin_o_dim, omega_roll_rel_o_dim, r_ball_dim, f_o,
        p.trac.A, p.trac.B, p.trac.C, p.trac.D, p.lub.Lambda_LSS, p.lub.beta_temp, p.lub.effusivity;
        h_c=h_film_o_dim, Lambda=Lambda_o, tau_0=p.lub.tau_0_eyring,
        eta_base=ctx.mu_liq_dyn, alpha_pv=p.lub.alpha_pv, mu_bdry=p.lub.mu_boundary,
        G_ct=p.lub.G_carreau, n_ct=p.lub.n_carreau, a_ct=p.lub.a_carreau
    )
    
    # Decompose Traction moments and forces back to (x, r, theta)
    # Normals in (x, r) plane: n_loc = [sin_alpha, cos_alpha]
    n_i_loc = (sin_alpha_i, cos_alpha_i)
    n_o_loc = (sin_alpha_o, cos_alpha_o)
    
    # lateral traction F_lat along contact tangent t̂=(cosα,-sinα) decomposes as:
    # F_lat_x =  F_lat * cosα,   F_lat_r = -F_lat * sinα
    # Convert from dimensional Newtons to nondimensional force!
    F_tr_i_ax  =  F_tr_i_rad_lat * cos_alpha_i / ctx.Q_scale      # axial component (X direction)
    F_tr_i_rad = -F_tr_i_rad_lat * sin_alpha_i / ctx.Q_scale      # radial component
    F_tr_o_ax  =  F_tr_o_rad_lat * cos_alpha_o / ctx.Q_scale
    F_tr_o_rad = -F_tr_o_rad_lat * sin_alpha_o / ctx.Q_scale
    
    F_tr_i_tan = F_tr_i_tan / ctx.Q_scale
    F_tr_o_tan = F_tr_o_tan / ctx.Q_scale

    # Precise vectors from ball center to contact patch (in local x, r, theta frame)
    # The normal n̂=(sinα,cosα) points INTO ball, so contact patch = -d/2 * n̂
    r_cp_i_ball = (-d/2 * sin_alpha_i, -d/2 * cos_alpha_i, 0.0)
    r_cp_o_ball = (-d/2 * sin_alpha_o, -d/2 * cos_alpha_o, 0.0)

    # Moment = r_cp × F_tr
    # Both r_cp and F_tr are nondimensional. Their product is exactly nondimensional moment.
    M_tr_i_ax   = r_cp_i_ball[2] * F_tr_i_tan
    M_tr_i_rad  = -r_cp_i_ball[1] * F_tr_i_tan
    M_tr_i_tan  = r_cp_i_ball[1] * F_tr_i_rad - r_cp_i_ball[2] * F_tr_i_ax

    M_tr_o_ax   = r_cp_o_ball[2] * F_tr_o_tan
    M_tr_o_rad  = -r_cp_o_ball[1] * F_tr_o_tan
    M_tr_o_tan  = r_cp_o_ball[1] * F_tr_o_rad - r_cp_o_ball[2] * F_tr_o_ax

    # Spin friction moments (vector aligns with contact normal pointing into the ball)
    M_sp_i_ax  = M_sp_i_n * sin_alpha_i / (ctx.Q_scale * ctx.L_scale)
    M_sp_i_rad = M_sp_i_n * cos_alpha_i / (ctx.Q_scale * ctx.L_scale)
    M_sp_o_ax  = M_sp_o_n * sin_alpha_o / (ctx.Q_scale * ctx.L_scale)
    M_sp_o_rad = M_sp_o_n * cos_alpha_o / (ctx.Q_scale * ctx.L_scale)

    return (
        # Loads
        Q_i=Q_i, Q_o=Q_o,
        Q_i_dim=Q_i * ctx.Q_scale, Q_o_dim=Q_o * ctx.Q_scale,
        
        # Geometry
        delta_i=delta_i, delta_o=delta_o,
        delta_i_sm=delta_i_sm, delta_o_sm=delta_o_sm,
        F_hertz_i_nd=F_hertz_i_nd, F_hertz_o_nd=F_hertz_o_nd,
        Y_dyn_i=Y_dyn_i, Y_dyn_o=Y_dyn_o,
        alpha_i=alpha_i, alpha_o=alpha_o,
        n_i_loc=n_i_loc, n_o_loc=n_o_loc,
        cp_i_loc=r_cp_i_ball,
        cp_o_loc=r_cp_o_ball,
        
        # Kinematics
        omega_m=theta_dot_b,
        omega_R=omega_R,
        omega_R_x=omega_R_x, omega_R_r=omega_R_r, omega_R_t=omega_R_t,
        
        # Traction Forces (Nondimensional) — already divided by Q_scale at L271-277
        # removed spurious second Q_scale division that made
        # traction forces ~Q_scale times too weak (double nondimensionalization).
        # Moments at L286-292 were computed from the correct (singly-divided) values,
        # so only the force fields in this NamedTuple were affected.
        F_tr_i_ax=F_tr_i_ax,
        F_tr_i_tan=F_tr_i_tan,
        F_tr_i_rad=F_tr_i_rad,
        F_tr_o_ax=F_tr_o_ax,
        F_tr_o_tan=F_tr_o_tan,
        F_tr_o_rad=F_tr_o_rad,
        
        # Moments (Nondimensional)
        M_tr_i_ax=M_tr_i_ax, M_tr_o_ax=M_tr_o_ax,
        M_tr_i_rad=M_tr_i_rad, M_tr_o_rad=M_tr_o_rad, 
        M_tr_i_tan=M_tr_i_tan, M_tr_o_tan=M_tr_o_tan,
        M_sp_i_ax=M_sp_i_ax, M_sp_o_ax=M_sp_o_ax,
        M_sp_i_rad=M_sp_i_rad, M_sp_o_rad=M_sp_o_rad, 
        M_sp_i_tan=0.0, M_sp_o_tan=0.0,
        M_ch_x=M_ch_x_nd, M_ch_r=M_ch_r_nd, M_ch_t=M_ch_t_nd, # <--- 新增
        # [新增] 输出 Heathcote 滚动阻力矩与偏航力矩
        M_roll_i=M_rr_i_n / (ctx.Q_scale * ctx.L_scale), 
        M_roll_o=M_rr_o_n / (ctx.Q_scale * ctx.L_scale),
        M_yaw_i=M_yaw_i_n / (ctx.Q_scale * ctx.L_scale),
        M_yaw_o=M_yaw_o_n / (ctx.Q_scale * ctx.L_scale),
        
        # Heat and Drag (Nondimensional)
        H_i_tot=(H_slide_i + H_spin_i) / ctx.P_scale,
        H_o_tot=(H_slide_o + H_spin_o) / ctx.P_scale,
        P_sq_i=P_diss_i, P_sq_o=P_diss_o,
        P_churn=P_churn_aero_dim / ctx.P_scale, P_drag_b=P_drag_total_dim / ctx.P_scale, # <--- 替换为真实值 (含Palmgren粘性)
        
        F_drag_b_ax=0.0, F_drag_b_rad=0.0, F_drag_b_tan=F_drag_b_tan_nd, # <--- 施加切向风阻
        
        # Field Output dimensions
        u_roll_i_dim=u_roll_i_dim, u_roll_o_dim=u_roll_o_dim,
        # F_tr_i/o_tan are nondimensional (divided by Q_scale at L314).
        # Field output must be dimensional [N] for correct plot display.
        F_trac_i_dim=F_tr_i_tan * ctx.Q_scale, F_trac_o_dim=F_tr_o_tan * ctx.Q_scale,
        M_sp_i_dim=M_sp_i_ax * ctx.Q_scale * ctx.L_scale, M_sp_o_dim=M_sp_o_ax * ctx.Q_scale * ctx.L_scale,
        F_drag_dim=F_drag_total_dim,   M_ch_dim=M_churn_mag_dim, # <--- 给绘图输出 (含Palmgren粘性)
        omega_ball_x_dim=bv.omega_x * ctx.W_scale, omega_ball_y_dim=bv.omega_y * ctx.W_scale, omega_ball_z_dim=bv.omega_z * ctx.W_scale,
        omega_spin_i_dim=omega_spin_i_dim, omega_spin_o_dim=omega_spin_o_dim,
        H_slide_i_dim=H_slide_i, H_slide_o_dim=H_slide_o,
        H_spin_i_dim=H_spin_i,   H_spin_o_dim=H_spin_o,
        # Heathcote differential-rolling dissipation (subset of H_spin)
        H_ehl_roll_i_dim=H_heath_i, H_ehl_roll_o_dim=H_heath_o,
        v_ir_theta_dim=v_ir_theta_dim, v_or_theta_dim=v_or_theta_dim,
        v_ball_theta=v_ball_theta_dim,
        u_entrain_i_dim=u_entrain_i_dim, u_entrain_o_dim=u_entrain_o_dim,
        a_i_dim=a_i_dim, b_i_dim=b_i_dim, a_o_dim=a_o_dim, b_o_dim=b_o_dim,
        h_film_i_dim=h_film_i_dim, h_film_o_dim=h_film_o_dim,
        h_min_i_dim=h_min_i_dim, h_min_o_dim=h_min_o_dim,
        Lambda_i=Lambda_i, Lambda_o=Lambda_o
    )
end
