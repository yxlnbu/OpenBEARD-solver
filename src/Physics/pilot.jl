# =====================================================================
# Physics/pilot.jl — Cage-Race pilot land contact dynamics
# # Implements C1-smooth Hunt-Crossley normal contact and Coulomb friction
# between the cage land and its pilot surface (Inner or Outer Race).
# =====================================================================

using LinearAlgebra

const PILOT_HOTSPOT_HISTORY_CACHE = Ref{Tuple{String,Vector{Float64},Dict{String,Vector{Float64}}}}(("", Float64[], Dict{String,Vector{Float64}}()))

# ── Runtime feature flags (resolved ONCE from ENV) ───────────────────
# These flags are queried on EVERY RHS evaluation (kernel.jl), so they must
# not hit ENV in the hot loop: `lowercase(strip(get(ENV, ...)))` allocates
# 3 strings per call and was a dominant share of the measured ~5.7 kB/RHS
# garbage. `refresh_runtime_flags!()` (OpenTBEAD.jl) re-reads ENV; it is
# called from `__init__` so precompiled child processes still honor env vars.
const PILOT_DUAL_GUIDE          = Ref(false)
const PILOT_DISTRIBUTED_GUIDE   = Ref(false)
const PILOT_DISTRIBUTED_PATCH   = Ref(false)
const PILOT_PATCH_HISTORY       = Ref(false)
const PILOT_FORCE_EVOLUTION     = Ref(false)
const PILOT_HOTSPOT_HISTORY_PATH = Ref{String}("")

"""
    compute_cage_pilot_forces(u, p, ctx)

Compute the nondimensional forces and moments acting on the cage and
the pilot race due to land interaction.

Returns: (dF_cg_pilot, dF_race_pilot, P_diss_pilot)
  dF: [Fx, Fy, Fz, Mx, My, Mz]
"""
function compute_cage_pilot_forces(u, p::ODEParams, ctx::KinematicContext)
    # 1. Geometry and States
    cp = p.cage
    s = p.scale
    
    # Cage center position and velocity
    x_c, y_c, z_c = u.cage.pos.x, u.cage.pos.y, u.cage.pos.z
    vx_c, vy_c, vz_c = u.cage.vel.vx, u.cage.vel.vy, u.cage.vel.vz
    gam_cy, gam_cz = u.cage.pos.vgam_y, u.cage.pos.vgam_z
    omega_cx, omega_cy, omega_cz = u.cage.vel.theta_dot_cage, u.cage.vel.vgam_y_dot, u.cage.vel.vgam_z_dot
    
    # Pilot land axial position (relative to bearing center)
    x_pilot = cp.x_pilot_nd
    
    # Kinematic Lever Arms (Axial)
    rx_c = x_pilot - x_c
    
    # Virtual shifted center coordinates for gap calculation
    y_con_c = y_c + rx_c * gam_cz
    z_con_c = z_c - rx_c * gam_cy
    
    # Identify pilot ring (IR or OR)
    if cp.pilot_is_inner
        x_ir, y_ir, z_ir = u.ir.pos.x, u.ir.pos.y, u.ir.pos.z
        vx_ir, vy_ir, vz_ir = u.ir.vel.vx, u.ir.vel.vy, u.ir.vel.vz
        gam_iry, gam_irz = u.ir.pos.vgam_y, u.ir.pos.vgam_z
        omega_irx, omega_iry, omega_irz = ctx.omega_ir, u.ir.vel.vgam_y_dot, u.ir.vel.vgam_z_dot
        
        rx_ir = x_pilot - x_ir
        
        y_con_ir = y_ir + rx_ir * gam_irz
        z_con_ir = z_ir - rx_ir * gam_iry
        
        dy = y_con_c - y_con_ir
        dz = z_con_c - z_con_ir
    else
        # Outer Race is stationary
        vx_ir, vy_ir, vz_ir = 0.0, 0.0, 0.0
        omega_irx, omega_iry, omega_irz = ctx.omega_or, 0.0, 0.0
        rx_ir = x_pilot
        dy = y_con_c
        dz = z_con_c
    end
    
    r_rel = hypot(dy, dz)
    
    # 2. Normal Force (Hunt-Crossley)
    # Clearance gap
    gap_nd = r_rel - cp.pilot_clr
    
    # Strict C¹-continuous quadratic Hermite penalty.
    # Old cubic: (x+ε)³/(4ε²) has f'(ε) = 3/4 ≠ 1 (derivative jump!)
    # New quadratic: (x+ε)²/(4ε) gives f'(ε) = 1 (exactly matches linear branch)
    # This eliminates Jacobian discontinuity that caused FBDF step-size collapse.
    # eps_c_nd sourced from Config (default 1e-4 preserves legacy behavior).
    eps_c_nd = cp.eps_pilot
    smooth_pen(x) = x > eps_c_nd ? x : (x < -eps_c_nd ? zero(x) : (x + eps_c_nd)^2 / (4 * eps_c_nd))
    pen_nd = smooth_pen(gap_nd)
    
    # No C0 truncation, let mathematics smoothly approach zero phantom force    
    # Normal unit vector from race to cage
    # Use smooth Euclidean norm to avoid Jacobian degeneracy at r_rel=0
    # Old: ny = dy / (r_rel + 1e-12) → ∂ny/∂dy = 1/1e-12 = 1e12 at origin
    # New: ny = dy / sqrt(r_rel² + eps²) → ∂ny/∂dy = 1/eps = 1e4 at origin (manageable)
    r_safe = sqrt(r_rel^2 + 1e-8)   # eps² = 1e-8 → eps ≈ 1e-4 nondim ≈ 100nm
    ny = dy / r_safe
    nz = dz / r_safe
    hotspot_angle = _pilot_hotspot_angle(ctx, cp.pilot_is_inner)
    if hotspot_angle !== nothing
        blend = clamp(_env_float("OPENTBEAD_PILOT_HOTSPOT_BLEND", 1.0), 0.0, 1.0)
        ny_hot = cos(hotspot_angle)
        nz_hot = sin(hotspot_angle)
        ny_mix = (1.0 - blend) * ny + blend * ny_hot
        nz_mix = (1.0 - blend) * nz + blend * nz_hot
        n_mix = sqrt(ny_mix^2 + nz_mix^2 + 1e-12)
        ny = ny_mix / n_mix
        nz = nz_mix / n_mix
    end
    
    # 3. Full 3D Kinematics for Contact Points
    R_pilot_nd = cp.pilot_is_inner ? p.geom.D_i / 2.0 : p.geom.D_o / 2.0
    
    if cp.pilot_is_inner
        ry_cg = -R_pilot_nd * ny
        rz_cg = -R_pilot_nd * nz
        # Both bodies share the exact same spatial contact point.
        # r_ir MUST equal r_cg to satisfy N3L Torque balance (M_c + M_r = 0).
        ry_ir = -R_pilot_nd * ny
        rz_ir = -R_pilot_nd * nz
    else
        ry_cg = R_pilot_nd * ny
        rz_cg = R_pilot_nd * nz
        ry_ir = R_pilot_nd * ny
        rz_ir = R_pilot_nd * nz
    end
    
    # Velocity of cage contact point: v_c = v_cm + omega_c x r_cg
    vcx_con_pt = vx_c + omega_cy * rz_cg - omega_cz * ry_cg
    vcy_con_pt = vy_c + omega_cz * rx_c - omega_cx * rz_cg
    vcz_con_pt = vz_c + omega_cx * ry_cg - omega_cy * rx_c
    
    # Velocity of Race contact point
    virx_con_pt = vx_ir + omega_iry * rz_ir - omega_irz * ry_ir
    viry_con_pt = vy_ir + omega_irz * rx_ir - omega_irx * rz_ir
    virz_con_pt = vz_ir + omega_irx * ry_ir - omega_iry * rx_ir
    
    # Relative velocity
    vx_rel = vcx_con_pt - virx_con_pt
    vy_rel = vcy_con_pt - viry_con_pt
    vz_rel = vcz_con_pt - virz_con_pt
    
    # Normal piercing velocity: v_pen = v_rel . n
    v_pen_nd = vy_rel * ny + vz_rel * nz
    
    # Normal stiffness force F_k = k * pen^1.5
    F_normal_nd = cp.k_pilot * pen_nd^1.5
    
    # Damping force F_d = F_n * chi * v_pen
    F_damping_nd = F_normal_nd * (cp.chi_hc * s.V) * v_pen_nd
    
    # smooth_max_zero instead of hard max (see ball_kernel.jl).
    eps_F_pl = typeof(F_normal_nd)(1e-5)
    F_total_nd = hunt_crossley_total_force(F_normal_nd, F_damping_nd, v_pen_nd, eps_F_pl)
    pilot_gain = _pilot_force_evolution_gain(ctx)
    F_normal_nd *= pilot_gain
    F_total_nd *= pilot_gain

    # 4. Friction Force
    # Slide vector is relative velocity minus normal component
    v_slide_x = vx_rel
    v_slide_y = vy_rel - v_pen_nd * ny
    v_slide_z = vz_rel - v_pen_nd * nz
    
    v_slide_mag = hypot(v_slide_x, hypot(v_slide_y, v_slide_z))

    # C^∞ Karnopp-style regularization.
    # Replaces mu_eff · v_i / (|v|+1e-12) whose 2nd derivative spiked to ~1e24.
    # The new ratio tanh(|v|·k)/sqrt(v²+v_reg²) is analytic and gives:
    #   |v|≪v_reg   : linear viscous  (slope = mu_pilot·k/v_reg)
    #   |v|≫v_reg   : Coulomb          (|F_fric| = mu_pilot·F_N)
    # Scales aligned with traction v_ref = 3e-4 (sweep-validated sweet spot).
    v_reg_pl = typeof(F_normal_nd)(3e-4)
    k_tanh   = typeof(F_normal_nd)(1.0 / 3e-4)
    mu_factor = cp.mu_pilot * tanh(v_slide_mag * k_tanh) / sqrt(v_slide_mag^2 + v_reg_pl^2)
    F_fric_mag = mu_factor * F_total_nd * v_slide_mag  # retained for heat accounting below

    F_fric_x = -mu_factor * F_total_nd * v_slide_x
    F_fric_y = -mu_factor * F_total_nd * v_slide_y
    F_fric_z = -mu_factor * F_total_nd * v_slide_z
    
    # 5. Consolidate Force and Moment (on Cage)
    # Normal force direction: always strictly restoring towards center (-n)
    sign_normal = -1.0
    F_c_x = F_fric_x
    F_c_y = sign_normal * F_total_nd * ny + F_fric_y
    F_c_z = sign_normal * F_total_nd * nz + F_fric_z

    # Low-order cage-guide oil-film shear, kept separate from dry pilot
    # contact so benchmark calibration can enable it without altering legacy
    # dry-contact cases.
    P_guide_oil = zero(F_total_nd)
    if p.lub.cage_oil_multiplier > 0.0
        h_guide_dim = max(cp.pilot_clr * s.L, 1e-9)
        R_guide_dim = max(R_pilot_nd * s.L, 1e-9)
        L_guide_dim = max(cp.L_pilot_nd * s.L, 1e-9)
        c_guide_dim = p.lub.cage_oil_multiplier * p.lub.mu_oil *
                      (2.0 * pi * R_guide_dim * L_guide_dim) / h_guide_dim
        c_guide_nd = c_guide_dim * s.V / s.Q

        F_oil_x = -c_guide_nd * v_slide_x
        F_oil_y = -c_guide_nd * v_slide_y
        F_oil_z = -c_guide_nd * v_slide_z
        F_c_x += F_oil_x
        F_c_y += F_oil_y
        F_c_z += F_oil_z
        P_guide_oil = c_guide_nd * (v_slide_x^2 + v_slide_y^2 + v_slide_z^2)
    end
    
    # Moments on cage: M_c = r_cg x F_c
    M_c_x = ry_cg * F_c_z - rz_cg * F_c_y
    M_c_y = rz_cg * F_c_x - rx_c * F_c_z
    M_c_z = rx_c * F_c_y - ry_cg * F_c_x
    
    # 1st Law of Thermodynamics (Energy Conservation).
    # Elastic spring force (F_normal_nd) is conservative and must NOT be converted to heat.
    # [闭环核查 Fix1] Hunt-Crossley 阻尼耗散功率使用解析非负公式。
    # 旧公式 (F_total - F_normal)*v_pen 在 smooth_max_zero 截断 F_total 时会产生负值，
    # 导致引导面注入 +1.33W 的虚假机械能。
    # 新公式 P_damp = F_normal * chi * v_pen² ≡ c·v² ≥ 0，是 Hunt-Crossley 耗散函数
    # 的解析等价形式，无需截断即可保证非负。
    P_damp_pen = hunt_crossley_dissipated_power(F_total_nd, F_normal_nd, v_pen_nd)
    P_diss = P_damp_pen + F_fric_mag * v_slide_mag + P_guide_oil
    
    # Reaction on Race (Newton's 3rd Law)
    F_r_x = -F_c_x
    F_r_y = -F_c_y
    F_r_z = -F_c_z
    
    # Race reaction moments: M_race = r_ir x F_r
    M_r_x = ry_ir * F_r_z - rz_ir * F_r_y
    M_r_y = rz_ir * F_r_x - rx_ir * F_r_z
    M_r_z = rx_ir * F_r_y - ry_ir * F_r_x

    # [实锤四修复] Pilot Land Angular Stiffness (Dynamic Restoring Moment)
    # 单点接触的力臂为零，无法提供抗倾覆力矩。
    # 真实引导面具有物理宽度 L_pilot，边缘卡住时产生等效 Winkler 基础角刚度:
    # k_eff = dF/dδ = 1.5 * k * δ^0.5, K_tilt = k_eff * L²/12
    # pen_nd > 0 时才有接触，游隙内悬浮时 K_tilt = 0（无幽灵扭簧）
    k_eff_dynamic = 1.5 * cp.k_pilot * sqrt(pen_nd)
    K_tilt = k_eff_dynamic * (cp.L_pilot_nd^2 / 12.0)
    
    if cp.pilot_is_inner
        gam_rel_y = gam_cy - gam_iry
        gam_rel_z = gam_cz - gam_irz
        omega_rel_y = omega_cy - omega_iry
        omega_rel_z = omega_cz - omega_irz
    else
        gam_rel_y = gam_cy
        gam_rel_z = gam_cz
        omega_rel_y = omega_cy
        omega_rel_z = omega_cz
    end

    # Dynamic angular damping and restoring moments
    # [终极物理修复] Hunt-Crossley 扭转阻尼严格积分应正比于接触力 F_total_nd，绝非角刚度 K_tilt！
    M_damp_y = (F_total_nd * cp.L_pilot_nd^2 / 12.0) * (cp.chi_hc * s.V) * omega_rel_y
    M_damp_z = (F_total_nd * cp.L_pilot_nd^2 / 12.0) * (cp.chi_hc * s.V) * omega_rel_z

    M_restore_y = -K_tilt * gam_rel_y - M_damp_y
    M_restore_z = -K_tilt * gam_rel_z - M_damp_z

    M_c_y += M_restore_y
    M_c_z += M_restore_z

    # Angular damping dissipation heat
    # Removed redundant smooth_max_zero
    P_diss += M_damp_y * omega_rel_y + M_damp_z * omega_rel_z

    # N3L reaction on race
    M_r_y -= M_restore_y
    M_r_z -= M_restore_z
    
    # SVector: stack-allocated (heap Vectors here cost 2 allocations per RHS call)
    dF_cg = SVector(F_c_x, F_c_y, F_c_z, M_c_x, M_c_y, M_c_z)
    dF_race = SVector(F_r_x, F_r_y, F_r_z, M_r_x, M_r_y, M_r_z)

    return (dF_cg, dF_race, P_diss)
end

# Hot-loop accessors: plain Ref reads, zero allocation. ENV is parsed once
# in refresh_runtime_flags!() (see OpenTBEAD.jl __init__).
@inline pilot_dual_guide_enabled()        = PILOT_DUAL_GUIDE[]
@inline pilot_distributed_guide_enabled() = PILOT_DISTRIBUTED_GUIDE[]
@inline pilot_distributed_patch_enabled() = PILOT_DISTRIBUTED_PATCH[]
@inline pilot_patch_history_enabled()     = PILOT_PATCH_HISTORY[]
@inline pilot_force_evolution_enabled()   = PILOT_FORCE_EVOLUTION[]
@inline pilot_hotspot_history_enabled()   = !isempty(PILOT_HOTSPOT_HISTORY_PATH[])

function _load_pilot_hotspot_history(path::String)
    cached_path, cached_t, cached_cols = PILOT_HOTSPOT_HISTORY_CACHE[]
    cached_path == path && return cached_t, cached_cols
    lines = collect(eachline(path))
    isempty(lines) && error("Empty hotspot history CSV: $path")
    header = split(lines[1], ',')
    idx = Dict(strip(name) => i for (i, name) in enumerate(header))
    haskey(idx, "time_s") || error("Hotspot history CSV missing time_s: $path")
    names = [strip(name) for name in header if occursin("theta", lowercase(strip(name)))]
    isempty(names) && error("Hotspot history CSV has no theta columns: $path")
    times = Float64[]
    cols = Dict(name => Float64[] for name in names)
    for line in lines[2:end]
        parts = split(line, ',')
        length(parts) >= idx["time_s"] || continue
        t = tryparse(Float64, strip(parts[idx["time_s"]]))
        t === nothing && continue
        push!(times, t)
        for name in names
            value = NaN
            if haskey(idx, name) && length(parts) >= idx[name]
                parsed = tryparse(Float64, strip(parts[idx[name]]))
                parsed !== nothing && (value = parsed)
            end
            push!(cols[name], value)
        end
    end
    PILOT_HOTSPOT_HISTORY_CACHE[] = (path, times, cols)
    return times, cols
end

function _interp_angle_history(times::Vector{Float64}, values::Vector{Float64}, t::Float64)
    isempty(times) && return nothing
    valid = findall(isfinite, values)
    isempty(valid) && return nothing
    t <= times[valid[1]] && return values[valid[1]]
    t >= times[valid[end]] && return values[valid[end]]
    hi = searchsortedfirst(times, t)
    hi = clamp(hi, 2, length(times))
    lo = hi - 1
    while lo > 1 && !isfinite(values[lo])
        lo -= 1
    end
    while hi < length(values) && !isfinite(values[hi])
        hi += 1
    end
    (!isfinite(values[lo]) || !isfinite(values[hi])) && return nothing
    dt = max(times[hi] - times[lo], eps(Float64))
    a = clamp((t - times[lo]) / dt, 0.0, 1.0)
    v0 = values[lo]
    dv = atan(sin(values[hi] - v0), cos(values[hi] - v0))
    return v0 + a * dv
end

function _pilot_hotspot_angle(ctx::KinematicContext, pilot_is_inner::Bool)
    path = PILOT_HOTSPOT_HISTORY_PATH[]
    isempty(path) && return nothing
    isfile(path) || error("OPENTBEAD_PILOT_HOTSPOT_HISTORY_CSV not found: $path")
    default_col = pilot_is_inner ? "cage_guide_inner_max_theta_rad" : "cage_guide_outer_max_theta_rad"
    col = strip(get(ENV, "OPENTBEAD_PILOT_HOTSPOT_COLUMN", default_col))
    times, cols = _load_pilot_hotspot_history(String(path))
    haskey(cols, col) || error("Hotspot history CSV missing column $col")
    angle = _interp_angle_history(times, cols[col], ctx.t * ctx.p.scale.T)
    angle === nothing && return nothing
    offset_deg = _env_float("OPENTBEAD_PILOT_HOTSPOT_OFFSET_DEG", 0.0)
    return angle + offset_deg * pi / 180.0
end

function _pilot_force_evolution_gain(ctx::KinematicContext)
    pilot_force_evolution_enabled() || return 1.0
    min_gain = clamp(_env_float("OPENTBEAD_PILOT_FORCE_EVOLUTION_MIN", 0.1), 0.0, 1.0)
    t0 = _env_float("OPENTBEAD_PILOT_FORCE_EVOLUTION_START_S", 0.0)
    t1 = _env_float("OPENTBEAD_PILOT_FORCE_EVOLUTION_END_S", 0.88)
    power = max(_env_float("OPENTBEAD_PILOT_FORCE_EVOLUTION_POWER", 2.0), 0.1)
    t_dim = ctx.t * ctx.p.scale.T
    denom = max(t1 - t0, eps(Float64))
    s = clamp((t_dim - t0) / denom, 0.0, 1.0)
    smooth = s^3 * (10.0 + s * (-15.0 + 6.0 * s))
    return min_gain + (1.0 - min_gain) * smooth^power
end

function _env_int(name, default)
    value = tryparse(Int, get(ENV, name, ""))
    return value === nothing ? default : max(value, 1)
end

function _env_float(name, default)
    value = tryparse(Float64, get(ENV, name, ""))
    return value === nothing ? default : value
end

function _with_pilot_side(p::ODEParams, pilot_is_inner::Bool)
    cp = p.cage
    cp_side = CageParams(
        cp.pocket_clr,
        cp.k_pocket,
        cp.mu_pocket,
        cp.k_pilot,
        cp.mu_pilot,
        cp.pilot_clr,
        pilot_is_inner,
        cp.cage_ir,
        cp.cage_or,
        cp.cage_web,
        cp.c_cage,
        cp.x_pilot_nd,
        cp.L_pilot_nd,
        cp.chi_hc,
        cp.eps_pocket,
        cp.eps_pilot,
    )
    return ODEParams(
        p.geom,
        p.mass,
        p.hertz,
        p.lub,
        p.trac,
        p.damp,
        cp_side,
        p.load,
        p.scale,
        p.thermal,
        p.defect,
    )
end

function compute_cage_pilot_forces_for_side(u, p::ODEParams, ctx::KinematicContext, pilot_is_inner::Bool)
    p_side = p.cage.pilot_is_inner == pilot_is_inner ? p : _with_pilot_side(p, pilot_is_inner)
    return compute_cage_pilot_forces(u, p_side, ctx)
end

function compute_cage_pilot_forces_distributed_for_side(u, p::ODEParams, ctx::KinematicContext, pilot_is_inner::Bool; pocket_force_y=nothing, pocket_force_z=nothing, guide_patch_y=nothing, guide_patch_z=nothing, guide_patch_activity=nothing)
    p_side = p.cage.pilot_is_inner == pilot_is_inner ? p : _with_pilot_side(p, pilot_is_inner)
    cp = p_side.cage
    s = p_side.scale

    ntheta = _env_int("OPENTBEAD_DISTRIBUTED_PILOT_NTHETA", 24)
    nx = _env_int("OPENTBEAD_DISTRIBUTED_PILOT_NX", 3)
    stiffness_scale = _env_float("OPENTBEAD_DISTRIBUTED_PILOT_STIFFNESS_SCALE", 1.0)
    patch_enabled = pilot_distributed_patch_enabled()
    dtheta = 2.0 * pi / ntheta
    patch_half_width = clamp(_env_float("OPENTBEAD_DISTRIBUTED_PILOT_PATCH_HALF_WIDTH_DEG", 35.0) * pi / 180.0, 0.25 * dtheta, pi)
    patch_offset = _env_float("OPENTBEAD_DISTRIBUTED_PILOT_PATCH_OFFSET_DEG", 0.0) * pi / 180.0
    patch_velocity_lead = _env_float("OPENTBEAD_DISTRIBUTED_PILOT_PATCH_VELOCITY_LEAD_S", 0.0) / s.T
    patch_pocket_blend = clamp(_env_float("OPENTBEAD_DISTRIBUTED_PILOT_PATCH_POCKET_BLEND", 0.0), 0.0, 1.0)
    nonpatch_weight = stiffness_scale / (ntheta * nx)

    x_c, y_c, z_c = u.cage.pos.x, u.cage.pos.y, u.cage.pos.z
    vx_c, vy_c, vz_c = u.cage.vel.vx, u.cage.vel.vy, u.cage.vel.vz
    gam_cy, gam_cz = u.cage.pos.vgam_y, u.cage.pos.vgam_z
    omega_cx = u.cage.vel.theta_dot_cage
    omega_cy = u.cage.vel.vgam_y_dot
    omega_cz = u.cage.vel.vgam_z_dot

    if pilot_is_inner
        x_r, y_r, z_r = u.ir.pos.x, u.ir.pos.y, u.ir.pos.z
        vx_r, vy_r, vz_r = u.ir.vel.vx, u.ir.vel.vy, u.ir.vel.vz
        gam_ry, gam_rz = u.ir.pos.vgam_y, u.ir.pos.vgam_z
        omega_rx, omega_ry, omega_rz = ctx.omega_ir, u.ir.vel.vgam_y_dot, u.ir.vel.vgam_z_dot
    else
        x_r, y_r, z_r = zero(x_c), zero(y_c), zero(z_c)
        vx_r, vy_r, vz_r = zero(vx_c), zero(vy_c), zero(vz_c)
        gam_ry, gam_rz = zero(gam_cy), zero(gam_cz)
        omega_rx, omega_ry, omega_rz = ctx.omega_or, zero(omega_cy), zero(omega_cz)
    end

    R_pilot_nd = pilot_is_inner ? p_side.geom.D_i / 2.0 : p_side.geom.D_o / 2.0
    radial_sign = pilot_is_inner ? -1.0 : 1.0
    eps_c_nd = cp.eps_pilot
    smooth_pen(x) = x > eps_c_nd ? x : (x < -eps_c_nd ? zero(x) : (x + eps_c_nd)^2 / (4 * eps_c_nd))

    F_c_x = zero(x_c); F_c_y = zero(x_c); F_c_z = zero(x_c)
    M_c_x = zero(x_c); M_c_y = zero(x_c); M_c_z = zero(x_c)
    F_r_x = zero(x_c); F_r_y = zero(x_c); F_r_z = zero(x_c)
    M_r_x = zero(x_c); M_r_y = zero(x_c); M_r_z = zero(x_c)
    P_diss = zero(x_c)

    for ix in 1:nx
        axial_frac = nx == 1 ? 0.0 : -0.5 + (ix - 1) / (nx - 1)
        x_pilot = cp.x_pilot_nd + axial_frac * cp.L_pilot_nd
        rx_c = x_pilot - x_c
        rx_r = pilot_is_inner ? x_pilot - x_r : x_pilot

        y_con_c = y_c + rx_c * gam_cz
        z_con_c = z_c - rx_c * gam_cy
        y_con_r = y_r + rx_r * gam_rz
        z_con_r = z_r - rx_r * gam_ry
        dy = y_con_c - y_con_r
        dz = z_con_c - z_con_r
        vy_con_c = vy_c + rx_c * omega_cz - vx_c * gam_cz
        vz_con_c = vz_c - rx_c * omega_cy + vx_c * gam_cy
        vy_con_r = vy_r + rx_r * omega_rz - vx_r * gam_rz
        vz_con_r = vz_r - rx_r * omega_ry + vx_r * gam_ry
        dy_rate = vy_con_c - vy_con_r
        dz_rate = vz_con_c - vz_con_r
        center_y = dy + patch_velocity_lead * dy_rate
        center_z = dz + patch_velocity_lead * dz_rate
        if patch_pocket_blend > 0.0 && pocket_force_y !== nothing && pocket_force_z !== nothing
            fmag = sqrt(pocket_force_y^2 + pocket_force_z^2)
            emag = sqrt(center_y^2 + center_z^2)
            if fmag > eps(Float64) && emag > eps(Float64)
                center_y = (1.0 - patch_pocket_blend) * center_y / emag + patch_pocket_blend * pocket_force_y / fmag
                center_z = (1.0 - patch_pocket_blend) * center_z / emag + patch_pocket_blend * pocket_force_z / fmag
            end
        end
        if pilot_patch_history_enabled() && guide_patch_y !== nothing && guide_patch_z !== nothing && guide_patch_activity !== nothing
            hmag = sqrt(guide_patch_y^2 + guide_patch_z^2)
            cmag = sqrt(center_y^2 + center_z^2)
            if hmag > eps(Float64) && cmag > eps(Float64)
                a_hist = clamp(guide_patch_activity, 0.0, 1.0)
                center_y = (1.0 - a_hist) * center_y / cmag + a_hist * guide_patch_y / hmag
                center_z = (1.0 - a_hist) * center_z / cmag + a_hist * guide_patch_z / hmag
            end
        end
        patch_center = atan(center_z, center_y) + patch_offset

        for itheta in 1:ntheta
            phi = 2.0 * pi * (itheta - 0.5) / ntheta
            theta_weight = nonpatch_weight
            if patch_enabled
                dphi = atan(sin(phi - patch_center), cos(phi - patch_center))
                overlap = max(0.0, min(dphi + 0.5 * dtheta, patch_half_width) - max(dphi - 0.5 * dtheta, -patch_half_width))
                overlap <= 0.0 && continue
                theta_weight = stiffness_scale * overlap / (2.0 * patch_half_width * nx)
            end
            ny = cos(phi)
            nz = sin(phi)
            pen_nd = smooth_pen(dy * ny + dz * nz - cp.pilot_clr)
            pen_nd <= 0.0 && continue

            ry_cg = radial_sign * R_pilot_nd * ny
            rz_cg = radial_sign * R_pilot_nd * nz
            ry_race = radial_sign * R_pilot_nd * ny
            rz_race = radial_sign * R_pilot_nd * nz

            vcx = vx_c + omega_cy * rz_cg - omega_cz * ry_cg
            vcy = vy_c + omega_cz * rx_c - omega_cx * rz_cg
            vcz = vz_c + omega_cx * ry_cg - omega_cy * rx_c

            vrx = vx_r + omega_ry * rz_race - omega_rz * ry_race
            vry = vy_r + omega_rz * rx_r - omega_rx * rz_race
            vrz = vz_r + omega_rx * ry_race - omega_ry * rx_r

            vx_rel = vcx - vrx
            vy_rel = vcy - vry
            vz_rel = vcz - vrz
            v_pen_nd = vy_rel * ny + vz_rel * nz

            F_normal_nd = theta_weight * cp.k_pilot * pen_nd^1.5
            F_damping_nd = F_normal_nd * (cp.chi_hc * s.V) * v_pen_nd
            F_total_nd = hunt_crossley_total_force(F_normal_nd, F_damping_nd, v_pen_nd, typeof(F_normal_nd)(1e-5))

            v_slide_x = vx_rel
            v_slide_y = vy_rel - v_pen_nd * ny
            v_slide_z = vz_rel - v_pen_nd * nz
            v_slide_mag = hypot(v_slide_x, hypot(v_slide_y, v_slide_z))
            v_reg_pl = typeof(F_normal_nd)(3e-4)
            k_tanh = typeof(F_normal_nd)(1.0 / 3e-4)
            mu_factor = cp.mu_pilot * tanh(v_slide_mag * k_tanh) / sqrt(v_slide_mag^2 + v_reg_pl^2)

            fx = -mu_factor * F_total_nd * v_slide_x
            fy = -F_total_nd * ny - mu_factor * F_total_nd * v_slide_y
            fz = -F_total_nd * nz - mu_factor * F_total_nd * v_slide_z

            F_c_x += fx; F_c_y += fy; F_c_z += fz
            M_c_x += ry_cg * fz - rz_cg * fy
            M_c_y += rz_cg * fx - rx_c * fz
            M_c_z += rx_c * fy - ry_cg * fx

            frx = -fx; fry = -fy; frz = -fz
            F_r_x += frx; F_r_y += fry; F_r_z += frz
            M_r_x += ry_race * frz - rz_race * fry
            M_r_y += rz_race * frx - rx_r * frz
            M_r_z += rx_r * fry - ry_race * frx

            P_diss += hunt_crossley_dissipated_power(F_total_nd, F_normal_nd, v_pen_nd)
            P_diss += mu_factor * F_total_nd * v_slide_mag^2
        end
    end

    dF_cg = SVector(F_c_x, F_c_y, F_c_z, M_c_x, M_c_y, M_c_z)
    dF_race = SVector(F_r_x, F_r_y, F_r_z, M_r_x, M_r_y, M_r_z)
    return (dF_cg, dF_race, P_diss)
end
