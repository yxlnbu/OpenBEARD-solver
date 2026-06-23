# =====================================================================
# Scales/nondim.jl — Non-dimensionalization scales (Gupta Ch. 6)
# # Port of nondim.py::Scales + all conversion functions.
# =====================================================================

"""
    Scales — characteristic scales for non-dimensionalization.

Q0 = Y_inner * L0^(3/2)  (force scale from inner Hertz stiffness)
L0 = r_ball             (length scale)
T0 = sqrt(m_ball / Y_inner) * L0^(-1/4)  (time scale)
"""
struct Scales
    Q::Float64    # force [N]
    L::Float64    # length [m]
    T::Float64    # time [s]
    V::Float64    # velocity [m/s]
    W::Float64    # angular velocity [rad/s]
    K::Float64    # stiffness [N/m^{3/2}]
    I::Float64    # moment of inertia [kg·m²]
    M::Float64    # moment [N·m]
end

"""
    Scales(geom, hertz_inner) → Scales

Create non-dimensional scales from bearing geometry + inner Hertz contact.
"""
function Scales(geom::BearingGeometry, hertz_inner::HertzContact)
    L = r_ball(geom)                    # length scale = ball radius
    Y = hertz_inner.Upsilon
    m = ball_mass(geom)

    Q = Y * L^1.5                       # force scale
    T = sqrt(m / (Y * sqrt(L)))          # time scale: sqrt(m/(Y*L^{1/2})) = sqrt(m/Y)*L^{-1/4}
    V = L / T                           # velocity scale
    W = 1.0 / T                         # angular velocity scale
    K = Y                               # stiffness scale
    I_scale = m * L^2                   # inertia scale
    M_scale = Q * L                     # moment scale

    Scales(Q, L, T, V, W, K, I_scale, M_scale)
end

# ── Non-dimensionalize ────────────────────────────────────────────────

@inline nondim_force(s::Scales, F) = F / s.Q
@inline nondim_length(s::Scales, x) = x / s.L
@inline nondim_time(s::Scales, t) = t / s.T
@inline nondim_vel(s::Scales, v) = v / s.V
@inline nondim_angvel(s::Scales, omega) = omega / s.W
@inline nondim_moment(s::Scales, M) = M / s.M
@inline nondim_inertia(s::Scales, I) = I / s.I
@inline nondim_stiff(s::Scales, K) = K / s.K
@inline nondim_mass(s::Scales, m) = m * s.L / (s.Q * s.T^2)

# ── Dimensionalize ────────────────────────────────────────────────────

@inline dim_force(s::Scales, F_star) = F_star * s.Q
@inline dim_length(s::Scales, x_star) = x_star * s.L
@inline dim_time(s::Scales, t_star) = t_star * s.T
@inline dim_vel(s::Scales, v_star) = v_star * s.V
@inline dim_angvel(s::Scales, omega_star) = omega_star * s.W
@inline dim_moment(s::Scales, M_star) = M_star * s.M
@inline dim_inertia(s::Scales, I_star) = I_star * s.I

# ── State vector conversion ──────────────────────────────────────────

"""
    nondim_state(u_dim, scales, n_balls) → u_star

Convert full dimensional ComponentArray state vector to non-dimensional form.
Uses semantic property access — completely immune to state layout changes.
"""
function nondim_state(u_dim::AbstractVector{Float64}, scales::Scales, n_balls::Int)
    u_star = copy(u_dim)
    s = scales

    # ── Inner race position (lengths → nondim, angles pass through) ──
    u_star.ir.pos.x /= s.L
    u_star.ir.pos.y /= s.L
    u_star.ir.pos.z /= s.L
    # vgam_y, vgam_z are angles — already dimensionless

    # ── Inner race velocity (linear → V, angular → W) ──
    try
        u_star.ir.vel.vx /= s.V
    catch e
        println("DEBUG: ir.vel = ", u_star.ir.vel)
        println("DEBUG: ComponentArrays error: ", e)
        rethrow(e)
    end
    u_star.ir.vel.vy /= s.V
    u_star.ir.vel.vz /= s.V
    u_star.ir.vel.vgam_y_dot /= s.W
    u_star.ir.vel.vgam_z_dot /= s.W

    # ── Ball states ──
    for j in 1:n_balls
        # Position: x, r are lengths; theta and quaternion are dimensionless
        u_star.ball[j].pos.x /= s.L
        u_star.ball[j].pos.r /= s.L
        # theta, q0-q3 are dimensionless — pass through

        # Velocity: vx, vr are linear; theta_dot, omega_x, omega_y, omega_z are angular
        u_star.ball[j].vel.vx /= s.V
        u_star.ball[j].vel.vr /= s.V
        u_star.ball[j].vel.theta_dot /= s.W
        u_star.ball[j].vel.omega_x /= s.W
        u_star.ball[j].vel.omega_y /= s.W
        u_star.ball[j].vel.omega_z /= s.W
    end

    # ── Cage position (lengths → nondim, angles pass through) ──
    u_star.cage.pos.x /= s.L
    u_star.cage.pos.y /= s.L
    u_star.cage.pos.z /= s.L
    # theta, vgam_y, vgam_z are angles — already dimensionless

    # ── Cage velocity ──
    u_star.cage.vel.vx /= s.V
    u_star.cage.vel.vy /= s.V
    u_star.cage.vel.vz /= s.V
    u_star.cage.vel.theta_dot_cage /= s.W
    u_star.cage.vel.vgam_y_dot /= s.W
    u_star.cage.vel.vgam_z_dot /= s.W

    # ── Thermal & heat accumulator: pass through unchanged ──
    # Temperatures [K] are dimensional, heat accumulators are nondim energy

    return u_star
end
