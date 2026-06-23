# =====================================================================
# Physics/thermal_conductance.jl — Physics-based thermal conductances
# # Correlations for the 6-node LPTN:
# G_film        — EHL oil-film conduction (race ↔ ball)
# G_ball_conv   — Ball-oil convection (Ranz-Marshall)
# G_conduction  — Conduction through solid (race → shaft/housing)
# G_convection  — Surface natural/forced convection to ambient
# ΔT_flash      — Hertz contact flash temperature (Jaeger)
# =====================================================================

"""
    G_film(k_oil, a, b, h_film) → G [W/K]

EHL oil-film conduction between race and ball.
Heat flows through the thin oil film over the Hertz contact ellipse area.

  G = k_oil · π · a · b / h_film

where a, b are semi-axes of the Hertz contact ellipse [m]
and h_film is the minimum EHL film thickness [m].
"""
@inline function G_film(k_oil::Float64, a::Float64, b::Float64, h_film::Float64)
    return k_oil * π * a * b / max(h_film, 1e-9)
end

"""
    G_ball_conv(k_oil, d_ball, ω_ball, ν_oil, Pr, V_orbit=0.0) → G [W/K]

Ball-to-oil convection using Ranz-Marshall correlation for a sphere:

  Nu = 2 + 0.6 · Re^0.5 · Pr^(1/3)
  u_char = √((ω·d/2)² + V_orbit²)
  Re = u_char · d_ball / ν

`ω_ball` is the ball's total angular velocity [rad/s].
`V_orbit` is the ball's orbital velocity [m/s] (default 0.0).
The wetted area is assumed to be the full sphere: A = π·d².
"""
@inline function G_ball_conv(k_oil::Float64, d_ball::Float64,
                              ω_ball::Float64, ν_oil::Float64, Pr::Float64, V_orbit::Float64=0.0)
    u_char = hypot(abs(ω_ball) * d_ball / 2.0, V_orbit)
    Re = u_char * d_ball / max(ν_oil, 1e-12)
    Re = min(Re, 1e8)  # clamp to prevent overflow
    Nu = 2.0 + 0.6 * sqrt(Re) * cbrt(Pr)
    h_conv = Nu * k_oil / max(d_ball, 1e-9)
    A_ball = π * d_ball^2   # full sphere surface
    return h_conv * A_ball
end

"""
    G_conduction(k, A_cross, L_path) → G [W/K]

One-dimensional conduction through a solid annular or cylindrical path.

  G = k · A / L

k = thermal conductivity [W/(m·K)]
A_cross = cross-sectional area [m²]
L_path = conduction path length [m]
"""
@inline function G_conduction(k::Float64, A_cross::Float64, L_path::Float64)
    return k * A_cross / max(L_path, 1e-9)
end

"""
    G_convection(h, A_surface) → G [W/K]

Convective heat transfer from an exposed surface.

  G = h · A

h = convection coefficient [W/(m²·K)]
A_surface = exposed surface area [m²]
"""
@inline function G_convection(h::Float64, A_surface::Float64)
    return h * A_surface
end

"""
    flash_temperature(Q_fric, u_slide, a_hertz, k_solid, α_diff) → ΔT [K]

Jaeger moving heat source model for contact flash temperature rise.

  q_flux = Q_fric / (π·a²)                  (convert total power to flux)
  ΔT = q_flux·a / (k · √(π·Pe))             for Pe > 5
  ΔT = q_flux·a / (k · π)                   for Pe ≤ 5

where Pe = u_slide · a / (2 · α_diff) is the Peclet number.

# Arguments
- `Q_fric`: total friction power in the contact [W] (NOT flux)
- `u_slide`: sliding velocity [m/s]
- `a_hertz`: semi-major axis of contact [m]
- `k_solid`: thermal conductivity of race/ball [W/(m·K)]
- `α_diff`: thermal diffusivity = k/(ρ·c) [m²/s]

Returns ΔT in Kelvin.
"""
@inline function flash_temperature(Q_fric::Float64, u_slide::Float64,
                                    a_hertz::Float64, k_solid::Float64,
                                    α_diff::Float64)
    # Contact area (assume circular for simplicity: A ≈ π·a²)
    A_contact = π * a_hertz^2
    q_flux = abs(Q_fric) / max(A_contact, 1e-18)  # [W/m²]

    Pe = abs(u_slide) * a_hertz / (2.0 * max(α_diff, 1e-15))

    if Pe > 5.0
        # High-speed (moving source) regime
        ΔT = q_flux * a_hertz / (k_solid * sqrt(π * Pe))
    else
        # Low-speed (stationary source) regime
        ΔT = q_flux * a_hertz / (k_solid * π)
    end
    return ΔT
end

"""
    compute_thermal_conductances(geom, lub, mat, qs, th, h_inner, h_outer, ω_ir) → NamedTuple

Compute all physics-based thermal conductances for the 6-node LPTN.

Uses quasi-static solution for representative contact geometry.
`h_inner`, `h_outer` are `HertzContact` precomputed objects.
`ω_ir` is inner race angular velocity [rad/s].

Returns (G_ir_ball, G_or_ball, G_ball_oil, G_ir_shaft, G_or_hsg, G_shaft_amb, G_hsg_amb).
"""
function compute_thermal_conductances(geom, lub, mat, qs, th,
                                       h_inner, h_outer, ω_ir::Float64)
    Z = geom.n_balls
    d = geom.d          # ball diameter [m]
    d_m = geom.d_m      # pitch diameter [m]
    k_oil = lub.K_th    # oil thermal conductivity [W/(m·K)]
    k_steel = th.k_steel
    h_ambient = th.h_ambient
    ν_oil = lub.mu_0 / lub.rho_lub   # kinematic viscosity [m²/s]
    Pr = lub.mu_0 * lub.c_p / k_oil  # Prandtl number
    E_prime = composite_modulus(mat, mat)

    # Representative quantities from QS solution
    Q_avg_i = mean(qs.Q_inner)
    Q_avg_o = mean(qs.Q_outer)
    α_avg = deg2rad(mean(qs.alpha_inner))
    ω_ball_avg = mean(qs.omega_R)   # ball self-rotation [rad/s]
    ω_cage_avg = mean(qs.omega_m)
    V_orbit_avg = abs(ω_cage_avg) * d_m / 2.0

    # Dimensional contact ellipse semi-axes using hertz_ab
    a_i, b_i = hertz_ab(Q_avg_i, h_inner.a_star, h_inner.b_star, E_prime, h_inner.sum_rho)
    a_o, b_o = hertz_ab(Q_avg_o, h_outer.a_star, h_outer.b_star, E_prime, h_outer.sum_rho)
    a_i = clamp(a_i, 1e-6, 0.01)
    b_i = clamp(b_i, 1e-6, 0.01)
    a_o = clamp(a_o, 1e-6, 0.01)
    b_o = clamp(b_o, 1e-6, 0.01)

    # EHL film thickness — representative entrainment velocities
    v_ir_contact = abs(ω_ir - ω_cage_avg) * (d_m / 2 - d / 2 * cos(α_avg))
    v_or_contact = abs(0.0 - ω_cage_avg) * (d_m / 2 + d / 2 * cos(α_avg))
    v_ball_contact = abs(ω_ball_avg) * d / 2
    u_entrain_i = 0.5 * (v_ir_contact + v_ball_contact)
    u_entrain_o = 0.5 * (v_or_contact + v_ball_contact)

    R_x_i = 1.0 / (2.0 / d + 2.0 * cos(α_avg) / (d_m - d * cos(α_avg)))
    R_x_o = 1.0 / (2.0 / d - 2.0 * cos(α_avg) / (d_m + d * cos(α_avg)))

    κ_e_i = h_inner.a_star > 0 ? h_inner.a_star / h_inner.b_star : 1.0
    κ_e_o = h_outer.a_star > 0 ? h_outer.a_star / h_outer.b_star : 1.0

    h_film_i = film_thickness_2d_multigrid(u_entrain_i, Q_avg_i, E_prime, R_x_i, κ_e_i,
        lub.mu_0, lub.alpha_pv, k_oil, lub.beta_temp)
    h_film_o = film_thickness_2d_multigrid(u_entrain_o, Q_avg_o, E_prime, R_x_o, κ_e_o,
        lub.mu_0, lub.alpha_pv, k_oil, lub.beta_temp)
    h_film_i = max(h_film_i, 1e-8)
    h_film_o = max(h_film_o, 1e-8)

    # G_ir_ball and G_or_ball (EHL film conduction, summed over Z balls)
    G_ir_b = Z * G_film(k_oil, a_i, b_i, h_film_i)
    G_or_b = Z * G_film(k_oil, a_o, b_o, h_film_o)

    # G_ball_oil (ball-oil convection, summed over Z balls)
    G_b_oil = Z * G_ball_conv(k_oil, d, ω_ball_avg, ν_oil, Pr, V_orbit_avg)

    # Geometry auto-estimates
    d_shaft = isnan(th.d_shaft) ? d_m - 2.5 * d : th.d_shaft
    d_housing = isnan(th.d_housing) ? d_m + 3.0 * d : th.d_housing
    L_bearing = isnan(th.L_bearing) ? d * 1.2 : th.L_bearing

    # G_ir_shaft: radial conduction through inner race to shaft
    # Fourier Law for cylindrical steady-state conduction: G = 2pi kL / ln(r_out / r_in).
    r_shaft = max(d_shaft / 2, 0.001)
    r_race_i = max(d_m / 2.0, r_shaft + 1e-4)
    G_ir_sh = 2.0 * π * k_steel * max(L_bearing, 0.001) / log(r_race_i / r_shaft)

    # G_or_hsg: radial conduction through outer race to housing
    r_race_o = max(d_m / 2.0, 0.001)
    r_hsg = max(d_housing / 2, r_race_o + 1e-4)  # ensure r_out > r_in
    G_or_h = 2.0 * π * k_steel * max(L_bearing, 0.001) / log(r_hsg / r_race_o)

    # G_shaft_amb: shaft surface convection
    A_shaft_surface = π * d_shaft * L_bearing * 2.0
    G_sh_amb = G_convection(h_ambient, max(A_shaft_surface, 1e-6))

    # G_hsg_amb: housing surface convection
    A_hsg_surface = π * d_housing * L_bearing * 3.0
    G_hsg_amb_val = G_convection(h_ambient, max(A_hsg_surface, 1e-6))

    # Clamp all to reasonable range [0.1, 1e4] W/K
    clamp_G(G) = clamp(G, 0.1, 1e4)

    return (
        G_ir_ball   = clamp_G(G_ir_b),
        G_or_ball   = clamp_G(G_or_b),
        G_ball_oil  = clamp_G(G_b_oil),
        G_ir_shaft  = clamp_G(G_ir_sh),
        G_or_hsg    = clamp_G(G_or_h),
        G_shaft_amb = clamp_G(G_sh_amb),
        G_hsg_amb   = clamp_G(G_hsg_amb_val),
        h_film_i    = h_film_i,
        h_film_o    = h_film_o,
    )
end

