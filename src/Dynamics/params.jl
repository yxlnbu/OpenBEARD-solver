# =====================================================================
# Dynamics/params.jl — Structured parameter builder for the ODE kernel
# # Type definitions are in params_types.jl (included before Physics layer).
# This file contains only the build_params constructor function.
# =====================================================================

using Printf
using Statistics: mean

"""
    build_params(geom, mat, lub, trac, cage, config, scales, h_inner, h_outer) → ODEParams

Build structured parameter pack for the ODE kernel (all nondimensional).
"""
function build_params(geom::BearingGeometry, mat::MaterialParams,
    lub::LubricantParams, trac::TractionParams,
    cage::CageGeometry, config::SimulationConfig,
    scales::Scales,
    h_inner::HertzContact, h_outer::HertzContact;
    qs::Union{Nothing,QuasiStaticResult}=nothing,
    verbose::Bool=false)
    s = scales

    # ── Geometry ──
    α_f = alpha_free(geom)
    B_i = (geom.f_i - 0.5) * geom.d
    B_o = (geom.f_o - 0.5) * geom.d

    # IR raceway centrifugal expansion (opt-in): single source of truth is
    # centrifugal_ring_growth (Config/types.jl) — ADORE-QS-benchmark-validated
    # rotating-annulus solution. δr★ = cf_exp_coeff·(ω★)²; the growth at
    # ω = 1 rad/s IS the dimensional coefficient C [m·s²] since u ∝ ω².
    cf_exp_coeff = 0.0
    if config.centrifugal_expansion
        C_cf = centrifugal_ring_growth(geom, mat; omega_rad_s=1.0,
                                       k_shaft_stiff=config.thermal.k_shaft_stiff)
        cf_exp_coeff = C_cf / (s.T^2 * s.L)
    end

    # Inner-ring press-fit raceway growth (nondim). Combined with the centrifugal
    # term via a smooth maximum in the kernel (the fit is relieved at speed), so the
    # warm-start IC and the dynamic groove center stay consistent with the QS solver.
    u_fit_dim = press_fit_ring_growth(geom; interference=config.fit_inner,
                                      bore_diameter=config.fit_bore_diameter)

    geom_nd = GeomParams(
        nondim_length(s, geom.d),
        nondim_length(s, geom.d_m),
        geom.f_i, geom.f_o, α_f, geom.n_balls,
        nondim_length(s, D_i(geom)),
        nondim_length(s, D_o(geom)),
        nondim_length(s, (geom.f_i - 0.5) * geom.d),
        nondim_length(s, (geom.f_o - 0.5) * geom.d),
        nondim_length(s, B_i * sin(α_f)),
        nondim_length(s, -B_o * sin(α_f)),
        cf_exp_coeff,
        nondim_length(s, config.delta_r_thermal),
        nondim_length(s, u_fit_dim)
    )

    # ── Mass/Inertia ──
    mass_nd = MassParams(
        nondim_mass(s, ball_mass(geom)),
        nondim_inertia(s, ball_inertia(geom)),
        nondim_mass(s, inner_race_mass(geom)),
        nondim_inertia(s, inner_race_inertia_polar(geom)),
        nondim_inertia(s, inner_race_inertia_diametral(geom)),
        nondim_mass(s, cage.cage_mass),
        nondim_inertia(s, cage.cage_inertia_xx),
        nondim_inertia(s, cage.cage_inertia_yy)
    )

    # ── Hertz ──
    hertz_nd = HertzParams(
        composite_modulus(mat, mat) / (s.Q / s.L^2),
        nondim_stiffness(h_inner, s),
        nondim_stiffness(h_outer, s),
        h_inner.a_star, h_inner.b_star,
        h_outer.a_star, h_outer.b_star,
        h_inner.sum_rho * s.L,
        h_outer.sum_rho * s.L,
        h_inner.E2, h_outer.E2,
        config.integrator.eps_contact,
        0.0  # c_sq placeholder — computed below after K_hertz is known
    )

    # ── Lubricant ──
    churn = config.churning
    lub_nd = LubParams(
        lub.mu_0, lub.alpha_pv, lub.beta_temp, lub.Lambda_LSS,
        lub.T_0, lub.K_th, lub.rho_lub,
        effective_density(churn.rho_oil, churn.rho_air, churn.fill_fraction),
        churn.mu_oil, mat.effusivity, churn.drag_multiplier, churn.f_v_palmgren,
        churn.cage_oil_multiplier,
        lub.sigma_rms, lub.mu_boundary, lub.tau_0_eyring,
        lub.kthermal_film, lub.G_carreau, lub.n_carreau, lub.a_carreau
    )

    # ── Traction ──
    trac_nd = TractionCoeffs(trac.A, trac.B, trac.C, trac.D)

    # ── Per-mode damping ──
    ζ = config.zeta
    Z = geom.n_balls
    m_ball_dim = ball_mass(geom)
    m_ir_dim = inner_race_mass(geom)
    m_cage_dim = cage.cage_mass
    I_ball_dim = ball_inertia(geom)
    r_ball_dim = r_ball(geom)

    if qs !== nothing && any(qs.delta_inner .> 0)
        δ_avg = 0.5 * (mean(qs.delta_inner) + mean(qs.delta_outer))
    else
        δ_avg = 1e-6
    end
    K_hertz = 1.5 * h_inner.Upsilon * sqrt(max(δ_avg, 1e-8))

    c_ball_trans_dim = 2ζ * sqrt(K_hertz * m_ball_dim)
    c_ir_dim = 2ζ * sqrt(Z * K_hertz * m_ir_dim)
    K_cage_proxy = K_hertz * 0.01
    c_cage_dim = 2ζ * sqrt(K_cage_proxy * m_cage_dim)
    c_ball_orbit_dim = 2ζ * sqrt(K_cage_proxy * m_ball_dim)
    K_rot = K_hertz * r_ball_dim^2
    c_ball_spin_dim = 2ζ * sqrt(K_rot * I_ball_dim)
    c_tilt_dim = c_ir_dim * (geom.d_m / 2)^2 * 0.1

    nondim_force_damp(c) = c * s.V / s.Q
    nondim_moment_damp(c) = c * s.W / s.M

    # ── Contact-level squeeze-film damping (replaces absolute-velocity c_ball_t) ──
    # Physical basis: c_sq = 2·ζ·√(K_hertz·m_ball)
    # Applied to contact-normal squeeze velocity δ̇ at EACH contact (inner + outer).
    # With two contacts per ball, the effective damping ratio per ball ≈ 2·ζ_contact,
    # which provides comparable dissipation to the removed absolute-velocity damper.
    ζ_contact = ζ  # use full system damping ratio — 5% cap was too weak
    c_sq_dim = 2ζ_contact * sqrt(K_hertz * m_ball_dim)
    c_sq_nd = nondim_force_damp(c_sq_dim)

    # Overwrite c_sq in hertz_nd (struct is immutable, so rebuild)
    hertz_nd = HertzParams(
        hertz_nd.E_prime, hertz_nd.Y_i, hertz_nd.Y_o,
        hertz_nd.a_i, hertz_nd.b_i, hertz_nd.a_o, hertz_nd.b_o,
        hertz_nd.sr_i, hertz_nd.sr_o, hertz_nd.E2_i, hertz_nd.E2_o,
        hertz_nd.eps_contact, c_sq_nd
    )

    damp_nd = DampingCoeffs(
        nondim_force_damp(c_ball_trans_dim),
        nondim_force_damp(c_ball_orbit_dim),
        nondim_moment_damp(c_ball_spin_dim),
        nondim_force_damp(c_ir_dim),
        nondim_force_damp(c_cage_dim),
        nondim_moment_damp(c_tilt_dim)
    )

    if verbose
    @printf("\n=== Per-Mode Damping (ζ = %.2f) ===\n", ζ)
    @printf("  K_hertz = %.2e N/m  (δ_avg = %.2f µm)\n", K_hertz, δ_avg * 1e6)
    @printf("  c_sq (contact squeeze) = %.2f N·s/m  (c★ = %.6f, ζ_contact = %.3f)\n", c_sq_dim, c_sq_nd, ζ_contact)
    @printf("  c_ball_trans  = %.2f N·s/m  (c★ = %.6f)  [viscous bath drag — active in ball EOM]\n", c_ball_trans_dim, damp_nd.c_ball_trans)
    @printf("  c_ball_orbit  = %.2f N·s/m  (c★ = %.6f)  [LEGACY — NOT USED IN BALL EOM]\n", c_ball_orbit_dim, damp_nd.c_ball_orbit)
    @printf("  c_ball_spin   = %.4f N·m·s   (c★ = %.6f)  [LEGACY — NOT USED IN BALL EOM]\n", c_ball_spin_dim, damp_nd.c_ball_spin)
    @printf("  c_ir          = %.2f N·s/m  (c★ = %.6f)\n", c_ir_dim, damp_nd.c_ir)
    @printf("  c_cage        = %.2f N·s/m  (c★ = %.6f)\n", c_cage_dim, damp_nd.c_cage)
    @printf("  c_tilt        = %.2f N·s/m  (c★ = %.6f)\n", c_tilt_dim, damp_nd.c_tilt)
    end  # if verbose

    # ── Cage ──
    cage_nd = CageParams(
        nondim_length(s, cage.pocket_clearance),
        cage.stiffness_pocket / (s.Q / (s.L^1.5)),
        cage.mu_pocket,
        cage.stiffness_pilot / (s.Q / (s.L^1.5)),
        cage.mu_pilot,
        nondim_length(s, cage.pilot_clearance),
        cage.pilot_is_inner,
        nondim_length(s, cage.cage_inner_radius),
        nondim_length(s, cage.cage_outer_radius),
        nondim_length(s, churn.cage_web),
        cage.c_damping / (s.Q * s.T / s.L),
        0.0,   # x_pilot_nd: axial offset of pilot shoulder [nondim], default zero
        nondim_length(s, churn.cage_web * 0.3),  # L_pilot_nd: pilot land width ≈ 30% of cage web
        0.08,  # chi_hc: Hunt-Crossley damping coefficient [s/m]
        config.integrator.eps_cage_pocket,    # exposed to Config
        config.integrator.eps_cage_pilot      # exposed to Config
    )

    # ── Loads ──
    ω_ir_dim = config.inner_race_speed
    γ = geom.d * cos(α_f) / geom.d_m
    ω_cage_dim = 0.5 * ω_ir_dim * (1 - γ)

    # Gravity nondimensionalization: acceleration a★ = a·T²/L
    g_nd_fac = s.T^2 / s.L
    load_nd = LoadParams(
        nondim_angvel(s, config.inner_race_speed),
        nondim_angvel(s, config.outer_race_speed),
        nondim_angvel(s, ω_cage_dim),
        nondim_force(s, config.F_axial),
        nondim_force(s, config.F_radial),
        nondim_time(s, config.t_ramp_end),
        config.mu_spin, config.zeta,
        nondim_moment(s, config.M_y),
        nondim_moment(s, config.M_z),
        config.gravity[1] * g_nd_fac,
        config.gravity[2] * g_nd_fac,
        config.gravity[3] * g_nd_fac
    )

    # ── Scales ──
    scale_nd = ScaleFactors(s.V, s.W, s.L, s.Q, s.T)

    # ── Thermal (6-node LPTN) ──
    th = config.thermal
    th_accel = th.th_accel
    C_ir = (isnan(th.C_ir) ? inner_race_mass(geom) * th.c_steel : th.C_ir) / th_accel
    C_or = (isnan(th.C_or) ? inner_race_mass(geom) * 1.5 * th.c_steel : th.C_or) / th_accel
    C_ball = (isnan(th.C_ball) ? ball_mass(geom) * Z * th.c_steel : th.C_ball) / th_accel
    C_oil = (isnan(th.C_oil) ? ball_mass(geom) * Z * 10.0 * (lub.rho_lub / geom.rho_ball) * lub.c_p : th.C_oil) / th_accel

    # Shaft and housing capacitances (auto-estimate from geometry)
    d_shaft_est = isnan(th.d_shaft) ? geom.d_m - 2.5 * geom.d : th.d_shaft
    d_housing_est = isnan(th.d_housing) ? geom.d_m + 3.0 * geom.d : th.d_housing
    L_bearing_est = isnan(th.L_bearing) ? geom.d * 1.2 : th.L_bearing

    shaft_volume = π / 4 * d_shaft_est^2 * L_bearing_est * 2.0
    housing_volume = π / 4 * (d_housing_est^2 - (geom.d_m + geom.d + 0.004)^2) * L_bearing_est
    C_shaft = (isnan(th.C_shaft) ? geom.rho_ball * shaft_volume * th.c_steel : th.C_shaft) / th_accel
    C_housing = (isnan(th.C_housing) ? geom.rho_ball * max(housing_volume, 1e-8) * th.c_steel : th.C_housing) / th_accel

    # ── Thermal parameters must NOT be non-dimensionalized since T_new calculation is in SI [W, J/K, K] ──
    nondim_mcp(C) = C
    nondim_G(G) = G

    T_oil_in = isnan(th.T_oil_inlet) ? th.T_init : th.T_oil_inlet
    if th.oil_flow_rate > 0.0
        V_dot_m3s = th.oil_flow_rate / 60.0 / 1e6
        m_dot = lub.rho_lub * V_dot_m3s
        mdot_cp = m_dot * lub.c_p
    else
        mdot_cp = 0.0
    end

    # Determine thermal conductances (auto vs manual)
    if th.G_mode == "auto" && qs !== nothing && any(qs.Q_inner .> 0)
        # Physics-based correlations from QS solution
        ω_ir_dim = config.inner_race_speed
        G_auto = compute_thermal_conductances(geom, lub, mat, qs, th,
                                              h_inner, h_outer, ω_ir_dim)
        G_ir_ball_val   = isnan(th.G_ir_ball)   ? G_auto.G_ir_ball   : th.G_ir_ball
        G_or_ball_val   = isnan(th.G_or_ball)   ? G_auto.G_or_ball   : th.G_or_ball
        G_ball_oil_val  = isnan(th.G_ball_oil)  ? G_auto.G_ball_oil  : th.G_ball_oil
        G_ir_shaft_val  = isnan(th.G_ir_shaft)  ? G_auto.G_ir_shaft  : th.G_ir_shaft
        G_or_hsg_val    = isnan(th.G_or_hsg)    ? G_auto.G_or_hsg    : th.G_or_hsg
        G_shaft_amb_val = isnan(th.G_shaft_amb) ? G_auto.G_shaft_amb : th.G_shaft_amb
        G_hsg_amb_val   = isnan(th.G_hsg_amb)   ? G_auto.G_hsg_amb   : th.G_hsg_amb
        G_or_oil_val    = isnan(th.G_or_oil)    ? 0.0                : th.G_or_oil

        if verbose
        @printf("  Auto-computed thermal conductances:\n")
        @printf("    G_ir_ball  = %8.2f W/K  (EHL h_film_i=%.2f μm)\n", G_ir_ball_val, G_auto.h_film_i * 1e6)
        @printf("    G_or_ball  = %8.2f W/K  (EHL h_film_o=%.2f μm)\n", G_or_ball_val, G_auto.h_film_o * 1e6)
        @printf("    G_ball_oil = %8.2f W/K  (Ranz-Marshall)\n", G_ball_oil_val)
        @printf("    G_ir_shaft = %8.2f W/K  (conduction)\n", G_ir_shaft_val)
        @printf("    G_or_hsg   = %8.2f W/K  (conduction)\n", G_or_hsg_val)
        @printf("    G_shaft_amb= %8.2f W/K  (convection)\n", G_shaft_amb_val)
        @printf("    G_hsg_amb  = %8.2f W/K  (convection)\n", G_hsg_amb_val)
        end  # if verbose
    else
        # Manual mode: use explicit values (backward compat with old 4-node TOMLs)
        G_ir_ball_val   = isnan(th.G_ir_ball)   ? 50.0 : th.G_ir_ball
        G_or_ball_val   = isnan(th.G_or_ball)   ? 50.0 : th.G_or_ball
        G_ball_oil_val  = isnan(th.G_ball_oil)  ? 20.0 : th.G_ball_oil
        # Map legacy G_or_amb → G_or_hsg, G_oil_amb → G_hsg_amb
        G_ir_shaft_val  = isnan(th.G_ir_shaft)  ? 50.0 : th.G_ir_shaft
        G_or_hsg_val    = isnan(th.G_or_hsg)    ? (isnan(th.G_or_amb) ? 10.0 : th.G_or_amb) : th.G_or_hsg
        G_shaft_amb_val = isnan(th.G_shaft_amb) ? 5.0  : th.G_shaft_amb
        G_hsg_amb_val   = isnan(th.G_hsg_amb)   ? (isnan(th.G_oil_amb) ? 5.0 : th.G_oil_amb) : th.G_hsg_amb
        G_or_oil_val    = isnan(th.G_or_oil)    ? 0.0  : th.G_or_oil
    end

    thermal_nd = ThermalNDParams(
        nondim_mcp(C_ir), nondim_mcp(C_or), nondim_mcp(C_ball), nondim_mcp(C_oil),
        nondim_mcp(C_shaft), nondim_mcp(C_housing),
        nondim_G(G_ir_ball_val), nondim_G(G_or_ball_val),
        nondim_G(G_ball_oil_val),
        nondim_G(G_ir_shaft_val), nondim_G(G_or_hsg_val),
        nondim_G(G_shaft_amb_val), nondim_G(G_hsg_amb_val),
        th.T_ambient, th.CTE, th.T_init,
        geom.rho_ball, mat.E,
        nondim_G(mdot_cp), T_oil_in, th_accel,
        th.k_shaft_stiff,
        th.eta_ball,
        nondim_G(G_or_oil_val)
    )

    # ── Defects ──
    defect_nd = DefectParams(
        config.defects.active,
        config.defects.is_inner,
        nondim_length(s, config.defects.depth),
        config.defects.width_rad,
        config.defects.theta_0
    )

    return ODEParams(geom_nd, mass_nd, hertz_nd, lub_nd, trac_nd, damp_nd,
                     cage_nd, load_nd, scale_nd, thermal_nd, defect_nd)
end

# ── Legacy compat: keep N_PARAMS symbol for postprocess backward compat ──
const N_PARAMS = 93
