# =====================================================================
# Dynamics/params_types.jl — Type definitions for structured ODE parameters
# # Separated from params.jl to allow early inclusion before Physics layer.
# =====================================================================

"""
    GeomParams — Nondimensional bearing geometry for ODE kernel.
"""
struct GeomParams
    D::Float64       # ball diameter ★
    d_m::Float64     # pitch diameter ★
    f_i::Float64     # inner conformity
    f_o::Float64     # outer conformity
    alpha_0::Float64 # free contact angle [rad]
    Z::Int           # number of balls
    D_i::Float64     # inner groove center diameter ★
    D_o::Float64     # outer groove center diameter ★
    drb_i::Float64   # distance race-ball center inner ★
    drb_o::Float64   # distance race-ball center outer ★
    x_gi0::Float64   # inner groove center axial offset ★
    x_go0::Float64   # outer groove center axial offset ★
    cf_exp_coeff::Float64  # IR centrifugal raceway expansion: δr★ = cf_exp_coeff·(ω★_ir)²
                           # (rotating-annulus plane-stress solution × k_shaft_stiff; 0 = off)
    delta_r_static::Float64 # static raceway radial expansion ★ (config.delta_r_thermal;
                            # positive = clearance consumption, matches the QS convention)
    u_fit_star::Float64    # inner-ring press-fit raceway growth ★ (press_fit_ring_growth).
                           # Combined with the centrifugal term via a smooth maximum (the fit
                           # is relieved at speed), NOT added — see kinematics.jl delta_r_cf.
end

"""
    MassParams — Nondimensional masses and inertias.
"""
struct MassParams
    m_ball::Float64
    J_ball::Float64
    m_ir::Float64
    I_p_ir::Float64   # inner-race polar moment of inertia (spin axis) ★
    I_d_ir::Float64   # inner-race diametral moment of inertia (tilt axes) ★
    cage_mass::Float64
    cage_Ixx::Float64
    cage_Iyy::Float64
end

"""
    HertzParams — Nondimensional Hertz contact precomputations.
"""
struct HertzParams
    E_prime::Float64
    Y_i::Float64
    Y_o::Float64
    a_i::Float64
    b_i::Float64
    a_o::Float64
    b_o::Float64
    sr_i::Float64
    sr_o::Float64
    E2_i::Float64
    E2_o::Float64
    eps_contact::Float64
    c_sq::Float64         # squeeze-film damping coefficient [nondim]
end

"""
    LubParams — Lubricant properties for EHL/traction.
"""
struct LubParams
    mu_0::Float64
    alpha_pv::Float64
    beta_temp::Float64
    Lambda_LSS::Float64
    T_0::Float64
    K_th::Float64
    rho_lub::Float64
    rho_eff::Float64
    mu_oil::Float64
    effusivity::Float64
    drag_multiplier::Float64
    f_v_palmgren::Float64     # Palmgren viscous friction factor
    cage_oil_multiplier::Float64
    sigma_rms::Float64        # composite RMS surface roughness [m] (Λ = h_min/σ)
    mu_boundary::Float64      # boundary friction coefficient; 0 ⇒ mixed-lube branch OFF
    tau_0_eyring::Float64     # Ree–Eyring stress τ₀ [Pa]; 0 ⇒ SKF 4-parameter curve
    kthermal_film::Int        # 0 = legacy Cheng-style ϕ_T; 1 = Harris/ADORE film reduction
    G_carreau::Float64        # Carreau–Yasuda shear modulus G [Pa]; 0 ⇒ branch OFF
    n_carreau::Float64        # Carreau–Yasuda power-law exponent n
    a_carreau::Float64        # Carreau–Yasuda transition exponent a
end

"""
    TractionCoeffs — 4-parameter traction curve coefficients.
"""
struct TractionCoeffs
    A::Float64
    B::Float64
    C::Float64
    D::Float64
end

"""
    DampingCoeffs — Per-mode damping coefficients (nondimensional).
"""
struct DampingCoeffs
    c_ball_trans::Float64
    c_ball_orbit::Float64
    c_ball_spin::Float64
    c_ir::Float64
    c_cage::Float64
    c_tilt::Float64
end

"""
    CageParams — Nondimensional cage geometry and contact.
"""
struct CageParams
    pocket_clr::Float64
    k_pocket::Float64
    mu_pocket::Float64
    k_pilot::Float64
    mu_pilot::Float64
    pilot_clr::Float64
    pilot_is_inner::Bool
    cage_ir::Float64
    cage_or::Float64
    cage_web::Float64
    c_cage::Float64
    x_pilot_nd::Float64   # nondim axial offset of pilot shoulder from bearing midplane
    L_pilot_nd::Float64   # nondim pilot land axial width
    chi_hc::Float64       # Hunt-Crossley damping coefficient [s/m] (dim, not nondim)
    # C¹ quadratic Hermite smoothing windows (nondim).
    eps_pocket::Float64   # pocket contact smoothing half-width
    eps_pilot::Float64    # pilot land contact smoothing half-width
end

"""
    LoadParams — Applied loads and speeds (nondimensional).
"""
struct LoadParams
    omega_ir::Float64
    omega_or::Float64
    omega_cage::Float64
    F_a::Float64
    F_r::Float64
    t_ramp::Float64
    mu_spin::Float64
    zeta::Float64
    M_y::Float64       # external moment on IR about inertial y [nondim]
    M_z::Float64       # external moment on IR about inertial z [nondim]
    g_x::Float64       # gravity acceleration, inertial frame [nondim]
    g_y::Float64
    g_z::Float64
end

"""
    ScaleFactors — Dimensional scale factors for kernel use.
"""
struct ScaleFactors
    V::Float64
    W::Float64
    L::Float64
    Q::Float64
    T::Float64
end

"""
    ThermalNDParams — Nondimensional 6-node thermal network parameters.

Nodes: T_ir, T_or, T_ball, T_oil, T_shaft, T_housing.
"""
struct ThermalNDParams
    mcp_i::Float64
    mcp_o::Float64
    mcp_ball::Float64
    mcp_oil::Float64
    mcp_shaft::Float64
    mcp_hsg::Float64
    G_ir_ball::Float64
    G_or_ball::Float64
    G_ball_oil::Float64
    G_ir_shaft::Float64
    G_or_hsg::Float64
    G_shaft_amb::Float64
    G_hsg_amb::Float64
    T_amb::Float64
    CTE::Float64
    T_ref::Float64
    rho_race::Float64
    E_young::Float64
    oil_flow_mdot_cp::Float64
    T_oil_inlet::Float64
    th_accel::Float64     # thermal capacity acceleration factor — used to scale back thermal expansion
    k_shaft_stiff::Float64  # shaft constraint reduction factor for centrifugal expansion [0,1]
                            # 1.0 = free ring (no constraint), 0.25 = typical press-fit on solid shaft
    eta_ball::Float64       # contact-heat fraction routed to the ball (race gets 1−η)
    G_or_oil::Float64       # outer-race ↔ oil convection [W/K] (0 = path absent, legacy topology)
end


"""
    DefectParams — Localized fault (spall) tracking.
"""
struct DefectParams
    active::Bool
    is_inner::Bool
    depth::Float64        # non-dimensional depth (normalized by L_scale)
    width_rad::Float64    # angular width [rad]
    theta_0::Float64      # reference phase [rad]
end

"""
    ODEParams — Complete structured parameter pack for the ODE kernel.
"""
struct ODEParams
    geom::GeomParams
    mass::MassParams
    hertz::HertzParams
    lub::LubParams
    trac::TractionCoeffs
    damp::DampingCoeffs
    cage::CageParams
    load::LoadParams
    scale::ScaleFactors
    thermal::ThermalNDParams
    defect::DefectParams
end
