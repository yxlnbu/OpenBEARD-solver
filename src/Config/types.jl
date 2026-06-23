# =====================================================================
# Config/types.jl — All configuration structs for OpenTBEAD
# # Julia port of bearing.py, ehl_traction.py, cage.py, churning.py,
# dynamics.py::SimulationConfig, thermal.py, integrator.py.
# # Design: immutable `@kwdef` structs + free functions for derived quantities.
# All SI units: [m], [N], [Pa], [rad], [s].
# =====================================================================

using LinearAlgebra

# ── Material ──────────────────────────────────────────────────────────

"""
    MaterialParams(; E, nu)

Elastic material properties for contacting bodies.
"""
Base.@kwdef struct MaterialParams
    E::Float64     # Young's modulus [Pa]
    nu::Float64    # Poisson's ratio [-]
    effusivity::Float64 = 12000.0  # Thermal effusivity [W·s^0.5/(m^2·K)]

    function MaterialParams(E, nu, effusivity=12000.0)
        check_positive("E (Young's modulus)", E, "MaterialParams")
        check_range("nu (Poisson's ratio)", nu, 0.0, 0.5, "MaterialParams";
            inclusive=:neither)
        warn_range("E (Young's modulus)", E, 1e9, 1e12, "MaterialParams")
        check_positive("effusivity", effusivity, "MaterialParams")
        new(E, nu, effusivity)
    end
end

"Plane strain modulus: E/(1 - ν²)"
E_plane_strain(m::MaterialParams) = m.E / (1.0 - m.nu^2)

"Hertzian reduced modulus for identical materials: E/(2(1 - ν²))"
E_star(m::MaterialParams) = m.E / (2.0 * (1.0 - m.nu^2))

"""
    composite_modulus(m1, m2)

Composite elastic modulus E* for two contacting bodies.
1/E* = (1-ν₁²)/E₁ + (1-ν₂²)/E₂
"""
function composite_modulus(m1::MaterialParams, m2::MaterialParams)
    inv_E = (1.0 - m1.nu^2) / m1.E + (1.0 - m2.nu^2) / m2.E
    return 1.0 / inv_E
end

# ── Bearing Geometry ──────────────────────────────────────────────────

"""
    BearingGeometry(; d, n_balls, f_i, f_o, d_m, alpha_0, P_d=0, rho_ball=7800)

Angular contact ball bearing geometry. All lengths [m], angles [rad].
"""
Base.@kwdef struct BearingGeometry
    d::Float64           # Ball diameter [m]
    n_balls::Int         # Number of balls
    f_i::Float64         # Inner groove conformity r_i/d
    f_o::Float64         # Outer groove conformity r_o/d
    d_m::Float64         # Pitch diameter [m]
    alpha_0::Float64     # Free contact angle [rad]
    P_d::Float64 = 0.0   # Diametral clearance [m]
    rho_ball::Float64 = 7800.0  # Ball density [kg/m³]

    function BearingGeometry(d, n_balls, f_i, f_o, d_m, alpha_0, P_d, rho_ball)
        check_positive("d (ball diameter)", d, "BearingGeometry")
        n_balls < 3 && throw(ArgumentError(
            "n_balls (BearingGeometry) must be >= 3, got $n_balls"))
        check_range("f_i (inner conformity)", f_i, 0.5, 0.6, "BearingGeometry";
            inclusive=:neither)
        check_range("f_o (outer conformity)", f_o, 0.5, 0.6, "BearingGeometry";
            inclusive=:neither)
        check_positive("d_m (pitch diameter)", d_m, "BearingGeometry")
        d >= d_m && throw(ArgumentError(
            "d ($d) must be < d_m ($d_m)"))
        d / d_m >= 0.5 && throw(ArgumentError(
            "γ' = d/d_m = $(d/d_m) must be < 0.5"))
        check_range("alpha_0 (contact angle)", alpha_0, 0.0, π / 3, "BearingGeometry")
        check_non_negative("P_d (clearance)", P_d, "BearingGeometry")
        check_positive("rho_ball (density)", rho_ball, "BearingGeometry")
        warn_range("rho_ball (density)", rho_ball, 1000.0, 20000.0, "BearingGeometry")
        new(d, n_balls, f_i, f_o, d_m, alpha_0, P_d, rho_ball)
    end
end

# ── BearingGeometry derived quantities (free functions) ──

r_ball(g::BearingGeometry) = g.d / 2
r_i(g::BearingGeometry) = g.f_i * g.d
r_o(g::BearingGeometry) = g.f_o * g.d

"""
    alpha_free(g::BearingGeometry)

Free contact angle accounting for *additional* diametral clearance P_d.
Harris §7.2 adapted for angular-contact bearings where α₀ is the
designed contact angle at zero additional clearance:

    cos(α_f) = cos(α₀) - P_d / (2·B_D)

where B_D = (f_i - 0.5)·d + (f_o - 0.5)·d.
When P_d = 0, returns α₀.  α_f increases monotonically with P_d.
"""
function alpha_free(g::BearingGeometry)
    if g.P_d <= 0.0
        return g.alpha_0
    end
    B_D = (g.f_i - 0.5) * g.d + (g.f_o - 0.5) * g.d
    cos_af = cos(g.alpha_0) - g.P_d / (2.0 * B_D)
    cos_af = clamp(cos_af, -1.0, 1.0)  # guard
    return acos(cos_af)
end

# Locus of groove-curvature centers (Harris 5th ed. eq. 2.30/2.31):
# the INNER groove arc center lies radially OUTBOARD of the ball center
# (contact point at d_m/2 - (d/2)cosα, center f_i·d further along the
# contact normal toward/past the ball center), the OUTER one INBOARD.
# The QS solver (QuasiStatic/solver.jl R_i) always used the correct sign;
# these two had the signs swapped, biasing the IR-tilt moment arm by
# ~2(f-0.5)·d·cosα/d_m (≈1%) and the pilot-land radius proxy.
"Inner groove curvature-center locus diameter: D_i = d_m + (2f_i - 1)·d·cos(α_f)"
D_i(g::BearingGeometry) = g.d_m + (2g.f_i - 1) * g.d * cos(alpha_free(g))

"Outer groove curvature-center locus diameter: D_o = d_m - (2f_o - 1)·d·cos(α_f)"
D_o(g::BearingGeometry) = g.d_m - (2g.f_o - 1) * g.d * cos(alpha_free(g))

"Ball mass [kg] — solid sphere"
ball_mass(g::BearingGeometry) = g.rho_ball * (4 / 3) * π * r_ball(g)^3

"Ball moment of inertia [kg·m²] about any diameter: (2/5)mr²"
ball_inertia(g::BearingGeometry) = 0.4 * ball_mass(g) * r_ball(g)^2

# ── Inner-ring physical annulus (raceway-anchored) ──
# The inner ring's *outer* surface is the raceway groove bottom at
# R = d_m/2 - (d/2)cos(α), NOT the pitch radius d_m/2 (that is where the balls
# sit — the ring cannot occupy it). The previous estimate anchored the ring at
# the pitch radius, overstating the ring mass by ~1.8x and, combined with the
# point-mass polar moment m·(D_i/2)², the polar inertia by ~2.9x. That inflated
# the drive torque/power, the stored rotational KE, and the tilt gyroscopics.
# Wall thickness is estimated at ~0.5·d (typical DGBB inner-ring section); pass a
# known bore via the shaft diameter for exactness if required.
_inner_ring_R_outer(g::BearingGeometry) = g.d_m / 2 - (g.d / 2) * cos(alpha_free(g))
_inner_ring_R_inner(g::BearingGeometry) = max(_inner_ring_R_outer(g) - 0.5 * g.d, 0.05 * g.d_m)
_inner_ring_width(g::BearingGeometry)   = 1.2 * g.d

"Inner race mass [kg] — raceway-anchored annular ring"
function inner_race_mass(g::BearingGeometry)
    Ro = _inner_ring_R_outer(g); Ri = _inner_ring_R_inner(g)
    return g.rho_ball * π * (Ro^2 - Ri^2) * _inner_ring_width(g)
end

"""
    centrifugal_ring_growth(g, m; omega_rad_s, k_shaft_stiff=1.0) → Δr [m]

Radial growth of the inner-ring raceway at angular speed ω: rotating annulus,
plane stress, free-free boundary, evaluated at the raceway-anchored outer
radius b (thin-ring limit u = ρω²b³/E verified analytically).

Validated against Gupta's ADORE-QS 8.50 (see VALIDATION_ADORE.md): for the
zero-fit high-speed ball bearing ADORE's operating-clearance collapse is
68.3 µm radial; this closed form gives 69.8 µm — i.e. ADORE behaves as a FREE
ring (`k_shaft_stiff = 1.0`), because at speed the shaft grows too and a
slip-fit ring is unconstrained. Reduce `k_shaft_stiff` only when a heavy
interference fit is demonstrably RETAINED at operating speed.
"""
function centrifugal_ring_growth(g::BearingGeometry, m::MaterialParams;
                                 omega_rad_s::Float64, k_shaft_stiff::Float64=1.0)
    a = _inner_ring_R_inner(g)
    b = _inner_ring_R_outer(g)
    ν = m.nu
    u_b = g.rho_ball * omega_rad_s^2 * (3 + ν) * (1 - ν) * b / (8 * m.E) *
          (a^2 + b^2 + (1 + ν) / (1 - ν) * a^2 - (1 + ν) / (3 + ν) * b^2)
    return k_shaft_stiff * u_b
end

"""
    press_fit_ring_growth(g; interference, bore_diameter=NaN) → u_b [m]

Inner-ring raceway radial growth produced by an interference (shrink/press) fit on
a solid, same-material shaft. For a ring of bore radius a and raceway radius b with
DIAMETRAL interference I, sharing the interference with a solid shaft of the same
elastic constants, the Lamé thick-ring solution gives the interface pressure
p = (I/2)·E·(b²−a²)/(2·a·b²) and hence the raceway (outer-surface) radial growth

    u_b = (I/2) · a/b

(the E and ν dependence cancels for matched materials). POSITIVE = the raceway
moves outward = the operating clearance is consumed (preload), the same sign
convention as `delta_r_thermal` and `centrifugal_ring_growth`.

Validated against ADORE-QS (VALIDATION_RESULTS.md): the BallBrg case's 50 µm
inner-ring diametral interference (Rec 9.0) gives u_b = 25 µm·(50/61.4) ≈ 20.4 µm,
recovering ADORE's low-speed contact angle to ≤0.5%.

`bore_diameter` is the shaft-fit (ring bore) diameter; when NaN the raceway-anchored
estimate `_inner_ring_R_inner` is used. The inner-ring fit is RELIEVED at speed as
the spinning ring grows off the shaft — callers should combine this with the
centrifugal growth via a (smooth) maximum rather than a sum.
"""
function press_fit_ring_growth(g::BearingGeometry; interference::Float64,
                               bore_diameter::Float64=NaN)
    interference <= 0.0 && return 0.0
    b = _inner_ring_R_outer(g)
    a = isnan(bore_diameter) ? _inner_ring_R_inner(g) : 0.5 * bore_diameter
    return 0.5 * interference * a / b
end

"Inner race polar moment of inertia [kg·m²] (spin axis): ½·m·(Rₒ²+Rᵢ²)"
function inner_race_inertia_polar(g::BearingGeometry)
    Ro = _inner_ring_R_outer(g); Ri = _inner_ring_R_inner(g)
    return 0.5 * inner_race_mass(g) * (Ro^2 + Ri^2)
end

"Inner race diametral moment of inertia [kg·m²]: ¼·m·(Rₒ²+Rᵢ²) + (1/12)·m·w²"
function inner_race_inertia_diametral(g::BearingGeometry)
    Ro = _inner_ring_R_outer(g); Ri = _inner_ring_R_inner(g); w = _inner_ring_width(g)
    return inner_race_mass(g) * (0.25 * (Ro^2 + Ri^2) + w^2 / 12)
end

"Angular spacing between ball centers [rad]"
ball_spacing(g::BearingGeometry) = 2π / g.n_balls

"Σρ̄ for ball/inner-race contact"
function sum_rho_inner(g::BearingGeometry)
    cos_a = cos(alpha_free(g))
    ρ_ball = 2.0 / g.d
    ρ_ir_roll = 2.0 * cos_a / (g.d_m - g.d * cos_a)
    ρ_ir_cross = -1.0 / r_i(g)
    return 2ρ_ball + ρ_ir_roll + ρ_ir_cross
end

"Σρ̄ for ball/outer-race contact"
function sum_rho_outer(g::BearingGeometry)
    cos_a = cos(alpha_free(g))
    ρ_ball = 2.0 / g.d
    ρ_or_roll = -2.0 * cos_a / (g.d_m + g.d * cos_a)
    ρ_or_cross = -1.0 / r_o(g)
    return 2ρ_ball + ρ_or_roll + ρ_or_cross
end

"Curvature difference F(ρ) for ball/inner contact"
function F_rho_inner(g::BearingGeometry)
    cos_a = cos(alpha_free(g))
    ρ_ir_roll = 2.0 * cos_a / (g.d_m - g.d * cos_a)
    ρ_ir_cross = -1.0 / r_i(g)
    sr = sum_rho_inner(g)
    abs(sr) < 1e-30 && return 0.0
    return abs(ρ_ir_cross - ρ_ir_roll) / sr
end

"Curvature difference F(ρ) for ball/outer contact"
function F_rho_outer(g::BearingGeometry)
    cos_a = cos(alpha_free(g))
    ρ_or_roll = -2.0 * cos_a / (g.d_m + g.d * cos_a)
    ρ_or_cross = -1.0 / r_o(g)
    sr = sum_rho_outer(g)
    abs(sr) < 1e-30 && return 0.0
    return abs(ρ_or_cross - ρ_or_roll) / sr
end

# ── Standard catalog ─────────────────────────────────────────────────



"""
    bearing_custom(; bore, outer, d_ball, n_balls, alpha_deg, f_i=0.52, f_o=0.53)

Create a custom bearing from basic catalog dimensions.
"""
function bearing_custom(; bore, outer, d_ball, n_balls, alpha_deg, f_i=0.52, f_o=0.53)
    geom = BearingGeometry(
        d=d_ball,
        n_balls=n_balls,
        f_i=f_i,
        f_o=f_o,
        d_m=(bore + outer) / 2.0,
        alpha_0=deg2rad(alpha_deg),
        P_d=0.0,
        rho_ball=7800.0,
    )
    mat = MaterialParams(E=2.08e11, nu=0.3)
    return geom, mat
end

# ── Lubricant ─────────────────────────────────────────────────────────

"""
    LubricantParams(; mu_0, alpha_pv, beta_temp=0.05, ...)

EHL lubricant properties. All SI units.
"""
Base.@kwdef struct LubricantParams
    mu_0::Float64           # Reference dynamic viscosity [Pa·s]
    alpha_pv::Float64       # Pressure-viscosity coefficient [1/Pa]
    beta_temp::Float64 = 0.05   # Temperature-viscosity coefficient [1/K]
    Lambda_LSS::Float64 = 0.04  # Limiting shear stress coefficient [-]
    T_0::Float64 = 350.0       # Reference temperature [K]
    K_th::Float64 = 0.14       # Thermal conductivity [W/(m·K)]
    rho_lub::Float64 = 860.0   # Lubricant density [kg/m³]
    c_p::Float64 = 2000.0      # Specific heat capacity [J/(kg·K)]
    # ── Mixed-lubrication / rheology extensions (defaults keep both OFF) ──
    sigma_rms::Float64 = 0.05e-6  # composite RMS roughness σ = √(σ₁²+σ₂²) [m]
    mu_boundary::Float64 = 0.0    # boundary friction coefficient (>0 enables Λ-ratio blending)
    tau_0_eyring::Float64 = 0.0   # Ree–Eyring stress τ₀ [Pa] (>0 enables sinh⁻¹ shear branch)
    # ── Lubrication-fidelity upgrades (2026-06-11; defaults keep all OFF) ──
    kthermal_film::Int = 0        # 0 = legacy inline Cheng-style ϕ_T;
                                  # 1 = Harris–Kotzalas/ADORE thermal film reduction
    G_carreau::Float64 = 0.0      # Carreau–Yasuda effective shear modulus G [Pa]
                                  # (>0 enables generalized-Newtonian traction branch)
    n_carreau::Float64 = 0.625    # Carreau–Yasuda power-law exponent n ∈ (0,1]
    a_carreau::Float64 = 2.0      # Carreau–Yasuda transition exponent a

    function LubricantParams(mu_0, alpha_pv, beta_temp, Lambda_LSS, T_0, K_th,
        rho_lub, c_p, sigma_rms=0.05e-6, mu_boundary=0.0, tau_0_eyring=0.0,
        kthermal_film=0, G_carreau=0.0, n_carreau=0.625, a_carreau=2.0)
        check_positive("mu_0 (viscosity)", mu_0, "LubricantParams")
        check_positive("alpha_pv", alpha_pv, "LubricantParams")
        check_range("T_0 (reference temp)", T_0, 250.0, 800.0, "LubricantParams")
        check_positive("K_th", K_th, "LubricantParams")
        check_positive("rho_lub", rho_lub, "LubricantParams")
        check_positive("sigma_rms", sigma_rms, "LubricantParams")
        check_non_negative("mu_boundary", mu_boundary, "LubricantParams")
        check_non_negative("tau_0_eyring", tau_0_eyring, "LubricantParams")
        (kthermal_film in (0, 1)) || throw(ArgumentError("kthermal_film must be 0 or 1"))
        check_non_negative("G_carreau", G_carreau, "LubricantParams")
        (0.0 < n_carreau <= 1.0) || throw(ArgumentError("n_carreau must be in (0, 1]"))
        check_positive("a_carreau", a_carreau, "LubricantParams")
        new(mu_0, alpha_pv, beta_temp, Lambda_LSS, T_0, K_th, rho_lub, c_p,
            sigma_rms, mu_boundary, tau_0_eyring,
            kthermal_film, G_carreau, n_carreau, a_carreau)
    end
end

"Standard MIL-L-23699 lubricant"
function lubricant_mil_l_23699()
    LubricantParams(
        mu_0=0.005,
        alpha_pv=1.5e-8,
        beta_temp=0.04,
        Lambda_LSS=0.04,
        T_0=350.0,
        K_th=0.14,
    )
end

# ── Traction ──────────────────────────────────────────────────────────

"""
    TractionParams(; kappa_0, kappa_inf, kappa_m, u_m)

4-parameter traction curve: κ = (A + B·u)·exp(-C·u) + D
Boundary conditions solved at construction time (A, B, C, D stored).
"""
struct TractionParams
    kappa_0::Float64    # Initial traction coefficient κ(0)
    kappa_inf::Float64  # Asymptotic traction coefficient κ(∞)
    kappa_m::Float64    # Peak traction coefficient
    u_m::Float64        # Slip velocity at peak [m/s]
    A::Float64          # Solved parameter
    B::Float64          # Solved parameter
    C::Float64          # Solved parameter
    D::Float64          # Solved parameter

    function TractionParams(; kappa_inf, kappa_m, u_m, kappa_0=0.0)
        check_positive("u_m", u_m, "TractionParams")
        kappa_m <= kappa_inf && throw(ArgumentError(
            "kappa_m ($kappa_m) must be > kappa_inf ($kappa_inf)"))

        D = kappa_inf
        A = kappa_0 - kappa_inf
        target = kappa_m - kappa_inf

        function residual(B_val)
            x = A + B_val * u_m
            x <= 0 && return -target  # guard against invalid exponent denominator
            return x * exp(-B_val * u_m / x) - target
        end

        # Bisection search for B
        # Lower bound must ensure A + B*u_m > 0
        B_lo = max(0.0, (kappa_inf - kappa_0) / u_m) + 1e-6
        B_hi = 5.0 * target / u_m + B_lo + 1.0
        for _ in 1:100
            B_mid = 0.5 * (B_lo + B_hi)
            if residual(B_mid) > 0
                B_hi = B_mid
            else
                B_lo = B_mid
            end
        end
        B_val = 0.5 * (B_lo + B_hi)

        # Derive C from peak condition: dκ/du = 0 at u_m
        C = B_val / (A + B_val * u_m)

        new(kappa_0, kappa_inf, kappa_m, u_m, A, B_val, C, D)
    end
end

"Default traction parameters (EHL-consistent: κ(0) = 0)"
function traction_params_default()
    TractionParams(kappa_inf=0.04, kappa_m=0.10, u_m=0.5)
end

# ── Cage Geometry ─────────────────────────────────────────────────────

"""
    CageGeometry(; pocket_radius, pocket_clearance, n_pockets, ...)

Cage geometry parameters for ball/cage interaction.
"""
Base.@kwdef struct CageGeometry
    pocket_radius::Float64       # [m]
    pocket_clearance::Float64    # [m]
    n_pockets::Int
    cage_inner_radius::Float64   # [m]
    cage_outer_radius::Float64   # [m]
    pilot_clearance::Float64     # [m]
    pilot_is_inner::Bool = true
    cage_mass::Float64           # [kg]
    cage_inertia_xx::Float64     # [kg·m²]
    cage_inertia_yy::Float64     # [kg·m²]
    stiffness_pocket::Float64 = 1e8     # [N/m]
    stiffness_pilot::Float64 = 1e9     # [N/m]
    mu_pocket::Float64 = 0.05
    mu_pilot::Float64 = 0.03
    c_damping::Float64 = 50.0   # [N·s/m]

    function CageGeometry(pocket_radius, pocket_clearance, n_pockets,
        cage_inner_radius, cage_outer_radius, pilot_clearance,
        pilot_is_inner, cage_mass, cage_inertia_xx, cage_inertia_yy,
        stiffness_pocket, stiffness_pilot,
        mu_pocket, mu_pilot, c_damping)
        check_positive("pocket_radius", pocket_radius, "CageGeometry")
        check_positive("pocket_clearance", pocket_clearance, "CageGeometry")
        n_pockets < 3 && throw(ArgumentError("n_pockets must be >= 3"))
        check_positive("cage_mass", cage_mass, "CageGeometry")
        new(pocket_radius, pocket_clearance, n_pockets,
            cage_inner_radius, cage_outer_radius, pilot_clearance,
            pilot_is_inner, cage_mass, cage_inertia_xx, cage_inertia_yy,
            stiffness_pocket, stiffness_pilot, mu_pocket, mu_pilot, c_damping)
    end
end

"Create CageGeometry from BearingGeometry with default ratios"
function cage_from_bearing(g::BearingGeometry;
    pocket_clearance_ratio=0.01,
    pilot_clearance_ratio=0.002,
    pilot_is_inner=true)
    rb = r_ball(g)
    pocket_r = rb * 1.01   # slightly larger than ball
    pocket_clr = g.d * pocket_clearance_ratio

    # Cage radii: simple approximation
    cage_ir = g.d_m / 2 - rb * 1.2
    cage_or = g.d_m / 2 + rb * 1.2
    pilot_clr = g.d_m * pilot_clearance_ratio

    # Cage mass: thin annular ring
    cage_width = g.d * 1.0
    cage_thickness = rb * 0.4
    R_mid = g.d_m / 2
    cage_vol = 2π * R_mid * cage_thickness * cage_width
    ρ_cage = 2700.0   # aluminium typical
    cage_m = ρ_cage * cage_vol

    # Cage inertia (thin ring approximation)
    I_xx = cage_m * R_mid^2
    I_yy = 0.5 * cage_m * R_mid^2

    CageGeometry(
        pocket_radius=pocket_r,
        pocket_clearance=pocket_clr,
        n_pockets=g.n_balls,
        cage_inner_radius=cage_ir,
        cage_outer_radius=cage_or,
        pilot_clearance=pilot_clr,
        pilot_is_inner=pilot_is_inner,
        cage_mass=cage_m,
        cage_inertia_xx=I_xx,
        cage_inertia_yy=I_yy,
    )
end

# ── Churning Parameters ──────────────────────────────────────────────

"""
    ChurningParams(; rho_oil=860, rho_air=0.6, mu_oil=5e-3, fill_fraction=0.02, cage_web=0.5e-3)
"""
Base.@kwdef struct ChurningParams
    rho_oil::Float64 = 860.0
    rho_air::Float64 = 0.6
    mu_oil::Float64 = 5.0e-3
    fill_fraction::Float64 = 0.02
    cage_web::Float64 = 0.5e-3
    drag_multiplier::Float64 = 1.0
    f_v_palmgren::Float64 = 2.0    # Palmgren viscous friction factor (Harris Table 12.3: DGBB ≈ 2.0)
    cage_oil_multiplier::Float64 = 0.0

    function ChurningParams(rho_oil, rho_air, mu_oil, fill_fraction, cage_web,
        drag_multiplier=1.0, f_v_palmgren=2.0, cage_oil_multiplier=0.0)
        check_positive("rho_oil", rho_oil, "ChurningParams")
        check_non_negative("rho_air", rho_air, "ChurningParams")
        check_positive("mu_oil", mu_oil, "ChurningParams")
        check_range("fill_fraction", fill_fraction, 0.0, 1.0, "ChurningParams")
        check_non_negative("cage_web", cage_web, "ChurningParams")
        check_non_negative("drag_multiplier", drag_multiplier, "ChurningParams")
        check_non_negative("f_v_palmgren", f_v_palmgren, "ChurningParams")
        check_non_negative("cage_oil_multiplier", cage_oil_multiplier, "ChurningParams")
        new(rho_oil, rho_air, mu_oil, fill_fraction, cage_web, drag_multiplier,
            f_v_palmgren, cage_oil_multiplier)
    end
end

"Effective density of oil-air mixture"
rho_eff(p::ChurningParams) = p.rho_oil * p.fill_fraction + p.rho_air * (1 - p.fill_fraction)

# ── Integrator Config ─────────────────────────────────────────────────

"""
    IntegratorConfig(; rtol=1e-6, atol=1e-7, ...)

`atol` is a NONDIMENSIONAL absolute tolerance applied to the whole state vector.
With the ball-radius length scale (L≈12 mm here), the legacy default `atol=1e-9`
corresponds to ≈12 pm of displacement — far below any physically meaningful
resolution. Because the state is dominated by near-zero mechanical components
(velocities, quaternion deviations, off-load displacements), such a tiny floor
forced the adaptive integrator to resolve sub-nanometer numerical noise,
collapsing the accepted step to ~1e-8 s (≈100× below `h_max`). Ablation showed
this — not the contact/traction/friction regularizations — is the dominant
step-size limiter. `atol=1e-7` (≈1.2 nm) preserves few-Newton contact-load
accuracy (dQ/Q = 1.5·dδ/δ) while letting dt run at `h_max`, a ~40× speedup with
no measurable change in contact loads or the energy/momentum invariants.
"""
Base.@kwdef struct IntegratorConfig
    rtol::Float64 = 1e-6
    atol::Float64 = 1e-7
    h_max::Float64 = 1e-3
    max_steps::Int = 100_000
    eps_contact::Float64 = 1e-5   # cubic Hermite toe δ_c (nondim ≈ 100nm asperity compliance zone)
    # C¹ quadratic Hermite smoothing windows for cage pocket & pilot contact.
    # Default 1e-4 (nondim, ≈ 1 μm at typical bearing scale) was previously hardcoded across
    # pilot.jl, ball_kernel.jl, field_output.jl, and hamiltonian_audit.jl. Exposing here
    # allows sensitivity sweeps without code edits.
    eps_cage_pocket::Float64 = 1e-4
    eps_cage_pilot::Float64  = 1e-4
    # Block-wise absolute tolerances (opt-in). The state mixes O(1) positions,
    # O(10⁻³) velocities, ~350 K temperatures and unboundedly growing heat/work
    # accumulators; a scalar atol forces the integrator to resolve noise on
    # blocks where it buys nothing. When enabled, mech blocks keep `atol`,
    # quaternions get 0.1·atol, thermal nodes get `atol_thermal` [K], and the
    # accumulators get `atol_accum` (nondim energy).
    blockwise_atol::Bool = false
    atol_thermal::Float64 = 1e-3
    atol_accum::Float64 = 1e-2
    function IntegratorConfig(rtol, atol, h_max, max_steps, eps_contact,
                              eps_cage_pocket, eps_cage_pilot, blockwise_atol,
                              atol_thermal, atol_accum)
        # Guard against the legacy atol=1e-9 trap (see docstring): a nondimensional
        # scalar atol below ~1e-8 (≈10 pm at the ball-radius scale) sits under the
        # dynamics' noise floor, so the controller chases roundoff on near-zero
        # mechanical DOF and pins dt to ~1e-9 s (warm-start step-size collapse /
        # MaxIters). atol=1e-7 (≈1 nm) preserves contact-load accuracy.
        (atol < 1e-8) && @warn(
            "IntegratorConfig: scalar atol=$atol is very tight (< 1e-8 nondim); it can " *
            "pin the adaptive step to the noise floor (warm-start step-size collapse / " *
            "MaxIters). Prefer atol≈1e-7, or set blockwise_atol=true.", maxlog=1)
        new(rtol, atol, h_max, max_steps, eps_contact, eps_cage_pocket,
            eps_cage_pilot, blockwise_atol, atol_thermal, atol_accum)
    end
end

# ── Thermal Parameters ────────────────────────────────────────────────

"""
    ThermalParams(; T_ambient=300, ...)

Lumped Parameter Thermal Network (LPTN) 6-node model parameters.
Nodes: T_ir, T_or, T_ball, T_oil, T_shaft, T_housing.

G_mode: "auto" → physics-based correlations (NaN G values computed),
        "manual" → use explicit G values from TOML.
"""
Base.@kwdef struct ThermalParams
    T_ambient::Float64 = 300.0       # [K]
    T_init::Float64 = 350.0          # [K]
    # Heat capacities (NaN → auto-estimate from geometry)
    C_ir::Float64 = NaN              # inner race [J/K]
    C_or::Float64 = NaN              # outer race
    C_ball::Float64 = NaN            # all balls
    C_oil::Float64 = NaN             # oil sump
    C_shaft::Float64 = NaN           # shaft [J/K]
    C_housing::Float64 = NaN         # housing [J/K]
    # Thermal conductances (NaN → auto-compute via correlations)
    G_ir_ball::Float64 = NaN         # [W/K] inner race–ball (EHL film)
    G_or_ball::Float64 = NaN         # [W/K] outer race–ball (EHL film)
    G_ball_oil::Float64 = NaN        # [W/K] ball–oil (convection)
    G_ir_shaft::Float64 = NaN        # [W/K] inner race–shaft (conduction)
    G_or_hsg::Float64 = NaN          # [W/K] outer race–housing (conduction)
    G_shaft_amb::Float64 = NaN       # [W/K] shaft–ambient (convection)
    G_hsg_amb::Float64 = NaN         # [W/K] housing–ambient (convection)
    G_or_oil::Float64 = NaN          # [W/K] outer race–oil (convection; NaN → 0 = legacy topology)
    # Legacy fields (kept for backward compatibility of old 4-node TOMLs)
    G_or_amb::Float64 = NaN          # [W/K] old: outer race–ambient (mapped to G_or_hsg + G_hsg_amb)
    G_oil_amb::Float64 = NaN         # [W/K] old: oil–ambient (mapped to G_hsg_amb contribution)
    # Material properties
    k_steel::Float64 = 46.0          # [W/(m·K)] steel thermal conductivity
    h_ambient::Float64 = 10.0        # [W/(m²·K)] natural convection coefficient
    CTE::Float64 = 12.0e-6           # [1/K]
    T_ref::Float64 = 293.15          # [K]
    eta_ball::Float64 = 0.5          # heat partition fraction to ball
    c_steel::Float64 = 460.0         # [J/(kg·K)]
    # Geometry for auto-estimation (NaN → computed from bearing geometry)
    d_shaft::Float64 = NaN           # [m] shaft diameter
    d_housing::Float64 = NaN         # [m] housing outer diameter
    L_bearing::Float64 = NaN         # [m] bearing width
    # Oil flow
    oil_flow_rate::Float64 = 0.0     # [cm³/min] (0 = no circulation)
    T_oil_inlet::Float64 = NaN       # [K] (NaN → use T_init)
    # New node initial temperatures (NaN → auto)
    T_shaft_init::Float64 = NaN      # [K] (NaN → T_init)
    T_housing_init::Float64 = NaN    # [K] (NaN → T_ambient)
    # Control
    G_mode::String = "auto"          # "auto" | "manual"
    th_accel::Float64 = 1.0          # thermal capacity acceleration factor (1.0 = true physics)
    k_shaft_stiff::Float64 = 1.0     # shaft constraint factor for centrifugal ring expansion.
                                      # 1.0 = free ring (DEFAULT — benchmark-validated: ADORE-QS's
                                      #       zero-fit clearance collapse 68.3 µm vs free-ring 69.8 µm;
                                      #       at speed the shaft grows too, so a slip-fit ring is free)
                                      # <1.0 only when a heavy interference fit is RETAINED at speed
end


"Mutable LPTN 4-node temperature state"
mutable struct LPTNState
    T_ir::Float64
    T_or::Float64
    T_ball::Float64
    T_oil::Float64
end

LPTNState() = LPTNState(350.0, 350.0, 350.0, 350.0)
LPTNState(T::Float64) = LPTNState(T, T, T, T)

as_array(s::LPTNState) = @SVector [s.T_ir, s.T_or, s.T_ball, s.T_oil]

function lptn_from_array(arr)
    LPTNState(arr[1], arr[2], arr[3], arr[4])
end

Base.copy(s::LPTNState) = LPTNState(s.T_ir, s.T_or, s.T_ball, s.T_oil)

# ── Defect Parameters ───────────────────────────────────────────────────

"""
    DefectConfig(; active=false, is_inner=true, depth=0.0, width_rad=0.05, theta_0=0.0)

Configuration for physical localized spalls on raceways.
"""
Base.@kwdef struct DefectConfig
    active::Bool = false
    is_inner::Bool = true         # True if on inner race, false if outer
    depth::Float64 = 0.0          # Spall depth [m]
    width_rad::Float64 = 0.05     # Angular width [rad]
    theta_0::Float64 = 0.0        # Azimuthal position (or initial phase if rotating) [rad]
end

# ── Simulation Config ─────────────────────────────────────────────────

"""
    SimulationConfig(; t_end, dt_output, inner_race_speed, ...)
"""
Base.@kwdef struct SimulationConfig
    t_end::Float64 = 0.01
    dt_output::Float64 = 1e-5
    inner_race_speed::Float64 = 0.0     # [rad/s]
    outer_race_speed::Float64 = 0.0     # [rad/s]
    F_axial::Float64 = 0.0              # [N]
    F_radial::Float64 = 0.0             # [N]
    M_y::Float64 = 0.0                  # external moment on IR about y [N·m]
    M_z::Float64 = 0.0                  # external moment on IR about z [N·m]
    gravity::NTuple{3,Float64} = (0.0, 0.0, 0.0)  # inertial (x,y,z) gravity [m/s²]
    centrifugal_expansion::Bool = false # apply IR raceway centrifugal growth δr(ω)
    t_ramp_end::Float64 = 0.0           # [s]
    mu_spin::Float64 = 0.06             # spin friction coefficient
    c_structural::Float64 = 10.0        # structural damping [N·s/m]
    zeta::Float64 = 0.03                # damping ratio
    alpha2_relax_time::Float64 = 2e-4   # minimum α₂ first-order relaxation time [s]
    delta_r_thermal::Float64 = 0.0      # static raceway radial EXPANSION [m]; POSITIVE value
                                        # consumes clearance (preload). Sign fixed 2026-06-10 —
                                        # previously inverted AND silently dropped by the drivers.
    fit_inner::Float64 = 0.0            # inner-ring shaft DIAMETRAL interference fit [m] (0 = none).
                                        # Raceway growth u_b=(I/2)·a/b (press_fit_ring_growth) consumes
                                        # operating clearance; RELIEVED at speed (combined with the
                                        # centrifugal growth via a smooth maximum, not a sum).
    fit_bore_diameter::Float64 = NaN   # shaft-fit (ring bore) diameter [m] for the fit calc
                                        # (NaN → raceway-anchored bore estimate).
    initial_cage_rpm::Float64 = NaN     # [RPM] Warm-start cage speed
    integrator::IntegratorConfig = IntegratorConfig()
    churning::ChurningParams = ChurningParams()
    thermal::ThermalParams = ThermalParams()
    defects::DefectConfig = DefectConfig()

    function SimulationConfig(t_end, dt_output, inner_race_speed, outer_race_speed, F_axial, F_radial,
        M_y, M_z, gravity, centrifugal_expansion,
        t_ramp_end, mu_spin, c_structural, zeta, alpha2_relax_time,
        delta_r_thermal, fit_inner, fit_bore_diameter, initial_cage_rpm, integrator, churning, thermal, defects)
        check_positive("t_end", t_end, "SimulationConfig")
        dt_output >= t_end && throw(ArgumentError(
            "dt_output ($dt_output) must be < t_end ($t_end)"))
        check_non_negative("inner_race_speed", inner_race_speed, "SimulationConfig")
        check_non_negative("fit_inner", fit_inner, "SimulationConfig")
        check_range("zeta", zeta, 0.0, 1.0, "SimulationConfig")
        check_positive("alpha2_relax_time", alpha2_relax_time, "SimulationConfig")
        new(t_end, dt_output, inner_race_speed, outer_race_speed, F_axial, F_radial,
            M_y, M_z, gravity, centrifugal_expansion,
            t_ramp_end, mu_spin, c_structural, zeta, alpha2_relax_time, delta_r_thermal,
            fit_inner, fit_bore_diameter, initial_cage_rpm, integrator, churning, thermal, defects)
    end
end
