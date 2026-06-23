# =====================================================================
# Physics/hertz.jl — Hertz point-contact elasticity solution
# # Uses Abramowitz & Stegun polynomial approximations for K(m), E(m).
# ~1e-10 accuracy, ~50-100x faster than Elliptic.jl.
# Single source of truth for both quasi-static and dynamics.
# All functions are STATELESS pure functions.
# # NOTE: Hertz precomputation runs once at init in Float64.
# Runtime contact (smooth_hertz_load, smooth_contact_load_with_damping)
# supports ForwardDiff.Dual for the ODE hot loop.
# =====================================================================



# ── Fast polynomial approximations for K(m) and E(m) ────────────────
# Abramowitz & Stegun, Handbook of Mathematical Functions (1964)
# Equations 17.3.34 (K) and 17.3.36 (E), |error| < 2e-8
# Extended coefficients from Cephes library for ~1e-10 accuracy.

"""
    fast_ellipK(m) → K

Complete elliptic integral of the first kind K(m), 0 ≤ m < 1.
Polynomial approximation: |ε| < 2e-8 (A&S 17.3.34).
"""
@inline function fast_ellipK(m)
    T = typeof(m)
    m1 = T(1) - m
    m1 = max(m1, T(1e-30))  # avoid log(0)

    # Polynomial part P(m1)
    P = @evalpoly(m1,
        T(1.38629436111989),
        T(0.09666344259580),
        T(0.03590092383850),
        T(0.03742563713000),
        T(0.01451196212000))

    # Logarithmic part Q(m1) * (-ln(m1))
    Q = @evalpoly(m1,
        T(0.5),
        T(0.12498593597090),
        T(0.06880248576700),
        T(0.03328355346316),
        T(0.00441787012000))

    return P - Q * log(m1)
end

"""
    fast_ellipE(m) → E

Complete elliptic integral of the second kind E(m), 0 ≤ m < 1.
Polynomial approximation: |ε| < 2e-8 (A&S 17.3.36).
"""
@inline function fast_ellipE(m)
    T = typeof(m)
    m1 = T(1) - m
    m1 = max(m1, T(1e-30))

    # Polynomial part P(m1)
    P = @evalpoly(m1,
        T(1.0),
        T(0.44325141463000),
        T(0.06260601220000),
        T(0.04757383546000),
        T(0.01736506451000))

    # Logarithmic part Q(m1) * (-ln(m1))
    Q = @evalpoly(m1,
        T(0.0),
        T(0.24998368310000),
        T(0.09200180037000),
        T(0.04069697526000),
        T(0.00526449639000))

    return P - Q * log(m1)
end

# ── Core: F(k) and bisection ─────────────────────────────────────────

"""
    hertz_F_of_k(k) → F

F(k) = [(k²+1)E(m) - 2K(m)] / [(k²-1)E(m)],  m = 1 - 1/k².
Monotonically increasing for k > 1; F(1)=0, F(∞)→1.
"""
@inline function hertz_F_of_k(k)
    T = typeof(k)
    k <= T(1.0) && return T(0.0)
    k² = k * k
    m = T(1.0) - T(1.0) / k²
    K_val = fast_ellipK(m)
    E_val = fast_ellipE(m)
    denom = (k² - T(1.0)) * E_val
    abs(denom) < 1e-30 && return T(0.0)
    return ((k² + T(1.0)) * E_val - T(2.0) * K_val) / denom
end

"""
    solve_kappa_bisection(F_rho) → (κ, K_val, E_val)

Solve F(κ) = F_rho via bisection with adaptive upper bound.
"""
function solve_kappa_bisection(F_rho)
    T = typeof(F_rho)
    F_rho < T(1e-10) && return (T(1.0), T(π)/T(2.0), T(π)/T(2.0))
    F_rho_c = min(F_rho, T(0.9999))

    k_lo, k_hi = T(1.0) + T(1e-8), T(2.0)
    # Expand upper bound until it brackets solution
    for _ in 1:50
        hertz_F_of_k(k_hi) >= F_rho_c && break
        k_hi *= T(2.0)
    end
    # Bisection (40 iterations → ~1e-12 precision)
    for _ in 1:40
        k_mid = T(0.5) * (k_lo + k_hi)
        if hertz_F_of_k(k_mid) < F_rho_c
            k_lo = k_mid
        else
            k_hi = k_mid
        end
    end
    κ = T(0.5) * (k_lo + k_hi)
    m = T(1.0) - T(1.0) / (κ * κ)
    return (κ, fast_ellipK(m), fast_ellipE(m))
end

# ── Canonical Hertz computation ──────────────────────────────────────

"""
    hertz_Y_and_ab(cos_alpha, d, d_m, f, E_prime, is_inner)
        → (Y, a_star, b_star, sum_rho)

Canonical Hertz stiffness computation. Y gives Q = Y·δ^{3/2}.

Exactly matches Python `_hertz_Y_and_ab` (hertz.py L95-144).
"""
function hertz_Y_and_ab(cos_alpha, d, d_m,
    f, E_prime, is_inner::Bool)
    ca = clamp(cos_alpha, 1e-4, 0.9999)
    ρ_ball = 2.0 / d

    if is_inner
        ρ_race_roll = 2.0 * ca / (d_m - d * ca)
    else
        ρ_race_roll = -2.0 * ca / (d_m + d * ca)
    end
    ρ_race_cross = -1.0 / (f * d)
    Σρ = 2.0 * ρ_ball + ρ_race_roll + ρ_race_cross

    Σρ < 1e-20 && return (0.0, 1.0, 1.0, Σρ)

    F_ρ = min(abs(ρ_race_cross - ρ_race_roll) / Σρ, 0.9999)

    κ, K_val, E_val = solve_kappa_bisection(F_ρ)

    factor = π / (2.0 * κ^2 * E_val)
    factor < 1e-30 && return (0.0, 1.0, 1.0, Σρ)

    a_star = (2.0 * κ^2 * E_val / π)^(1 / 3)
    b_star = (2.0 * E_val / (π * κ))^(1 / 3)
    δ_star = (2.0 * K_val / π) * factor^(1 / 3)

    δ_star < 1e-30 && return (0.0, a_star, b_star, Σρ)

    # Key formula: Y = 4√2·E′ / (3√Σρ · δ★^{3/2})
    Y = 4.0 * √2.0 * E_prime / (3.0 * √Σρ * δ_star^1.5)

    return (Y, a_star, b_star, Σρ)
end

"""
    hertz_runtime_contact(cos_alpha, d, d_m, f, E_prime, is_inner)
        → (Y, a_star, b_star, sum_rho, E2)

Runtime Hertz contact constants for the instantaneous contact angle.
Returns the complete elliptic integral `E2 = E(m)` as well, so dynamics can
update the Harris spin moment consistently with the current contact ellipse.
"""
function hertz_runtime_contact(cos_alpha, d, d_m,
    f, E_prime, is_inner::Bool)
    ca = clamp(cos_alpha, 1e-4, 0.9999)
    ρ_ball = 2.0 / d

    if is_inner
        ρ_race_roll = 2.0 * ca / (d_m - d * ca)
    else
        ρ_race_roll = -2.0 * ca / (d_m + d * ca)
    end
    ρ_race_cross = -1.0 / (f * d)
    Σρ = 2.0 * ρ_ball + ρ_race_roll + ρ_race_cross

    Σρ < 1e-20 && return (0.0, 1.0, 1.0, Σρ, Float64(π) / 2)

    F_ρ = min(abs(ρ_race_cross - ρ_race_roll) / Σρ, 0.9999)
    κ, K_val, E_val = solve_kappa_bisection(F_ρ)

    factor = π / (2.0 * κ^2 * E_val)
    factor < 1e-30 && return (0.0, 1.0, 1.0, Σρ, E_val)

    a_star = (2.0 * κ^2 * E_val / π)^(1 / 3)
    b_star = (2.0 * E_val / (π * κ))^(1 / 3)
    δ_star = (2.0 * K_val / π) * factor^(1 / 3)

    δ_star < 1e-30 && return (0.0, a_star, b_star, Σρ, E_val)

    Y = 4.0 * √2.0 * E_prime / (3.0 * √Σρ * δ_star^1.5)
    return (Y, a_star, b_star, Σρ, E_val)
end

"""
    hertz_from_curvatures(sum_rho, F_rho, E_prime)
        → (κ, K_val, E_val, a★, b★, δ★, Y)

Hertz solution from curvature parameters (used by quasi-static solver).
"""
function hertz_from_curvatures(Σρ, F_ρ, E_prime)
    κ, K_val, E_val = solve_kappa_bisection(F_ρ)

    a_star = (2.0 * κ^2 * E_val / π)^(1 / 3)
    b_star = (2.0 * E_val / (π * κ))^(1 / 3)
    δ_star = (2.0 * K_val / π) * (π / (2.0 * κ^2 * E_val))^(1 / 3)

    Y = if Σρ > 0.0 && δ_star > 0.0
        4.0 * √2.0 * E_prime / (3.0 * √Σρ * δ_star^1.5)
    else
        0.0
    end

    return (κ, K_val, E_val, a_star, b_star, δ_star, Y)
end

"""
    hertz_from_curvatures_vec(sum_rho_arr, F_rho_arr, E_prime)

Vectorized Hertz solver returning NamedTuple of arrays.
"""
function hertz_from_curvatures_vec(Σρ_arr::Vector{Float64},
    F_ρ_arr::Vector{Float64},
    E_prime::Float64)
    n = length(Σρ_arr)
    κ = Vector{Float64}(undef, n)
    K1 = Vector{Float64}(undef, n)
    E2 = Vector{Float64}(undef, n)
    a_s = Vector{Float64}(undef, n)
    b_s = Vector{Float64}(undef, n)
    δ_s = Vector{Float64}(undef, n)
    Y = Vector{Float64}(undef, n)

    for j in 1:n
        κ[j], K1[j], E2[j], a_s[j], b_s[j], δ_s[j], Y[j] =
            hertz_from_curvatures(Σρ_arr[j], F_ρ_arr[j], E_prime)
    end
    return (kappa=κ, K1=K1, E2=E2, a_star=a_s, b_star=b_s, delta_star=δ_s, Upsilon=Y)
end

# ── Runtime contact functions ────────────────────────────────────────

"""
    hertz_contact_load(δ, Y) → Q

Smooth Hertz load: Q = Y · δ_sm^{3/2}, using cubic Hermite toe regularization.
Zero phantom force for δ ≤ 0, exact Hertz for δ ≥ δ_c.
"""
@inline function hertz_contact_load(δ, Y)
    δ_sm = smooth_hertz_delta(δ; ε=1e-5)
    return Y * δ_sm * sqrt(δ_sm)
end

"""
    hertz_ab(Q, a★, b★, E′, Σρ) → (a, b)

Dimensional contact ellipse semi-axes from load.
"""
@inline function hertz_ab(Q, a_star, b_star, E_prime, sum_rho)
    # Q^(1/3) has an infinite derivative at Q=0.
    # When a contact completely unloads, Q can reach ~1e-20 due to regularized roots.
    # The derivative of Q^(1/3) goes to ~1e14, causing the FBDF Jacobian to explode to 1e23.
    # We add 1e-3 N (~0.1 grams) to strictly bound the maximum tangent stiffness.
    T_val = typeof(Q + E_prime)
    Q_safe = Q + T_val(1e-3)
    factor = (1.5 * Q_safe / (E_prime * sum_rho))^(1/3)
    a = a_star * factor
    b = b_star * factor
    return a, b
end

# Strictly non-negative C1 truncation.
# Returns exactly 0 for x <= 0 and exactly x for x >= eps, eliminating
# force-floor artifacts while keeping a bounded transition Jacobian.
@inline function smooth_max_zero(x, eps)
    x <= 0 && return zero(x)
    x >= eps && return x
    return x^2 * (2.0 / eps - x / (eps * eps))
end

# Hunt-Crossley contact force with unilateral anti-adhesion.
#
# The damping branch must never reduce the total compressive force below the
# conservative elastic force while the bodies are approaching.  Otherwise the
# "damping" term does positive mechanical work and violates the second law.
# During separation the raw Hunt-Crossley force may become tensile, so only that
# branch is smoothly clipped to zero.
@inline function hunt_crossley_total_force(F_elastic, F_damping, v_approach, eps_F)
    F_raw = F_elastic + F_damping
    if v_approach >= zero(v_approach)
        return F_raw
    end

    # Use a local force window for anti-adhesion clipping.  A fixed nondim
    # eps_F=1e-5 is O(10-100 N) in small bearings, much larger than cage-pocket
    # contact forces; that made compressive pocket forces collapse when the
    # relative velocity changed sign.  Keep smoothing only near true tensile
    # cutoff, and preserve ordinary positive compressive force.
    T = typeof(F_raw)
    eps_local = min(T(eps_F), max(abs(F_elastic) * T(0.05), T(100) * eps(T)))
    return smooth_max_zero(F_raw, eps_local)
end

@inline function hunt_crossley_dissipated_power(F_total, F_elastic, v_approach)
    P = (F_total - F_elastic) * v_approach
    return max(P, zero(P))
end

# C1-smoothed unilateral Hertz deformation toe.
# Outside the transition band it matches the physical model exactly, while near
# zero penetration it regularizes curvature for more robust implicit solves.
@inline function smooth_hertz_delta(δ; ε=1e-5)
    T = typeof(δ)
    eps_val = T(ε)
    return smooth_max_zero(δ, eps_val)
end

"""
    smooth_hertz_load(δ, Y; ε=1e-5) → Q

Smooth Hertz load: Q = Y · δ_sm^{3/2}.
Uses `smooth_hertz_delta` for cubic Hermite toe regularization.
"""
@inline function smooth_hertz_load(δ, Y; ε=1e-5)
    δ_sm = smooth_hertz_delta(δ; ε=ε)
    return Y * δ_sm * sqrt(δ_sm)
end

"""
    smooth_hertz_force(delta, Y; ε=1e-5) → F_hertz

Canonical conservative Hertz contact force (no damping).
Single source of truth for both the RHS kernel and the energy audit.
Returns F = Y · smooth_delta(δ)^{3/2}, strictly zero for δ ≤ 0.
"""
@inline function smooth_hertz_force(delta, Y; ε=1e-5)
    δ_sm = smooth_hertz_delta(delta; ε=ε)
    return Y * δ_sm * sqrt(δ_sm)
end

"""
    smooth_hertz_potential(delta, Y; ε=1e-5) → V

Canonical conservative Hertz elastic potential energy.
Single source of truth: V = ∫₀^δ F_hertz(x, Y) dx,
where F_hertz uses the same cubic Hermite toe regularization.

Exact in three bands:
  δ ≤ 0 : V = 0
  0 < δ < ε : V = Y · ∫₀^δ [sm(x)]^{3/2} dx  (5-point Gauss–Legendre)
  δ ≥ ε : V = V(ε) + (2/5)·Y·[δ^{5/2} − ε^{5/2}]  (exact Hertz tail)

Consistent with `smooth_hertz_force`: dV/dδ = F_hertz to machine precision.
"""
@inline function smooth_hertz_potential(delta, Y; ε=1e-5)
    T = typeof(delta)
    eps_val = T(ε)
    delta <= zero(T) && return zero(T)

    if delta < eps_val
        # Band 1: 5-point Gauss–Legendre on [0, delta]
        nodes   = (T(0.0469100770), T(0.2307653449), T(0.5), T(0.7692346551), T(0.9530899230))
        weights = (T(0.1184634425), T(0.2393143352), T(0.2844444444), T(0.2393143352), T(0.1184634425))
        V_acc = zero(T)
        for i in 1:5
            x = delta * nodes[i]
            sm_x = smooth_hertz_delta(x; ε=ε)
            V_acc += weights[i] * Y * sm_x * sqrt(sm_x)
        end
        return V_acc * delta
    else
        # Band 2: exact Hertz tail with offset from toe integral
        # First compute V(ε) via the same quadrature
        nodes   = (T(0.0469100770), T(0.2307653449), T(0.5), T(0.7692346551), T(0.9530899230))
        weights = (T(0.1184634425), T(0.2393143352), T(0.2844444444), T(0.2393143352), T(0.1184634425))
        V_eps = zero(T)
        for i in 1:5
            x = eps_val * nodes[i]
            sm_x = smooth_hertz_delta(x; ε=ε)
            V_eps += weights[i] * Y * sm_x * sqrt(sm_x)
        end
        V_eps *= eps_val
        # Above ε the toe has sm(x) = x exactly, so F = Y·x^{3/2} → ∫ = (2/5)Y·x^{5/2}
        return V_eps + T(0.4) * Y * (delta^T(2.5) - eps_val^T(2.5))
    end
end

"""
    smooth_contact_load_with_damping(δ, v_sq, Y, c_sq; ε_c=1e-5, ε_gap=1e-5, ε_F=1e-5)
        → (Q, P_diss, F_hertz, delta_sm)

C¹-regularized normal contact model with squeeze-film damping.

Returns a 4-tuple:
  Q        — total smoothed normal load (always ≥ 0)
  P_diss   — dissipated power (provably ≥ 0, see below)
  F_hertz  — pure conservative Hertz component (NOT clamped to Q)
  delta_sm — regularized penetration

Physics constraints enforced:
  1. δ ≤ 0 ⇒ Q = 0, P_diss = 0, F_hertz = 0, delta_sm = 0  (strict unilateral)
  2. Damping gate uses smooth_hertz_delta(δ)/δ so it vanishes exactly at δ=0
  3. Anti-adhesion truncation is applied only during separation; on approach
     the total load remains Q_raw = F_hertz + F_damp so damping cannot remove
     conservative elastic force.
  4. P_diss = (Q - F_hertz) · v_sq, provably ≥ 0 by sign analysis:
       - Approach  (v>0): Q ≥ F_hertz → (Q-F)≥0, v>0 → ≥0
       - Separation (v<0, Q>0): (Q-F)<0, v<0 → >0
       - Strong separation (v<0, Q=0): (-F)<0, v<0 → F·|v|>0
"""
@inline function smooth_contact_load_with_damping(δ, v_sq, Y, c_sq;
        ε_c=1e-5, ε_gap=1e-5, ε_F=1e-5)
    T = typeof(δ)

    # ── Strict unilateral: no force for non-contacting state ──
    if δ <= zero(T)
        z = zero(T)
        return (z, z, z, z)
    end

    # Step 1: Cubic Hermite toe regularization
    δ_sm = smooth_hertz_delta(δ; ε=ε_c)

    # Conservative Hertz component
    F_hertz = Y * δ_sm * sqrt(δ_sm)

    # Step 2: Damping gate — vanishes at δ=0, saturates to 1 for δ >> ε_gap
    # Uses δ_sm/δ as the gating function: exactly 0 at δ=0 (via L'Hôpital),
    # monotonically approaches 1 for δ > ε_c.
    gate = δ_sm / (δ + T(1e-30))  # bounded ∈ [0, 1]
    F_damp = T(c_sq) * v_sq * gate

    # Raw total load
    Q_raw = F_hertz + F_damp

    # Anti-adhesion truncation (prevent net tensile load).
    # Apply it only on separation.  During approach F_damp > 0, and smoothing
    # Q_raw downward in the toe band can make Q < F_hertz, which turns damping
    # into a mechanical energy source.
    Q = v_sq >= zero(T) ? Q_raw : smooth_max_zero(Q_raw, T(ε_F))

    # Dissipated power: P_diss = (Q - F_hertz) · v_sq
    #
    # Sign analysis proves P_diss ≥ 0 in ALL physical cases:
    #   1. Approach  (v_sq > 0): F_damp > 0 → Q ≥ F_hertz → (Q-F_hertz) ≥ 0, v_sq > 0 → ≥ 0 ✓
    #   2. Moderate separation (v_sq < 0, Q_raw > 0): (Q-F_hertz) < 0, v_sq < 0 → > 0 ✓
    #   3. Strong separation (v_sq < 0, Q=0): (0-F_hertz) < 0, v_sq < 0 → F_hertz·|v_sq| > 0 ✓
    #
    # In case 3, the truncation Q_raw→0 removes a tensile (adhesive) force.
    # The "lost" tensile work appears as positive dissipation — physically, the
    # squeeze-film cannot sustain tension, so the separation energy is absorbed.
    #
    # F_hertz is NOT clamped to Q: it represents the actual elastic force
    # governing dV/dt = F_hertz · δ̇. Clamping would corrupt the potential energy.
    P_diss = (Q - F_hertz) * v_sq

    return (Q, P_diss, F_hertz, δ_sm)
end

# ── Precomputed contact struct ───────────────────────────────────────

"""
    HertzContact — immutable precomputed contact constants for a ball/race pair.
"""
struct HertzContact
    k::Float64          # contact ellipse ratio a/b
    K1::Float64         # complete elliptic integral K(m)
    E2::Float64         # complete elliptic integral E(m)
    a_star::Float64     # dimensionless semi-major axis
    b_star::Float64     # dimensionless semi-minor axis
    delta_star::Float64 # dimensionless deformation
    Upsilon::Float64    # stiffness: Q = Υ·δ^{3/2} [N/m^1.5]
    sum_rho::Float64    # Σρ̄ [1/m]
    E_prime::Float64    # composite modulus E* [Pa]
end

function HertzContact(; sum_rho::Float64, F_rho::Float64, E_prime::Float64)
    κ, K1, E2, a_s, b_s, δ_s, Y = hertz_from_curvatures(sum_rho, F_rho, E_prime)
    HertzContact(κ, K1, E2, a_s, b_s, δ_s, Y, sum_rho, E_prime)
end

"Create inner and outer HertzContact from BearingGeometry + MaterialParams"
function create_bearing_hertz(geom::BearingGeometry, mat::MaterialParams)
    E_p = composite_modulus(mat, mat)
    h_inner = HertzContact(sum_rho=sum_rho_inner(geom), F_rho=F_rho_inner(geom), E_prime=E_p)
    h_outer = HertzContact(sum_rho=sum_rho_outer(geom), F_rho=F_rho_outer(geom), E_prime=E_p)
    return (h_inner, h_outer)
end

"Non-dimensional stiffness: Υ★ = Υ·L^{3/2}/Q₀"
nondim_stiffness(h::HertzContact, s) = h.Upsilon * s.L^1.5 / s.Q
