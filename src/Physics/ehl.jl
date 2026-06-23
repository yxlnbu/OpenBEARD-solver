# =====================================================================
# Physics/ehl.jl — Elastohydrodynamic Lubrication film thickness
# # Port of ehl_traction.py film thickness and viscosity functions.
# Stateless pure functions: (params_in) → (h, ϕ_T)
# Generic types: supports Float64 and ForwardDiff.Dual
# =====================================================================

"""
    viscosity(p, T, lub) → μ

Lubricant dynamic viscosity at given pressure and temperature.
μ = μ₀ · exp(α·p + β·(T₀ - T))
"""
@inline function viscosity(p, T, lub::LubricantParams)
    exponent = lub.alpha_pv * p + lub.beta_temp * (lub.T_0 - T)
    exponent = clamp(exponent, -30.0, 30.0)  # overflow protection
    return lub.mu_0 * exp(exponent)
end

"""
    thermal_correction(μ₀, u_mean, K_th, T₀) → ϕ_T

Thermal correction factor for film thickness.
ϕ_T ≈ 1/(1 + 0.1·Q_m^{0.64}), Q_m = 2μ₀u²/(K_th·T₀)
"""
@inline function thermal_correction(μ₀, u_mean, K_th, beta_temp)
    u² = u_mean^2
    T_ret = typeof(μ₀ * u²)
    (u² < 1e-30 || K_th < 1e-30 || beta_temp < 1e-10) && return one(T_ret)
    Q_m = 4.0 * beta_temp * μ₀ * u² / K_th
    return 1.0 / (1.0 + 0.1 * Q_m^0.64)
end

"""
    film_thickness_hd(u_mean, Q, E_prime, R_eff, κ_e, μ₀, α_pv, K_th, T₀) → h

Hamrock-Dowson central film thickness with thermal correction.
h/R = 2.69·U^{0.67}·G^{0.53}·(1 - 0.61·exp(-0.73κ))/W^{0.067}
"""
function film_thickness_hd(u_mean, Q, E_prime, R_eff, κ_e,
    μ₀, α_pv, K_th, beta_temp)
    T_ret = typeof(u_mean * Q)
    (abs(u_mean) < 1e-15 || E_prime < 1e-10 || R_eff < 1e-15) && return zero(T_ret)

    E_2star = 2.0 * E_prime   # EHL convention E' = 2E*

    # Dimensionless groups
    U_param = μ₀ * abs(u_mean) / (E_2star * R_eff)
    G_param = α_pv * E_2star
    W_param = max(abs(Q) / (E_2star * R_eff^2), 1e-30)

    # Log-domain computation to avoid underflow
    ln_h_R = log(2.69) + 0.67 * log(U_param + 1e-30) +
             0.53 * log(G_param + 1e-30) - 0.067 * log(W_param)

    # Ellipticity correction
    ellip_corr = 1.0 - 0.61 * exp(-0.73 * κ_e)

    h = R_eff * exp(ln_h_R) * ellip_corr

    # Thermal correction
    ϕ_T = thermal_correction(μ₀, u_mean, K_th, beta_temp)
    h *= ϕ_T

    # ── Unloaded-contact gate ──
    # Hamrock-Dowson presumes a *loaded* EHL conjunction; its weak h ∝ W^{-0.067}
    # dependence makes h diverge (→∞) as the load W → 0, so a separated contact
    # (δ ≤ 0 ⇒ Q → 0) would otherwise report a large, unphysical film (e.g. the
    # ~45x-inflated h_i seen at unloaded inner contacts). Physically: no load ⇒ no
    # EHL film. Gate by the dimensionless load relative to the lower bound of H-D
    # validity (W_min ≈ 1e-8 ⇔ Q ≈ 0.2 N here); genuinely loaded contacts (W ≫
    # W_min) and the QS-based thermal-conductance path (Q ~ tens of N) are
    # unaffected. C^∞ smooth so it never harms Jacobian conditioning.
    W_min = T_ret(1e-8)
    load_gate = W_param / (W_param + W_min)
    h *= load_gate

    return max(h, zero(T_ret))
end

"""
    thermal_reduction_film(μ₀, β, u_mean, K_th, p_max, E′, S) → φ_T

Harris–Kotzalas-class thermal film-reduction factor (the form used by Gupta's
ADORE/ADORE-QS):

    φ_T = [1 − 13.2·(p_max/E′)·L^0.42] / [1 + 0.213·(1 + 2.23·S^0.83)·L^0.64]

with thermal loading parameter `L = μ₀·β·ū²/k`, maximum Hertz pressure `p_max`,
plane-strain modulus `E′ = E/(1−ν²) = 2E*`, and slide-to-roll ratio
`S = |v_slip|/ū`. Inlet shear heating (denominator) + pressure-dependent inlet
viscosity loss (numerator). Verified against ADORE-QS 8.50's printed per-contact
"Reduction Factor" to 5 decimals at 100 rpm (0.98912/0.98727 vs 0.9891/0.9872)
and to the input-conditioning limit (~20 %) at 25 krpm where the numerator
approaches zero. Opt-in via `LubricantParams.kthermal_film = 1` — much stronger
(and more realistic) than the legacy inline Cheng-style `thermal_correction` at
high entrainment speeds (0.013 vs 0.17 at 100 m/s).
"""
@inline function thermal_reduction_film(mu0, beta_temp, u_mean, K_th, p_max, E_prime, S)
    T = typeof(mu0 * u_mean + p_max)
    (K_th < 1e-30 || beta_temp < 1e-12 || E_prime < 1e-10) && return one(T)
    L = mu0 * beta_temp * u_mean^2 / K_th + T(1e-30)
    S_pos = abs(S) + T(1e-12)
    num = T(1.0) - T(13.2) * (max(p_max, zero(T)) / E_prime) * L^T(0.42)
    den = T(1.0) + T(0.213) * (T(1.0) + T(2.23) * S_pos^T(0.83)) * L^T(0.64)
    # Numerator → 0 marks total inlet-viscosity collapse; floor keeps the film
    # positive and the Jacobian finite (film is load-gated anyway down there).
    return clamp(num, T(0.005), T(1.0)) / den
end

"""
    film_thickness_hd_min(u_mean, Q, E_prime, R_eff, κ_e, μ₀, α_pv, K_th, beta_temp) → h_min

Hamrock–Dowson MINIMUM film thickness (1977):
h_min/R = 3.63·U^{0.68}·G^{0.49}·W^{-0.073}·(1 - exp(-0.68κ))

Same dimensionless groups, E′ = 2E* convention, thermal inlet-shear correction
and unloaded-contact gate as `film_thickness_hd`. Used for the film parameter
Λ = h_min/σ that gauges the mixed-lubrication regime. The numerical correction
table applies to the central film only; h_min uses the bare H-D formula.
"""
function film_thickness_hd_min(u_mean, Q, E_prime, R_eff, κ_e,
    μ₀, α_pv, K_th, beta_temp)
    T_ret = typeof(u_mean * Q)
    (abs(u_mean) < 1e-15 || E_prime < 1e-10 || R_eff < 1e-15) && return zero(T_ret)

    E_2star = 2.0 * E_prime   # EHL convention E' = 2E*

    U_param = μ₀ * abs(u_mean) / (E_2star * R_eff)
    G_param = α_pv * E_2star
    W_param = max(abs(Q) / (E_2star * R_eff^2), 1e-30)

    ln_h_R = log(3.63) + 0.68 * log(U_param + 1e-30) +
             0.49 * log(G_param + 1e-30) - 0.073 * log(W_param)

    ellip_corr = 1.0 - exp(-0.68 * κ_e)

    h = R_eff * exp(ln_h_R) * ellip_corr
    h *= thermal_correction(μ₀, u_mean, K_th, beta_temp)

    W_min = T_ret(1e-8)
    h *= W_param / (W_param + W_min)

    return max(h, zero(T_ret))
end

"""
    film_thickness_2d_multigrid(u_mean, Q, E_prime, R_eff, κ_e, μ₀, α_pv, K_th, beta_temp; n_nodes=65) → h_c

Corrected 2D EHL film thickness.

When a precomputed FMG-FAS correction table is loaded (via `set_ehl_correction_table!`),
the Hamrock-Dowson result is multiplied by φ(U, W, κe) to match numerical precision.
Otherwise, falls back to the standard H-D formula.
"""
function film_thickness_2d_multigrid(u_mean, Q, E_prime, R_eff, κ_e, μ₀, α_pv, K_th, beta_temp; n_nodes=65)
    h_hd = film_thickness_hd(u_mean, Q, E_prime, R_eff, κ_e, μ₀, α_pv, K_th, beta_temp)

    # Apply correction table if available
    tab = EHL_CORRECTION_TABLE[]
    if tab !== nothing
        E_2star = 2.0 * E_prime
        U_param = μ₀ * abs(u_mean) / (E_2star * R_eff + 1e-30)
        W_param = max(abs(Q) / (E_2star * R_eff^2 + 1e-30), 1e-30)
        phi = lookup_correction(tab, U_param, W_param, κ_e)
        return h_hd * phi
    end

    return h_hd
end

# ── Global correction table reference ──────────────────────────────

"""Global reference to the loaded EHL correction table (nothing = disabled)."""
const EHL_CORRECTION_TABLE = Ref{Union{Nothing, EHLCorrectionTable}}(nothing)

"""
    set_ehl_correction_table!(tab::EHLCorrectionTable)

Load a precomputed correction table into the global reference.
All subsequent calls to `film_thickness_2d_multigrid` will apply corrections.
"""
function set_ehl_correction_table!(tab::EHLCorrectionTable)
    EHL_CORRECTION_TABLE[] = tab
    nU, nW, nK = size(tab.phi)
    @printf("  EHL correction table loaded: %d × %d × %d\n", nU, nW, nK)
    @printf("  U range: [10^%.1f, 10^%.1f], W range: [10^%.1f, 10^%.1f], κ: [%.1f, %.1f]\n",
            tab.log_U[1], tab.log_U[end], tab.log_W[1], tab.log_W[end], tab.κ[1], tab.κ[end])
end

"""
    clear_ehl_correction_table!()

Disable the correction table, reverting to standard H-D formula.
"""
function clear_ehl_correction_table!()
    EHL_CORRECTION_TABLE[] = nothing
end


