# =====================================================================
# Physics/traction.jl — 4-parameter traction curve + spin moment
# # Port of dynamics_numba.py::_traction_coeff, _spin_moment
# Generic types: supports Float64 and ForwardDiff.Dual
# =====================================================================

"""
    traction_coefficient(u_abs, A, B, C, D) → κ

4-parameter SKF traction curve: κ = (A + B·u)·exp(-C·u) + D.
Includes micro-gradient (1e-6·u) to stabilise Jacobian.
"""
@inline function traction_coefficient(u_abs, A, B, C, D)
    κ = (A + B * u_abs) * exp(-C * u_abs) + D + 1e-6 * u_abs
    return κ
end

"""
    tehd_traction_coefficient(...)

Lumped thermo-elasto-hydrodynamic (TEHD) traction model embedding:
1. Macro isothermal 4-parameter traction (SKF curve)
2. Bair-Winer LSS truncation (Limiting Shear Stress)
3. Archard contact flash temperature
4. Nahme viscosity thermal softening
5. Shear Wave Speed limit (High-slip regime physical cap)
"""
@inline function tehd_traction_coefficient(u_abs, P_mean, b_hz, u_entrain,
    A, B, C, D, Lambda_LSS, beta_temp, effusivity)

    T_ret = typeof(u_abs * P_mean)
    eps_v = T_ret(1e-6)
    u_s_smooth = abs(u_abs) + eps_v

    # 1. Isothermal SKF traction
    mu_iso = (A + B * u_s_smooth) * exp(-C * u_s_smooth) + D
    (P_mean <= eps_v) && return mu_iso

    # 2. Bair-Winer LSS truncation
    mu_eff = mu_iso / hypot(T_ret(1.0), mu_iso / (Lambda_LSS + eps_v))

    # 3. Archard contact flash temperature (Predictor)
    q_heat_pred = mu_eff * P_mean * u_s_smooth
    u_entrain_eff = abs(u_entrain) + T_ret(0.5) * u_s_smooth
    # Archard moving heat source formula: ΔT = 1.11 * q * √(L_char) / (effusivity * √u)
    flash_term = (T_ret(1.11) * sqrt(abs(b_hz) + eps_v)) / (T_ret(effusivity) * sqrt(u_entrain_eff + eps_v))
    dT_flash_pred = flash_term * q_heat_pred

    # 4. Nahme thermal softening (Corrector)
    phi_T_pred = T_ret(1.0) / sqrt(T_ret(1.0) + beta_temp * dT_flash_pred)
    q_heat_corr = q_heat_pred * phi_T_pred
    dT_flash_corr = flash_term * q_heat_corr
    phi_T = T_ret(1.0) / sqrt(T_ret(1.0) + beta_temp * dT_flash_corr)

    return mu_eff * phi_T
end

"""
    spin_moment(ω_spin, Q, a, b, μ_spin, E2) → M_spin

Harris spin friction moment with precomputed elliptic integral.
M_spin = (3/8)·μ·Q·a·E2 · tanh(ω/ε)
E2 = complete elliptic integral E(m) precomputed from contact geometry.

Note: `b` (minor semi-axis) is accepted for API uniformity with callers
that unpack both semi-axes, but is not used in the Harris formula.
"""
function spin_moment(ω_spin, Q, a, b, μ_spin, E2)
    Q < 1e-15 && return zero(Q)
    a < 1e-15 && return zero(a)

    # Harris formula: M_s = (3/8) μ Q a E(m)
    M = (3.0 / 8.0) * μ_spin * Q * a * E2

    # C∞ sign function: tanh(ω_spin/ε_spin)
    ε_spin = 1.0  # [rad/s] transition width
    sign_smooth = tanh(ω_spin / ε_spin)

    return M * sign_smooth
end

# ── Active quadrature: 5×8 = 40 points ──
# Radial:  5-point Gauss–Legendre on [0,1] (variable substitution u = ρ²)
# Azimuth: 8-point uniform sampling at θ = (i-1)·π/4 (periodic trapezoidal rule,
#          which is spectrally accurate for the 2π-periodic integrand).
# Validated: <1% relative error vs 40-point reference for NASA 120mm bearing.
const TRACTION_N_RADIAL = 5
const TRACTION_NTHETA = 8

# GL5 on [0,1]
const TRACTION_NODES = SVector{5, Float64}(
    0.046910077030668, 0.230765344947158, 0.5, 0.769234655052842, 0.953089922969332
)
const TRACTION_WEIGHTS = SVector{5, Float64}(
    0.118463442528095, 0.239314335249683, 0.284444444444444, 0.239314335249683, 0.118463442528095
)
const TRACTION_RHO = SVector{5, Float64}(   # ρ = √u
    0.216587342728954, 0.480380416906390, 0.707106781186548, 0.877060234563810, 0.976263244708785
)
# 8 azimuthal points at θ = (i-1)*π/4
const TRACTION_SIN_THETA = SVector{8, Float64}(
    0.0, 0.7071067811865475, 1.0, 0.7071067811865476, 0.0, -0.7071067811865475, -1.0, -0.7071067811865476
)
const TRACTION_COS_THETA = SVector{8, Float64}(
    1.0, 0.7071067811865476, 0.0, -0.7071067811865475, -1.0, -0.7071067811865476, 0.0, 0.7071067811865475
)

# Ultra-low-speed regularization for traction onset.
# Defaults are set here; __init__() in OpenTBEAD.jl re-reads ENV at every load
# so that child processes (spawned by run_sequence.jl) pick up env-var overrides
# even when running from a precompiled cache.
# # A prior v_ref scan showed that without this regularization (or with v_ref
# too small, ≤ 1e-4) the SKF four-parameter intercept kappa_0 is effectively
# a Heaviside step at v→0, injecting a |A|·δ(v) term into the Jacobian and
# collapsing the FBDF step size to O(1e-9) s. Sweet spot observed at
#     v_ref = 3e-4   →  dt saturates at h_max within ~2000 inner steps.
#   Baseline / v_ref=1e-4 / v_ref=1e-5 all collapse.
#   v_ref=1e-3 slightly over-smooths (dt ≈ 6 µs, still OK).
# Enabled by default; env vars can still override in either direction.
const TRACTION_ULTRALOW_REG_ENABLED = Ref(true)
const TRACTION_ULTRALOW_REG_VREF    = Ref(3e-4)

@inline function regularized_traction_intercept(v_mag, A, D, ::Type{T}) where {T}
    if !TRACTION_ULTRALOW_REG_ENABLED[]
        return A
    end
    kappa_0 = A + D
    v_ref = T(TRACTION_ULTRALOW_REG_VREF[])
    return kappa_0 * tanh(v_mag / v_ref) - D
end

"""
    fast_erfc(x) → erfc(x), x ≥ 0

Complementary error function, Abramowitz & Stegun 7.1.26 rational
approximation (|ε| ≤ 1.5e-7) — same A&S-polynomial approach as the elliptic
integrals in hertz.jl; avoids a SpecialFunctions dependency in the hot loop.
"""
@inline function fast_erfc(x)
    T = typeof(x)
    t = T(1) / (T(1) + T(0.3275911) * x)
    poly = t * @evalpoly(t, T(0.254829592), T(-0.284496736), T(1.421413741),
                            T(-1.453152027), T(1.061405429))
    return poly * exp(-x * x)
end

# Roelands pressure-viscosity (numerically stable alternative to Barus exp(αp)
# at GPa-level Hertz pressures): η(p) = η₀·exp[(ln η₀ + 9.67)((1 + p/p_r)^Z − 1)]
# with p_r = 1.96e8 Pa and Z chosen so dln η/dp|₀ = α (matches the measured
# pressure-viscosity coefficient at ambient pressure).
const ROELANDS_PR = 1.96e8

@inline function roelands_viscosity(eta0, alpha_pv, p)
    T = typeof(eta0 * p)
    p_pos = max(p, zero(T))
    lnfac = log(eta0) + T(9.67)          # ln(η₀/η_∞), η_∞ = 6.31e-5 Pa·s
    lnfac <= zero(T) && return T(eta0)   # degenerate ultra-thin oils: fall back
    Z_roe = alpha_pv * T(ROELANDS_PR) / lnfac
    expo = lnfac * ((T(1) + p_pos / T(ROELANDS_PR))^Z_roe - T(1))
    return eta0 * exp(min(expo, T(40.0)))  # overflow guard; LSS caps τ anyway
end

"""
    integrate_tehd_contact_force(u_roll, u_side, P_mean, a_hz, b_hz, u_entrain,
                                 ω_spin, ω_roll_abs, R_ball, f_geom,
                                 A, B, C, D, Lambda_LSS, beta_temp, effusivity;
                                 flash_length=nothing)
        → (F_roll, F_side, H_slide, H_spin, M_spin)

Integrate local TEHD shear stress over the Hertz ellipse using a 5×8 mixed
polar quadrature (5-point Gauss–Legendre radial × 8-point periodic trapezoidal
azimuthal; the latter is spectrally accurate on 2π-periodic integrands) and return:
- `F_roll`: signed net traction force along the rolling/sliding direction [N]
- `F_side`: signed net traction force along the lateral creepage direction [N]
- `H_slide`: signed sliding power = Σ(dF_roll · u_roll + dF_lat · u_side) [W]
- `H_spin`: spin-induced shear power contribution [W]
- `M_spin`: net spin friction torque about contact normal [N·m]

When `flash_length` is `nothing` (default), uses `b_hz` — the Hertz semi-axis
in the rolling direction — as the Jaeger/Archard moving-heat-source length
(the source dimension ALONG the surface velocity is what sets the flash
temperature of a fast-moving source).

This is a closer match to Gupta-style local contact mechanics than the older
`κ * Q` lumped traction surrogate.
"""
function integrate_tehd_contact_force(u_roll, u_side, P_mean, a_hz, b_hz, u_entrain,
    ω_spin, ω_roll_rel, R_ball, f_geom,
    A, B, C, D, Lambda_LSS, beta_temp, effusivity;
    flash_length=nothing,
    h_c=0.0, Lambda=Inf, tau_0=0.0, eta_base=0.0, alpha_pv=0.0, mu_bdry=0.0,
    G_ct=0.0, n_ct=0.625, a_ct=2.0)

    T_ret = typeof((u_roll + u_side) * P_mean + a_hz * b_hz + ω_spin * R_ball)
    eps_num = T_ret(1e-12)

    (P_mean <= eps_num || a_hz <= eps_num || b_hz <= eps_num || R_ball <= eps_num) &&
        return (zero(T_ret), zero(T_ret), zero(T_ret), zero(T_ret), zero(T_ret), zero(T_ret), zero(T_ret), zero(T_ret))

    p_max = T_ret(1.5) * P_mean
    conf_factor = (T_ret(2.0) * f_geom - T_ret(1.0)) / (T_ret(2.0) * f_geom)
    dtheta = T_ret(2.0 * π / TRACTION_NTHETA)

    u_roll_eff = sqrt(u_entrain^2 + T_ret(1e-6))
    flash_len = isnothing(flash_length) ? (b_hz + eps_num) : (flash_length + eps_num)

    # ── Mixed-lubrication boundary weight (opt-in: mu_bdry > 0) ──
    # Gaussian-roughness exceedance: with combined surface heights ~ N(0,σ²),
    # the probability that local asperity height exceeds the minimum film is
    # 2Φ(−Λ) = erfc(Λ/√2). w_b → 1 as Λ → 0 (boundary), → 0 for Λ ≳ 3 (full
    # film, the classic rule). Blended: τ = w_b·μ_bdry·p + (1−w_b)·τ_EHL.
    w_b = (mu_bdry > 0 && isfinite(Lambda)) ?
        T_ret(fast_erfc(max(Lambda, zero(Lambda)) / sqrt(2.0))) : zero(T_ret)
    w_f = T_ret(1.0) - w_b

    # ── Rheology branch gates (opt-in, need a resolved film) ──
    # Carreau–Yasuda: τ = η(p)·γ̇·[1 + (λγ̇)^a]^((n−1)/a), λ(p) = η(p)/G —
    # the "measured rheology" generalized-Newtonian class ADORE uses (its deck
    # prints G, n, a). Takes precedence over Ree–Eyring when both are set.
    # Ree–Eyring: τ = τ₀·asinh(η(p)·γ̇/τ₀). Both use γ̇ = v_slip/h_c, Roelands
    # η(p); the LSS cap and Jaeger flash-temperature softening apply downstream.
    use_carreau = (G_ct > 0) && (h_c > 1e-9) && (eta_base > 0)
    use_eyring = !use_carreau && (tau_0 > 0) && (h_c > 1e-9) && (eta_base > 0)
    inv_h = (use_eyring || use_carreau) ? T_ret(1.0) / T_ret(h_c) : zero(T_ret)
    tau0_T = T_ret(tau_0)
    G_ct_T = T_ret(G_ct)
    ct_exp = T_ret((n_ct - 1.0) / a_ct)
    a_ct_T = T_ret(a_ct)

    F_roll = zero(T_ret); F_side = zero(T_ret)
    H_slide = zero(T_ret); H_spin = zero(T_ret); H_total = zero(T_ret)
    # Isolated Heathcote differential-rolling dissipation.
    # H_heathcote := Σ dF_roll · u_heathcote   (appears as a subset of H_total).
    H_heathcote = zero(T_ret)
    M_spin = zero(T_ret); M_roll_res = zero(T_ret); M_yaw = zero(T_ret)

    # [物理修复] 相对滚动速度引起的曲面滑移补偿项 
    heathcote_coeff = ω_roll_rel * conf_factor / (T_ret(2.0) * R_ball)
    flash_coeff = T_ret(1.11) * sqrt(flash_len) / (T_ret(effusivity) * sqrt(u_roll_eff))

    @fastmath @inbounds for i_u in 1:TRACTION_N_RADIAL
        u_nd = T_ret(TRACTION_NODES[i_u])
        wu = T_ret(TRACTION_WEIGHTS[i_u])
        ρ_val = T_ret(TRACTION_RHO[i_u])
        p_local = p_max * sqrt(max(zero(T_ret), T_ret(1.0) - u_nd + eps_num))
        τ_lim_eff_sq = (Lambda_LSS * p_local)^2 + eps_num

        @inbounds for i_theta in 1:TRACTION_NTHETA
            s_th = T_ret(TRACTION_SIN_THETA[i_theta])
            c_th = T_ret(TRACTION_COS_THETA[i_theta])
            
            # [物理修复] 严格对齐长短轴关系：x_c横向对应半轴a，y_c滚动向对应半轴b
            x_c = a_hz * c_th * ρ_val
            y_c = b_hz * s_th * ρ_val

            u_heathcote = heathcote_coeff * x_c^2
            # Strict v = ω × r cross-product.
            # ω = (0,0,ω_spin), r = (x_c, y_c, 0) → v = (-ω·y_c, +ω·x_c, 0)
            # Old code had inverted signs (+ω·y, -ω·x) producing an irrotational flow field.
            v_micro_lat = -ω_spin * y_c
            v_micro_roll = ω_spin * x_c + u_heathcote

            v_lat = u_side + v_micro_lat
            v_roll = u_roll + v_micro_roll
            
            v_mag = sqrt(v_lat^2 + v_roll^2 + eps_num)
            if use_carreau
                # Carreau–Yasuda generalized-Newtonian shear at local pressure
                γ_dot = v_mag * inv_h
                η_p = roelands_viscosity(T_ret(eta_base), T_ret(alpha_pv), p_local)
                λγ = η_p * γ_dot / G_ct_T
                τ_iso = η_p * γ_dot * (T_ret(1.0) + λγ^a_ct_T)^ct_exp
            elseif use_eyring
                # Ree–Eyring nonlinear-viscous shear at local Hertz pressure
                γ_dot = v_mag * inv_h
                η_p = roelands_viscosity(T_ret(eta_base), T_ret(alpha_pv), p_local)
                τ_iso = tau0_T * asinh(η_p * γ_dot / tau0_T)
            else
                A_eff = regularized_traction_intercept(v_mag, A, D, T_ret)
                mu_local_iso = (A_eff + B * v_mag) * exp(-C * v_mag) + D + T_ret(1e-6) * v_mag
                τ_iso = mu_local_iso * p_local
            end
            τ_actual = τ_iso / sqrt(T_ret(1.0) + τ_iso^2 / τ_lim_eff_sq)

            q_local_pred = τ_actual * v_mag
            dT_flash_pred = flash_coeff * q_local_pred
            thermal_reduction_pred = T_ret(1.0) / sqrt(T_ret(1.0) + beta_temp * dT_flash_pred)
            
            q_local_corr = q_local_pred * thermal_reduction_pred
            dT_flash_corr = flash_coeff * q_local_corr
            
            thermal_reduction = T_ret(1.0) / sqrt(T_ret(1.0) + beta_temp * dT_flash_corr)
            τ_final = τ_actual * thermal_reduction

            # Mixed-lubrication blend: asperity-borne boundary shear + film shear.
            # w_b = 0 (default) leaves the pure EHL path bit-identical.
            # The boundary (Coulomb-like) term gets the same tanh(v/v_ref)
            # ultra-low-speed onset as the SKF intercept — a finite shear at
            # v→0 would re-inject the |A|·δ(v) Jacobian spike that collapsed
            # the FBDF step size before the v_ref sweep fix.
            if w_b > zero(T_ret)
                v_ref_b = T_ret(TRACTION_ULTRALOW_REG_VREF[])
                τ_bdry = mu_bdry * p_local * tanh(v_mag / v_ref_b)
                τ_final = w_b * τ_bdry + w_f * τ_final
            end

            dF = τ_final * (a_hz * b_hz * 0.5 * wu * dtheta)
            dF_lat = dF * (v_lat / v_mag)
            dF_roll = dF * (v_roll / v_mag)
            q_local = dF_roll * v_roll + dF_lat * v_lat

            F_roll += dF_roll
            F_side += dF_lat
            H_slide += dF_roll * u_roll + dF_lat * u_side
            H_total += q_local
            
            # Strict torque M_z = (r × F)_z = x·F_y - y·F_x
            # Old code used reversed sign (y·F_lat - x·F_roll) to compensate
            # for the inverted v_micro above. Now both are physically correct.
            H_spin += ω_spin * (x_c * dF_roll - y_c * dF_lat) + dF_roll * u_heathcote
            # Isolate pure Heathcote differential-rolling dissipation
            # so the EHL-rolling channel can be reported separately from spin.
            H_heathcote += dF_roll * u_heathcote
            
            M_spin += x_c * dF_roll - y_c * dF_lat
            
            # 曲面差速产生的附加阻力矩 (Rolling Resistance & Yaw Torque)
            z_eff = conf_factor * x_c^2 / (T_ret(2.0) * R_ball)
            M_roll_res += -dF_roll * z_eff
            M_yaw      +=  dF_lat * z_eff
        end
    end

    # [闭环核查 Fix4] 将 H_spin 重定义为 H_total - H_slide 的残差，确保分解闭合。
    # 注意：重定义后 H_spin 是 *有符号分解量*，不是独立耗散通道。
    # 它包含自旋-滑动交叉项，可以单独为负值。
    # 第二定律保证的是总量 H_total = H_slide + H_spin ≥ 0（每个积分点 τ·v·dA ≥ 0）。
    # H_heathcote 同理也是有符号分解量。
    H_spin = H_total - H_slide

    # 导出完整的 8 项输出
    return (F_roll, F_side, H_slide, H_spin, M_spin, M_roll_res, M_yaw, H_heathcote)
end
