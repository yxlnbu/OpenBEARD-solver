# =====================================================================
# Physics/drag_churning.jl — Lubricant drag & churning losses
# # Port of dynamics_numba.py::_drag_force, _churning_moment, churning.py
# Generic types: supports Float64 and ForwardDiff.Dual
# =====================================================================

"""
    drag_coefficient_SN(Re) → C_D

White (1974) or Dallavalle (1948) sphere drag: C_D = 24/Re + 6/(1+√Re) + 0.4.
Valid for Re < 2×10⁵.
"""
@inline function drag_coefficient_SN(Re)
    # Remove numerical singularity from hard zero-truncation, using epsilon regularization for C1 continuity.
    return 24.0 / (Re + 1e-12) + 6.0 / (1.0 + sqrt(Re + 1e-12)) + 0.4
end

"""
    drag_force(V_abs, d, ρ, μ, web) → F_drag

Sphere drag force opposing orbital translation.
F = C_D · ½ρV² · A,  A = π/4·d² - w·d
"""
@inline function drag_force(V_abs, d, ρ, μ, web)
    T_ret = typeof(V_abs * ρ)
    (V_abs < 1e-15 || ρ < 1e-10) && return zero(T_ret)
    Re = ρ * V_abs * d / μ
    C_D = drag_coefficient_SN(Re)
    A = max(0.25 * π * d^2 - web * d, zero(T_ret))
    return C_D * 0.5 * ρ * V_abs^2 * A
end

"""
    churning_moment(ω_abs, r, ρ, μ) → M_churn

True 3D Sphere viscous churning/spin drag moment.
M_e = ½ρω²r⁵·C_m, with laminar/turbulent spherical C_m.
Generic: supports Float64 and ForwardDiff.Dual.
"""
function churning_moment(ω_abs, r, ρ, μ)
    T_ret = typeof(ω_abs * r * ρ)
    (ω_abs < 1e-10 || ρ < 1e-10 || r < 1e-10) && return zero(T_ret)
    Re = ρ * r^2 * ω_abs / μ
    Re < 1e-10 && return zero(T_ret)

    # Smooth laminar/turbulent transition (C∞) via blending, avoids if/else branch for AD
    # Empirical drag torque formulation for high-speed 3D spherical rotation.
    C_lam = (16.0 * π) / (Re + 1e-30)
    C_turb = 0.192 / (Re + 1e-30)^0.20 # Bowden-Lord spinning sphere correlation
    σ = 1.0 / (1.0 + exp(-(Re - 300_000.0) / 30_000.0))  # sigmoid blend
    C_n = (1.0 - σ) * C_lam + σ * C_turb

    return 0.5 * ρ * ω_abs^2 * r^5 * C_n
end

"""
    palmgren_viscous_drag_force(ω_bearing, d_m, n_balls, ν_cSt, f_v=2.0) → F_drag_per_ball [N]

Palmgren/SKF viscous friction torque converted to per-ball tangential drag force.

The Palmgren viscous torque is:
    M_v = 0.8 · f_v · (ν · n)^{2/3} · d_m³ · 1e-7   [N·mm]

where ν is kinematic viscosity [cSt], n is bearing speed [RPM], d_m is pitch diameter [mm],
and f_v is a bearing-type factor (≈ 2.0 for deep groove ball bearings, Harris & Kotzalas Table 12.3).

This viscous torque represents EHL film shear resistance and scales as μ^{2/3}·n^{2/3}·d_m³,
which is fundamentally different from aerodynamic drag (∝ ρ·V²). It dominates the
speed-dependent friction component under normal lubrication conditions.

The total bearing torque is distributed equally to each ball as a tangential drag force:
    F_drag_per_ball = M_v / (n_balls · d_m/2)

Arguments:
- `ω_bearing`: bearing/shaft angular velocity [rad/s]
- `d_m`: pitch diameter [m]
- `n_balls`: number of rolling elements
- `ν_cSt`: kinematic viscosity of lubricant [cSt]
- `f_v`: bearing-type viscous friction factor (default 2.0 for DGBB, Harris Table 12.3)

Returns: `F_drag_per_ball` [N], always ≥ 0
"""
@inline function palmgren_viscous_drag_force(ω_bearing, d_m, n_balls, ν_cSt, f_v=2.0)
    T_ret = typeof(ω_bearing * d_m)
    (abs(ω_bearing) < 1e-10 || d_m < 1e-10 || ν_cSt < 1e-10) && return zero(T_ret)
    
    # Palmgren/SKF viscous torque is parameterized by bearing operating speed.
    n_rpm = abs(ω_bearing) * 30.0 / π
    d_m_mm = d_m * 1e3
    
    # Palmgren formula: M_v = 0.8 · f_v · (ν·n)^{2/3} · d_m³ · 1e-7 [N·mm]
    M_v_Nmm = T_ret(0.8) * f_v * (ν_cSt * n_rpm)^(T_ret(2.0)/T_ret(3.0)) * d_m_mm^3 * T_ret(1e-7)
    M_v_Nm = M_v_Nmm * T_ret(1e-3)    # convert N·mm → N·m
    
    # Distribute to per-ball tangential force
    R_pitch = d_m / T_ret(2.0)
    F_per_ball = M_v_Nm / (n_balls * R_pitch)
    
    return F_per_ball
end

"""
    effective_density(ρ_oil, ρ_air, fill) → ρ_eff
"""
@inline function effective_density(ρ_oil, ρ_air, fill)
    f = clamp(fill, 0.0, 1.0)
    return ρ_oil * f + ρ_air * (1.0 - f)
end
