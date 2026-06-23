# =====================================================================
# Transforms/quaternion.jl — Unit quaternion kinematics
# Generic version for ForwardDiff compatibility
# =====================================================================

# Quaternions.jl ≥ 0.7 removed `imag(::Quaternion)` in favor of `imag_part`
# (returns the (x,y,z) tuple). The old `using Quaternions: imag` silently bound
# Base.imag — a latent MethodError caught by test/runtests.jl.
using Quaternions: Quaternion, quat, normalize, imag_part
using StaticArrays

const QUAT_IDENTITY = Quaternion(1.0, 0.0, 0.0, 0.0)

"""Unit quaternion identity"""

"""
    quat_from_components(s, v1, v2, v3) → Quaternion

Create quaternion q = s + v1·i + v2·j + v3·k.
"""
@inline quat_from_components(s, v1, v2, v3) = Quaternion(s, v1, v2, v3)

"""
    quat_derivative(q, ω_body) → dq/dt

Quaternion kinematic equation: q̇ = ½ q ⊗ [0, ω_body].
"""
@inline function quat_derivative(q::Quaternion, ω::AbstractVector)
    ω_q = Quaternion(zero(eltype(ω)), ω[1], ω[2], ω[3])
    return 0.5 * q * ω_q
end

"""
    rotate_vector(q, v) → v'

Rotate vector v by quaternion q: v' = q v q*.
"""
@inline function rotate_vector(q::Quaternion, v::AbstractVector)
    v_q = Quaternion(zero(eltype(v)), v[1], v[2], v[3])
    r = q * v_q * conj(q)
    ip = imag_part(r)
    return SVector{3,typeof(real(r))}(ip[1], ip[2], ip[3])
end

"""
    inv_rotate_vector(q, v) → v'

Inverse-rotate vector v by quaternion q: v' = q* v q.
"""
@inline function inv_rotate_vector(q::Quaternion, v::AbstractVector)
    v_q = Quaternion(zero(eltype(v)), v[1], v[2], v[3])
    r = conj(q) * v_q * q
    ip = imag_part(r)
    return SVector{3,typeof(real(r))}(ip[1], ip[2], ip[3])
end

"""
    quat_to_rotmat(q) → SMatrix{3,3}

Convert quaternion to 3×3 rotation matrix (body → inertial).
"""
function quat_to_rotmat(q::Quaternion)
    s = real(q)
    v1, v2, v3 = imag_part(q)
    n = s^2 + v1^2 + v2^2 + v3^2
    n < 1e-30 && return SMatrix{3,3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    fac = 2.0 / n
    xx = v1 * v1 * fac
    yy = v2 * v2 * fac
    zz = v3 * v3 * fac
    xy = v1 * v2 * fac
    xz = v1 * v3 * fac
    yz = v2 * v3 * fac
    wx = s * v1 * fac
    wy = s * v2 * fac
    wz = s * v3 * fac
    @SMatrix [
        1.0-yy-zz xy-wz xz+wy;
        xy+wz 1.0-xx-zz yz-wx;
        xz-wy yz+wx 1.0-xx-yy
    ]
end

"""
    quat_renormalize(q) → q_normalized

Enforce unit norm constraint: q → q / |q|.
"""
@inline function quat_renormalize(q::Quaternion)
    n = sqrt(real(q)^2 + sum(abs2, imag_part(q)))
    n < 1e-30 && return QUAT_IDENTITY
    return q / n
end

"""
    quat_from_euler_zyx(η, ξ, λ) → Quaternion

Convert Tait-Bryan Z-Y-X angles to quaternion.
Useful for converting initial conditions from the Python code.
"""
function quat_from_euler_zyx(η, ξ, λ)
    c1, s1 = cos(η / 2), sin(η / 2)
    c2, s2 = cos(ξ / 2), sin(ξ / 2)
    c3, s3 = cos(λ / 2), sin(λ / 2)
    w = c1 * c2 * c3 + s1 * s2 * s3
    x = c1 * c2 * s3 - s1 * s2 * c3
    y = c1 * s2 * c3 + s1 * c2 * s3
    z = s1 * c2 * c3 - c1 * s2 * s3
    return Quaternion(w, x, y, z)
end

"""
    omega_body_from_euler(η, ξ, λ, η̇, ξ̇, λ̇) → SVector{3}

Angular velocity in body frame from Euler angle rates.
(For converting initial conditions.)
"""
function omega_body_from_euler(η, ξ, λ, η̇, ξ̇, λ̇)
    cξ, sξ = cos(ξ), sin(ξ)
    cλ, sλ = cos(λ), sin(λ)
    ω_x = λ̇ - η̇ * sξ
    ω_y = ξ̇ * cλ + η̇ * cξ * sλ
    ω_z = -ξ̇ * sλ + η̇ * cξ * cλ
    return SVector{3}(ω_x, ω_y, ω_z)
end

"""
    kinematics_quat_derivative(qw, qx, qy, qz, wx, wy, wz)

Generic allocation-free pure quaternion derivative with Baumgarte stabilization.
Computes `dq = 0.5 * [0, ω_I] ⊗ q + β·(1 - |q|²)·q` (inertial-frame left-multiply).
Caller must supply **inertial-frame** angular velocity components (wx, wy, wz).

The Baumgarte correction term continuously enforces the unit-norm constraint
|q| = 1 without discrete callbacks, preserving the FBDF Nordsieck history
matrix and enabling full multi-step order acceleration. The coefficient is
adapted online as `β = max(2*||ω||, 100.0)` to track very fast spin states
without under-constraining the quaternion manifold.

Returns `(dqw, dqx, dqy, dqz)`.
"""
# Baumgarte stabilization gain floor (nondimensional, 1/time).
# The ball quaternion is a PASSIVE diagnostic: a sphere's orientation never
# feeds back into the dynamics, so the unit-norm constraint only needs gentle
# stabilization. A large floor (the legacy value was 100) injects an artificial
# stiff mode with eigenvalue -2β that is ~5 orders of magnitude faster than the
# physical ball spin (ω ~ 1e-3 nondim), collapsing the adaptive step size of
# non-BDF integrators (Rodas5) by ~100x. A floor of O(1) keeps |q|≈1 over the
# whole simulation (decay timescale 1/(2β) ≪ T_sim) without the stiffness.
const QUAT_BAUMGARTE_BETA = Ref(2.0)

@inline function kinematics_quat_derivative(qw, qx, qy, qz, wx, wy, wz)
    # Baumgarte stabilization: continuous manifold constraint enforcement
    err = 1.0 - (qw^2 + qx^2 + qy^2 + qz^2)
    ω_norm = sqrt(wx^2 + wy^2 + wz^2)
    β = max(2.0 * ω_norm, QUAT_BAUMGARTE_BETA[])
    corr = β * err

    dqw = 0.5 * (-wx * qx - wy * qy - wz * qz) + corr * qw
    dqx = 0.5 * ( wx * qw + wy * qz - wz * qy) + corr * qx
    dqy = 0.5 * ( wy * qw - wx * qz + wz * qx) + corr * qy
    dqz = 0.5 * ( wz * qw + wx * qy - wy * qx) + corr * qz

    return dqw, dqx, dqy, dqz
end
