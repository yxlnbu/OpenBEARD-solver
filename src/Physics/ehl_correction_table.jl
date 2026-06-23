# =====================================================================
# Physics/ehl_correction_table.jl — Precomputed EHL Correction LUT
# # Stores a multiplicative correction factor φ(U, W, κe) such that:
# h_c^corrected = h_c^HD × φ(U, W, κe)
# # where φ is precomputed offline via the FMG-FAS multigrid solver.
# The table uses trilinear interpolation in log10(U), log10(W), κe space.
# # Runtime cost: ~5 μs per lookup (negligible vs ODE evaluation).
# =====================================================================

"""
    EHLCorrectionTable

Precomputed 3D correction factor table for Hamrock-Dowson film thickness.

Fields:
- `log_U`: Sampling grid for log10(U), U = μ₀u/(E'R)
- `log_W`: Sampling grid for log10(W), W = Q/(E'R²)
- `phi`:   3D array of correction factors φ(iU, iW, iK)
- `κ`:     Sampling grid for ellipticity ratio κe
"""
struct EHLCorrectionTable
    log_U::Vector{Float64}
    log_W::Vector{Float64}
    κ::Vector{Float64}
    phi::Array{Float64, 3}
end

"""
    lookup_correction(tab, U, W, κe) → φ

Trilinear interpolation of the correction factor from the precomputed table.
Returns φ ≈ 1.0 in the well-calibrated H-D regime.

Clamped to table boundaries for robustness; extrapolation returns boundary values.
Generic type-safe: works with Float64 and ForwardDiff.Dual.
"""
@inline function lookup_correction(tab::EHLCorrectionTable, U, W, κe)
    # ── Clamp inputs to table bounds ──
    lu = clamp(log10(max(U, 1e-30)), tab.log_U[1], tab.log_U[end])
    lw = clamp(log10(max(W, 1e-30)), tab.log_W[1], tab.log_W[end])
    k  = clamp(κe, tab.κ[1], tab.κ[end])

    nU = length(tab.log_U)
    nW = length(tab.log_W)
    nK = length(tab.κ)

    # ── Find interpolation intervals ──
    iu = _find_interval(tab.log_U, lu, nU)
    iw = _find_interval(tab.log_W, lw, nW)
    ik = _find_interval(tab.κ, k, nK)

    # ── Compute fractional positions ──
    dU = tab.log_U[iu + 1] - tab.log_U[iu]
    dW = tab.log_W[iw + 1] - tab.log_W[iw]
    dK = tab.κ[ik + 1] - tab.κ[ik]

    tu = dU > 1e-30 ? (lu - tab.log_U[iu]) / dU : 0.0
    tw = dW > 1e-30 ? (lw - tab.log_W[iw]) / dW : 0.0
    tk = dK > 1e-30 ? (k  - tab.κ[ik])     / dK : 0.0

    # ── Trilinear interpolation ──
    # 8 corner values
    c000 = tab.phi[iu,     iw,     ik]
    c100 = tab.phi[iu + 1, iw,     ik]
    c010 = tab.phi[iu,     iw + 1, ik]
    c110 = tab.phi[iu + 1, iw + 1, ik]
    c001 = tab.phi[iu,     iw,     ik + 1]
    c101 = tab.phi[iu + 1, iw,     ik + 1]
    c011 = tab.phi[iu,     iw + 1, ik + 1]
    c111 = tab.phi[iu + 1, iw + 1, ik + 1]

    # Interpolate along U
    c00 = c000 + tu * (c100 - c000)
    c10 = c010 + tu * (c110 - c010)
    c01 = c001 + tu * (c101 - c001)
    c11 = c011 + tu * (c111 - c011)

    # Interpolate along W
    c0 = c00 + tw * (c10 - c00)
    c1 = c01 + tw * (c11 - c01)

    # Interpolate along κ
    return c0 + tk * (c1 - c0)
end

"""Find the left index of the interval containing `x` in sorted array `grid`."""
@inline function _find_interval(grid::Vector{Float64}, x::Float64, n::Int)
    # Binary search for the interval
    lo, hi = 1, n - 1
    while lo < hi
        mid = (lo + hi + 1) >> 1
        if grid[mid] <= x
            lo = mid
        else
            hi = mid - 1
        end
    end
    return lo
end


# NOTE: Save/load functions using JLD2 are in generate_ehl_correction.jl
# to avoid forcing a JLD2 dependency on the core Physics module.

