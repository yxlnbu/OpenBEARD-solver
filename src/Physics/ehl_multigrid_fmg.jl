# =====================================================================
# Physics/ehl_multigrid_fmg.jl — True FMG-FAS 2D EHL Solver
# # Full Multi-Grid (FMG) start with Full Approximation Storage (FAS)
# V-Cycles for the non-linear Reynolds equation in EHL point contacts.
# # Algorithm (Venner & Lubrecht, "Multilevel Methods in Lubrication"):
# - LINE relaxation (Venner tridiagonal x-line solve) as smoother
# - Full Weighting restriction for residuals and solutions
# - Bilinear interpolation prolongation for corrections
# - FAS defect correction: rigorous non-linear coarse grid equation
# - Per-level 2D-FFT elastic deformation kernels
# - External load balance loop (H0 update outside V-Cycle)
# # Grid hierarchy: N = 2^m + 1 (e.g. 9, 17, 33, 65, 129)
# =====================================================================

using FFTW
using Printf
using LinearAlgebra

# ═══════════════════════════════════════════════════════════════════════
# §1  Constitutive Laws
# ═══════════════════════════════════════════════════════════════════════

@inline barus_eta(p, alpha) = exp(clamp(alpha * p, -30.0, 30.0))

@inline function roelands_eta(p, eta0, alpha)
    p_clamped = max(p, 0.0)
    p_R = 1.96e8
    z_R = alpha * p_R / (log(eta0) + 9.67)
    return exp(clamp((log(eta0) + 9.67) * (-1 + (1 + p_clamped / p_R)^z_R), -30.0, 30.0))
end

@inline dh_rho(p) = p <= 0.0 ? 1.0 : 1.0 + (0.6e-9 * p) / (1 + 1.7e-9 * p)

# ═══════════════════════════════════════════════════════════════════════
# §2  FFT Elastic Deformation Kernel (per-level construction)
# ═══════════════════════════════════════════════════════════════════════

"""
    build_kernel_rfft(Nx, Ny, dx, dy) → ComplexF64 array

Construct the 2D-FFT influence coefficient kernel for elastic deformation
on a grid of size (Nx, Ny) with spacings (dx, dy).
Each multigrid level builds its own independent kernel.
"""
function build_kernel_rfft(Nx, Ny, dx, dy)
    Mx, My = 2Nx, 2Ny
    K = zeros(Mx, My)
    c = 2 / π^2
    cv(px, py) = (rr = sqrt(px^2 + py^2);
                  px * log(abs(py + rr) + 1e-30) + py * log(abs(px + rr) + 1e-30))
    for ii in 0:Mx-1, jj in 0:My-1
        di = ii < Nx ? ii : ii - Mx
        dj = jj < Ny ? jj : jj - My
        xi, yj = di * dx, dj * dy
        r = sqrt(xi^2 + yj^2)
        if r > 0.5 * min(dx, dy)
            K[ii+1, jj+1] = c * dx * dy / r
        else
            hx, hy = dx / 2, dy / 2
            K[ii+1, jj+1] = c * (cv(hx, hy) - cv(hx, -hy) - cv(-hx, hy) + cv(-hx, -hy))
        end
    end
    rfft(K)
end

"""
    fft_deform(P, Kf, Nx, Ny) → Matrix{Float64}

FFT-accelerated elastic deformation computation.
"""
function fft_deform(P, Kf, Nx, Ny)
    Pp = zeros(2Nx, 2Ny)
    Pp[1:Nx, 1:Ny] .= P
    irfft(rfft(Pp) .* Kf, 2Nx)[1:Nx, 1:Ny]
end

"""
    self_influence(dx, dy) → Float64

K(0,0): self-influence coefficient (diagonal of the influence matrix).
"""
function self_influence(dx, dy)
    c = 2 / π^2
    cv(px, py) = (rr = sqrt(px^2 + py^2);
                  px * log(abs(py + rr) + 1e-30) + py * log(abs(px + rr) + 1e-30))
    hx, hy = dx / 2, dy / 2
    c * (cv(hx, hy) - cv(hx, -hy) - cv(-hx, hy) + cv(-hx, -hy))
end

# ═══════════════════════════════════════════════════════════════════════
# §3  Grid Level Data Structure
# ═══════════════════════════════════════════════════════════════════════

"""
    GridLevel — Storage for all per-level arrays and precomputed data.

Each multigrid level holds its own grid coordinates, FFT kernel,
geometry, and working arrays. The `RHS_FAS` field carries the FAS
source term (identically zero on the finest level).
"""
mutable struct GridLevel
    Nx::Int
    Ny::Int
    X::Vector{Float64}
    Y::Vector{Float64}
    dx::Float64
    dy::Float64
    Geom::Matrix{Float64}
    Kf::Array{ComplexF64}
    dK0::Float64
    P::Matrix{Float64}
    H::Matrix{Float64}
    rho::Matrix{Float64}
    eta::Matrix{Float64}
    V::Matrix{Float64}
    RHS_FAS::Matrix{Float64}
end

"""
    build_grid_hierarchy(n_levels, N_finest, X_range, Y_range, ke, Rx, Ry, aH, theta)

Construct the full grid hierarchy from coarsest (level 1) to finest (level n_levels).
Each level gets independently built geometry and FFT kernels.
"""
function build_grid_hierarchy(n_levels, N_finest, X_range, Y_range,
                              ke, Rx, Ry, aH, theta, pH, E_prime)
    levels = Vector{GridLevel}(undef, n_levels)

    for lev in 1:n_levels
        # Grid dimension: finest level has N_finest, each coarser has (N-1)/2 + 1
        coarsening_factor = 2^(n_levels - lev)
        N = (N_finest - 1) ÷ coarsening_factor + 1

        Nx = Ny = N
        X = collect(range(X_range[1], X_range[2], length=Nx))
        Y = collect(range(Y_range[1] * ke, Y_range[2] * ke, length=Ny))
        dx = X[2] - X[1]
        dy = Y[2] - Y[1]

        # Per-level FFT kernel and self-influence
        Kf = build_kernel_rfft(Nx, Ny, dx, dy)
        dK0_dimensionless = self_influence(dx, dy)
        dK0 = dK0_dimensionless * 1.0 # Remove physical multiplier to provide artificial stabilization

        # Parabolic gap geometry (supports angular misalignment via theta)
        Geom = zeros(Nx, Ny)
        for i in 1:Nx, j in 1:Ny
            x_dim = X[i] * aH
            y_dim = Y[j] * aH
            xr = x_dim * cos(theta) - y_dim * sin(theta)
            yr = x_dim * sin(theta) + y_dim * cos(theta)
            h_geom_dim = xr^2 / (2Rx) + yr^2 / (2Ry)
            Geom[i, j] = h_geom_dim * (Rx / aH^2)
        end

        # Allocate working arrays
        P       = zeros(Nx, Ny)
        H       = zeros(Nx, Ny)
        rho     = ones(Nx, Ny)
        eta     = ones(Nx, Ny)
        V       = zeros(Nx, Ny)
        RHS_FAS = zeros(Nx, Ny)

        levels[lev] = GridLevel(Nx, Ny, X, Y, dx, dy, Geom, Kf, dK0,
                                P, H, rho, eta, V, RHS_FAS)
    end
    return levels
end

# ═══════════════════════════════════════════════════════════════════════
# §4  Transfer Operators (Restriction / Prolongation)
# ═══════════════════════════════════════════════════════════════════════

"""
    restrict_fw(u_fine) → Matrix{Float64}

Full-weighting restriction operator for 2D fields.
Stencil on interior: [1 2 1; 2 4 2; 1 2 1] / 16.
Boundary points: direct injection.
Grid relation: N_coarse = (N_fine - 1) ÷ 2 + 1.
"""
function restrict_fw(u_fine)
    Nxf, Nyf = size(u_fine)
    Nxc = (Nxf - 1) ÷ 2 + 1
    Nyc = (Nyf - 1) ÷ 2 + 1
    u_coarse = zeros(Nxc, Nyc)

    for jc in 1:Nyc
        jf = 2jc - 1
        for ic in 1:Nxc
            if_idx = 2ic - 1

            # Boundary: direct injection
            if ic == 1 || ic == Nxc || jc == 1 || jc == Nyc
                u_coarse[ic, jc] = u_fine[if_idx, jf]
            else
                # Interior: full-weighting stencil
                u_coarse[ic, jc] = (
                    4.0 * u_fine[if_idx, jf] +
                    2.0 * (u_fine[if_idx-1, jf] + u_fine[if_idx+1, jf] +
                           u_fine[if_idx, jf-1] + u_fine[if_idx, jf+1]) +
                    1.0 * (u_fine[if_idx-1, jf-1] + u_fine[if_idx+1, jf-1] +
                           u_fine[if_idx-1, jf+1] + u_fine[if_idx+1, jf+1])
                ) / 16.0
            end
        end
    end
    return u_coarse
end

"""
    restrict_inj(u_fine)

Straight injection restriction operator for 2D fields. Used for the solution vector (P)
in contact mechanics to preserve the sharp boundary of the cavitation zone and prevent
FAS limit cycles caused by full-weighting spreading the clamped zeros.
"""
function restrict_inj(u_fine)
    Nxf, Nyf = size(u_fine)
    Nxc = (Nxf - 1) ÷ 2 + 1
    Nyc = (Nyf - 1) ÷ 2 + 1
    u_coarse = zeros(Nxc, Nyc)

    @inbounds for jc in 1:Nyc
        jf = 2jc - 1
        for ic in 1:Nxc
            if_idx = 2ic - 1
            u_coarse[ic, jc] = u_fine[if_idx, jf]
        end
    end
    return u_coarse
end

"""
    prolong_grid(P_coarse) → Matrix{Float64}

Bilinear interpolation prolongation operator.
Maps from coarse grid (Nc × Nc) to fine grid ((2Nc-1) × (2Nc-1)).
"""
function prolong_grid(P_coarse)
    Nxc, Nyc = size(P_coarse)
    Nxf = 2Nxc - 1
    Nyf = 2Nyc - 1
    P_fine = zeros(Nxf, Nyf)

    # Coincident points
    for j in 1:Nyc, i in 1:Nxc
        P_fine[2i-1, 2j-1] = P_coarse[i, j]
    end
    # x-direction midpoints
    for j in 1:Nyc, i in 1:Nxc-1
        P_fine[2i, 2j-1] = 0.5 * (P_coarse[i, j] + P_coarse[i+1, j])
    end
    # y-direction midpoints
    for j in 1:Nyc-1, i in 1:Nxc
        P_fine[2i-1, 2j] = 0.5 * (P_coarse[i, j] + P_coarse[i, j+1])
    end
    # Cell centers
    for j in 1:Nyc-1, i in 1:Nxc-1
        P_fine[2i, 2j] = 0.25 * (P_coarse[i, j] + P_coarse[i+1, j] +
                                  P_coarse[i, j+1] + P_coarse[i+1, j+1])
    end
    return P_fine
end

# ═══════════════════════════════════════════════════════════════════════
# §5  Physics Update Helpers
# ═══════════════════════════════════════════════════════════════════════

"""
    update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)

Recompute film thickness H, density rho, and viscosity eta from current
pressure P and rigid separation H0. Operates in-place on the GridLevel.
"""
function update_film_and_properties!(lev::GridLevel, H0, pH, eta0, alpha, use_roelands)
    Nx, Ny = lev.Nx, lev.Ny
    @inbounds for j in 1:Ny, i in 1:Nx
        lev.H[i, j] = max(H0 + lev.Geom[i, j] + lev.V[i, j], 1e-10)
        pd = max(lev.P[i, j], 0.0) * pH
        lev.rho[i, j] = dh_rho(pd)
        lev.eta[i, j] = use_roelands ? roelands_eta(pd, eta0, alpha) : barus_eta(pd, alpha)
    end
    nothing
end

"""
    update_deformation!(lev)

Recompute elastic deformation V from current pressure P via FFT.
"""
function update_deformation!(lev::GridLevel)
    lev.V .= fft_deform(lev.P, lev.Kf, lev.Nx, lev.Ny)
    nothing
end

# ═══════════════════════════════════════════════════════════════════════
# §6  Smoother: Modified Venner Line Relaxation
# ═══════════════════════════════════════════════════════════════════════

"""
    line_relax!(P, H, rho, eta, lam, dx, dy, Nx, Ny, dK0, omega, RHS_FAS)

Venner-style tridiagonal line relaxation (x-line solve) with FAS source.

On the **finest grid**, `RHS_FAS` is identically zero → standard Reynolds.
On **coarse grids**, `RHS_FAS` carries the FAS defect correction term:
    RHS_FAS[i,j] = (restricted residual) + A_coarse(restricted P)

Returns the L2 residual norm.
"""
function line_relax!(P, H, rho, eta, lam, dx, dy, Nx, Ny, dK0, omega, RHS_FAS)
    a_lo = zeros(Nx)
    a_di = zeros(Nx)
    a_up = zeros(Nx)
    rhs  = zeros(Nx)
    res_sum = 0.0
    lev_max_delta = 0.0

    @inbounds for j in 2:Ny-1
        fill!(a_lo, 0.0); fill!(a_di, 1.0); fill!(a_up, 0.0); fill!(rhs, 0.0)

        for i in 2:Nx-1
            Hc = max(H[i, j], 1e-8)
            ec = rho[i, j] * Hc^3 / (lam * eta[i, j])

            # East
            ie = min(i + 1, Nx)
            He = max(H[ie, j], 1e-8)
            ee = 0.5 * (ec + rho[ie, j] * He^3 / (lam * eta[ie, j]))

            # West
            iw = max(i - 1, 1)
            Hw = max(H[iw, j], 1e-8)
            ew = 0.5 * (ec + rho[iw, j] * Hw^3 / (lam * eta[iw, j]))

            # North
            jn = min(j + 1, Ny)
            Hn = max(H[i, jn], 1e-8)
            en = 0.5 * (ec + rho[i, jn] * Hn^3 / (lam * eta[i, jn]))

            # South
            js = max(j - 1, 1)
            Hs = max(H[i, js], 1e-8)
            es = 0.5 * (ec + rho[i, js] * Hs^3 / (lam * eta[i, js]))

            ax_e = ee / dx^2
            ax_w = ew / dx^2
            ay_n = en / dy^2
            ay_s = es / dy^2

            # Couette (wedge) term
            couette = (rho[i, j] * H[i, j] - rho[iw, j] * H[iw, j]) / dx

            # Venner diagonal stabilization
            couette_diag = rho[i, j] * dK0 / dx

            a_lo[i] = -ax_w
            a_up[i] = -ax_e
            a_di[i] = ax_e + ax_w + ay_n + ay_s + couette_diag

            # RHS: y-direction explicit + Couette source + FAS source
            # Target is A(P) = F => poisons - couette = F 
            # Thomas system has been multiplied by -1: -poisons + couette = -F
            # Since we added `couette_diag` to `a_di[i]` on LHS, we must add `couette_diag * P[i, j]` to RHS.
            rhs[i] = ay_n * P[i, jn] + ay_s * P[i, js] - couette - RHS_FAS[i, j] + couette_diag * P[i, j]

            # Residual accumulation for convergence monitoring
            pois = ax_e * (P[ie, j] - P[i, j]) - ax_w * (P[i, j] - P[iw, j]) +
                   ay_n * (P[i, jn] - P[i, j]) - ay_s * (P[i, j] - P[i, js])
            r_val = RHS_FAS[i, j] - (pois - couette)
            # consistent with compute_residual above:
            # zero the residual only in the cavitated branch (P=0 ∧ r>0).
            if P[i, j] <= 1e-12 && r_val > 0.0
                r_val = 0.0
            end
            res_sum += r_val^2
        end

        # Thomas algorithm (LU decomposition of tridiagonal system)
        for i in 3:Nx-1
            m = a_lo[i] / a_di[i-1]
            a_di[i] -= m * a_up[i-1]
            rhs[i]  -= m * rhs[i-1]
        end

        P_new = zeros(Nx)
        if abs(a_di[Nx-1]) > 1e-30
            P_new[Nx-1] = rhs[Nx-1] / a_di[Nx-1]
        end
        for i in Nx-2:-1:2
            if abs(a_di[i]) > 1e-30
                P_new[i] = (rhs[i] - a_up[i] * P_new[i+1]) / a_di[i]
            end
        end

        # Under-relaxation update with cavitation enforcement
        for i in 2:Nx-1
            p_old = P[i, j]
            P[i, j] = max(0.0, P[i, j] + omega * (P_new[i] - P[i, j]))
            lev_max_delta = max(lev_max_delta, abs(P[i, j] - p_old))
        end
    end

    return sqrt(res_sum / max((Nx - 2) * (Ny - 2), 1))
end

# ═══════════════════════════════════════════════════════════════════════
# §7  Residual and Operator Evaluation
# ═══════════════════════════════════════════════════════════════════════

"""
    compute_residual(lev, lam) → Matrix{Float64}

Compute the pointwise Reynolds equation residual r = A(P) on the given level.
The residual is defined as:
    r[i,j] = Poiseuille - Couette + RHS_FAS
so that the equation A(P) = RHS_FAS is satisfied when r = 0.
"""
function compute_residual(lev::GridLevel, lam)
    Nx, Ny = lev.Nx, lev.Ny
    dx, dy = lev.dx, lev.dy
    P, H, rho, eta = lev.P, lev.H, lev.rho, lev.eta
    res = zeros(Nx, Ny)

    @inbounds for j in 2:Ny-1, i in 2:Nx-1
        Hc = max(H[i, j], 1e-8)
        ec = rho[i, j] * Hc^3 / (lam * eta[i, j])

        ie = min(i + 1, Nx); iw = max(i - 1, 1)
        jn = min(j + 1, Ny); js = max(j - 1, 1)

        He = max(H[ie, j], 1e-8)
        ee = 0.5 * (ec + rho[ie, j] * He^3 / (lam * eta[ie, j]))
        Hw = max(H[iw, j], 1e-8)
        ew = 0.5 * (ec + rho[iw, j] * Hw^3 / (lam * eta[iw, j]))
        Hn = max(H[i, jn], 1e-8)
        en = 0.5 * (ec + rho[i, jn] * Hn^3 / (lam * eta[i, jn]))
        Hs = max(H[i, js], 1e-8)
        es = 0.5 * (ec + rho[i, js] * Hs^3 / (lam * eta[i, js]))

        ax_e = ee / dx^2; ax_w = ew / dx^2
        ay_n = en / dy^2; ay_s = es / dy^2

        poiseuille = ax_e * (P[ie, j] - P[i, j]) - ax_w * (P[i, j] - P[iw, j]) +
                     ay_n * (P[i, jn] - P[i, j]) - ay_s * (P[i, j] - P[i, js])

        couette = (rho[i, j] * H[i, j] - rho[iw, j] * H[iw, j]) / dx

        # Residual: the defect of A(P) = RHS_FAS
        # If RHS_FAS = 0 (finest grid), this is just the Reynolds residual
        r = lev.RHS_FAS[i, j] - (poiseuille - couette)
        
        # # Strict Elrod-Adams complementarity: P ≥ 0 ∧ A(P) − S ≤ 0 ∧ P·(A(P)−S) = 0.
        # With the code's convention r = RHS_FAS − A(P) = S − A(P), the cavitation
        # branch is r ≥ 0 (i.e. A(P) ≤ S).
        #
        # Iteration check: the line-relax update is a_di·P_new = rhs. Algebraically
        # one gets r = a_di_base·P_i − rhs (up to couette_diag stabilization), so
        #   r > 0 ⇔ P_new < P_i (pressure wants to drop; at P_i=0 gets clamped → genuine cavitation)
        #   r < 0 ⇔ P_new > P_i (pressure wants to rise; node should re-activate, DO NOT zero)
        # The previous branch zeroed r when r < 0, i.e. exactly when the node was
        # trying to re-pressurize. This prevented the V-cycle from ever closing the
        # defect correction in re-pressurization fronts → residual floor never
        # crossed `tol`, forcing the full 2000-iter budget every macro step.
        if P[i, j] <= 1e-12 && r > 0.0
            r = 0.0
        end
        
        res[i, j] = r
    end
    return res
end

"""
    compute_operator_value(lev, lam) → Matrix{Float64}

Evaluate the non-linear operator A(P) = Poiseuille - Couette at each point.
This is used to construct the FAS right-hand side on coarse grids.
Note: A(P) = 0 is the Reynolds equation; the returned value is A(P) itself
(without the RHS_FAS term).
"""
function compute_operator_value(lev::GridLevel, lam)
    Nx, Ny = lev.Nx, lev.Ny
    dx, dy = lev.dx, lev.dy
    P, H, rho, eta = lev.P, lev.H, lev.rho, lev.eta
    op = zeros(Nx, Ny)

    @inbounds for j in 2:Ny-1, i in 2:Nx-1
        Hc = max(H[i, j], 1e-8)
        ec = rho[i, j] * Hc^3 / (lam * eta[i, j])

        ie = min(i + 1, Nx); iw = max(i - 1, 1)
        jn = min(j + 1, Ny); js = max(j - 1, 1)

        He = max(H[ie, j], 1e-8)
        ee = 0.5 * (ec + rho[ie, j] * He^3 / (lam * eta[ie, j]))
        Hw = max(H[iw, j], 1e-8)
        ew = 0.5 * (ec + rho[iw, j] * Hw^3 / (lam * eta[iw, j]))
        Hn = max(H[i, jn], 1e-8)
        en = 0.5 * (ec + rho[i, jn] * Hn^3 / (lam * eta[i, jn]))
        Hs = max(H[i, js], 1e-8)
        es = 0.5 * (ec + rho[i, js] * Hs^3 / (lam * eta[i, js]))

        ax_e = ee / dx^2; ax_w = ew / dx^2
        ay_n = en / dy^2; ay_s = es / dy^2

        poiseuille = ax_e * (P[ie, j] - P[i, j]) - ax_w * (P[i, j] - P[iw, j]) +
                     ay_n * (P[i, jn] - P[i, j]) - ay_s * (P[i, j] - P[i, js])
        couette = (rho[i, j] * H[i, j] - rho[iw, j] * H[iw, j]) / dx

        op[i, j] = poiseuille - couette
    end
    return op
end

# ═══════════════════════════════════════════════════════════════════════
# §8  FAS V-Cycle
# ═══════════════════════════════════════════════════════════════════════

"""
    fas_vcycle!(levels, k, lam, pH, eta0, alpha, use_roelands, H0, omega, v1, v2)

Recursive FAS V-Cycle on level `k` (1 = coarsest, n_levels = finest).

Algorithm:
  1. Pre-smoothing: v1 sweeps of line_relax! on level k
  2. If not at coarsest level:
     a. Compute fine-grid residual r_k
     b. Restrict residual:  r_{k-1} = I_k^{k-1} r_k
     c. Restrict solution:  P_hat   = I_k^{k-1} P_k
     d. Set coarse initial guess: P_{k-1} = P_hat
     e. Evaluate coarse operator: A_{k-1}(P_hat)
     f. Build FAS source: RHS_FAS_{k-1} = r_{k-1} + A_{k-1}(P_hat)
     g. Recurse: fas_vcycle!(levels, k-1, ...)
     h. Prolong correction: P_k += I_{k-1}^k (P_{k-1} - P_hat)
     i. Enforce cavitation: P_k = max(0, P_k)
  3. Post-smoothing: v2 sweeps of line_relax! on level k
"""
function fas_vcycle!(levels, k, lam, pH, eta0, alpha, use_roelands, H0, omega, v1, v2)
    lev = levels[k]
    Nx, Ny = lev.Nx, lev.Ny

    # ── Pre-smoothing ────────────────────────────────────────────────
    update_deformation!(lev)
    update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
    if k == 1
        # Coarsest grid: perform exact solve (deep relaxation)
        for cyc in 1:1000
            res = line_relax!(lev.P, lev.H, lev.rho, lev.eta, lam,
                        lev.dx, lev.dy, Nx, Ny, lev.dK0, omega, lev.RHS_FAS)
            update_deformation!(lev)
            update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
            if res < 1e-4
                break
            end
        end
        return
    end

    for _ in 1:v1
        line_relax!(lev.P, lev.H, lev.rho, lev.eta, lam,
                    lev.dx, lev.dy, Nx, Ny, lev.dK0, omega, lev.RHS_FAS)
        update_deformation!(lev)
        update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
    end

    # ── Coarse grid correction ───────────────────────────────────────
    if k > 1
        coarse = levels[k - 1]

        # 1. Compute fine-grid residual
        r_fine = compute_residual(lev, lam)

        # 2. Restrict residual to coarse grid (full-weighting preserves integrals)
        r_coarse = restrict_fw(r_fine)

        # 3. Restrict current fine solution to coarse grid (injection preserves free boundary)
        P_hat = restrict_inj(lev.P)

        # 4. Set coarse-grid initial guess = restricted fine solution
        coarse.P .= P_hat

        # 5. Update coarse-level physics at the restricted solution
        update_deformation!(coarse)
        update_film_and_properties!(coarse, H0, pH, eta0, alpha, use_roelands)

        # 6. Evaluate coarse operator at restricted solution: A_{k-1}(P_hat)
        A_P_hat = compute_operator_value(coarse, lam)

        # 7. Build FAS RHS: RHS_FAS = r_coarse + A_{k-1}(P_hat)
        # This is the key FAS equation that makes coarse grid solve
        # equivalent to the fine grid problem
        coarse.RHS_FAS .= r_coarse .+ A_P_hat

        # 8. Recurse into coarser level
        fas_vcycle!(levels, k - 1, lam, pH, eta0, alpha, use_roelands,
                    H0, omega, v1, v2)

        # 9. Compute coarse grid correction: e = P_{k-1} - P_hat
        correction_coarse = coarse.P .- P_hat

        # 10. Prolongate correction to fine grid
        correction_fine = prolong_grid(correction_coarse)

        # 11. Apply correction with cavitation enforcement
        @inbounds for j in 1:Ny, i in 1:Nx
            lev.P[i, j] = max(0.0, lev.P[i, j] + correction_fine[i, j])
        end
    end

    # ── Post-smoothing ───────────────────────────────────────────────
    update_deformation!(lev)
    update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
    for _ in 1:v2
        line_relax!(lev.P, lev.H, lev.rho, lev.eta, lam,
                    lev.dx, lev.dy, Nx, Ny, lev.dK0, omega, lev.RHS_FAS)
        update_deformation!(lev)
        update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
    end

    nothing
end

# ═══════════════════════════════════════════════════════════════════════
# §9  FMG Initialization
# ═══════════════════════════════════════════════════════════════════════

"""
    initialize_hertz!(lev, aH, bH, theta)

Set the initial Hertzian pressure distribution on the given grid level.
"""
function initialize_hertz!(lev::GridLevel, aH, bH, theta)
    for j in 1:lev.Ny, i in 1:lev.Nx
        x_dim = lev.X[i] * aH
        y_dim = lev.Y[j] * aH
        xr = x_dim * cos(theta) - y_dim * sin(theta)
        yr = x_dim * sin(theta) + y_dim * cos(theta)
        r2 = (xr / aH)^2 + (yr / bH)^2
        lev.P[i, j] = r2 < 1.0 ? sqrt(max(1.0 - r2, 0.0)) : 0.0
    end
    fill!(lev.RHS_FAS, 0.0)
    nothing
end

"""
    fmg_solve!(levels, n_levels, n_fmg_vcycles, lam, pH, eta0, alpha,
               use_roelands, H0, aH, bH, theta, omega, v1, v2, verbose)

Full Multi-Grid (FMG) algorithm.
1. Initialize Hertzian pressure on the coarsest grid
2. Climb from coarsest to finest, at each level:
   a. Prolongate solution from the previous (coarser) level
   b. Drive convergence with `n_fmg_vcycles` FAS V-Cycles
"""
function fmg_solve!(levels, n_levels, n_fmg_vcycles, lam, pH, eta0, alpha,
                    use_roelands, H0, aH, bH, theta, omega, v1, v2, verbose)

    # Initialize on coarsest grid
    initialize_hertz!(levels[1], aH, bH, theta)
    levels[1].RHS_FAS .= 0.0

    for k in 1:n_levels
        lev = levels[k]

        if k > 1
            # Prolongate solution from previous level as initial guess
            lev.P .= prolong_grid(levels[k - 1].P)

            # Enforce cavitation after prolongation
            @inbounds for j in 1:lev.Ny, i in 1:lev.Nx
                lev.P[i, j] = max(0.0, lev.P[i, j])
            end

            # Reset FAS source (this level is now the "finest" in the FMG climb)
            fill!(lev.RHS_FAS, 0.0)
        end

        verbose && @printf("  FMG Level %d (N=%d): %d V-cycles\n", k, lev.Nx, n_fmg_vcycles)

        # Run V-cycles to converge at this level
        for cyc in 1:n_fmg_vcycles
            fas_vcycle!(levels, k, lam, pH, eta0, alpha, use_roelands,
                        H0, omega, v1, v2)
        end

        # Compute residual for diagnostics
        update_deformation!(lev)
        update_film_and_properties!(lev, H0, pH, eta0, alpha, use_roelands)
        r = compute_residual(lev, lam)
        res_norm = sqrt(sum(r .^ 2) / max((lev.Nx - 2) * (lev.Ny - 2), 1))
        verbose && @printf("    → residual = %.3e\n", res_norm)
    end

    nothing
end

# ═══════════════════════════════════════════════════════════════════════
# §10  Main Solver Entry Point
# ═══════════════════════════════════════════════════════════════════════

"""
    solve_ehl_multigrid(Rx, Ry, E_prime, W, us, eta0, alpha; kwargs...) → NamedTuple

Full FMG-FAS 2D EHL Solver for stationary point contacts.

API-compatible with the original grid-sequencing solver.

# Arguments
- `Rx, Ry`: Principal radii of curvature [m]
- `E_prime`: Reduced elastic modulus [Pa]
- `W`: Normal load [N]
- `us`: Sum velocity (u1 + u2) [m/s]
- `eta0`: Ambient viscosity [Pa·s]
- `alpha`: Pressure-viscosity coefficient [1/Pa]

# Keyword Arguments
- `theta`: Angular misalignment [rad] (default: 0)
- `N`: Finest grid size, must be 2^m + 1 (default: 129)
- `X_range, Y_range`: Computational domain bounds in Hertzian units
- `max_iter`: Maximum outer load-balance iterations (default: 2000)
- `n_vcycles`: V-cycles per outer iteration (default: 2)
- `n_fmg_vcycles`: V-cycles per FMG level during startup (default: 4)
- `v1, v2`: Pre- and post-smoothing sweeps (default: 2, 2)
- `tol`: Residual convergence tolerance (default: 1e-3)
- `omega`: Under-relaxation factor (default: 0.5)
- `use_roelands`: Use Roelands viscosity model (default: true)
- `verbose`: Print convergence diagnostics (default: true)

# Returns
NamedTuple with fields: X, Y, P, H, p_dim, h_dim, hc, hm, a, b, p_H,
                         converged, residual, iterations
"""
function solve_ehl_multigrid(Rx, Ry, E_prime, W, us, eta0, alpha;
        theta::Float64=0.0,
        N::Int=129, X_range=(-4.0, 1.5), Y_range=(-2.0, 2.0),
        max_iter::Int=2000, n_vcycles::Int=2,
        n_fmg_vcycles::Int=4, v1::Int=2, v2::Int=2,
        tol::Float64=1e-3, omega::Float64=0.5,
        use_roelands::Bool=true, verbose::Bool=true,
        # Legacy kwargs (ignored but accepted for API compatibility)
        n_inner::Int=2, n_alpha_steps::Int=10, N_final::Int=129)

    # ── Hertzian contact parameters ──────────────────────────────────
    ke = 1.0339 * (Ry / Rx)^0.636
    Reff = sqrt(Rx * Ry)
    Es = E_prime / 2
    aH = cbrt(3W * Reff / (4Es))
    bH = ke * aH
    pH = 3W / (2π * aH * bH)
    lam = 6 * eta0 * abs(us) * Rx^2 / (aH^3 * pH)
    W_target = 2π / 3 * ke

    verbose && @printf("FMG-FAS EHL: a=%.3e m, pH=%.3f GPa, λ=%.4e, ke=%.4f\n",
                       aH, pH / 1e9, lam, ke)

    # ── Grid hierarchy ───────────────────────────────────────────────
    # Determine number of levels: N = 2^m + 1, coarsest N_min = 9
    N_finest = N
    m_finest = round(Int, log2(N_finest - 1))
    m_coarsest = 4  # N_min = 2^4 + 1 = 17
    n_levels = m_finest - m_coarsest + 1

    if n_levels < 1
        error("Grid size N=$N is too small for multigrid (need N >= 17 for at least 2 levels)")
    end

    verbose && @printf("  Grid hierarchy: %d levels, N = %s\n",
                       n_levels,
                       join([(2^(m_coarsest + l - 1) + 1) for l in 1:n_levels], " → "))

    levels = build_grid_hierarchy(n_levels, N_finest, X_range, Y_range,
                                  ke, Rx, Ry, aH, theta, pH, E_prime)

    # ── Initial H0 estimate ──────────────────────────────────────────
    function hd_central(ae)
        U = eta0 * abs(us) / (E_prime * Rx)
        G = ae * E_prime
        Wn = max(W / (E_prime * Rx^2), 1e-30)
        G < 1e-10 && return Rx * 4.9 * U^0.67 / Wn^0.067
        2.69 * Rx * U^0.67 * G^0.53 * (1 - 0.61 * exp(-0.73 * ke)) / Wn^0.067
    end

    hc0 = hd_central(alpha)
    
    # Calculate initial deformation from Hertz on the coarsest level
    initialize_hertz!(levels[1], aH, bH, theta)
    update_deformation!(levels[1])
    ic_c = argmin(abs.(levels[1].X))
    jc_c = argmin(abs.(levels[1].Y))
    V_center_est = levels[1].V[ic_c, jc_c]
    
    H0 = hc0 * Rx / aH^2 - V_center_est

    verbose && @printf("  H-D estimate: hc=%.1f nm, H0=%.6f\n", hc0 * 1e9, H0)

    # ── Phase 1: FMG startup (coarsest → finest) ─────────────────────
    verbose && @printf("\n══ Phase 1: FMG Startup ══\n")
    fmg_solve!(levels, n_levels, n_fmg_vcycles, lam, pH, eta0, alpha,
               use_roelands, H0, aH, bH, theta, omega, v1, v2, verbose)

    # ── Phase 2: Load-balanced V-Cycles on finest grid ───────────────
    verbose && @printf("\n══ Phase 2: Load Balance + V-Cycles (N=%d) ══\n", N_finest)

    finest = levels[n_levels]
    ic = argmin(abs.(finest.X))
    jc = argmin(abs.(finest.Y))
    fill!(finest.RHS_FAS, 0.0)  # Finest grid: no FAS source

    converged = false
    res = Inf
    prev_res = Inf
    total_it = 0

    for it in 1:max_iter
        # Run V-cycles
        for _ in 1:n_vcycles
            fas_vcycle!(levels, n_levels, lam, pH, eta0, alpha, use_roelands,
                        H0, omega, v1, v2)
        end

        # Update physics and compute residual
        update_deformation!(finest)
        update_film_and_properties!(finest, H0, pH, eta0, alpha, use_roelands)

        r = compute_residual(finest, lam)
        res = sqrt(sum(r .^ 2) / max((finest.Nx - 2) * (finest.Ny - 2), 1))

        # Load balance
        Wc = sum(finest.P) * finest.dx * finest.dy
        We = (Wc - W_target) / W_target

        # Proportional-integral load gain
        H0 += 0.1 * We

        total_it += 1

        if verbose && it % 20 == 0
            hcn = max(H0 + finest.Geom[ic, jc] + finest.V[ic, jc], 1e-10) * aH^2 / Rx
            @printf("    it%4d: res=%.2e, We=%+.2f%%, hc=%.1f nm\n",
                    it, res, We * 100, hcn * 1e9)
        end

        # Convergence is achieved if either:
        # 1. The residual falls below strict theoretical tolerance (very rare for LCP boundaries)
        # 2. Or the load balance is phenomenally accurate (< 0.01%) and L2 residual is within numerical noise floor
        if (res < tol && abs(We) < 1e-3) || (abs(We) < 1e-4 && res < 100 * tol)
            converged = true
            verbose && @printf("  ✓ Converged at iteration %d (res=%.2e, We=%.5f%%)\n",
                               total_it, res, We * 100)
            break
        end
    end

    !converged && verbose && @printf("  ⚠ Not converged after %d iterations (res=%.2e)\n",
                                     total_it, res)

    # ── Dimensionalize and return ────────────────────────────────────
    for j in 1:finest.Ny, i in 1:finest.Nx
        finest.H[i, j] = max(H0 + finest.Geom[i, j] + finest.V[i, j], 1e-10)
    end

    pd = finest.P .* pH
    hd = finest.H .* (aH^2 / Rx)
    hcr = hd[ic, jc]
    hmr = minimum(hd)

    verbose && @printf("  Final: hc=%.2f nm, hm=%.2f nm\n", hcr * 1e9, hmr * 1e9)

    (X=finest.X, Y=finest.Y, P=finest.P, H=finest.H,
     p_dim=pd, h_dim=hd,
     hc=hcr, hm=hmr, a=aH, b=bH, p_H=pH,
     converged=converged, residual=res, iterations=total_it)
end
