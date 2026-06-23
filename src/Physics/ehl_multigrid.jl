# =====================================================================
# Physics/ehl_multigrid.jl — Full 2D EHL Solver (Venner Line Relaxation)
# # Implements the Venner & Lubrecht algorithm:
# - LINE relaxation (solve entire x-line via banded system)
# - Elastic influence coefficients included in the diagonal
# - FFT-accelerated elastic deformation
# - Progressive alpha loading for convergence
# # Reference: Venner & Lubrecht, Ch.6 "Multilevel Methods in Lubrication"
# theComputeKid/ehl-point-stationary (MATLAB reference)
# =====================================================================

using FFTW
using Printf
using LinearAlgebra

# ── Constitutive ─────────────────────────────────────────────────────
@inline barus_eta(p, alpha) = exp(clamp(alpha * p, -30.0, 30.0))
@inline function roelands_eta(p, eta0, alpha)
    p_clamped = max(p, 0.0)
    p_R = 1.96e8
    z_R = alpha * p_R / (log(eta0) + 9.67)
    return exp(clamp((log(eta0)+9.67)*(-1+(1+p_clamped/p_R)^z_R), -30.0, 30.0))
end
@inline dh_rho(p) = p <= 0.0 ? 1.0 : 1.0 + (0.6e-9*p)/(1+1.7e-9*p)

# ── FFT Deformation ──────────────────────────────────────────────────
function build_kernel_rfft(Nx, Ny, dx, dy)
    Mx, My = 2Nx, 2Ny; K = zeros(Mx, My); c = 2/π^2
    cv(px,py) = (rr=sqrt(px^2+py^2); px*log(abs(py+rr)+1e-30)+py*log(abs(px+rr)+1e-30))
    for ii=0:Mx-1, jj=0:My-1
        di = ii<Nx ? ii : ii-Mx; dj = jj<Ny ? jj : jj-My
        xi,yj = di*dx, dj*dy; r = sqrt(xi^2+yj^2)
        if r > 0.5*min(dx,dy); K[ii+1,jj+1] = c*dx*dy/r
        else; hx,hy=dx/2,dy/2; K[ii+1,jj+1]=c*(cv(hx,hy)-cv(hx,-hy)-cv(-hx,hy)+cv(-hx,-hy)); end
    end
    rfft(K)
end

function fft_deform(P, Kf, Nx, Ny)
    Pp = zeros(2Nx, 2Ny); Pp[1:Nx,1:Ny] .= P
    irfft(rfft(Pp) .* Kf, 2Nx)[1:Nx, 1:Ny]
end

# ── Multigrid Prolongation ──────────────────────────────────────────
function prolong_grid(P_coarse)
    Nc = size(P_coarse, 1)
    Nf = 2Nc - 1
    P_fine = zeros(Nf, Nf)
    for j=1:Nc, i=1:Nc
        P_fine[2i-1, 2j-1] = P_coarse[i, j]
    end
    for j=1:Nc, i=1:Nc-1
        P_fine[2i, 2j-1] = 0.5 * (P_coarse[i, j] + P_coarse[i+1, j])
    end
    for j=1:Nc-1, i=1:Nc
        P_fine[2i-1, 2j] = 0.5 * (P_coarse[i, j] + P_coarse[i, j+1])
    end
    for j=1:Nc-1, i=1:Nc-1
        P_fine[2i, 2j] = 0.25 * (P_coarse[i,j] + P_coarse[i+1,j] + P_coarse[i,j+1] + P_coarse[i+1,j+1])
    end
    return P_fine
end

# ── Self-influence coefficient (diagonal of K) ──────────────────────
function self_influence(dx, dy)
    # K(0,0) = (2/π²) * ∫∫_{cell} 1/sqrt(x²+y²) dxdy
    c = 2/π^2
    cv(px,py) = (rr=sqrt(px^2+py^2); px*log(abs(py+rr)+1e-30)+py*log(abs(px+rr)+1e-30))
    hx,hy = dx/2, dy/2
    c*(cv(hx,hy)-cv(hx,-hy)-cv(-hx,hy)+cv(-hx,-hy))
end

# ── LINE RELAXATION (Venner Algorithm) ───────────────────────────────
"""
    line_relax!(P, H, rho, eta, lam, dx, dy, Nx, Ny, dK0, omega)

Venner-style line relaxation with 3-bands (tridiagonal).
Elasticity is coupled through the diagonal via dK0.
"""
function line_relax!(P, H, rho, eta, lam, dx, dy, Nx, Ny, dK0, omega)
    a_lo = zeros(Nx); a_di = zeros(Nx); a_up = zeros(Nx); rhs = zeros(Nx)
    res_sum = 0.0

    for j in 2:Ny-1
        fill!(a_lo, 0.0); fill!(a_di, 1.0); fill!(a_up, 0.0); fill!(rhs, 0.0)

        for i in 2:Nx-1
            Hc = max(H[i,j], 1e-8)
            ec = rho[i,j]*Hc^3/(lam*eta[i,j])

            He = max(H[min(i+1,Nx),j], 1e-8)
            ee = 0.5*(ec + rho[min(i+1,Nx),j]*He^3/(lam*eta[min(i+1,Nx),j]))
            Hw = max(H[max(i-1,1),j], 1e-8)
            ew = 0.5*(ec + rho[max(i-1,1),j]*Hw^3/(lam*eta[max(i-1,1),j]))
            Hn = max(H[i,min(j+1,Ny)], 1e-8)
            en = 0.5*(ec + rho[i,min(j+1,Ny)]*Hn^3/(lam*eta[i,min(j+1,Ny)]))
            Hs = max(H[i,max(j-1,1)], 1e-8)
            es = 0.5*(ec + rho[i,max(j-1,1)]*Hs^3/(lam*eta[i,max(j-1,1)]))

            ax_e = ee/dx^2; ax_w = ew/dx^2
            ay_n = en/dy^2; ay_s = es/dy^2
            couette = (rho[i,j]*H[i,j] - rho[max(i-1,1),j]*H[max(i-1,1),j])/dx
            
            # Venner diagonal stabilization
            couette_diag = rho[i,j] * dK0 / dx

            a_lo[i] = -ax_w
            a_up[i] = -ax_e
            a_di[i] = ax_e + ax_w + ay_n + ay_s + couette_diag

            # LHS is negated for positive diagonal (Thomas stability),
            # so RHS source must also be negated: -couette
            # Compensate RHS for artificial diagonal terms to eliminate pseudo-transient numerical errors.
            rhs[i] = ay_n*P[i,min(j+1,Ny)] + ay_s*P[i,max(j-1,1)] - couette + couette_diag * P[i,j]

            pois = ax_e*(P[min(i+1,Nx),j]-P[i,j]) - ax_w*(P[i,j]-P[max(i-1,1),j]) +
                   ay_n*(P[i,min(j+1,Ny)]-P[i,j]) - ay_s*(P[i,j]-P[i,max(j-1,1)])
            res_sum += (pois - couette)^2
        end

        # Thomas algorithm
        for i in 3:Nx-1
            m = a_lo[i] / a_di[i-1]
            a_di[i] -= m * a_up[i-1]
            rhs[i] -= m * rhs[i-1]
        end
        P_new = zeros(Nx)
        P_new[Nx-1] = rhs[Nx-1] / a_di[Nx-1]
        for i in Nx-2:-1:2
            if abs(a_di[i]) > 1e-30
                P_new[i] = (rhs[i] - a_up[i]*P_new[i+1]) / a_di[i]
            end
        end

        for i in 2:Nx-1
            P[i,j] = max(0.0, P[i,j] + omega * (P_new[i] - P[i,j]))
        end
    end
    return sqrt(res_sum / max((Nx-2)*(Ny-2), 1))
end

# ── Main Solver ──────────────────────────────────────────────────────
function solve_ehl_multigrid(Rx, Ry, E_prime, W, us, eta0, alpha;
        N::Int=129, X_range=(-4.0,1.5), Y_range=(-2.0,2.0),
        max_iter::Int=2000, n_inner::Int=3,
        tol::Float64=1e-3, omega::Float64=0.3,
        use_roelands::Bool=true, verbose::Bool=true,
        n_alpha_steps::Int=10)

    ke = 1.0339*(Ry/Rx)^0.636
    Reff = sqrt(Rx*Ry); Es = E_prime/2
    aH = cbrt(3W*Reff/(4Es)); bH = ke*aH
    pH = 3W/(2π*aH*bH)
    lam = 12*eta0*abs(us)*Rx^2/(aH^3*pH)
    verbose && @printf("MG-EHL: a=%.3e, pH=%.3f GPa, λ=%.4e\n", aH, pH/1e9, lam)

    Nx=Ny=N
    X = range(X_range[1],X_range[2],length=Nx)|>collect
    Y = range(Y_range[1]*ke, Y_range[2]*ke, length=Ny)|>collect
    dx=X[2]-X[1]; dy=Y[2]-Y[1]

    # Self-influence coefficient
    dK0 = self_influence(dx, dy)
    verbose && @printf("  dK0=%.6f\n", dK0)

    Kf = build_kernel_rfft(Nx, Ny, dx, dy)
    Y_factor = Rx / Ry
    Geom = [X[i]^2/2 + Y_factor * Y[j]^2/2 for i=1:Nx, j=1:Ny]
    ic = argmin(abs.(X)); jc = argmin(abs.(Y))

    function hd_central(ae)
        U = eta0*abs(us)/(E_prime*Rx); G = ae*E_prime
        Wn = max(W/(E_prime*Rx^2), 1e-30)
        G < 1e-10 && return Rx*4.9*U^0.67/Wn^0.067
        2.69*Rx*U^0.67*G^0.53*(1-0.61*exp(-0.73*ke))/Wn^0.067
    end

    # Initial Hertz pressure
    P = zeros(Nx,Ny)
    for j=1:Ny, i=1:Nx
        r2 = X[i]^2+(Y[j]*aH/bH)^2
        r2<1 && (P[i,j]=sqrt(max(1-r2,0.0)))
    end
    V = fft_deform(P, Kf, Nx, Ny)

    H = zeros(Nx,Ny); rho = ones(Nx,Ny); eta = ones(Nx,Ny)
    W_target = 2π/3

    # Set H₀ to target
    hc0 = hd_central(alpha)
    H0 = hc0*Rx/aH^2 - V[ic,jc]

    converged = false; res = Inf; total_it = 0

    verbose && @printf("  Direct Venner Solve: α=%.3e, hc_HD=%.1f nm, H0=%.6f\n",
                      alpha, hc0*1e9, H0)

    for it in 1:max_iter
        for j=1:Ny, i=1:Nx
            H[i,j] = max(H0 + Geom[i,j] + V[i,j], 1e-10)
            pd = max(P[i,j],0)*pH
            rho[i,j] = dh_rho(pd)
            eta[i,j] = use_roelands ? roelands_eta(pd,eta0,alpha) : barus_eta(pd,alpha)
        end

        # Venner Line relaxation
        for _ in 1:n_inner
            res = line_relax!(P, H, rho, eta, lam, dx, dy, Nx, Ny, dK0, omega)
        end

        V .= fft_deform(P, Kf, Nx, Ny)

        Wc = sum(P)*dx*dy
        We = (Wc-W_target)/W_target
        
        # Proportional load balance
        H0 += 1e-3 * We

        total_it += 1
        if verbose && it%50==0
            hcn = max(H0+Geom[ic,jc]+V[ic,jc],1e-10)*aH^2/Rx
            @printf("    it%4d: res=%.2e, We=%.1f%%, hc=%.1f nm\n", it, res, We*100, hcn*1e9)
        end

        if res<tol && abs(We)<0.02
            converged=true
            verbose && @printf("  ✓ Conv(%d, res=%.2e)\n", total_it, res)
            break
        end
    end

    !converged && verbose && @printf("  ⚠ Not converged (res=%.2e)\n", res)

    for j=1:Ny, i=1:Nx
        H[i,j] = max(H0+Geom[i,j]+V[i,j], 1e-10)
    end
    pd = P.*pH; hd = H.*(aH^2/Rx)
    hcr=hd[ic,jc]; hmr=minimum(hd)
    verbose && @printf("  hc=%.2f nm, hm=%.2f nm\n", hcr*1e9, hmr*1e9)

    (X=X, Y=Y, P=P, H=H, p_dim=pd, h_dim=hd,
     hc=hcr, hm=hmr, a=aH, b=bH, p_H=pH,
     converged=converged, residual=res, iterations=total_it)
end
