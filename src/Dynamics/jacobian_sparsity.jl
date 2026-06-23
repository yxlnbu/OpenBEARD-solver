# =====================================================================
# Dynamics/jacobian_sparsity.jl — Sparse colored Jacobian builder
#
# The RHS Jacobian is "arrowhead": balls do not couple to each other, but the
# body-velocity, cage, guide-patch, thermal and heat-accumulator rows each depend
# on ALL balls (force/heat summation). It is ~5% dense and admits a column
# coloring of ~65 colors at Z=10 (a ~2.6x ceiling on Jacobian-eval cost). This is
# a secondary speedup: the dominant win is the Jacobian-reusing QNDF solver (the
# new default). Sparse coloring composes with it for a further ~1.3-1.7x.
#
# `build_sparse_jac` detects the pattern numerically over a short pilot trajectory
# (union of nonzeros), then greedy-colors the columns. Pass the returned
# `(jac_prototype, colorvec)` to `run_simulation`. Always verify accuracy against a
# dense run on a new case (a coupling that is zero only during detection would be
# missed — for this bearing the ball↔hub couplings are structurally always present).
# =====================================================================

using SparseArrays

"Greedy distance-1 column coloring of a boolean sparsity pattern."
function greedy_column_color(S::SparseMatrixCSC{Bool})
    n = size(S, 2)
    ST = sparse(transpose(S))          # row i of S = column i of ST
    colors = zeros(Int, n)
    used = falses(n)
    for j in 1:n
        fill!(used, false)
        for i in findall(@view S[:, j])           # rows touched by column j
            for k in findall(@view ST[:, i])      # columns sharing row i
                (k != j && colors[k] > 0) && (used[colors[k]] = true)
            end
        end
        c = 1
        while c <= n && used[c]; c += 1; end
        colors[j] = c
    end
    return colors
end

"""
    build_sparse_jac(geom, mat, lub, trac, cage, config;
                     n_samples=10, pilot_frac=0.3, threshold=1e-9,
                     alg=QNDF(autodiff=false), verbose=false)
        → (jac_prototype::SparseMatrixCSC{Float64}, colorvec::Vector{Int})

Detect the ODE Jacobian sparsity pattern over a short pilot solve and return a
sparse prototype + column coloring for `run_simulation(...; jac_prototype, colorvec)`.
"""
function build_sparse_jac(geom::BearingGeometry, mat::MaterialParams,
        lub::LubricantParams, trac::TractionParams, cage::CageGeometry,
        config::SimulationConfig; n_samples::Int=10, pilot_frac::Float64=0.3,
        threshold::Float64=1e-9, alg=QNDF(autodiff=false), verbose::Bool=false)

    Z = geom.n_balls
    h_inner, h_outer = create_bearing_hertz(geom, mat)
    scales = Scales(geom, h_inner)
    qs = solve_quasi_static(geom, mat, config)
    params = build_params(geom, mat, lub, trac, cage, config, scales, h_inner, h_outer; qs=qs)
    qs_ic = config.t_ramp_end > 0.0 ?
        solve_quasi_static(geom, mat, config; n_rpm=0.0, x0=qs.sol_vec) : qs
    u0_star = nondim_state(init_state(geom, qs_ic, config, lub), scales, Z)
    ca_axes = getaxes(u0_star); u0_flat = copy(getdata(u0_star)); n = length(u0_flat)
    pt = (params, ca_axes)
    rhs!(du, u, t) = (ode_rhs!(ComponentArray(du, ca_axes), ComponentArray(u, ca_axes), pt, t); nothing)

    # Pilot trajectory → representative states (covers contact make/break dynamics)
    t_pilot = nondim_time(scales, max(config.t_ramp_end, pilot_frac * config.t_end))
    states = Vector{Vector{Float64}}()
    push!(states, copy(u0_flat))
    if t_pilot > 0
        f = ODEFunction((du, u, p, t) -> rhs!(du, u, t))
        sol = solve(ODEProblem(f, copy(u0_flat), (0.0, t_pilot), pt), alg;
            reltol=config.integrator.rtol, abstol=config.integrator.atol,
            dtmax=config.integrator.h_max / scales.T,
            saveat=t_pilot / n_samples, maxiters=config.integrator.max_steps)
        append!(states, Vector.(sol.u))
    end

    # Union of nonzero patterns (central FD)
    S = spzeros(Bool, n, n); for i in 1:n; S[i, i] = true; end
    du0 = zeros(n); dup = zeros(n); dum = zeros(n); col = zeros(n)
    for (si, uvec) in enumerate(states)
        t = (si - 1) / max(length(states) - 1, 1) * t_pilot
        rhs!(du0, uvec, t)
        gmax = 0.0
        Jcols = Vector{Vector{Float64}}(undef, n)
        for j in 1:n
            h = 1e-7 * max(abs(uvec[j]), 1e-3)
            up = copy(uvec); up[j] += h; rhs!(dup, up, t)
            um = copy(uvec); um[j] -= h; rhs!(dum, um, t)
            @. col = (dup - dum) / (2h)
            Jcols[j] = copy(col)
            gmax = max(gmax, maximum(abs, col))
        end
        thr = threshold * gmax
        for j in 1:n, i in 1:n
            abs(Jcols[j][i]) > thr && (S[i, j] = true)
        end
    end

    colors = greedy_column_color(S)
    verbose && @printf("build_sparse_jac: n=%d, nnz=%d (%.1f%% dense), %d colors (ceiling %.1fx)\n",
        n, nnz(S), nnz(S) / n^2 * 100, maximum(colors), n / maximum(colors))
    return Float64.(S), colors
end
