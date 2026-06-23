# =====================================================================
# Validation/dataset_loaders.jl
# =====================================================================
# Two-tier validation strategy to address PK4 (zero real ground truth):
#
#   Tier 1 — Commercial software cross-validation (Romax Classic/Designer)
#             Romax quasi-static and time-averaged outputs serve as the
#             numerical reference benchmark. This is standard practice for
#             computational tribology papers (see e.g. Weinzapfel & Sadeghi
#             2009 vs. BEAST; Stacke et al. 2001 vs. ADORE).
#
#   Tier 2 — Experimental dataset loaders (DIRG, HIT, UORED)
#             Scaffolding preserved pending data access agreements.
#             Replace randn() bodies with real CSV/MAT ingestion once
#             dataset is available.
#
# Romax export conventions assumed by this loader:
#   - Export path: File → Export → Tabular Results (CSV)
#   - Contact Analysis results: "BallLoadDistribution.csv"
#   - Bearing Performance results: "BearingPerformance.csv"
#   - Shaft Stiffness results: "BearingStiffness.csv"
# =====================================================================

using DelimitedFiles
using Statistics: mean
using Printf
using Random

# ─────────────────────────────────────────────────────────────────────
# §1  Romax Commercial Benchmark Loader
# ─────────────────────────────────────────────────────────────────────

"""
    RomaxQuasiStaticBenchmark

Container for quasi-static bearing results exported from Romax Classic
or Romax Designer. Fields are populated by `load_romax_benchmark()`.
"""
struct RomaxQuasiStaticBenchmark
    # Operating condition
    n_rpm::Float64          # [rpm] inner ring speed
    F_axial_N::Float64      # [N]   applied axial load
    F_radial_N::Float64     # [N]   applied radial load

    # Stiffness (from Romax → Bearing Stiffness table)
    K_axial::Float64        # [N/m]  axial stiffness
    K_radial::Float64       # [N/m]  radial stiffness

    # Contact geometry (from Romax → Contact Analysis)
    # Arrays of length n_balls
    alpha_inner_deg::Vector{Float64}   # [deg] inner contact angle per ball
    alpha_outer_deg::Vector{Float64}   # [deg] outer contact angle per ball
    Q_inner_N::Vector{Float64}         # [N]   inner contact load per ball
    Q_outer_N::Vector{Float64}         # [N]   outer contact load per ball

    # Bearing performance (from Romax → Bearing Performance)
    M_friction_Nm::Float64   # [N·m]  total friction torque
    P_heat_W::Float64        # [W]    total heat generation
    h_film_inner_nm::Float64 # [nm]   minimum EHL film thickness (inner)
    h_film_outer_nm::Float64 # [nm]   minimum EHL film thickness (outer)
end

"""
    load_romax_benchmark(dir::String; n_rpm, F_axial_N, F_radial_N) → RomaxQuasiStaticBenchmark

Load quasi-static Romax export from a directory containing the standard
CSVs produced by Romax Classic/Designer. The expected file layout is:

    <dir>/
      BallLoadDistribution.csv   — per-ball contact loads and angles
      BearingPerformance.csv     — torque, heat, film thickness summary
      BearingStiffness.csv       — 6×6 stiffness matrix (first 2 diagonals used)

Each CSV is expected to have a header row. Column order must match the
Romax default export template (documented in the supplementary data README).

# Arguments
- `dir`: Directory containing the three Romax export CSVs
- `n_rpm`: Operating speed [rpm] (informational metadata)
- `F_axial_N`: Applied axial load [N]
- `F_radial_N`: Applied radial load [N] (0 for pure axial)
"""
function load_romax_benchmark(dir::String;
        n_rpm::Float64     = 5000.0,
        F_axial_N::Float64 = 1000.0,
        F_radial_N::Float64 = 0.0)

    ball_file  = joinpath(dir, "BallLoadDistribution.csv")
    perf_file  = joinpath(dir, "BearingPerformance.csv")
    stiff_file = joinpath(dir, "BearingStiffness.csv")

    for f in (ball_file, perf_file, stiff_file)
        isfile(f) || error(
            "Romax export file not found: $f\n" *
            "Run Romax → File → Export → Tabular Results and place CSVs in: $dir")
    end

    # ── BallLoadDistribution.csv ───────────────────────────────────
    # Expected columns: Ball#, alpha_inner[deg], alpha_outer[deg],
    #                   Q_inner[N], Q_outer[N]
    ball_data       = readdlm(ball_file,  ',', Float64, '\n'; skipstart=1)
    alpha_inner_deg = ball_data[:, 2]
    alpha_outer_deg = ball_data[:, 3]
    Q_inner_N       = ball_data[:, 4]
    Q_outer_N       = ball_data[:, 5]

    # ── BearingPerformance.csv ─────────────────────────────────────
    # Expected columns: M_friction[Nm], P_heat[W],
    #                   h_film_inner[nm], h_film_outer[nm]
    perf_data        = readdlm(perf_file,  ',', Float64, '\n'; skipstart=1)
    M_friction_Nm    = perf_data[1, 1]
    P_heat_W         = perf_data[1, 2]
    h_film_inner_nm  = perf_data[1, 3]
    h_film_outer_nm  = perf_data[1, 4]

    # ── BearingStiffness.csv ───────────────────────────────────────
    # Expected: 6×6 stiffness matrix; use K[1,1]=K_axial, K[2,2]=K_radial
    stiff_data = readdlm(stiff_file, ',', Float64, '\n'; skipstart=1)
    K_axial    = stiff_data[1, 1]
    K_radial   = stiff_data[2, 2]

    return RomaxQuasiStaticBenchmark(
        n_rpm, F_axial_N, F_radial_N,
        K_axial, K_radial,
        alpha_inner_deg, alpha_outer_deg, Q_inner_N, Q_outer_N,
        M_friction_Nm, P_heat_W, h_film_inner_nm, h_film_outer_nm
    )
end

# ─────────────────────────────────────────────────────────────────────
# §2  Cross-Validation Against OpenTBEAD Steady-State Solver
# ─────────────────────────────────────────────────────────────────────

"""
    CrossValidationResult

Stores the quantitative deviations between OpenTBEAD and Romax.
"""
struct CrossValidationResult
    # Relative errors (|OpenTBEAD - Romax| / |Romax|)
    err_K_axial_pct::Float64
    err_K_radial_pct::Float64
    err_alpha_mean_pct::Float64
    err_alpha_max_pct::Float64
    err_Q_inner_mean_pct::Float64
    err_Q_inner_max_pct::Float64
    err_M_friction_pct::Float64
    err_h_film_inner_pct::Float64
    err_h_film_outer_pct::Float64
    passed::Bool
    summary::String
end

"""
    crossvalidate_vs_romax(opentbead_result, romax; kwargs...) → CrossValidationResult

Compare OpenTBEAD quasi-static/steady-state results against a Romax benchmark.

# Expected fields in `opentbead_result` (NamedTuple or struct)
- `.K_axial`         [N/m]
- `.K_radial`        [N/m]
- `.alpha_i_deg`     Vector{Float64} of length Z  [deg]
- `.Q_inner`         Vector{Float64} of length Z  [N]
- `.M_friction_Nm`   [N·m]
- `.h_film_inner_nm` [nm]
- `.h_film_outer_nm` [nm]

# Tolerance defaults (relative error thresholds)
- `tol_stiffness = 0.05`  (5%)  — identical Hertz theory; tight
- `tol_load      = 0.03`  (3%)  — very sensitive to geometry inputs
- `tol_torque    = 0.10`  (10%) — traction model differences expected
- `tol_film      = 0.15`  (15%) — FMG-FAS vs. Romax Moes/Hamrock
"""
function crossvalidate_vs_romax(opentbead_result, romax::RomaxQuasiStaticBenchmark;
        tol_stiffness::Float64 = 0.05,
        tol_load::Float64      = 0.03,
        tol_torque::Float64    = 0.10,
        tol_film::Float64      = 0.15)

    relerr(a, b) = abs(a - b) / (abs(b) + 1e-30)

    err_Ka = relerr(opentbead_result.K_axial,  romax.K_axial)
    err_Kr = relerr(opentbead_result.K_radial, romax.K_radial)

    Z = length(romax.Q_inner_N)
    err_alpha = [relerr(opentbead_result.alpha_i_deg[j], romax.alpha_inner_deg[j])
                 for j in 1:Z]
    err_Q     = [relerr(opentbead_result.Q_inner[j],     romax.Q_inner_N[j])
                 for j in 1:Z]

    err_M   = relerr(opentbead_result.M_friction_Nm,   romax.M_friction_Nm)
    err_hfi = relerr(opentbead_result.h_film_inner_nm, romax.h_film_inner_nm)
    err_hfo = relerr(opentbead_result.h_film_outer_nm, romax.h_film_outer_nm)

    checks = [
        ("K_axial",       err_Ka,            tol_stiffness),
        ("K_radial",      err_Kr,            tol_stiffness),
        ("alpha_mean",    mean(err_alpha),   tol_load),
        ("alpha_max",     maximum(err_alpha),tol_load * 2.0),
        ("Q_inner_mean",  mean(err_Q),       tol_load),
        ("Q_inner_max",   maximum(err_Q),    tol_load * 2.0),
        ("M_friction",    err_M,             tol_torque),
        ("h_film_inner",  err_hfi,           tol_film),
        ("h_film_outer",  err_hfo,           tol_film),
    ]

    passed = all(e <= t for (_, e, t) in checks)

    lines = String[]
    push!(lines, "═══ OpenTBEAD vs. Romax Cross-Validation ═══")
    push!(lines, @sprintf("  %-20s  %8s  %8s  %5s", "Quantity", "Error%", "Tol%", "Pass?"))
    push!(lines, "  " * "─"^50)
    for (name, e, t) in checks
        tick = e <= t ? "✓" : "✗"
        push!(lines, @sprintf("  %-20s  %7.2f%%  %7.2f%%   %s", name, e*100, t*100, tick))
    end
    push!(lines, "  " * "─"^50)
    push!(lines, passed ? "  ✓ ALL tolerance checks PASSED" :
                          "  ✗ One or more checks FAILED — review mismatch above")
    summary = join(lines, "\n")
    println(summary)

    return CrossValidationResult(
        err_Ka * 100, err_Kr * 100,
        mean(err_alpha) * 100, maximum(err_alpha) * 100,
        mean(err_Q) * 100,     maximum(err_Q) * 100,
        err_M * 100, err_hfi * 100, err_hfo * 100,
        passed, summary
    )
end

# ─────────────────────────────────────────────────────────────────────
# §3  Experimental Dataset Loaders (Scaffolding — Pending Data Access)
# ─────────────────────────────────────────────────────────────────────
# STATUS: awaiting data access agreements with respective institutions.
# Function signatures and field names are frozen so downstream code
# compiles. Replace randn() with real CSV/MAT ingestion once data
# is available. Each function emits @warn, not silent randn().
# ─────────────────────────────────────────────────────────────────────

"""
    load_dirg_dataset(filepath::String; allow_mock::Bool=false)

Load the DIRG High-Speed Aerospace Bearing Dataset (Politecnico di Torino).
Expected format: CSV [time_s, acc_x_g, acc_y_g, acc_z_g] at 12 kHz.

Errors if `filepath` does not exist, unless `allow_mock=true`.
"""
function load_dirg_dataset(filepath::String; allow_mock::Bool=false)
    if isfile(filepath) && !allow_mock
        error("DIRG dataset file found ($filepath) but real CSV parser not yet implemented.\n" *
              "Pass `allow_mock=true` to use synthetic placeholder data instead.")
    elseif !isfile(filepath) && !allow_mock
        error("DIRG dataset not found: $filepath\n" *
              "Provide a valid path, or pass `allow_mock=true` for synthetic placeholder data.")
    end
    @warn "load_dirg_dataset: returning MOCK synthetic placeholder (not physical validation)"
    rng = MersenneTwister(42)
    fs = 12000.0; dur = 2.0; N = round(Int, fs * dur)
    return (time=range(0, stop=dur, length=N),
            acc_x=randn(rng, N) .* 0.5, acc_y=randn(rng, N) .* 0.5, acc_z=randn(rng, N) .* 0.5,
            target_rpm=30000.0, _is_mock=true)
end

"""
    load_hit_twins_dataset(filepath::String; allow_mock::Bool=false)

Load the HIT Twin-Rotor Aero-Engine Database.
Errors if `filepath` does not exist, unless `allow_mock=true`.
"""
function load_hit_twins_dataset(filepath::String; allow_mock::Bool=false)
    if isfile(filepath) && !allow_mock
        error("HIT dataset file found ($filepath) but real MAT parser not yet implemented.\n" *
              "Pass `allow_mock=true` to use synthetic placeholder data instead.")
    elseif !isfile(filepath) && !allow_mock
        error("HIT dataset not found: $filepath\n" *
              "Provide a valid path, or pass `allow_mock=true` for synthetic placeholder data.")
    end
    @warn "load_hit_twins_dataset: returning MOCK synthetic placeholder"
    rng = MersenneTwister(42)
    fs = 25000.0; N = round(Int, fs * 1.5)
    return (time=range(0, stop=1.5, length=N),
            acc_casing=randn(rng, N) .* 2.0, speed_HP=6000.0, speed_LP=1000.0,
            _is_mock=true)
end

"""
    load_uored_dataset(filepath::String; allow_mock::Bool=false)

Load the UORED-VAFCLS Transient Speed Dataset (Univ. of Ottawa, 200 kHz).
Errors if `filepath` does not exist, unless `allow_mock=true`.
"""
function load_uored_dataset(filepath::String; allow_mock::Bool=false)
    if isfile(filepath) && !allow_mock
        error("UORED dataset file found ($filepath) but real CSV parser not yet implemented.\n" *
              "Pass `allow_mock=true` to use synthetic placeholder data instead.")
    elseif !isfile(filepath) && !allow_mock
        error("UORED dataset not found: $filepath\n" *
              "Provide a valid path, or pass `allow_mock=true` for synthetic placeholder data.")
    end
    @warn "load_uored_dataset: returning MOCK synthetic placeholder"
    rng = MersenneTwister(42)
    fs = 200000.0; N = round(Int, fs * 0.5)
    return (time=range(0, stop=0.5, length=N),
            acc_highfreq=randn(rng, N), acoustic=randn(rng, N) .* 0.1,
            _is_mock=true)
end
