include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))

using LinearAlgebra
using Printf
using Random
using Statistics

const OUTDIR = joinpath(@__DIR__, "review2_q5_large_sensitivity")
const PARAM_FIELDS = (
    :rpm,
    :F_a,
    :F_rz,
    :fit_inner,
    :delta_r_thermal,
    :E,
    :nu,
    :rho_ball,
    :d_ball,
    :d_m,
    :f_i,
    :f_o,
    :P_d,
    :alpha0_deg,
    :k_shaft_stiff,
)

const BASE = (
    rpm = 20000.0,
    F_a = 4500.0,
    F_rz = 2000.0,
    fit_inner = 50e-6,
    delta_r_thermal = 0.0,
    E = 1.9775e11,
    nu = 0.27574,
    rho_ball = 7827.0,
    d_ball = 19.05e-3,
    d_m = 0.140,
    f_i = 0.54,
    f_o = 0.52,
    P_d = 0.0,
    alpha0_deg = 25.0,
    k_shaft_stiff = 1.0,
)

const RANGES = Dict{Symbol,Tuple{Float64,Float64}}(
    :rpm => (18000.0, 22000.0),
    :F_a => (4050.0, 4950.0),
    :F_rz => (1800.0, 2200.0),
    :fit_inner => (40e-6, 60e-6),
    :delta_r_thermal => (-5e-6, 5e-6),
    :E => (0.95 * BASE.E, 1.05 * BASE.E),
    :nu => (BASE.nu - 0.01, BASE.nu + 0.01),
    :rho_ball => (0.98 * BASE.rho_ball, 1.02 * BASE.rho_ball),
    :d_ball => (0.995 * BASE.d_ball, 1.005 * BASE.d_ball),
    :d_m => (0.998 * BASE.d_m, 1.002 * BASE.d_m),
    :f_i => (BASE.f_i - 0.005, BASE.f_i + 0.005),
    :f_o => (BASE.f_o - 0.005, BASE.f_o + 0.005),
    :P_d => (0.0, 20e-6),
    :alpha0_deg => (BASE.alpha0_deg - 0.25, BASE.alpha0_deg + 0.25),
    :k_shaft_stiff => (0.8, 1.0),
)

const METRIC_FIELDS = (
    :ao_min, :ao_max, :ao_mean, :ao_p2p,
    :ai_min, :ai_max, :ai_mean, :ai_p2p,
    :qo_min, :qo_max, :qo_mean, :qo_p2p,
    :qi_min, :qi_max, :qi_mean, :qi_p2p,
    :fc_min, :fc_max, :fc_mean, :fc_p2p,
    :cage_ratio,
    :split_mean,
    :delta_a,
    :delta_ry,
    :delta_rz,
    :delta_r_op,
)

const RESULT_FIELDS = (
    :case_id,
    :source,
    :converged,
    :message,
    :n_iterations,
    :exit_flag,
    PARAM_FIELDS...,
    METRIC_FIELDS...,
)

const OUTPUTS_FOR_SENSITIVITY = (
    :ao_mean,
    :ai_mean,
    :qo_mean,
    :qi_mean,
    :fc_mean,
    :cage_ratio,
    :split_mean,
    :delta_r_op,
)

function setparam(p::NamedTuple, key::Symbol, value::Real)
    return (; p..., key => Float64(value))
end

function make_geom(p::NamedTuple)
    return BearingGeometry(
        d = p.d_ball,
        n_balls = 18,
        f_i = p.f_i,
        f_o = p.f_o,
        d_m = p.d_m,
        alpha_0 = deg2rad(p.alpha0_deg),
        P_d = p.P_d,
        rho_ball = p.rho_ball,
    )
end

function make_mat(p::NamedTuple)
    return MaterialParams(E = p.E, nu = p.nu)
end

function env4(v)
    return (minimum(v), maximum(v), mean(v), maximum(v) - minimum(v))
end

function nan_metrics()
    return NamedTuple{METRIC_FIELDS}(ntuple(_ -> NaN, length(METRIC_FIELDS)))
end

function qs_metrics(qs, p::NamedTuple)
    omega = p.rpm / 60.0 * 2pi
    ao = env4(qs.alpha_outer)
    ai = env4(qs.alpha_inner)
    qo = env4(qs.Q_outer)
    qi = env4(qs.Q_inner)
    fc = env4(qs.F_c)
    cage_ratio = mean(qs.omega_m) / omega
    split_mean = mean(qs.alpha_inner) - mean(qs.alpha_outer)
    return (
        ao_min = ao[1], ao_max = ao[2], ao_mean = ao[3], ao_p2p = ao[4],
        ai_min = ai[1], ai_max = ai[2], ai_mean = ai[3], ai_p2p = ai[4],
        qo_min = qo[1], qo_max = qo[2], qo_mean = qo[3], qo_p2p = qo[4],
        qi_min = qi[1], qi_max = qi[2], qi_mean = qi[3], qi_p2p = qi[4],
        fc_min = fc[1], fc_max = fc[2], fc_mean = fc[3], fc_p2p = fc[4],
        cage_ratio = cage_ratio,
        split_mean = split_mean,
        delta_a = qs.delta_a,
        delta_ry = qs.delta_ry,
        delta_rz = qs.delta_rz,
        delta_r_op = qs.delta_r_op,
    )
end

function result_row(case_id::String, source::String, p::NamedTuple; ok::Bool,
    message::String, n_iterations::Int = 0, exit_flag::Int = 0, metrics = nan_metrics())
    pvals = NamedTuple{PARAM_FIELDS}(Tuple(getproperty(p, k) for k in PARAM_FIELDS))
    return merge(
        (
            case_id = case_id,
            source = source,
            converged = ok,
            message = message,
            n_iterations = n_iterations,
            exit_flag = exit_flag,
        ),
        pvals,
        metrics,
    )
end

function clean_message(s::AbstractString)
    return replace(s, "\r" => " ", "\n" => " ", "," => ";")
end

function run_qs_case(case_id::String, source::String, p::NamedTuple)
    try
        geom = make_geom(p)
        mat = make_mat(p)
        qs = solve_quasi_static(
            geom,
            mat;
            F_a = p.F_a,
            F_rz = p.F_rz,
            n_rpm = p.rpm,
            delta_r_thermal = p.delta_r_thermal,
            fit_inner = p.fit_inner,
            fit_bore_diameter = 0.10,
            centrifugal_expansion = true,
            k_shaft_stiff = p.k_shaft_stiff,
            rc_assumption = :outer,
            gyro_factor = 0.0,
            tol = 1e-11,
            verbose = false,
        )
        msg = qs.converged ? "ok" : "not_converged"
        return result_row(case_id, source, p; ok = qs.converged, message = msg,
            n_iterations = qs.n_iterations, exit_flag = qs.exit_flag, metrics = qs_metrics(qs, p))
    catch err
        msg = clean_message(string(typeof(err), ": ", err))
        return result_row(case_id, source, p; ok = false, message = msg)
    end
end

function lhs_samples(n::Int)
    vals_by_param = Dict{Symbol,Vector{Float64}}()
    for key in PARAM_FIELDS
        low, high = RANGES[key]
        u = [((i - 1) + rand()) / n for i in 1:n]
        vals_by_param[key] = low .+ shuffle(u) .* (high - low)
    end

    samples = Vector{NamedTuple}(undef, n)
    for i in 1:n
        p = BASE
        for key in PARAM_FIELDS
            p = setparam(p, key, vals_by_param[key][i])
        end
        samples[i] = p
    end
    return samples
end

function oat_samples()
    samples = [("oat_baseline", BASE)]
    for key in PARAM_FIELDS
        low, high = RANGES[key]
        push!(samples, ("oat_$(key)_low", setparam(BASE, key, low)))
        push!(samples, ("oat_$(key)_high", setparam(BASE, key, high)))
    end
    return samples
end

function csv_cell(v)
    if v isa AbstractString
        s = replace(v, "\"" => "\"\"", "\r" => " ", "\n" => " ")
        if occursin(",", s) || occursin("\"", s)
            return "\"$(s)\""
        end
        return s
    elseif v isa Bool
        return string(v)
    elseif v isa Real
        return isfinite(v) ? @sprintf("%.12g", v) : "NaN"
    else
        return string(v)
    end
end

function write_csv(path::AbstractString, rows, fields)
    open(path, "w") do io
        println(io, join(string.(fields), ","))
        for row in rows
            println(io, join((csv_cell(getproperty(row, f)) for f in fields), ","))
        end
    end
end

function finite_lhs_rows(rows, output::Symbol)
    return [r for r in rows if r.source == "lhs" && r.converged && isfinite(getproperty(r, output))]
end

function fit_sensitivity(rows)
    sens_rows = NamedTuple[]
    for output in OUTPUTS_FOR_SENSITIVITY
        good = finite_lhs_rows(rows, output)
        n = length(good)
        if n <= length(PARAM_FIELDS) + 2
            continue
        end

        x = zeros(n, length(PARAM_FIELDS))
        for (i, r) in enumerate(good)
            for (j, key) in enumerate(PARAM_FIELDS)
                low, high = RANGES[key]
                mid = 0.5 * (low + high)
                half = 0.5 * (high - low)
                x[i, j] = (getproperty(r, key) - mid) / half
            end
        end
        y = [getproperty(r, output) for r in good]
        xaug = hcat(ones(n), x)
        coef = xaug \ y
        yhat = xaug * coef
        denom = sum((y .- mean(y)) .^ 2)
        r2 = denom > 0 ? 1.0 - sum((y .- yhat) .^ 2) / denom : NaN

        tmp = NamedTuple[]
        for (j, key) in enumerate(PARAM_FIELDS)
            effect = 2.0 * coef[j + 1]
            push!(tmp, (
                output = string(output),
                parameter = string(key),
                coef_per_half_range = coef[j + 1],
                effect_low_to_high = effect,
                abs_effect = abs(effect),
                r2 = r2,
                n = n,
                rank = 0,
            ))
        end

        sorted = sort(tmp, by = r -> -r.abs_effect)
        for (rank, row) in enumerate(sorted)
            push!(sens_rows, merge(row, (rank = rank,)))
        end
    end
    return sens_rows
end

function write_oat_deviations(path::AbstractString, rows)
    base = only([r for r in rows if r.case_id == "oat_baseline"])
    dev_rows = NamedTuple[]
    for r in rows
        r.case_id == "oat_baseline" && continue
        for output in OUTPUTS_FOR_SENSITIVITY
            y0 = getproperty(base, output)
            y = getproperty(r, output)
            pct = isfinite(y0) && abs(y0) > 0 ? 100.0 * (y - y0) / y0 : NaN
            push!(dev_rows, (
                case_id = r.case_id,
                output = string(output),
                baseline = y0,
                value = y,
                delta = y - y0,
                percent_delta = pct,
            ))
        end
    end
    fields = (:case_id, :output, :baseline, :value, :delta, :percent_delta)
    write_csv(path, dev_rows, fields)
end

function simple_quantile(v::Vector{Float64}, q::Float64)
    s = sort(v)
    isempty(s) && return NaN
    pos = 1.0 + (length(s) - 1.0) * q
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    lo == hi && return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])
end

function envelope_rows(rows)
    env_rows = NamedTuple[]
    for output in OUTPUTS_FOR_SENSITIVITY
        vals = [Float64(getproperty(r, output)) for r in finite_lhs_rows(rows, output)]
        push!(env_rows, (
            output = string(output),
            n = length(vals),
            min = simple_quantile(vals, 0.0),
            p05 = simple_quantile(vals, 0.05),
            median = simple_quantile(vals, 0.50),
            p95 = simple_quantile(vals, 0.95),
            max = simple_quantile(vals, 1.0),
            mean = isempty(vals) ? NaN : mean(vals),
            std = length(vals) > 1 ? std(vals) : NaN,
        ))
    end
    return env_rows
end

function unit_for(output::Symbol)
    output in (:ao_mean, :ai_mean, :split_mean) && return "deg"
    output in (:qo_mean, :qi_mean, :fc_mean) && return "N"
    output in (:delta_r_op,) && return "m"
    return "-"
end

function fmt_value(x::Real, unit::String)
    !isfinite(x) && return "NaN"
    if unit == "m"
        return @sprintf("%.3f um", x * 1e6)
    elseif unit == "-"
        return @sprintf("%.6g", x)
    elseif unit == "deg"
        return @sprintf("%.4f deg", x)
    elseif unit == "N"
        return @sprintf("%.3f N", x)
    end
    return @sprintf("%.6g %s", x, unit)
end

function write_summary(path::AbstractString, rows, sens_rows, envs)
    base = only([r for r in rows if r.case_id == "oat_baseline"])
    lhs_total = count(r -> r.source == "lhs", rows)
    lhs_ok = count(r -> r.source == "lhs" && r.converged, rows)

    open(path, "w") do io
        println(io, "# Review 2 Q5 large sensitivity scan")
        println(io)
        println(io, "- Baseline: BallBrg case, 20 krpm, axial load 4500 N, radial load 2000 N, 50 um inner-ring diametral fit, ADORE-QS-compatible outer race-control closure.")
        println(io, "- LHS samples: $(lhs_ok)/$(lhs_total) converged.")
        println(io, "- OAT samples: one low and one high perturbation for each scanned parameter, plus the baseline.")
        println(io)

        println(io, "## Parameter ranges")
        for key in PARAM_FIELDS
            low, high = RANGES[key]
            if key in (:fit_inner, :delta_r_thermal, :P_d, :d_ball, :d_m)
                println(io, "- $(key): $(@sprintf("%.6g", low * 1e6)) to $(@sprintf("%.6g", high * 1e6)) um")
            elseif key == :E
                println(io, "- $(key): $(@sprintf("%.6g", low / 1e9)) to $(@sprintf("%.6g", high / 1e9)) GPa")
            else
                println(io, "- $(key): $(@sprintf("%.6g", low)) to $(@sprintf("%.6g", high))")
            end
        end
        println(io)

        println(io, "## Baseline outputs")
        for output in OUTPUTS_FOR_SENSITIVITY
            unit = unit_for(output)
            println(io, "- $(output): $(fmt_value(getproperty(base, output), unit))")
        end
        println(io)

        println(io, "## LHS envelopes")
        for env in envs
            output = Symbol(env.output)
            unit = unit_for(output)
            println(io, "- $(env.output): p05=$(fmt_value(env.p05, unit)), median=$(fmt_value(env.median, unit)), p95=$(fmt_value(env.p95, unit)), min=$(fmt_value(env.min, unit)), max=$(fmt_value(env.max, unit))")
        end
        println(io)

        println(io, "## Dominant linear sensitivity terms")
        for output in OUTPUTS_FOR_SENSITIVITY
            rows_out = [r for r in sens_rows if r.output == string(output) && r.rank <= 5]
            isempty(rows_out) && continue
            unit = unit_for(output)
            r2 = rows_out[1].r2
            println(io, "- $(output) (linear R2=$(@sprintf("%.3f", r2))):")
            for r in rows_out
                sign = r.effect_low_to_high >= 0 ? "+" : ""
                println(io, "  - $(r.parameter): $(sign)$(fmt_value(r.effect_low_to_high, unit)) across low-to-high range")
            end
        end
    end
end

function main()
    n_lhs = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 256
    seed = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20260705
    mkpath(OUTDIR)
    Random.seed!(seed)

    rows = NamedTuple[]

    for (case_id, p) in oat_samples()
        row = run_qs_case(case_id, "oat", p)
        push!(rows, row)
        println("OAT $(case_id): $(row.converged ? "ok" : row.message)")
    end

    samples = lhs_samples(n_lhs)
    for (i, p) in enumerate(samples)
        row = run_qs_case(@sprintf("lhs_%04d", i), "lhs", p)
        push!(rows, row)
        if i % 25 == 0 || i == n_lhs
            ok = count(r -> r.source == "lhs" && r.converged, rows)
            println("LHS $(i)/$(n_lhs) complete, converged $(ok)")
        end
    end

    all_results = joinpath(OUTDIR, "qs_all_results.csv")
    write_csv(all_results, rows, RESULT_FIELDS)

    sens_rows = fit_sensitivity(rows)
    sens_path = joinpath(OUTDIR, "qs_sensitivity_summary.csv")
    write_csv(sens_path, sens_rows, (
        :output,
        :parameter,
        :coef_per_half_range,
        :effect_low_to_high,
        :abs_effect,
        :r2,
        :n,
        :rank,
    ))

    envs = envelope_rows(rows)
    env_path = joinpath(OUTDIR, "qs_lhs_envelopes.csv")
    write_csv(env_path, envs, (:output, :n, :min, :p05, :median, :p95, :max, :mean, :std))

    write_oat_deviations(joinpath(OUTDIR, "qs_oat_deviation_summary.csv"), rows)
    write_summary(joinpath(OUTDIR, "summary.md"), rows, sens_rows, envs)

    println("Wrote $(all_results)")
    println("Wrote $(sens_path)")
    println("Wrote $(env_path)")
    println("Wrote $(joinpath(OUTDIR, "summary.md"))")
end

main()
