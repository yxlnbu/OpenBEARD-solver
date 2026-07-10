# Regenerate ALL §3.2.2 data from one 100 ms constrained transient.
#   julia --project=. vv_adore/make_section32.jl [t_end_ms]
# Outputs:
#   paper/figdata/fig_dyn_ob.csv       (azimuthal overlay, fig:dyn)
#   paper/figdata/fig10_spinroll.csv   (spin/roll envelope, fig:spinroll)
#   stdout: tab:ballbrg_dyn table values
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 100.0) * 1e-3
geom = adore_geom(); mat = adore_mat(); lub = adore_lub()
trac = adore_trac(); cage = adore_cage()
Z = geom.n_balls
n_out = round(Int, t_end * 1e3 * 10)      # ~10 pts per ms
config = adore_config(t_end=t_end, n_out=n_out, drag_mult=0.0)

@printf("=== §3.2.2 master run: IR_CONSTRAIN=1, drag=OFF, t_end=%.0f ms ===\n", t_end*1e3)
@time res = run_simulation(geom, mat, lub, trac, cage, config)
nt = length(res.t)
@printf("retcode=%s  n=%d  t_final=%.3f ms\n", string(res.retcode), nt, res.t[end]*1e3)

# ---- extract basic fields ----
cg   = extract_cage_data(res); cage_omega = cg[6]
fo   = extract_all_balls_field_data(res)
ai   = rad2deg.(fo.alpha_i); ao = rad2deg.(fo.alpha_o)
Qi   = fo.Q_i; Qo = fo.Q_o
cage_ratio_ts = cage_omega ./ OMEGA_IR

# ---- steady window: last 20% ----
k0  = max(1, round(Int, 0.8nt)); win = k0:nt
env(M) = (mean(minimum(M[win, :], dims=2)), mean(maximum(M[win, :], dims=2)))
cr  = mean(cage_ratio_ts[win])
ev_ao = env(ao); ev_ai = env(ai); ev_qo = env(Qo); ev_qi = env(Qi)

println("\n──── Steady-window envelope ($(round(res.t[k0]*1e3,digits=1))–$(round(res.t[end]*1e3,digits=1)) ms) ────")
@printf("  alpha_o  %6.2f – %6.2f°   (ADORE  4.07 –  8.29°)\n", ev_ao...)
@printf("  alpha_i  %6.2f – %6.2f°   (ADORE 27.50 – 30.17°)\n", ev_ai...)
@printf("  Q_o      %6.0f – %6.0f N   (ADORE  2071 –  2550 N)\n", ev_qo...)
@printf("  Q_i      %6.0f – %6.0f N   (ADORE   294 –   796 N)\n", ev_qi...)
@printf("  cage     %6.4f           (ADORE  0.4577)\n", cr)

# ---- 1. fig_dyn_ob.csv: azimuthal distribution ----
FIGDATA = joinpath(@__DIR__, "..", "figdata")
open(joinpath(FIGDATA, "fig_dyn_ob.csv"), "w") do io
    println(io, "azimuth_deg,ao,ai,qo,qi")
    for j in 1:Z
        bd = extract_ball_data(res, j)
        for k in win
            psi = mod(rad2deg(bd[4][k]), 360.0)
            println(io, join(round.((psi, ao[k,j], ai[k,j], Qo[k,j], Qi[k,j]), digits=3), ","))
        end
    end
end
println("wrote fig_dyn_ob.csv")

# ---- 2. fig10_spinroll.csv: spin/roll envelope time-history ----
s = res.scales; p = res.params
t_ms = Float64[]; si_lo = Float64[]; si_hi = Float64[]
so_lo = Float64[]; so_hi = Float64[]; si_mean = Float64[]
for k in 1:nt
    u = ComponentArray(res.u[k,:], res.ca_axes...)
    ts = nondim_time(s, res.t[k])
    ctx = OpenTBEAD.build_kinematic_context(u, p, ts)
    sri = Float64[]; sro = Float64[]
    for j in 1:Z
        b = u.ball[j].pos; v = u.ball[j].vel
        r = OpenTBEAD.compute_ball_tehd_kinematics(ctx, b, v,
                OpenTBEAD.ball_omega(u, j, Z), j)
        wx = v.omega_x * s.W; wy = v.omega_y * s.W; wz = v.omega_z * s.W
        sθ, cθ = sincos(b.theta); wr = wz*cθ - wy*sθ
        push!(sri, (wx*sin(r.alpha_i) + wr*cos(r.alpha_i)) /
                   (wx*cos(r.alpha_i) - wr*sin(r.alpha_i)))
        push!(sro, (wx*sin(r.alpha_o) + wr*cos(r.alpha_o)) /
                   (wx*cos(r.alpha_o) - wr*sin(r.alpha_o)))
    end
    push!(t_ms, res.t[k]*1e3)
    push!(si_lo, minimum(sri)); push!(si_hi, maximum(sri))
    push!(so_lo, minimum(sro)); push!(so_hi, maximum(sro))
    push!(si_mean, mean(sri))
end
open(joinpath(FIGDATA, "fig10_spinroll.csv"), "w") do io
    println(io, "t_ms,OB_si_lo,OB_si_hi,OB_so_lo,OB_so_hi")
    for i in 1:nt
        @printf(io, "%.4f,%.5f,%.5f,%.5f,%.5f\n",
                t_ms[i], si_lo[i], si_hi[i], so_lo[i], so_hi[i])
    end
end
println("wrote fig10_spinroll.csv")

# ---- convergence diagnostic: mean inner s/r in successive 5 ms windows ----
println("\n──── inner spin/roll convergence (5 ms windows) ────")
edges = 0:5:ceil(t_end*1e3)
for w in 1:length(edges)-1
    lo, hi = edges[w], edges[w+1]
    idx = findall(x -> lo <= x < hi, t_ms)
    isempty(idx) && continue
    @printf("  %3.0f–%3.0f ms: mean=%.4f  env [%.4f, %.4f]\n",
            lo, hi, mean(si_mean[idx]), mean(si_lo[idx]), mean(si_hi[idx]))
end
last10 = findall(x -> x >= t_end*1e3 - 10, t_ms)
if length(last10) > 2
    tt = t_ms[last10] .- mean(t_ms[last10])
    slope = sum(tt .* (si_mean[last10] .- mean(si_mean[last10]))) / sum(tt.^2)
    @printf("\nlast-10ms drift = %.5f/ms (|slope|<0.002 => flat)\n", slope)
    @printf("final-2ms mean inner s/r = %.4f\n", mean(si_mean[t_ms .>= t_end*1e3-2]))
end

println("\n──── All §3.2.2 data exported. ────")
