# Dynamic (transient) validation of the caged 140 mm bearing vs ADORE step 100.
# Constrained inner ring (ADORE BC), ball-windage drag DISABLED, run long enough
# to reach a converged steady state; compare the steady-window envelope.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include(joinpath(@__DIR__, "adore_case.jl"))
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 25.0) * 1e-3
geom = adore_geom(); mat = adore_mat(); lub = adore_lub(); trac = adore_trac(); cage = adore_cage()
config = adore_config(t_end=t_end, n_out=250, drag_mult=0.0)   # drag OFF
@printf("IR_CONSTRAIN=%s  drag=OFF  t_end=%.1f ms\n", OpenTBEAD.IR_CONSTRAIN[], t_end*1e3)
res = run_simulation(geom, mat, lub, trac, cage, config)
nt = length(res.t); println("retcode=$(res.retcode)  n=$nt")

cg = extract_cage_data(res); cage_omega = cg[6]            # field 6 = theta_dot
fo = extract_all_balls_field_data(res)
ai = rad2deg.(fo.alpha_i); ao = rad2deg.(fo.alpha_o); Qi = fo.Q_i; Qo = fo.Q_o
cage_ratio_ts = cage_omega ./ OMEGA_IR

k0 = max(1, round(Int, 0.8nt)); win = k0:nt                # steady window = last 20%
env(M) = (mean(minimum(M[win, :], dims=2)), mean(maximum(M[win, :], dims=2)))
cr = mean(cage_ratio_ts[win])
ev_ao = env(ao); ev_ai = env(ai); ev_qo = env(Qo); ev_qi = env(Qi)
@printf("\nOpenBEARD steady (%.1f-%.1f ms, drag off):\n", res.t[k0]*1e3, res.t[end]*1e3)
@printf("  alpha_o %.2f-%.2f  alpha_i %.2f-%.2f  Q_o %.0f-%.0f  Q_i %.0f-%.0f  cage %.4f\n",
        ev_ao..., ev_ai..., ev_qo..., ev_qi..., cr)
A = ADORE_STEP100
@printf("ADORE step100:  alpha_o %.2f-%.2f  alpha_i %.2f-%.2f  Q_o %.0f-%.0f  Q_i %.0f-%.0f  cage %.4f\n",
        A.alpha_o..., A.alpha_i..., A.Q_o..., A.Q_i..., A.cage_ratio)

# --- azimuthal distribution over the steady window (for the curve comparison) ---
Z = geom.n_balls
open(joinpath(@__DIR__, "..", "paper", "figdata", "fig_dyn_ob.csv"), "w") do io
    println(io, "azimuth_deg,ao,ai,qo,qi")
    for j in 1:Z
        bd = extract_ball_data(res, j)
        for k in win
            psi = mod(rad2deg(bd[4][k]), 360.0)
            println(io, join(round.((psi, ao[k,j], ai[k,j], Qo[k,j], Qi[k,j]), digits=3), ","))
        end
    end
end
kmid = win[end]
jmax = argmax(Qi[kmid, :]); bdm = extract_ball_data(res, jmax)
@printf("OB load-zone (max Q_i): ball %d at azimuth %.1f deg  (ADORE max Q_i at ~185 deg)\n",
        jmax, mod(rad2deg(bdm[4][kmid]), 360.0))
println("fig_dyn_ob.csv written")
