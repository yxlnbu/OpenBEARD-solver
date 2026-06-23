# Rich time-history export of OpenTBEAD ball #1, for ADORE comparison.
# Usage: julia --project=. vv_adore/ob_timehistory.jl [t_end_ms] [ir_constrain 0/1]
irc = (length(ARGS) >= 2 ? ARGS[2] : "1")
ENV["OPENTBEAD_IR_CONSTRAIN"] = irc
include(joinpath(@__DIR__, "adore_case.jl"))
using Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 13.0) * 1e-3
n_rpm = 20000.0
geom = adore_geom(); mat = adore_mat(); lub = adore_lub(); trac = adore_trac(); cage = adore_cage()
config = adore_config(t_end=t_end, n_out=400, drag_mult=0.0)
@printf("IR_CONSTRAIN=%s  drag=OFF  t_end=%.2f ms\n", OpenTBEAD.IR_CONSTRAIN[], t_end*1e3)
@time res = run_simulation(geom, mat, lub, trac, cage, config)
nt = length(res.t); println("retcode=$(res.retcode)  n=$nt")

rev = res.t .* (n_rpm/60)
fo  = extract_all_balls_field_data(res); idx = fo.fo_idx
f(name) = fo.fo_ball[:, 1, idx[name]]            # ball #1 field series
bd1 = extract_ball_data(res, 1)                  # [2]=x(axial), [4]=theta(azimuth)
psi = mod.(rad2deg.(bd1[4]), 360.0)
mech = extract_mechanical_series(res)
vcol(k) = mech.vel[:, findfirst(==(k), mech.vel_names)]
acol(k) = mech.acc[:, findfirst(==(k), mech.acc_names)]
cg = extract_cage_data(res); cage_ratio = cg[6] ./ OMEGA_IR
power = vec(sum(fo.H_total, dims=2))
th = extract_thermal_data(res)

hdr = ["time_s","rev","psi_deg","Qi_N","Qo_N","ai_deg","ao_deg","uslide_i","uslide_o",
       "hfilm_i_m","hfilm_o_m","Hgen_i_W","Hgen_o_W","wx","wy","wz","theta_dot_rads",
       "r_dev_m","x_axial_m","vr_ms","vx_ms","ar_ms2","ax_ms2","atheta_rads2",
       "cage_ratio","power_loss_W","T_ir","T_or","T_ball"]
cols = (res.t, rev, psi, f(:Q_i), f(:Q_o), rad2deg.(f(:alpha_i)), rad2deg.(f(:alpha_o)),
        f(:u_slide_i), f(:u_slide_o), f(:h_film_i), f(:h_film_o),
        f(:H_slide_i).+f(:H_spin_i), f(:H_slide_o).+f(:H_spin_o),
        f(:omega_x), f(:omega_y), f(:omega_z), f(:theta_dot), f(:r_ball), bd1[2],
        vcol("ball1_vr"), vcol("ball1_vx"), acol("ball1_ar"), acol("ball1_ax"), acol("ball1_atheta"),
        cage_ratio, power, th.T_ir, th.T_or, th.T_ball)
out = joinpath(@__DIR__, "ob_timehistory_irc$(irc).csv")
open(out, "w") do io
    println(io, join(hdr, ","))
    for k in 1:nt
        println(io, join(getindex.(cols, k), ","))
    end
end
@printf("rev_end=%.3f  power %.0f..%.0f W  cage %.4f\nwrote %s\n",
        rev[end], minimum(power), maximum(power), mean(cage_ratio), out)
