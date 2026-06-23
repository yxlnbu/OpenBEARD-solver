# Kernel-side sanity: transient with press fit must warm-start cleanly (no spike).
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()

# config with physical fit
function cfg(n; t_end=0.5e-3)
    SimulationConfig(t_end=t_end, dt_output=t_end/100,
        inner_race_speed=n/60*2π, F_axial=4500.0, F_radial=2000.0, gravity=(0.0,0.0,-9.81),
        centrifugal_expansion=true, fit_inner=50e-6, fit_bore_diameter=0.10, t_ramp_end=0.0,
        thermal=ThermalParams(T_ambient=323.0,T_init=323.0,T_ref=323.0))
end

for n in (1909.0, 10000.0)
    res = run_simulation(geom, mat, lub, trac, cage, cfg(n))
    nt=length(res.t); fo=extract_all_balls_field_data(res); Qo=fo.Q_o; Qi=fo.Q_i; ai=rad2deg.(fo.alpha_i)
    # check: no warm-start load spike (Q at t=0 vs t=mid should be comparable, not 7x)
    @printf("%6.0f rpm: retcode=%s  Qo[t0]=%.0f-%.0f Qo[end]=%.0f-%.0f  ai[end]=%.1f-%.1f  (spike check: max Qo ratio=%.2f)\n",
        n, res.retcode, minimum(Qo[1,:]),maximum(Qo[1,:]),
        minimum(Qo[nt,:]),maximum(Qo[nt,:]), minimum(ai[nt,:]),maximum(ai[nt,:]),
        maximum(Qo)/maximum(Qo[1,:]))
end
println("(spike ratio near 1 = clean warm start; >>1 would mean fit IC/kernel mismatch)")
