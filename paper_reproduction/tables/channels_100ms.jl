# Dump per-channel cumulative dissipated energy over a 100 ms BallBrg transient.
# Run:  julia --project=. vv_adore/channels_100ms.jl
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using Printf
OpenTBEAD.refresh_runtime_flags!()
geom = adore_geom(); mat = adore_mat(); lub = adore_lub(); trac = adore_trac(); cage = adore_cage()
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end = 100e-3, n_out = 2000, drag_mult = 0.0))
a = OpenTBEAD.run_hamiltonian_audit(res)
t = a.t; M = a.metriplectic; dt = diff(t)

function cumE(sel)
    P = [-sel(m) for m in M]
    c = zeros(length(P))
    for k in 2:length(P); c[k] = c[k-1] + 0.5 * (P[k-1] + P[k]) * dt[k-1]; end
    c
end
E_slide = cumE(m -> m.P_traction_i + m.P_traction_o)
E_spin  = cumE(m -> m.P_spin_i + m.P_spin_o)
E_pilot = cumE(m -> m.P_diss_pilot)

open(joinpath(@__DIR__, "channels_100ms.csv"), "w") do io
    println(io, "t_ms,E_slide_J,E_spin_J,E_pilot_J")
    for k in eachindex(t)
        @printf(io, "%.6e,%.6e,%.6e,%.6e\n", t[k]*1e3, E_slide[k], E_spin[k], E_pilot[k])
    end
end
@printf("end (%.0f ms): slide=%.2f spin=%.2f pilot=%.2f J\n",
        t[end]*1e3, E_slide[end], E_spin[end], E_pilot[end])
println("wrote vv_adore/channels_100ms.csv")
