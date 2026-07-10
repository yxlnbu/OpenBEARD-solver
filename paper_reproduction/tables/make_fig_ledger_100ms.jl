# Dump energy-ledger + power-residual time series over 100 ms BallBrg transient.
# Run:  julia --project=. vv_adore/make_fig_ledger_100ms.jl
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using Printf
OpenTBEAD.refresh_runtime_flags!()
geom = adore_geom(); mat = adore_mat(); lub = adore_lub(); trac = adore_trac(); cage = adore_cage()
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end = 100e-3, n_out = 2000, drag_mult = 0.0))
a = OpenTBEAD.run_hamiltonian_audit(res)
t = a.t
e0 = a.energy[1]
Em0 = OpenTBEAD.total_mechanical(e0); Wd0 = e0.W_drive; Wl0 = e0.W_load; Hg0 = e0.H_gen_total

open(joinpath(@__DIR__, "fig_ledger_100ms.csv"), "w") do io
    println(io, "t_ms,dWext,dEmech,dHgen,closure_rel,power_resid,P_gyro")
    for k in eachindex(t)
        ek = a.energy[k]
        Emk = OpenTBEAD.total_mechanical(ek)
        dWext = (ek.W_drive - Wd0) + (ek.W_load - Wl0)
        dEmech = Emk - Em0
        dHgen = ek.H_gen_total - Hg0
        crel = abs(a.closure_error_J[k]) / Emk
        @printf(io, "%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e\n",
                t[k]*1e3, dWext, dEmech, dHgen, crel, a.power_residual[k], a.P_gyroscopic[k])
    end
end
@printf("end: max|power_resid|=%.1f W  max|P_gyro|=%.2e W\n",
        maximum(abs.(a.power_residual)), maximum(abs.(a.P_gyroscopic)))
println("wrote vv_adore/fig_ledger_100ms.csv")
