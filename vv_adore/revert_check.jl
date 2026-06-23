ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom();mat=adore_mat();lub=adore_lub();trac=adore_trac();cage=adore_cage()
res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=1.5e-3))
fo=extract_all_balls_field_data(res);ai=rad2deg.(fo.alpha_i);nt=length(res.t)
au=run_hamiltonian_audit(res;verbose=false);Em=total_mechanical(au.energy[end])
@printf("BASELINE RESTORED: retcode=%s ai=%.1f-%.1f Qo_max=%.0f | closure=%.2e of Em  2nd-law=%d/%d  gyro=%.1e\n",
  res.retcode, minimum(ai[nt,:]),maximum(ai[nt,:]), maximum(fo.Q_o[nt,:]),
  maximum(abs.(au.closure_error_J))/Em, count(au.second_law_violated),nt, maximum(abs.(au.P_gyroscopic)))
