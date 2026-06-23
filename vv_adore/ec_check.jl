# Verify physical consistency (energy closure, dissipation sign, no NaN/neg film)
# after the u_roll contact-radius fix.
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
include(joinpath(@__DIR__,"adore_case.jl"))
using Printf
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom();mat=adore_mat();lub=adore_lub();trac=adore_trac();cage=adore_cage()
res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=13e-3,n_out=400,drag_mult=0.0))
ec=extract_energy_conservation(res)
@printf("retcode = %s\n", res.retcode)
@printf("energy closure relative error = %.4f %%   (E_kernel=%.4f J)\n", ec.relative_error_pct, ec.E_kernel)
v=validate_physics_result(res; run_audit=true)
@printf("audit closure_max_rel      = %.3e\n", v.audit.closure_max_rel)
@printf("dissipative_positive_count = %d  (channels injecting energy; want 0)\n", v.audit.dissipative_positive_count)
@printf("heat_negative_count        = %d\n", v.heat_negative_count)
@printf("negative_film_count        = %d\n", v.negative_film_count)
@printf("state_nonfinite_count      = %d\n", v.state_nonfinite_count)
@printf("contact_violation_count    = %d\n", v.contact_violation_count)
