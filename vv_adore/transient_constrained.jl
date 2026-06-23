ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"   # rigid shaft mount (ADORE BC: 0 1 0 1 1)
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()    # pick up the ENV flag

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1.5) * 1e-3
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
config = adore_config(t_end=t_end)
to_rpm = 30/pi

@printf("IR_CONSTRAIN = %s\n", OpenTBEAD.IR_CONSTRAIN[])
res = run_simulation(geom, mat, lub, trac, cage, config)
nt = length(res.t); println("retcode=$(res.retcode)  n=$nt")

ir = extract_ir_data(res); cg = extract_cage_data(res)
fo = extract_all_balls_field_data(res)
ai = rad2deg.(fo.alpha_i); ao = rad2deg.(fo.alpha_o); Qi=fo.Q_i; Qo=fo.Q_o

# spin/roll per ball
Z = geom.n_balls
sr_i = zeros(nt,Z); sr_o = zeros(nt,Z)
for j in 1:Z
    d = extract_rolling_spin_decomposition(res, j)
    sr_i[:,j] = abs.(d.spin_norm_i_rpm) ./ (abs.(d.spin_roll_i_rpm) .+ 1e-9)
    sr_o[:,j] = abs.(d.spin_norm_o_rpm) ./ (abs.(d.spin_roll_o_rpm) .+ 1e-9)
end
cage_ratio_ts = cg.胃虈 ./ OMEGA_IR

env_at(M,k)=(minimum(M[k,:]),maximum(M[k,:]))
println("\n=== CONSTRAINED-IR convergence (envelope over balls) ===")
@printf("%6s | IRtilt_ur IRrad_um | %11s | %11s | %11s | %11s | sr_i | cage/in\n",
        "t[ms]","alpha_o","alpha_i","Q_o","Q_i")
for frac in (0.0,0.25,0.5,0.75,1.0)
    k=max(1,round(Int,frac*(nt-1))+1)
    u=ComponentArray(res.u[k,:],res.ca_axes...)
    tilt=hypot(u.ir.pos.vgam_y,u.ir.pos.vgam_z)*1e6
    ao_e=env_at(ao,k);ai_e=env_at(ai,k);qo_e=env_at(Qo,k);qi_e=env_at(Qi,k);si_e=env_at(sr_i,k)
    @printf("%6.3f | %8.1f %7.1f | %5.2f-%5.2f | %5.2f-%5.2f | %5.0f-%5.0f | %5.0f-%5.0f | %.2f-%.2f | %.4f\n",
        res.t[k]*1e3, tilt, hypot(ir.y[k],ir.z[k])*1e6,
        ao_e...,ai_e...,qo_e...,qi_e...,si_e..., cage_ratio_ts[k])
end
A=ADORE_STEP100
@printf("\nADORE step100: alpha_o %.2f-%.2f alpha_i %.2f-%.2f Q_o %.0f-%.0f Q_i %.0f-%.0f sr_i %.2f-%.2f cage %.4f\n",
        A.alpha_o...,A.alpha_i...,A.Q_o...,A.Q_i...,A.spinroll_i...,A.cage_ratio)

# steady window mean envelope (last 30%)
k0=max(1,round(Int,0.7nt)); win=k0:nt
me(M)=(mean(minimum(M[win,:],dims=2)),mean(maximum(M[win,:],dims=2)))
@printf("\nSteady-window mean envelope:\n")
@printf("  alpha_o %.2f-%.2f  alpha_i %.2f-%.2f  Q_o %.0f-%.0f  Q_i %.0f-%.0f  sr_i %.2f-%.2f  sr_o(mean) %.3f\n",
        me(ao)...,me(ai)...,me(Qo)...,me(Qi)..., me(sr_i)..., mean(sr_o[win,:]))

# energy audit
run_hamiltonian_audit(res; verbose=true)
