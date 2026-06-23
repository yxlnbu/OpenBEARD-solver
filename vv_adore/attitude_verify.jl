# Verify the two attitude knobs vs the conservation audit + primary quantities.
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage(); Z=geom.n_balls

function check(label; damp=0.0, scale=1.0, t_end=3e-3)
    ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
    ENV["OPENTBEAD_BALL_ATTITUDE_DAMP"]=string(damp)
    ENV["OPENTBEAD_BALL_SPIN_MOMENT_SCALE"]=string(scale)
    OpenTBEAD.refresh_runtime_flags!()
    res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=t_end,n_out=120))
    nt=length(res.t); s=res.scales; p=res.params
    fo=extract_all_balls_field_data(res); ai=rad2deg.(fo.alpha_i); Qo=fo.Q_o; Qi=fo.Q_i
    # spin/roll inner at end
    u=ComponentArray(res.u[nt,:],res.ca_axes...); ts=nondim_time(s,res.t[nt]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    sracc=0.0
    for j in 1:Z
        b=u.ball[j].pos; v=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
        wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
        sracc+=abs((wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
    end
    au=run_hamiltonian_audit(res; verbose=false)
    Em=total_mechanical(au.energy[end])
    @printf("%-22s | sr_i(3ms)=%.3f | ai=%.1f-%.1f Qo_max=%.0f Qi_max=%.0f | closure=%.1e of Em  2nd-law viol=%d/%d\n",
        label, sracc/Z, minimum(ai[nt,:]),maximum(ai[nt,:]), maximum(Qo[nt,:]),maximum(Qi[nt,:]),
        maximum(abs.(au.closure_error_J))/Em, count(au.second_law_violated), nt)
end

println("ADORE Mode0: inner s/r ~0.44; ai 27.5-30.2; Qo~2525 Qi~794; (closure should stay ~1e-6, 0 viol)")
println("-"^110)
check("baseline")
check("attitude damp=0.1"; damp=0.1)
check("spin scale=15"; scale=15.0)
check("spin scale=25"; scale=25.0)
