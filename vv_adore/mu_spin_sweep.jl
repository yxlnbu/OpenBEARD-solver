# Sweep the energy-consistent constant-mu Harris spin moment to match ADORE Mode0
# steady spin/roll (~0.44) WITHOUT breaking the energy closure.
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage(); Z=geom.n_balls

function check(mu_sh; t_end=8e-3)
    ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
    ENV["OPENTBEAD_MU_SPIN_HARRIS"]=string(mu_sh)
    ENV["OPENTBEAD_BALL_ATTITUDE_DAMP"]="0.0"; ENV["OPENTBEAD_BALL_SPIN_MOMENT_SCALE"]="1.0"
    OpenTBEAD.refresh_runtime_flags!()
    res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=t_end,n_out=160))
    nt=length(res.t); s=res.scales; p=res.params
    fo=extract_all_balls_field_data(res); ai=rad2deg.(fo.alpha_i); Qo=fo.Q_o; Qi=fo.Q_i
    # steady-window (last 25%) inner spin/roll mean envelope
    k0=max(1,round(Int,0.75nt)); win=k0:nt
    sri=Float64[]; sro=Float64[]
    for k in win
        u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
        for j in 1:Z
            b=u.ball[j].pos; v=u.ball[j].vel
            r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
            wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
            push!(sri,abs((wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i))))
            push!(sro,abs((wx*sin(r.alpha_o)+wr*cos(r.alpha_o))/(wx*cos(r.alpha_o)-wr*sin(r.alpha_o))))
        end
    end
    au=run_hamiltonian_audit(res; verbose=false); Em=total_mechanical(au.energy[end])
    @printf("mu_s=%.3f | sr_i(steady)=%.3f sr_o=%.3f | ai=%.1f-%.1f Qo=%.0f Qi=%.0f | closure=%.1e  2nd-law=%d/%d\n",
        mu_sh, mean(sri), mean(sro), minimum(ai[nt,:]),maximum(ai[nt,:]), maximum(Qo[nt,:]),maximum(Qi[nt,:]),
        maximum(abs.(au.closure_error_J))/Em, count(au.second_law_violated), nt)
end

println("TARGET ADORE Mode0 steady: sr_i ~0.44, sr_o ~0.03; closure must stay ~1e-6")
println("-"^115)
check(0.0)     # baseline (integrated TEHD)
check(0.010)
check(0.016)
check(0.022)
