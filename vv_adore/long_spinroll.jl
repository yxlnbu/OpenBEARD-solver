# Long OpenBEARD run (~13ms) to test if the ball spin/roll stabilizes (like ADORE
# Mode 0, bounded oscillation) or keeps drifting.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
Z=geom.n_balls

t_end = 13.0e-3
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end=t_end, n_out=260))
nt=length(res.t); s=res.scales; p=res.params
println("retcode=$(res.retcode)  n=$nt  t_end=$(t_end*1e3)ms")

function srenv(k)
    u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    so=Float64[]; si=Float64[]
    for j in 1:Z
        b=u.ball[j].pos; v=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
        wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
        push!(so,(wx*sin(r.alpha_o)+wr*cos(r.alpha_o))/(wx*cos(r.alpha_o)-wr*sin(r.alpha_o)))
        push!(si,(wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
    end
    (minimum(so),maximum(so),minimum(si),maximum(si))
end

println("\n=== OpenBEARD spin/roll evolution (DEF B, signed) ===")
@printf("%7s | %-18s | %-18s\n","t[ms]","outer [min,max]","inner [min,max]")
for tt in (0.0,1.3,2.6,3.9,5.2,6.5,8.0,10.0,13.0)
    k=clamp(round(Int, tt/1e3/t_end*(nt-1))+1, 1, nt)
    so0,so1,si0,si1=srenv(k)
    @printf("%7.1f | [%6.3f,%6.3f]  | [%6.3f,%6.3f]\n", res.t[k]*1e3, so0,so1, si0,si1)
end
println("\nADORE Mode0 13ms: outer [-0.04,0.03] (bounded ~0), inner [0.41,0.47] (stable ~0.44)")
