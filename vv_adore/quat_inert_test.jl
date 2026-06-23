# Is the ball orientation quaternion dynamically INERT (only integrated+output,
# never fed back into forces/slip)? If so, its missing orbital-precession carry
# cannot affect any result. Test: identity initial orientation vs a rotated one
# (ball started spun 120deg about (1,1,1)); compare steady results.
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
include(joinpath(@__DIR__,"adore_case.jl"))
using Printf, Statistics, ComponentArrays
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom();mat=adore_mat();lub=adore_lub();trac=adore_trac();cage=adore_cage()
config=adore_config(t_end=8e-3,n_out=100,drag_mult=0.0); Z=geom.n_balls
h_i,h_o=create_bearing_hertz(geom,mat); s=Scales(geom,h_i)
qs=solve_quasi_static(geom,mat,config)
base=copy(getdata(nondim_state(init_state(geom,qs,config,lub),s,Z)))
ca=getaxes(nondim_state(init_state(geom,qs,config,lub),s,Z))

function summary(ustart)
    res=run_simulation(geom,mat,lub,trac,cage,config; u_start=ustart)
    fo=extract_all_balls_field_data(res); rev=res.t.*(20000/60); m=rev.>2.0
    wmag=sqrt.(fo.omega_x[:,1].^2 .+ fo.omega_y[:,1].^2 .+ fo.omega_z[:,1].^2)
    cg=extract_cage_data(res)
    (Qo=mean(fo.Q_o[m,1]), Qi=mean(fo.Q_i[m,1]), wmag=mean(wmag[m]),
     cage=mean(cg[6][m])/OMEGA_IR, power=mean(vec(sum(fo.H_total,dims=2))[m]), rc=res.retcode)
end

a=summary(copy(base))                              # identity IC (q0=1)
uca=ComponentArray(copy(base),ca)
for j in 1:Z                                       # rotated IC: q=(.5,.5,.5,.5), |q|=1
    uca.ball[j].pos.q0=0.5; uca.ball[j].pos.q1=0.5
    uca.ball[j].pos.q2=0.5; uca.ball[j].pos.q3=0.5
end
b=summary(copy(getdata(uca)))

@printf("retcode identity=%s  rotated=%s\n", a.rc, b.rc)
@printf("%-8s %14s %14s %12s\n","quantity","identity-IC","rotated-IC","rel.diff")
for (nm,va,vb) in [("Q_o[N]",a.Qo,b.Qo),("Q_i[N]",a.Qi,b.Qi),("|w|",a.wmag,b.wmag),
                   ("cage",a.cage,b.cage),("power[W]",a.power,b.power)]
    @printf("%-8s %14.6g %14.6g %12.2e\n", nm, va, vb, abs(va-vb)/(abs(va)+1e-30))
end
println("\nIf rel.diff ~ 0 -> orientation is dynamically inert -> quaternion precession carry cannot affect results (no bug).")
