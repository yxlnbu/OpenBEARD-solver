# Race-control EMERGENCE test: start the ball at perturbed spin (above & below the
# steady value) via warm-start, and see whether the full traction dynamics pull it
# back to the SAME steady spin. Convergence regardless of IC => race control is
# computed from physics, not assumed.
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"
include(joinpath(@__DIR__,"adore_case.jl"))
using Printf, Statistics, ComponentArrays
OpenTBEAD.refresh_runtime_flags!()

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
config=adore_config(t_end=13e-3, n_out=200, drag_mult=0.0)
Z=geom.n_balls; W2RPM=60/(2pi)

# Build the baseline cold-start IC exactly as run_simulation does.
h_i,h_o=create_bearing_hertz(geom,mat); s=Scales(geom,h_i)
qs=solve_quasi_static(geom,mat,config)
u0=init_state(geom,qs,config,lub); u0s=nondim_state(u0,s,Z)
ca=getaxes(u0s); base=copy(getdata(u0s))

factors=[0.88, 0.94, 1.00, 1.06, 1.12]
out=joinpath(@__DIR__,"emergence_test.csv")
io=open(out,"w"); println(io,"factor,rev,wmag_rpm")
@printf("%-7s %12s %12s %8s\n","factor","IC |w| rpm","steady rpm","retcode")
for f in factors
    uca=ComponentArray(copy(base),ca)
    for j in 1:Z
        uca.ball[j].vel.omega_x *= f
        uca.ball[j].vel.omega_y *= f
        uca.ball[j].vel.omega_z *= f
    end
    res=run_simulation(geom,mat,lub,trac,cage,config; u_start=copy(getdata(uca)))
    rev=res.t .* (20000/60)
    fo=extract_all_balls_field_data(res)
    wmag=sqrt.(fo.omega_x[:,1].^2 .+ fo.omega_y[:,1].^2 .+ fo.omega_z[:,1].^2).*W2RPM
    steady = mean(wmag[rev .> 3.0])
    @printf("%-7.2f %12.0f %12.0f %8s\n", f, wmag[1], steady, string(res.retcode))
    for k in 1:length(rev)
        println(io, join((f, rev[k], wmag[k]), ","))
    end
end
close(io)
println("wrote ", out)
