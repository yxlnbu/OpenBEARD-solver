# Test the new press-fit model: physical fit inputs (50um interference, 100mm bore)
# combined with centrifugal via smooth-max, across 1909/10000/20000 rpm.
include("adore_case.jl")
using Printf, Statistics
geom=adore_geom(); mat=adore_mat()

# ADORE eval step0 envelopes [min,max]
refs = Dict(
 20000=>(ao=(3.986,8.390),ai=(27.45,30.22),qo=(2139.,2502.),qi=(295.,792.)),
 10000=>(ao=(12.45,17.11),ai=(25.71,28.48),qo=(756.,1226.),qi=(342.,831.)),
  1909=>(ao=(23.20,23.37),ai=(23.77,24.09),qo=(397.,882.),qi=(384.,868.)))

# Show u_fit and the speed-dependent relief
ufit = press_fit_ring_growth(geom; interference=50e-6, bore_diameter=0.10)
@printf("press-fit raceway growth u_fit = %.2f um (ADORE 50um inner interference, 100mm bore)\n", ufit*1e6)
@printf("centrifugal growth: 1909rpm=%.2f  10krpm=%.2f  20krpm=%.2f um\n",
    centrifugal_ring_growth(geom,mat;omega_rad_s=1909/60*2π)*1e6,
    centrifugal_ring_growth(geom,mat;omega_rad_s=10000/60*2π)*1e6,
    centrifugal_ring_growth(geom,mat;omega_rad_s=20000/60*2π)*1e6)
println("=> low speed: fit dominates; high speed: centrifugal dominates (smooth-max)\n")

env(v)=(minimum(v),maximum(v))
@printf("%6s | %-20s | %-20s | %-18s | %-18s\n","rpm","alpha_o OB/AD","alpha_i OB/AD","Q_o OB/AD","Q_i OB/AD")
for n in (1909,10000,20000)
    r=refs[n]
    qs=solve_quasi_static(geom,mat;F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
        rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,
        fit_inner=50e-6, fit_bore_diameter=0.10)
    ao=env(qs.alpha_outer);ai=env(qs.alpha_inner);qo=env(qs.Q_outer);qi=env(qs.Q_inner)
    @printf("%6d | %5.2f-%5.2f/%5.2f-%5.2f | %5.2f-%5.2f/%5.2f-%5.2f | %4.0f-%4.0f/%4.0f-%4.0f | %4.0f-%4.0f/%4.0f-%4.0f\n",
        n, ao...,r.ao..., ai...,r.ai..., qo...,r.qo..., qi...,r.qi...)
end