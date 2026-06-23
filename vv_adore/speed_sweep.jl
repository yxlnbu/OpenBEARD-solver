# Speed sweep: OpenBEARD QS vs fresh ADORE eval references at 1909/10000/20000 rpm.
# Demonstrates the model tracks the centrifugal contact-angle split across speeds
# (not tuned to a single point). Low speed adds the press-fit raceway expansion
# (delta_r_thermal=22um, Lame thick-ring from ADORE's 50um inner interference fit).
include("adore_case.jl")
using Printf, Statistics

# ADORE eval step0 envelopes [min,max] over 18 balls
refs = Dict(
 20000 => (ao=(3.986,8.390), ai=(27.45,30.22), qo=(2139.,2502.), qi=(295.,792.), fc=(1772.,1878.), orb=9154., drt=0.0),
 10000 => (ao=(12.45,17.11), ai=(25.71,28.48), qo=(756.,1226.), qi=(342.,831.), fc=(422.5,437.9), orb=4447., drt=0.0),
  1909 => (ao=(23.20,23.37), ai=(23.77,24.09), qo=(397.,882.), qi=(384.,868.), fc=(15.16,15.19), orb=835., drt=22e-6),
)
geom=adore_geom(); mat=adore_mat()
env(v)=(minimum(v),maximum(v))
ovl(a,b)=(a[1]<=b[2] && b[1]<=a[2])

println("============ SPEED SWEEP: OpenBEARD QS vs ADORE eval ============")
@printf("%6s | %-22s | %-22s | %-20s | %-20s | %8s %8s\n",
        "rpm","alpha_o OB / AD","alpha_i OB / AD","Q_o OB / AD","Q_i OB / AD","cageOB","cageAD")
for n in (1909,10000,20000)
    r=refs[n]; omega=n/60*2π
    qs=solve_quasi_static(geom,mat; F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
        rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,delta_r_thermal=r.drt)
    ao=env(qs.alpha_outer); ai=env(qs.alpha_inner); qo=env(qs.Q_outer); qi=env(qs.Q_inner)
    cage=mean(qs.omega_m)/omega
    note = n==1909 ? "(+fit 22um)" : ""
    @printf("%6d | %5.2f-%5.2f / %5.2f-%5.2f | %5.2f-%5.2f / %5.2f-%5.2f | %4.0f-%4.0f/%4.0f-%4.0f | %4.0f-%4.0f/%4.0f-%4.0f | %.4f/%.4f %s\n",
        n, ao...,r.ao..., ai...,r.ai..., qo...,r.qo..., qi...,r.qi..., cage, r.orb/n, note)
end
println("\nKey: contact-angle split (alpha_i - alpha_o) grows with speed (centrifugal):")
for n in (1909,10000,20000)
    r=refs[n]
    qs=solve_quasi_static(geom,mat; F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
        rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,delta_r_thermal=r.drt)
    ob_split=mean(qs.alpha_inner)-mean(qs.alpha_outer)
    ad_split=mean(r.ai)-mean(r.ao)
    @printf("  %6d rpm: OB split=%5.2f deg  AD split=%5.2f deg   F_c: OB %.0f AD %.0f N\n",
        n, ob_split, ad_split, mean(qs.F_c), mean(r.fc))
end
