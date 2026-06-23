include("adore_case.jl")
using Printf, Statistics
geom=adore_geom(); mat=adore_mat()
println("ADORE low-speed: alpha_o~23.3, alpha_i~23.9, Q_o[397,882], Q_i[384,868]")
for drt in [0.0, 10e-6, 15e-6, 18e-6, 20e-6, 25e-6]
    qs = solve_quasi_static(geom, mat; F_a=4500.0, F_rz=2000.0, n_rpm=1909.0,
            rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true,
            delta_r_thermal=drt)
    @printf("delta_r_thermal=%4.1f um:  alpha_o[%.2f,%.2f] alpha_i[%.2f,%.2f]  Q_o[%.0f,%.0f] Q_i[%.0f,%.0f]\n",
        drt*1e6, minimum(qs.alpha_outer),maximum(qs.alpha_outer),
        minimum(qs.alpha_inner),maximum(qs.alpha_inner),
        minimum(qs.Q_outer),maximum(qs.Q_outer), minimum(qs.Q_inner),maximum(qs.Q_inner))
end
