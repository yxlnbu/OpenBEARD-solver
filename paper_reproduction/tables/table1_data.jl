# Ground-truth Table 1 data: per-speed, per-quantity OpenBEARD result (mean +
# range over the 18 balls), the ADORE reference, and the RMS per-ball deviation,
# all from the SAME canonical QS settings used for the figures.
#   julia --project=. vv_adore/table1_data.jl
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using Statistics, Printf
geom = adore_geom(); mat = adore_mat(); Z = geom.n_balls
mir(v) = vcat(v, reverse(v[2:9]))   # balls 1-10 -> 18 by symmetry

# ADORE step-0 references (per ball 1-10, mirrored to 18)
ADo = Dict(20000=>mir([8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985]),
           10000=>mir([17.110,16.990,16.630,16.060,15.310,14.470,13.670,13.020,12.600,12.450]),
            1909=>mir([23.37,23.37,23.37,23.36,23.35,23.33,23.29,23.25,23.21,23.20]))
ADi = Dict(20000=>mir([27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22]),
           10000=>mir([25.710,25.780,26.000,26.340,26.790,27.290,27.760,28.150,28.400,28.480]),
            1909=>mir([23.77,23.78,23.80,23.83,23.88,23.93,23.99,24.04,24.08,24.09]))
AQo = Dict(20000=>mir([2502.,2485,2439,2375,2308,2247,2199,2165,2145,2139]),
           10000=>mir([1226.,1203,1142,1057,968,889,829,788,764,756]),
            1909=>mir([882.,865,819,749,666,581,506,447,410,397]))
AQi = Dict(20000=>mir([791.6,771.3,715.1,635.4,547.1,462.9,391.8,338.7,306.2,295.3]),
           10000=>mir([831.,808,746,659,567,485,421,376,350,342]),
            1909=>mir([868.,851,805,735,652,568,492,433,396,384]))

qsrun(n) = solve_quasi_static(geom, mat; F_a=4500.0, F_rz=2000.0, n_rpm=Float64(n),
    rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true,
    fit_inner=50e-6, fit_bore_diameter=0.10)

rms(o,a) = 100*sqrt(mean(((o .- a)./a).^2))
@printf("%6s %5s %8s %8s %16s %16s %7s\n","rpm","qty","OB_mean","AD_mean","OB_range","AD_range","RMS%")
for n in (20000,10000,1909)
    qs = qsrun(n)
    for (lab, ob, ad) in (("a_o", qs.alpha_outer, ADo[n]), ("a_i", qs.alpha_inner, ADi[n]),
                          ("Q_o", qs.Q_outer, AQo[n]),     ("Q_i", qs.Q_inner, AQi[n]))
        @printf("%6d %5s %8.2f %8.2f  %6.1f-%-7.1f %6.1f-%-7.1f %7.2f\n",
                n, lab, mean(ob), mean(ad), minimum(ob), maximum(ob),
                minimum(ad), maximum(ad), rms(ob, ad))
    end
end
