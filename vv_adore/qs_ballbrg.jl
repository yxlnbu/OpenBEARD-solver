# =====================================================================
# vv_adore/qs_ballbrg.jl
# Phase B: reproduce ADORE BallBrg quasi-static (step 0) in OpenBEARD's
# solve_quasi_static and compare per-ball + envelopes.
#
# ADORE case (BallBrg.txt, ADORE 5.70):
#   Z=18, D=19.05mm, d_m=140mm, alpha0=25deg, f_o=0.52, f_i=0.54
#   52100 steel E=1.9775e11, nu=0.27574, rho=7827
#   20000 rpm inner / 0 outer, F_axial(x)=4500 N, F_radial(z)=2000 N, T=323K
# =====================================================================
using OpenTBEAD
using Printf
using Statistics

# ---- ADORE step-0 reference (per ball 1..18, orbital pos 0,20,...,340 deg) ----
const ADORE_alpha_o = [8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985,
                       4.111,4.475,5.042,5.751,6.521,7.254,7.858,8.253]
const ADORE_alpha_i = [27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22,
                       30.14,29.91,29.55,29.11,28.63,28.17,27.79,27.54]
const ADORE_Q_o = [2502.,2485.,2439.,2375.,2308.,2247.,2199.,2165.,2145.,2139.,
                   2145.,2165.,2199.,2247.,2308.,2375.,2439.,2485.]
const ADORE_Q_i = [791.6,771.3,715.1,635.4,547.1,462.9,391.8,338.7,306.2,295.3,
                   306.2,338.7,391.8,462.9,547.1,635.4,715.1,771.3]
const ADORE_Fc  = [1772.,1775.,1783.,1796.,1813.,1831.,1850.,1865.,1875.,1878.,
                   1875.,1865.,1850.,1831.,1813.,1796.,1783.,1775.]
const ADORE_orb_rpm = [9024.,9031.,9052.,9085.,9127.,9173.,9219.,9257.,9282.,9291.,
                       9282.,9257.,9219.,9173.,9127.,9085.,9052.,9031.]
const ADORE_spinroll_i = [0.3839,0.3877,0.3987,0.4158,0.4368,0.4593,0.4804,0.4975,
                          0.5087,0.5126,0.5087,0.4975,0.4804,0.4593,0.4368,0.4158,0.3987,0.3877]

function build_geom()
    BearingGeometry(
        d = 19.05e-3, n_balls = 18,
        f_i = 0.54, f_o = 0.52,          # ADORE: INNER CUR FAC 0.54, OUTER 0.52
        d_m = 0.140, alpha_0 = deg2rad(25.0),
        P_d = 0.0,                        # 25deg already encodes the diametral play
        rho_ball = 7827.0,
    )
end

build_mat() = MaterialParams(E = 1.9775e11, nu = 0.27574)

pct(a,b) = b == 0 ? NaN : 100*(a-b)/abs(b)

function rms_pct(a::Vector, b::Vector)
    sqrt(mean((pct.(a,b)).^2))
end

function compare(label; gyro_factor=0.0, rc=:outer, cf=false)
    geom = build_geom(); mat = build_mat()
    n_rpm = 20000.0
    qs = solve_quasi_static(geom, mat; F_a=4500.0, F_rz=2000.0, n_rpm=n_rpm,
            rc_assumption=rc, gyro_factor=gyro_factor, centrifugal_expansion=cf,
            verbose=true)
    Z = geom.n_balls
    omega_ir = n_rpm/60*2π
    orb_rpm = qs.omega_m .* 60 ./ (2π)

    println("\n================ $label ================")
    println("converged=$(qs.converged)  race_control=$(qs.race_control)  delta_r_op=$(qs.delta_r_op)")
    @printf("%-3s %7s | %18s | %18s | %18s | %18s | %14s | %12s\n",
            "RE","psi","alpha_o (OB/AD)","alpha_i (OB/AD)","Q_o (OB/AD)","Q_i (OB/AD)","F_c (OB/AD)","orb_rpm OB/AD")
    for j in 1:Z
        psi = (j-1)*360/Z
        @printf("%-3d %7.1f | %7.3f/%6.3f | %7.3f/%6.3f | %7.0f/%6.0f | %7.1f/%6.1f | %6.0f/%6.0f | %6.0f/%6.0f\n",
            j, psi,
            qs.alpha_outer[j], ADORE_alpha_o[j],
            qs.alpha_inner[j], ADORE_alpha_i[j],
            qs.Q_outer[j], ADORE_Q_o[j],
            qs.Q_inner[j], ADORE_Q_i[j],
            qs.F_c[j], ADORE_Fc[j],
            orb_rpm[j], ADORE_orb_rpm[j])
    end

    println("\n--- Envelopes (OpenBEARD vs ADORE) ---")
    @printf("alpha_o : OB [%.3f, %.3f]   AD [3.985, 8.390]\n", minimum(qs.alpha_outer), maximum(qs.alpha_outer))
    @printf("alpha_i : OB [%.3f, %.3f]   AD [27.46, 30.22]\n", minimum(qs.alpha_inner), maximum(qs.alpha_inner))
    @printf("Q_o     : OB [%.0f, %.0f]   AD [2139, 2502]\n", minimum(qs.Q_outer), maximum(qs.Q_outer))
    @printf("Q_i     : OB [%.1f, %.1f]   AD [295.3, 791.6]\n", minimum(qs.Q_inner), maximum(qs.Q_inner))
    @printf("F_c     : OB [%.0f, %.0f]   AD [1772, 1878]\n", minimum(qs.F_c), maximum(qs.F_c))
    @printf("orb_rpm : OB [%.0f, %.0f]   AD [9024, 9291]\n", minimum(orb_rpm), maximum(orb_rpm))
    @printf("cage ratio OB = %.4f   AD = 0.4577\n", mean(qs.omega_m)/omega_ir)

    println("\n--- RMS %% deviation (per-ball) ---")
    @printf("alpha_o RMS%% = %6.2f   max%% = %6.2f\n", rms_pct(qs.alpha_outer,ADORE_alpha_o), maximum(abs.(pct.(qs.alpha_outer,ADORE_alpha_o))))
    @printf("alpha_i RMS%% = %6.2f   max%% = %6.2f\n", rms_pct(qs.alpha_inner,ADORE_alpha_i), maximum(abs.(pct.(qs.alpha_inner,ADORE_alpha_i))))
    @printf("Q_o     RMS%% = %6.2f   max%% = %6.2f\n", rms_pct(qs.Q_outer,ADORE_Q_o), maximum(abs.(pct.(qs.Q_outer,ADORE_Q_o))))
    @printf("Q_i     RMS%% = %6.2f   max%% = %6.2f\n", rms_pct(qs.Q_inner,ADORE_Q_i), maximum(abs.(pct.(qs.Q_inner,ADORE_Q_i))))
    @printf("F_c     RMS%% = %6.2f   max%% = %6.2f\n", rms_pct(qs.F_c,ADORE_Fc), maximum(abs.(pct.(qs.F_c,ADORE_Fc))))
    @printf("orb_rpm RMS%% = %6.2f\n", rms_pct(orb_rpm,ADORE_orb_rpm))
    return qs
end

compare("gyro=0, rc=outer, cf=OFF"; gyro_factor=0.0, rc=:outer, cf=false)
compare("gyro=0, rc=outer, cf=ON "; gyro_factor=0.0, rc=:outer, cf=true)
