# =====================================================================
# vv_adore/transient_ballbrg.jl
# Phase B: transient dynamic run vs ADORE step-100 (steady state).
# Tests the dynamic kernel: ball_kernel, kinematics, traction, cage.
# Usage: julia --project=. vv_adore/transient_ballbrg.jl [t_end_ms]
# =====================================================================
using OpenTBEAD
using Printf
using Statistics

t_end = (length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 1.0) * 1e-3   # ms -> s

# ---- ADORE step-100 reference envelopes (steady state) ----
const AD = (
    alpha_o = (4.07, 8.29),
    alpha_i = (27.5, 30.17),
    Q_o     = (2071., 2550.),
    Q_i     = (293.6, 796.0),
    F_c     = (1797., 1840.),
    spinroll_i = (0.408, 0.488),
    cage_ratio = 0.4577,
)

geom = BearingGeometry(d=19.05e-3, n_balls=18, f_i=0.54, f_o=0.52,
        d_m=0.140, alpha_0=deg2rad(25.0), P_d=0.0, rho_ball=7827.0)
mat  = MaterialParams(E=1.9775e11, nu=0.27574)

# MIL-L-7808 @ 323K (ADORE: mu0=8.61565e-3 Pa.s, alpha_pv=1.07562e-8,
#   K_th=0.142518, rho=945.429, c_p=1836.10).  T_0 set to 323 so mu(T)=mu0.
lub = LubricantParams(mu_0=8.61565e-3, alpha_pv=1.07562e-8, beta_temp=0.04,
        Lambda_LSS=0.04, T_0=323.0, K_th=0.142518, rho_lub=945.429, c_p=1836.10)

# ADORE 4-param SKF traction: A=-0.016,B=0.0382896,C=1.71782,D=0.016
#   reproduced by kappa_0=0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0
trac = TractionParams(kappa_0=0.0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0)
@printf("traction A,B,C,D = %.5f, %.6f, %.5f, %.5f (ADORE -0.016,0.038290,1.71782,0.016)\n",
        trac.A, trac.B, trac.C, trac.D)

cage = cage_from_bearing(geom)

n_rpm = 20000.0
omega_ir = n_rpm/60*2π   # rad/s
config = SimulationConfig(
    t_end=t_end, dt_output=t_end/120,
    inner_race_speed=omega_ir, outer_race_speed=0.0,
    F_axial=4500.0, F_radial=2000.0,
    gravity=(0.0,0.0,-9.81),
    centrifugal_expansion=true,
    t_ramp_end=0.0,                       # warm start at full speed (ADORE step0)
    thermal=ThermalParams(T_ambient=323.0, T_init=323.0, T_ref=323.0),
)

println("Running transient to t_end=$(t_end*1e3) ms ...")
@time res = run_simulation(geom, mat, lub, trac, cage, config; verbose=true)
println("retcode = ", res.retcode, "   n_saved = ", length(res.t))

Z = geom.n_balls
nt = length(res.t)

fo = extract_all_balls_field_data(res)   # Q_i,Q_o,alpha_i,alpha_o as (nt,Z)
alpha_i = rad2deg.(fo.alpha_i); alpha_o = rad2deg.(fo.alpha_o)
Qi = fo.Q_i; Qo = fo.Q_o

# spin/roll per ball (ratio = normal spin / rolling)
sr_i = zeros(nt,Z); sr_o = zeros(nt,Z)
for j in 1:Z
    d = extract_rolling_spin_decomposition(res, j)
    sr_i[:,j] = abs.(d.spin_norm_i_rpm) ./ (abs.(d.spin_roll_i_rpm) .+ 1e-9)
    sr_o[:,j] = abs.(d.spin_norm_o_rpm) ./ (abs.(d.spin_roll_o_rpm) .+ 1e-9)
end

# cage/inner ratio (DIRECT): cage spin theta_dot / omega_ir
cd = extract_cage_data(res)
cage_ratio_ts = cd.胃虈 ./ omega_ir

# F_c per ball (= 0.5 m d_m omega_orbit^2)
Fc = zeros(nt,Z)
m_ball = OpenTBEAD.ball_mass(geom)
for j in 1:Z
    bd = extract_ball_data(res, j)
    Fc[:,j] = 0.5*m_ball*geom.d_m .* (bd.胃虈).^2
end

env_at(M,k) = (minimum(M[k,:]), maximum(M[k,:]))   # envelope over balls at frame k

println("\n================ TRANSIENT CONVERGENCE (envelope over balls at each snapshot) ================")
@printf("%6s | %13s | %13s | %13s | %13s | %11s | %11s | %7s\n",
        "t[ms]","alpha_o","alpha_i","Q_o","Q_i","sr_i","sr_o","cage/in")
for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    k = max(1, round(Int, frac*(nt-1))+1)
    ao=env_at(alpha_o,k); ai=env_at(alpha_i,k); qo=env_at(Qo,k); qi=env_at(Qi,k)
    si=env_at(sr_i,k); so=env_at(sr_o,k)
    @printf("%6.3f | %5.2f-%5.2f | %5.2f-%5.2f | %5.0f-%5.0f | %5.0f-%5.0f | %4.2f-%4.2f | %4.2f-%4.2f | %7.4f\n",
        res.t[k]*1e3, ao..., ai..., qo..., qi..., si..., so..., cage_ratio_ts[k])
end
@printf("\nADORE step100: alpha_o %.2f-%.2f  alpha_i %.2f-%.2f  Q_o %.0f-%.0f  Q_i %.0f-%.0f  sr_i %.2f-%.2f  sr_o ~0  cage/in %.4f\n",
        AD.alpha_o..., AD.alpha_i..., AD.Q_o..., AD.Q_i..., AD.spinroll_i..., AD.cage_ratio)

# Per-ball spin/roll detail at final frame
println("\n--- Final-frame per-ball spin/roll & loads ---")
@printf("%-3s %8s %8s %8s %8s %8s %8s\n","RE","Q_o","Q_i","a_o","a_i","sr_i","sr_o")
for j in 1:Z
    @printf("%-3d %8.0f %8.1f %8.3f %8.3f %8.3f %8.3f\n",
        j, Qo[nt,j], Qi[nt,j], alpha_o[nt,j], alpha_i[nt,j], sr_i[nt,j], sr_o[nt,j])
end
