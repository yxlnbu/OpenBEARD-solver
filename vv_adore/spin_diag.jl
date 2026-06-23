# Diagnose spin/roll: QS omega_R/beta -> init_state -> kernel convention.
using OpenTBEAD
using Printf
using LinearAlgebra

geom = BearingGeometry(d=19.05e-3, n_balls=18, f_i=0.54, f_o=0.52,
        d_m=0.140, alpha_0=deg2rad(25.0), P_d=0.0, rho_ball=7827.0)
mat  = MaterialParams(E=1.9775e11, nu=0.27574)
n_rpm = 20000.0
to_rpm = 30/pi

# QS that matched ADORE (gyro=0, rc=outer, cf=on)
qs = solve_quasi_static(geom, mat; F_a=4500.0, F_rz=2000.0, n_rpm=n_rpm,
        rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true)

println("=== QS race-control kinematics (rc=outer) ===")
@printf("omega_ir = %.0f rpm\n", n_rpm)
@printf("%-3s %8s %8s %8s %10s\n","RE","a_i[d]","a_o[d]","beta[d]","omegaR[rpm]")
for j in 1:6
    @printf("%-3d %8.3f %8.3f %8.3f %10.0f\n", j, qs.alpha_inner[j], qs.alpha_outer[j],
            qs.beta[j], qs.omega_R[j]*to_rpm)
end

# Expected: under OUTER race control, ball ang-vel (rel to stationary outer)
# lies along the outer rolling tangent => spin_o = 0.
# kernel convention (kinematics.jl):
#   omega_r = omega_z*cos(psi) - omega_y*sin(psi)
#   spin_i  = (omega_ir - omega_x)*sin(a_i) - omega_r*cos(a_i)
#   roll_i  = (omega_ir - omega_x)*cos(a_i) + omega_r*sin(a_i)
#   spin_o  = (0       - omega_x)*sin(a_o) - omega_r*cos(a_o)
#   roll_o  = (0       - omega_x)*cos(a_o) + omega_r*sin(a_o)
function spinroll(omega_x, omega_y, omega_z, psi, omega_ir, a_i, a_o)
    s,c = sincos(psi)
    omega_r = omega_z*c - omega_y*s
    spin_i = (omega_ir-omega_x)*sin(a_i) - omega_r*cos(a_i)
    roll_i = (omega_ir-omega_x)*cos(a_i) + omega_r*sin(a_i)
    spin_o = (0.0-omega_x)*sin(a_o) - omega_r*cos(a_o)
    roll_o = (0.0-omega_x)*cos(a_o) + omega_r*sin(a_o)
    return spin_i,roll_i,spin_o,roll_o,omega_r
end

println("\n=== Spin/roll from QS-projected IC (using init_state formula) ===")
omega_ir_rad = n_rpm/60*2pi
@printf("%-3s %9s %9s %9s | %8s %8s | %8s %8s\n","RE","wx[rpm]","wr[rpm]","|w|[rpm]","spin_i","roll_i","spin_o","roll_o")
for j in 1:6
    psi = (j-1)*2pi/18
    omega_R = qs.omega_R[j]; beta = deg2rad(qs.beta[j])
    wr_x = omega_R*cos(beta); wr_r = omega_R*sin(beta)
    omega_x = wr_x; omega_y = wr_r*(-sin(psi)); omega_z = wr_r*cos(psi)
    a_i = deg2rad(qs.alpha_inner[j]); a_o = deg2rad(qs.alpha_outer[j])
    si,ri,so,ro,wr = spinroll(omega_x,omega_y,omega_z,psi,omega_ir_rad,a_i,a_o)
    wmag = sqrt(omega_x^2+omega_y^2+omega_z^2)
    @printf("%-3d %9.0f %9.0f %9.0f | sr_i=%6.3f | sr_o=%6.3f  (spin_i=%.0f roll_i=%.0f spin_o=%.0f roll_o=%.0f)\n",
            j, omega_x*to_rpm, wr*to_rpm, wmag*to_rpm, abs(si/ri), abs(so/ro),
            si*to_rpm, ri*to_rpm, so*to_rpm, ro*to_rpm)
end

println("\nADORE: spin/roll outer ~0 (outer control), inner ~0.38-0.51; ball ang-vel amplitude ~75000 rpm")
