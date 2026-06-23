# OpenBEARD QS vs Gupta (Tribology Trans., MinEnergyHypothesis) published Table 2,
# "Quasi-static / Race control" column. NASA 155mm/15-ball ACBB, 25 krpm, 22.24 kN thrust.
using OpenTBEAD, Statistics, Printf
geom = BearingGeometry(d=20.6375e-3, n_balls=15, f_i=0.54, f_o=0.52,
        d_m=0.155, alpha_0=deg2rad(24.0), P_d=0.0, rho_ball=8027.0)   # M-50 steel
mat  = MaterialParams(E=2.04e11, nu=0.30)                              # M-50
qs = solve_quasi_static(geom, mat; F_a=22240.0, F_rz=0.0, n_rpm=25000.0,
        rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true, fit_inner=0.0)
kr(x)=x*60/(2pi)/1000      # rad/s -> krpm
m=mean
@printf("%-30s %12s %12s\n","Quantity","OpenBEARD","Gupta(pub)")
@printf("%-30s %12.3f %12.3f\n","Outer contact load (kN)", m(qs.Q_outer)/1e3, 7.257)
@printf("%-30s %12.3f %12.3f\n","Inner contact load (kN)", m(qs.Q_inner)/1e3, 3.525)
@printf("%-30s %12.2f %12.2f\n","Outer contact angle (deg)", m(qs.alpha_outer), 11.79)
@printf("%-30s %12.2f %12.2f\n","Inner contact angle (deg)", m(qs.alpha_inner), 24.87)
@printf("%-30s %12.3f %12.3f\n","Centrifugal force (kN)", m(qs.F_c)/1e3, 3.906)
@printf("%-30s %12.3f %12.3f\n","Outer stress (GPa)", m(qs.sigma_max_outer)/1e9, 1.922)
@printf("%-30s %12.3f %12.3f\n","Inner stress (GPa)", m(qs.sigma_max_inner)/1e9, 1.951)
@printf("%-30s %12.2f %12.2f\n","Ball ang. velocity (krpm)", kr(m(abs.(qs.omega_R))), 94.63)
@printf("%-30s %12.2f %12.2f\n","Ball orbital vel. (krpm)", kr(m(qs.omega_m)), 11.14)
