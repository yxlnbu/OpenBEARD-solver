# Gupta NASA 155mm/15-ball ACBB benchmark (published in Gupta, Tribology Trans.,
# "minimum-energy/race-control" paper, and Gupta-Oswald-Zaretsky 2015). Pure
# thrust, cageless. Reference values are the PUBLISHED Table 2 (quasi-static,
# race-control column) -- no ADORE software is run.
using OpenTBEAD
# Table 1 geometry; M-50 VIMVAR steel (E reduced ~7% at the 492 K operating temp).
nasa_geom() = BearingGeometry(d=20.6375e-3, n_balls=15, f_i=0.54, f_o=0.52,
        d_m=0.155, alpha_0=deg2rad(24.0), P_d=0.0, rho_ball=8027.0)
nasa_mat()  = MaterialParams(E=1.6682e11, nu=0.28)        # M-50 VIMVAR @ 490 K (ADORE-QS tabulated value)
nasa_lub()  = LubricantParams(mu_0=2.5e-3, alpha_pv=1.0e-8, beta_temp=0.04,
        Lambda_LSS=0.04, T_0=492.0, K_th=0.142518, rho_lub=945.429, c_p=1836.10)  # MIL-L-23699 (repr.)
nasa_trac() = TractionParams(kappa_0=0.0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0)
nasa_qs()   = solve_quasi_static(nasa_geom(), nasa_mat(); F_a=22240.0, F_rz=0.0,
        n_rpm=25000.0, rc_assumption=:outer, gyro_factor=0.0,
        centrifugal_expansion=true, fit_inner=0.0)
