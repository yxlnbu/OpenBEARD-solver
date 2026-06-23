# Shared ADORE BallBrg case builders (faithful to BallBrg.txt input echo).
using OpenTBEAD

# Geometry: Z=18, D=19.05mm, d_m=140mm, alpha0=25deg, f_o=0.52, f_i=0.54
adore_geom() = BearingGeometry(d=19.05e-3, n_balls=18, f_i=0.54, f_o=0.52,
        d_m=0.140, alpha_0=deg2rad(25.0), P_d=0.0, rho_ball=7827.0)

# 52100 steel: E=1.9775e11, nu=0.27574
adore_mat() = MaterialParams(E=1.9775e11, nu=0.27574)

# MIL-L-7808 @ 323K
adore_lub() = LubricantParams(mu_0=8.61565e-3, alpha_pv=1.07562e-8, beta_temp=0.04,
        Lambda_LSS=0.04, T_0=323.0, K_th=0.142518, rho_lub=945.429, c_p=1836.10)

# 4-param SKF traction A=-0.016,B=0.0382896,C=1.71782,D=0.016
adore_trac() = TractionParams(kappa_0=0.0, kappa_inf=0.016, kappa_m=0.02, u_m=1.0)

# Cage matching ADORE echo:
#   CAGE OD 146.292mm, ID 130.073mm; mass 0.624467 kg;
#   I_polar(X) 2.99122e-3, I_diam(Y/Z) 1.56396e-3 kg.m^2; 18 pockets;
#   POC CLS I 1.2mm (diametral -> 0.6mm one-sided), guide land cls 1.5mm (->0.75mm);
#   inner-land guided; RE/CAGE & RACE/CAGE traction coeff 0.05.
function adore_cage()
    g = adore_geom()
    CageGeometry(
        pocket_radius   = r_ball(g)*1.02,
        pocket_clearance= 0.6e-3,
        n_pockets       = 18,
        cage_inner_radius = 0.130073/2,
        cage_outer_radius = 0.146292/2,
        pilot_clearance = 0.75e-3,
        pilot_is_inner  = true,
        cage_mass       = 0.624467,
        cage_inertia_xx = 2.99122e-3,
        cage_inertia_yy = 1.56396e-3,
        mu_pocket       = 0.05,
        mu_pilot        = 0.05,
    )
end

# default-cage variant (cage_from_bearing) for A/B comparison
default_cage() = cage_from_bearing(adore_geom())

const OMEGA_IR = 20000.0/60*2π   # rad/s

function adore_config(; t_end=1.5e-3, n_out=150, drag_mult=1.0, fill_frac=0.02,
        zeta=0.03, ramp=0.0, centrifugal=true, n_rpm=20000.0)
    SimulationConfig(t_end=t_end, dt_output=t_end/n_out,
        inner_race_speed=n_rpm/60*2π, outer_race_speed=0.0,
        F_axial=4500.0, F_radial=2000.0, gravity=(0.0,0.0,-9.81),
        centrifugal_expansion=centrifugal, t_ramp_end=ramp, zeta=zeta,
        fit_inner=50e-6, fit_bore_diameter=0.10,   # ADORE Rec9.0 inner interference + Rec4 shaft OD
        churning=ChurningParams(fill_fraction=fill_frac, drag_multiplier=drag_mult),
        thermal=ThermalParams(T_ambient=323.0, T_init=323.0, T_ref=323.0))
end

# ADORE step-0 (QS) and step-100 (steady) reference envelopes
const ADORE_STEP0 = (alpha_o=(3.985,8.390), alpha_i=(27.46,30.22),
    Q_o=(2139.,2502.), Q_i=(295.3,791.6), F_c=(1772.,1878.), spinroll_i=(0.384,0.513),
    cage_ratio=0.4577)
const ADORE_STEP100 = (alpha_o=(4.07,8.29), alpha_i=(27.5,30.17),
    Q_o=(2071.,2550.), Q_i=(293.6,796.0), F_c=(1797.,1840.), spinroll_i=(0.408,0.488),
    cage_ratio=0.4577)
