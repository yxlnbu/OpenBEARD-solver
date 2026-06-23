# Comprehensive comparison vs ADORE-full (BallBrg.txt) step0, ALL output quantities.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics, LinearAlgebra
OpenTBEAD.refresh_runtime_flags!()

# ---- ADORE-full step0 reference, balls 1..10 (mirror to 18: ball 11..18 = 9,8,...,2) ----
mir(v) = vcat(v, reverse(v[2:9]))   # 10 -> 18 by symmetry
AO  = mir([8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985])
AI  = mir([27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22])
QO  = mir([2502.,2485,2439,2375,2308,2247,2199,2165,2145,2139])
QI  = mir([791.6,771.3,715.1,635.4,547.1,462.9,391.8,338.7,306.2,295.3])
SO  = mir([1.590e9,1.587e9,1.577e9,1.563e9,1.548e9,1.534e9,1.523e9,1.515e9,1.510e9,1.509e9])
SI  = mir([1.402e9,1.390e9,1.355e9,1.303e9,1.239e9,1.171e9,1.108e9,1.055e9,1.020e9,1.008e9])
AAO = mir([2.379e-3,2.373e-3,2.359e-3,2.338e-3,2.316e-3,2.295e-3,2.278e-3,2.267e-3,2.260e-3,2.258e-3])
AAI = mir([1.259e-3,1.249e-3,1.217e-3,1.170e-3,1.113e-3,1.053e-3,9.960e-4,9.488e-4,9.174e-4,9.064e-4])
BBO = mir([3.157e-4,3.150e-4,3.131e-4,3.104e-4,3.074e-4,3.047e-4,3.026e-4,3.010e-4,3.001e-4,2.998e-4])
BBI = mir([2.140e-4,2.122e-4,2.070e-4,1.990e-4,1.894e-4,1.792e-4,1.695e-4,1.616e-4,1.562e-4,1.544e-4])
DO  = mir([1.604e-5,1.596e-5,1.577e-5,1.549e-5,1.520e-5,1.493e-5,1.471e-5,1.456e-5,1.447e-5,1.444e-5])
DI  = mir([8.903e-6,8.750e-6,8.319e-6,7.689e-6,6.958e-6,6.224e-6,5.569e-6,5.054e-6,4.725e-6,4.612e-6])
ORB = mir([9024.,9031,9052,9085,9127,9173,9219,9257,9282,9291])
AMP = mir([7.555e4,7.561e4,7.579e4,7.607e4,7.643e4,7.683e4,7.721e4,7.753e4,7.775e4,7.782e4])
THE = mir([172.6,172.7,173.1,173.6,174.3,174.9,175.6,176.1,176.4,176.5])
SRI = mir([0.3839,0.3877,0.3987,0.4158,0.4368,0.4593,0.4804,0.4975,0.5087,0.5126])
FC  = mir([1772.,1775,1783,1796,1813,1831,1850,1865,1875,1878])
RVO = mir([75.22,75.28,75.46,75.75,76.11,76.51,76.90,77.22,77.43,77.51])
RVI = mir([70.78,70.74,70.64,70.46,70.23,69.98,69.73,69.53,69.39,69.34])
TCO = mir([5.272e-3,5.236e-3,5.137e-3,5.003e-3,4.865e-3,4.745e-3,4.654e-3,4.593e-3,4.560e-3,4.549e-3])
TCI = mir([1.172e-2,1.159e-2,1.122e-2,1.066e-2,1.000e-2,9.324e-3,8.697e-3,8.186e-3,7.849e-3,7.731e-3])
FLO = mir([5.105e-7,5.111e-7,5.126e-7,5.148e-7,5.171e-7,5.191e-7,5.207e-7,5.218e-7,5.224e-7,5.226e-7])
FLI = mir([5.148e-7,5.170e-7,5.234e-7,5.333e-7,5.456e-7,5.590e-7,5.719e-7,5.830e-7,5.906e-7,5.934e-7])
HO  = mir([16.72,16.33,15.29,13.94,12.62,11.51,10.70,10.17,9.876,9.781])
HI  = mir([30.04,28.75,25.27,20.60,15.79,11.64,8.506,6.425,5.270,4.904])

# ---- OpenBEARD: QS + IC kinematics at 20000 rpm (with press fit) ----
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
n_rpm=20000.0; omega_ir=n_rpm/60*2π; Z=geom.n_balls
h_i,h_o=create_bearing_hertz(geom,mat); s=Scales(geom,h_i)
config=adore_config(t_end=1e-3)
# ADORE-QS convention: gyroscopic moment neglected in equilibrium (gyro_factor=0)
qs=solve_quasi_static(geom,mat; F_a=4500.0,F_rz=2000.0,n_rpm=n_rpm,
    rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true,
    fit_inner=50e-6, fit_bore_diameter=0.10)
p=build_params(geom,mat,lub,trac,cage,config,s,h_i,h_o; qs=qs)
u0=nondim_state(init_state(geom,qs,config,lub), s, Z)
ctx=OpenTBEAD.build_kinematic_context(u0,p,0.0)

# per-ball arrays
ob = Dict{Symbol,Vector{Float64}}()
for k in (:ao,:ai,:qo,:qi,:so,:si,:aao,:aai,:bbo,:bbi,:do_,:di,:orb,:amp,:the,:sri,:fc,:rvo,:rvi,:tco,:tci,:flo,:fli,:ho,:hi)
    ob[k]=zeros(Z)
end
for j in 1:Z
    bp=u0.ball[j].pos; bv=u0.ball[j].vel
    r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u0,j,Z),j)
    ob[:ao][j]=qs.alpha_outer[j]; ob[:ai][j]=qs.alpha_inner[j]
    ob[:qo][j]=qs.Q_outer[j];     ob[:qi][j]=qs.Q_inner[j]
    ob[:so][j]=qs.sigma_max_outer[j]; ob[:si][j]=qs.sigma_max_inner[j]
    ob[:aao][j]=r.a_o_dim; ob[:aai][j]=r.a_i_dim     # major half width
    ob[:bbo][j]=r.b_o_dim; ob[:bbi][j]=r.b_i_dim     # minor half width
    ob[:do_][j]=qs.delta_outer[j]; ob[:di][j]=qs.delta_inner[j]
    ob[:orb][j]=qs.omega_m[j]*30/pi
    ob[:amp][j]=abs(qs.omega_R[j])*30/pi
    ob[:the][j]=180-qs.beta[j]
    ob[:fc][j]=qs.F_c[j]
    # rolling velocity (cage-frame surface speed): (omega_race - omega_m)*R_contact
    Ro=geom.d_m/2 + (geom.d/2)*cosd(qs.alpha_outer[j]); Ri=geom.d_m/2 - (geom.d/2)*cosd(qs.alpha_inner[j])
    ob[:rvo][j]=abs(0-qs.omega_m[j])*Ro; ob[:rvi][j]=abs(omega_ir-qs.omega_m[j])*Ri
    # spin/roll DEF B
    wx=bv.omega_x*s.W;wy=bv.omega_y*s.W;wz=bv.omega_z*s.W; sθ,cθ=sincos(bp.theta); wr=wz*cθ-wy*sθ
    ai_r=deg2rad(qs.alpha_inner[j])
    ob[:sri][j]=abs((wx*sin(ai_r)+wr*cos(ai_r))/(wx*cos(ai_r)-wr*sin(ai_r)))
    # traction coeff = |F_trac|/Q
    ob[:tco][j]=abs(r.F_trac_o_dim)/max(qs.Q_outer[j],1e-9)
    ob[:tci][j]=abs(r.F_trac_i_dim)/max(qs.Q_inner[j],1e-9)
    ob[:flo][j]=r.h_film_o_dim; ob[:fli][j]=r.h_film_i_dim
    ob[:ho][j]=r.H_slide_o_dim+r.H_spin_o_dim; ob[:hi][j]=r.H_slide_i_dim+r.H_spin_i_dim
end

rms(a,b)=sqrt(mean((100 .*(a.-b)./abs.(b)).^2))
function row(name, obv, adv, unit, fmt)
    @printf("%-26s | %s | %s | %6.1f\n", name,
        Printf.format(Printf.Format("[%$fmt, %$fmt]"), minimum(obv), maximum(obv)),
        Printf.format(Printf.Format("[%$fmt, %$fmt]"), minimum(adv), maximum(adv)),
        rms(obv,adv))
end

println("="^92)
@printf("%-26s | %-22s | %-22s | %s\n","ADORE-full quantity (step0)","OpenBEARD [min,max]","ADORE [min,max]","RMS%%")
println("="^92)
row("Contact angle outer [deg]", ob[:ao],AO,"deg","6.2f")
row("Contact angle inner [deg]", ob[:ai],AI,"deg","6.2f")
row("Contact load outer [N]",    ob[:qo],QO,"N","6.0f")
row("Contact load inner [N]",    ob[:qi],QI,"N","6.0f")
row("Contact stress outer [GPa]",ob[:so]./1e9,SO./1e9,"GPa","5.3f")
row("Contact stress inner [GPa]",ob[:si]./1e9,SI./1e9,"GPa","5.3f")
row("Major half-width o [mm]",   ob[:aao].*1e3,AAO.*1e3,"mm","5.3f")
row("Major half-width i [mm]",   ob[:aai].*1e3,AAI.*1e3,"mm","5.3f")
row("Minor half-width o [um]",   ob[:bbo].*1e6,BBO.*1e6,"um","5.1f")
row("Minor half-width i [um]",   ob[:bbi].*1e6,BBI.*1e6,"um","5.1f")
row("Contact deflection o [um]", ob[:do_].*1e6,DO.*1e6,"um","5.2f")
row("Contact deflection i [um]", ob[:di].*1e6,DI.*1e6,"um","5.2f")
row("Orbital velocity [rpm]",    ob[:orb],ORB,"rpm","6.0f")
row("Ball spin amplitude [rpm]", ob[:amp],AMP,"rpm","6.0f")
row("Spin-axis Theta [deg]",     ob[:the],THE,"deg","6.1f")
row("Spin/roll inner",           ob[:sri],SRI,"-","5.3f")
row("Centrifugal force [N]",     ob[:fc],FC,"N","6.0f")
row("Rolling velocity o [m/s]",  ob[:rvo],RVO,"m/s","5.1f")
row("Rolling velocity i [m/s]",  ob[:rvi],RVI,"m/s","5.1f")
row("Traction coeff outer",      ob[:tco],TCO,"-","6.4f")
row("Traction coeff inner",      ob[:tci],TCI,"-","6.4f")
row("Lubricant film o [nm]",     ob[:flo].*1e9,FLO.*1e9,"nm","5.0f")
row("Lubricant film i [nm]",     ob[:fli].*1e9,FLI.*1e9,"nm","5.0f")
row("Contact heat outer [W]",    ob[:ho],HO,"W","5.1f")
row("Contact heat inner [W]",    ob[:hi],HI,"W","5.1f")
println("="^92)
println("Bulk/contact temperatures: ADORE 323.0 K isothermal (all nodes); OpenBEARD T_init=323.0 K  -> exact")
