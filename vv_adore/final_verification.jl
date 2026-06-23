# Consolidated final verification for the V&V section. Produces authoritative numbers.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()

rms(a,b)=sqrt(mean((100 .*(a.-b)./abs.(b)).^2))
maxd(a,b)=maximum(abs.(100 .*(a.-b)./abs.(b)))

# ---------- 1. QS speed sweep (per-ball RMS%) ----------
println("########## 1. QUASI-STATIC vs ADORE eval step0 (per-ball RMS% / max%) ##########")
AO=Dict(20000=>[8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985,4.111,4.475,5.042,5.751,6.521,7.254,7.858,8.253],
        10000=>[17.110,16.990,16.630,16.060,15.310,14.470,13.670,13.020,12.600,12.450,12.600,13.020,13.670,14.470,15.310,16.060,16.630,16.990],
         1909=>[23.37,23.37,23.37,23.36,23.35,23.33,23.29,23.25,23.21,23.20,23.21,23.25,23.29,23.33,23.35,23.36,23.37,23.37])
AI=Dict(20000=>[27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22,30.14,29.91,29.55,29.11,28.63,28.17,27.79,27.54],
        10000=>[25.710,25.780,26.000,26.340,26.790,27.290,27.760,28.150,28.400,28.480,28.400,28.150,27.760,27.290,26.790,26.340,26.000,25.780],
         1909=>[23.77,23.78,23.80,23.83,23.88,23.93,23.99,24.04,24.08,24.09,24.08,24.04,23.99,23.93,23.88,23.83,23.80,23.78])
QO=Dict(20000=>[2502.,2485,2439,2375,2308,2247,2199,2165,2145,2139,2145,2165,2199,2247,2308,2375,2439,2485],
        10000=>[1226.,1203,1142,1057,968,889,829,788,764,756,764,788,829,889,968,1057,1142,1203],
         1909=>[882.,865,819,749,666,581,506,447,410,397,410,447,506,581,666,749,819,865])
QI=Dict(20000=>[791.6,771.3,715.1,635.4,547.1,462.9,391.8,338.7,306.2,295.3,306.2,338.7,391.8,462.9,547.1,635.4,715.1,771.3],
        10000=>[831.,808,746,659,567,485,421,376,350,342,350,376,421,485,567,659,746,808],
         1909=>[868.,851,805,735,652,568,492,433,396,384,396,433,492,568,652,735,805,851])
@printf("%6s %10s %10s %10s %10s   (physical press fit: 50um interference, 100mm bore)\n",
        "rpm","aout RMS%","ain RMS%","Qout RMS%","Qin RMS%")
for n in (1909,10000,20000)
    qs=solve_quasi_static(geom,mat;F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
        rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,
        fit_inner=50e-6, fit_bore_diameter=0.10)
    @printf("%6d %10.2f %10.2f %10.2f %10.2f\n", n,
        rms(qs.alpha_outer,AO[n]), rms(qs.alpha_inner,AI[n]), rms(qs.Q_outer,QO[n]), rms(qs.Q_inner,QI[n]))
end

# ---------- 2. High-speed constrained transient vs step100 + audit ----------
println("\n########## 2. TRANSIENT (20krpm, constrained IR) vs ADORE step100 ##########")
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end=1.5e-3))
nt=length(res.t); Z=geom.n_balls; s=res.scales; p=res.params
fo=extract_all_balls_field_data(res); ai=rad2deg.(fo.alpha_i); ao=rad2deg.(fo.alpha_o); Qi=fo.Q_i; Qo=fo.Q_o
k0=max(1,round(Int,0.7nt)); win=k0:nt
me(M)=(mean(minimum(M[win,:],dims=2)),mean(maximum(M[win,:],dims=2)))
@printf("alpha_o OB %.2f-%.2f  ADORE 4.07-8.29\n", me(ao)...)
@printf("alpha_i OB %.2f-%.2f  ADORE 27.5-30.17\n", me(ai)...)
@printf("Q_o     OB %.0f-%.0f  ADORE 2071-2550\n", me(Qo)...)
@printf("Q_i     OB %.0f-%.0f  ADORE 294-796\n", me(Qi)...)
cd=extract_cage_data(res); @printf("cage ratio OB %.4f  ADORE 0.4577\n", mean(cd.胃虈[win])/OMEGA_IR)
# spin/roll DEF B
sri=fill(NaN,nt,Z); sro=fill(NaN,nt,Z)
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    for j in 1:Z
        bp=u.ball[j].pos;bv=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u,j,Z),j)
        wx=bv.omega_x*s.W;wy=bv.omega_y*s.W;wz=bv.omega_z*s.W;sθ,cθ=sincos(bp.theta);wr=wz*cθ-wy*sθ
        sri[k,j]=abs((wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
        sro[k,j]=abs((wx*sin(r.alpha_o)+wr*cos(r.alpha_o))/(wx*cos(r.alpha_o)-wr*sin(r.alpha_o)))
    end
end
@printf("spin/roll_i OB %.3f-%.3f (steady)  IC %.3f-%.3f  ADORE step0 0.38-0.51 step100 0.41-0.49\n",
        me(sri)..., minimum(sri[1,:]),maximum(sri[1,:]))
@printf("spin/roll_o OB %.4f (steady, ~0 -> outer-race control)\n", mean(sro[win,:]))
au=run_hamiltonian_audit(res; verbose=false)
Emech=total_mechanical(au.energy[end])
@printf("\nENERGY/MOMENTUM AUDIT: closure |err|=%.3e J (%.2e of E_mech=%.0fJ); 2nd-law violations=%d/%d; max|P_gyro|=%.2e W\n",
        maximum(abs.(au.closure_error_J)), maximum(abs.(au.closure_error_J))/Emech, Emech,
        count(au.second_law_violated), nt, maximum(abs.(au.P_gyroscopic)))
@printf("max|power residual|=%.3e W\n", maximum(abs.(au.power_residual)))
