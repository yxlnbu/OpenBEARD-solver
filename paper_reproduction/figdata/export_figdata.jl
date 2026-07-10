# =====================================================================
# paper/figdata/export_figdata.jl
# Exports all figure data (Figs 3-10) to CSV for the Origin/Python plotting
# pipeline (make_origin_figures.py). Run from the project root:
#   julia --project=. paper/figdata/export_figdata.jl
# Figs 8 & 10 run a 13 ms transient; the whole export takes a few minutes.
# =====================================================================
ENV["GKSwstype"]="100"
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()
const OUT = @__DIR__
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage(); Z=geom.n_balls
psi = collect(0:Z-1).*(360/Z)
mir(v)=vcat(v, reverse(v[2:9]))

writecsv(name, header, cols) = open(joinpath(OUT,name),"w") do io
    println(io, header)
    n=length(cols[1])
    for i in 1:n
        println(io, join((c isa AbstractVector ? c[i] : c for c in cols), ","))
    end
end

# ---- ADORE step0 references (balls 1-10 mirrored to 18) ----
ADO=Dict(20000=>mir([8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985]),
         10000=>mir([17.110,16.990,16.630,16.060,15.310,14.470,13.670,13.020,12.600,12.450]),
          1909=>mir([23.37,23.37,23.37,23.36,23.35,23.33,23.29,23.25,23.21,23.20]))
ADI=Dict(20000=>mir([27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22]),
         10000=>mir([25.710,25.780,26.000,26.340,26.790,27.290,27.760,28.150,28.400,28.480]),
          1909=>mir([23.77,23.78,23.80,23.83,23.88,23.93,23.99,24.04,24.08,24.09]))
ADQO=Dict(20000=>mir([2502.,2485,2439,2375,2308,2247,2199,2165,2145,2139]),
          10000=>mir([1226.,1203,1142,1057,968,889,829,788,764,756]),
           1909=>mir([882.,865,819,749,666,581,506,447,410,397]))
ADQI=Dict(20000=>mir([791.6,771.3,715.1,635.4,547.1,462.9,391.8,338.7,306.2,295.3]),
          10000=>mir([831.,808,746,659,567,485,421,376,350,342]),
           1909=>mir([868.,851,805,735,652,568,492,433,396,384]))
AD_FC=Dict(20000=>1825.,10000=>430.,1909=>15.2); AD_CAGE=Dict(20000=>0.4577,10000=>0.4447,1909=>0.4374)

qsrun(n;fit=50e-6)=solve_quasi_static(geom,mat;F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
    rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,fit_inner=fit,fit_bore_diameter=0.10)

# ============ Figs 3 & 4: contact angle / load vs azimuth, 3 speeds ============
println("export QS sweep (figs 3,4,5,7) ...")
spd=Int[]; az=Float64[]; oai=Float64[]; oao=Float64[]; oqi=Float64[]; oqo=Float64[]
aai=Float64[]; aao=Float64[]; aqi=Float64[]; aqo=Float64[]
for n in (1909,10000,20000)
    qs=qsrun(n)
    for j in 1:Z
        push!(spd,n); push!(az,psi[j])
        push!(oai,qs.alpha_inner[j]); push!(oao,qs.alpha_outer[j])
        push!(oqi,qs.Q_inner[j]); push!(oqo,qs.Q_outer[j])
        push!(aai,ADI[n][j]); push!(aao,ADO[n][j]); push!(aqi,ADQI[n][j]); push!(aqo,ADQO[n][j])
    end
end
writecsv("fig34_qs_azimuth.csv","rpm,azimuth_deg,OB_ai,OB_ao,OB_qi,OB_qo,AD_ai,AD_ao,AD_qi,AD_qo",
    (spd,az,oai,oao,oqi,oqo,aai,aao,aqi,aqo))

# ============ Fig 5: split & centrifugal force vs speed ============
sp=Float64[]; obsplit=Float64[]; adsplit=Float64[]; obfc=Float64[]; adfc=Float64[]; obcage=Float64[]; adcage=Float64[]
for n in (1909,10000,20000)
    qs=qsrun(n)
    push!(sp,n); push!(obsplit,mean(qs.alpha_inner)-mean(qs.alpha_outer)); push!(adsplit,mean(ADI[n])-mean(ADO[n]))
    push!(obfc,mean(qs.F_c)); push!(adfc,AD_FC[n])
    push!(obcage,mean(qs.omega_m)/(n/60*2π)); push!(adcage,AD_CAGE[n])
end
writecsv("fig5_split_speed.csv","rpm,OB_split,AD_split,OB_Fc,AD_Fc,OB_cage,AD_cage",
    (sp,obsplit,adsplit,obfc,adfc,obcage,adcage))

# ============ Fig 6: parity (per-ball OB vs ADORE at 20k) ============
println("export parity (fig 6) ...")
qs=qsrun(20000)
qty=String[]; obv=Float64[]; adv=Float64[]
for j in 1:Z
    push!(qty,"alpha_i"); push!(obv,qs.alpha_inner[j]); push!(adv,ADI[20000][j])
    push!(qty,"alpha_o"); push!(obv,qs.alpha_outer[j]); push!(adv,ADO[20000][j])
    push!(qty,"Q_i");     push!(obv,qs.Q_inner[j]);     push!(adv,ADQI[20000][j])
    push!(qty,"Q_o");     push!(obv,qs.Q_outer[j]);     push!(adv,ADQO[20000][j])
end
writecsv("fig6_parity.csv","quantity,OB,ADORE",(qty,obv,adv))

# ============ Fig 7: press-fit recovery and high-speed relief ============
# Three speeds span the relief: at 1909 rpm the fit dominates the clearance; by
# 10000 rpm centrifugal ring growth begins to overtake it; by 20000 rpm the fit
# and fit-free curves merge (the spinning ring has grown off the shaft).
println("export press-fit (fig 7) ...")
sp7=Int[]; az7=Float64[]; nofit=Float64[]; withfit=Float64[]; ad7=Float64[]
for n in (1909,10000,20000)
    q0=qsrun(n;fit=0.0); q1=qsrun(n;fit=50e-6)
    for j in 1:Z
        push!(sp7,n); push!(az7,psi[j]); push!(nofit,q0.alpha_inner[j]); push!(withfit,q1.alpha_inner[j]); push!(ad7,ADI[n][j])
    end
end
writecsv("fig7_pressfit.csv","rpm,azimuth_deg,OB_nofit_ai,OB_fit_ai,AD_ai",(sp7,az7,nofit,withfit,ad7))

# ---- Fig 7b: press-fit angle offset vs speed (the relief curve) ----
# Azimuth-mean inner-angle gap between fit-free and fitted assemblies. It decays
# from the low-speed fit offset toward zero as centrifugal ring growth (omega^2)
# overtakes the fixed interference through the smooth-max blend: the fit is relieved.
println("export press-fit relief vs speed (fig 7b) ...")
spR=Float64[]; gapR=Float64[]
for n in vcat([1909.0], collect(3000.0:1000.0:20000.0))
    q0=qsrun(n;fit=0.0); q1=qsrun(n;fit=50e-6)
    push!(spR,n); push!(gapR, mean(q0.alpha_inner)-mean(q1.alpha_inner))
end
writecsv("fig7b_relief.csv","rpm,gap_deg",(spR,gapR))

# ============ Fig 9: free vs constrained inner ring (BC) ============
println("export BC free vs constrained (fig 9) ...")
function bc_series(constrained)
    ENV["OPENTBEAD_IR_CONSTRAIN"]= constrained ? "1" : "0"; OpenTBEAD.refresh_runtime_flags!()
    res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=1.5e-3,n_out=150))
    nt=length(res.t); ir=extract_ir_data(res); fo=extract_all_balls_field_data(res); ai=rad2deg.(fo.alpha_i)
    t=res.t.*1e3; tilt=zeros(nt); rad=zeros(nt); alo=zeros(nt); ahi=zeros(nt)
    for k in 1:nt
        u=ComponentArray(res.u[k,:],res.ca_axes...)
        tilt[k]=hypot(u.ir.pos.vgam_y,u.ir.pos.vgam_z)*1e6; rad[k]=hypot(ir.y[k],ir.z[k])*1e6
        alo[k]=minimum(ai[k,:]); ahi[k]=maximum(ai[k,:])
    end
    (t,tilt,rad,alo,ahi)
end
tf,tiltf,radf,alof,ahif = bc_series(false)
tc,tiltc,radc,aloc,ahic = bc_series(true)
writecsv("fig9_bc.csv","t_ms,tilt_free_urad,rad_free_um,ai_lo_free,ai_hi_free,tilt_con_urad,rad_con_um,ai_lo_con,ai_hi_con",
    (tf,tiltf,radf,alof,ahif,tiltc,radc,aloc,ahic))

# ============ Figs 8 & 10: 13 ms constrained transient (audit + spin/roll) ====
println("export 13 ms transient (figs 8,10) — a few minutes ...")
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"; OpenTBEAD.refresh_runtime_flags!()
res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=13.0e-3,n_out=260))
nt=length(res.t); s=res.scales; p=res.params
# Fig 10 spin/roll envelope
t10=res.t.*1e3; si_lo=zeros(nt);si_hi=zeros(nt);so_lo=zeros(nt);so_hi=zeros(nt)
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    sri=Float64[];sro=Float64[]
    for j in 1:Z
        b=u.ball[j].pos;v=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
        wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W;sθ,cθ=sincos(b.theta);wr=wz*cθ-wy*sθ
        push!(sri,(wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
        push!(sro,(wx*sin(r.alpha_o)+wr*cos(r.alpha_o))/(wx*cos(r.alpha_o)-wr*sin(r.alpha_o)))
    end
    si_lo[k]=minimum(sri);si_hi[k]=maximum(sri);so_lo[k]=minimum(sro);so_hi[k]=maximum(sro)
end
writecsv("fig10_spinroll.csv","t_ms,OB_si_lo,OB_si_hi,OB_so_lo,OB_so_hi",(t10,si_lo,si_hi,so_lo,so_hi))

# Fig 8 energy audit time series
ec=extract_energy_closure(res); mp=extract_metriplectic(res)
writecsv("fig8_energy.csv","t_ms,closure_pct,E_kin_J,V_hertz_J,P_traction_W,P_drag_W,P_spin_W,P_churn_W",
    (ec.t.*1e3, ec.closure_error_pct, ec.E_kin, ec.V_hertz, mp.P_traction, mp.P_drag, mp.P_spin, mp.P_churning))

println("\nAll CSVs written to paper/figdata/. Files:")
foreach(f->println("  ",f), filter(f->endswith(f,".csv"), readdir(OUT)))
