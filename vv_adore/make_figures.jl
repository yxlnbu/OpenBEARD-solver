# =====================================================================
# vv_adore/make_figures.jl
# Generates the two manuscript figures (vector PDF) into paper/figures/:
#   fig_speed_sweep.pdf   — contact angle vs azimuth + race-control split,
#                           OpenBEARD (lines) vs ADORE (markers), 3 speeds.
#   fig_spinroll_mode0.pdf — ball spin/roll evolution over 13 ms,
#                           OpenBEARD vs ADORE mode 0 (full dynamics).
# Run:  julia --project=. vv_adore/make_figures.jl
# (Fig. 2 runs a 13 ms transient — a few minutes.)
# =====================================================================
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
ENV["GKSwstype"] = "100"   # headless GR (no display window)
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
using Plots
OpenTBEAD.refresh_runtime_flags!()
gr()
default(fontfamily="Computer Modern", framestyle=:box, grid=true, gridalpha=0.25,
        guidefontsize=11, tickfontsize=9, legendfontsize=8, titlefontsize=11,
        linewidth=2, markersize=4, size=(900,330), dpi=300)

const FIGDIR = joinpath(@__DIR__, "..", "paper", "figures")
mkpath(FIGDIR)
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage(); Z=geom.n_balls
psi = collect(0:Z-1) .* (360/Z)
mir(v)=vcat(v, reverse(v[2:9]))

# ====================== FIGURE 1: speed sweep ========================
println("Figure 1: quasi-static speed sweep ...")
AOref=Dict(20000=>mir([8.390,8.253,7.858,7.254,6.521,5.751,5.042,4.475,4.111,3.985]),
           10000=>mir([17.110,16.990,16.630,16.060,15.310,14.470,13.670,13.020,12.600,12.450]),
            1909=>mir([23.37,23.37,23.37,23.36,23.35,23.33,23.29,23.25,23.21,23.20]))
AIref=Dict(20000=>mir([27.46,27.54,27.79,28.17,28.63,29.11,29.55,29.91,30.14,30.22]),
           10000=>mir([25.710,25.780,26.000,26.340,26.790,27.290,27.760,28.150,28.400,28.480]),
            1909=>mir([23.77,23.78,23.80,23.83,23.88,23.93,23.99,24.04,24.08,24.09]))

plots1=[]
for n in (1909,10000,20000)
    qs=solve_quasi_static(geom,mat; F_a=4500.0,F_rz=2000.0,n_rpm=Float64(n),
        rc_assumption=:outer,gyro_factor=0.0,centrifugal_expansion=true,
        fit_inner=50e-6,fit_bore_diameter=0.10)
    p=plot(title="$(n) rpm", xlabel="ball azimuth (deg)",
           ylabel = n==1909 ? "contact angle (deg)" : "", legend = n==20000 ? :right : false,
           xticks=0:90:360, xlim=(-5,365))
    plot!(p, psi, qs.alpha_inner, c=:crimson, label="OpenBEARD, inner")
    plot!(p, psi, qs.alpha_outer, c=:royalblue, label="OpenBEARD, outer")
    scatter!(p, psi, AIref[n], c=:crimson, m=:circle, msw=0, label="ADORE, inner")
    scatter!(p, psi, AOref[n], c=:royalblue, m=:diamond, msw=0, label="ADORE, outer")
    push!(plots1,p)
end
fig1=plot(plots1..., layout=(1,3), size=(1050,330), left_margin=4Plots.mm, bottom_margin=5Plots.mm)
savefig(fig1, joinpath(FIGDIR,"fig_speed_sweep.pdf"))
println("  saved paper/figures/fig_speed_sweep.pdf")

# ====================== FIGURE 2: spin/roll vs ADORE mode 0 ===========
println("Figure 2: 13 ms transient spin/roll (a few minutes) ...")
t_end=13.0e-3
res=run_simulation(geom,mat,lub,trac,cage,adore_config(t_end=t_end,n_out=260))
nt=length(res.t); s=res.scales; p=res.params
ti=Float64[]; si_lo=Float64[]; si_hi=Float64[]; so_lo=Float64[]; so_hi=Float64[]
for k in 1:nt
    u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    sri=Float64[]; sro=Float64[]
    for j in 1:Z
        b=u.ball[j].pos; v=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,b,v,OpenTBEAD.ball_omega(u,j,Z),j)
        wx=v.omega_x*s.W;wy=v.omega_y*s.W;wz=v.omega_z*s.W; sθ,cθ=sincos(b.theta); wr=wz*cθ-wy*sθ
        push!(sri,(wx*sin(r.alpha_i)+wr*cos(r.alpha_i))/(wx*cos(r.alpha_i)-wr*sin(r.alpha_i)))
        push!(sro,(wx*sin(r.alpha_o)+wr*cos(r.alpha_o))/(wx*cos(r.alpha_o)-wr*sin(r.alpha_o)))
    end
    push!(ti,res.t[k]*1e3); push!(si_lo,minimum(sri)); push!(si_hi,maximum(sri))
    push!(so_lo,minimum(sro)); push!(so_hi,maximum(sro))
end
si_m=(si_lo.+si_hi)./2; so_m=(so_lo.+so_hi)./2

# ADORE mode 0 (full dynamics), envelopes at the 11 printed snapshots (0..13 ms)
ad_t = range(0,13.04,length=11)
ad_si_lo=[0.384,0.396,0.414,0.436,0.421,0.404,0.404,0.416,0.422,0.414,0.409]
ad_si_hi=[0.512,0.499,0.478,0.455,0.467,0.482,0.485,0.472,0.462,0.468,0.472]
ad_so_lo=[0.0,-0.043,-0.061,-0.076,-0.052,-0.031,-0.033,-0.046,-0.055,-0.044,-0.039]
ad_so_hi=[0.0,0.042,0.061,0.060,0.045,0.025,0.024,0.037,0.040,0.033,0.026]
ad_si_m=(ad_si_lo.+ad_si_hi)./2; ad_so_m=(ad_so_lo.+ad_so_hi)./2

pin=plot(title="inner contact", xlabel="time (ms)", ylabel="spin/roll ratio",
         legend=:topright, xlim=(0,13), ylim=(0.30,0.70))
plot!(pin, ti, si_hi, fillrange=si_lo, c=:royalblue, fα=0.15, lw=0, label="")
plot!(pin, ti, si_m, c=:royalblue, label="OpenBEARD (full dyn.)")
plot!(pin, ad_t, ad_si_hi, fillrange=ad_si_lo, c=:crimson, fα=0.12, lw=0, label="")
plot!(pin, ad_t, ad_si_m, c=:crimson, ls=:dash, m=:circle, msw=0, label="ADORE mode 0")

pout=plot(title="outer contact", xlabel="time (ms)", ylabel="spin/roll ratio",
          legend=false, xlim=(0,13), ylim=(-0.12,0.20))
hline!(pout,[0.0], c=:gray, ls=:dot, lw=1, label="")
plot!(pout, ti, so_hi, fillrange=so_lo, c=:royalblue, fα=0.15, lw=0, label="")
plot!(pout, ti, so_m, c=:royalblue, label="OpenBEARD")
plot!(pout, ad_t, ad_so_hi, fillrange=ad_so_lo, c=:crimson, fα=0.12, lw=0, label="")
plot!(pout, ad_t, ad_so_m, c=:crimson, ls=:dash, m=:circle, msw=0, label="ADORE mode 0")

fig2=plot(pin,pout, layout=(1,2), size=(960,360), left_margin=4Plots.mm, bottom_margin=5Plots.mm)
savefig(fig2, joinpath(FIGDIR,"fig_spinroll_mode0.pdf"))
println("  saved paper/figures/fig_spinroll_mode0.pdf")
println("Done. OB steady inner s/r = $(round(mean(si_m[end-20:end]),digits=3)) (ADORE ~0.44)")
