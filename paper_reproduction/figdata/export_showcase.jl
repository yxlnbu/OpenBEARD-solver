# Capability-showcase data for the Discussion section:
#  (D1) TEHD traction curve, Hamrock--Dowson film;
#  (D2) AD-vs-finite-difference Jacobian parity, cage whirl orbit.
#   julia --project=. paper/figdata/export_showcase.jl
ENV["GKSwstype"]="100"
include(joinpath(@__DIR__, "..", "..", "vv_adore", "adore_case.jl"))
using ForwardDiff, ComponentArrays, Statistics, Printf
OpenTBEAD.refresh_runtime_flags!()
const OUT = @__DIR__
geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
Ep = mat.E/(1-mat.nu^2)
wcsv(name,header,cols)=open(joinpath(OUT,name),"w") do io
    println(io,header); for i in 1:length(cols[1]); println(io, join((c[i] for c in cols), ",")); end
end

# ---- (D1a) TEHD traction: isothermal vs flash-thermal at 3 entrainment speeds ----
println("traction ...")
A,B,C,D = trac.A,trac.B,trac.C,trac.D; Lam=lub.Lambda_LSS; bt=lub.beta_temp; eff=mat.effusivity
Pm=1.6e9; bhz=1.8e-4
kappa(u,P,U)=OpenTBEAD.tehd_traction_coefficient(u, P, bhz, U, A,B,C,D, Lam, bt, eff)
us = collect(range(0.0, 2.5, length=120))
wcsv("show_traction.csv","u_slip,k_iso,k_U20,k_U50,k_U80",
     (us, [kappa(u,0.0,50.0) for u in us], [kappa(u,Pm,20.0) for u in us],
          [kappa(u,Pm,50.0) for u in us], [kappa(u,Pm,80.0) for u in us]))

# ---- (D1b) Hamrock--Dowson central & minimum film vs entrainment speed ----
println("film ...")
Q=500.0; Reff=6.0e-3; ke=8.0
hc(U)=OpenTBEAD.film_thickness_hd(U,Q,Ep,Reff,ke,lub.mu_0,lub.alpha_pv,lub.K_th,lub.beta_temp)
hm(U)=OpenTBEAD.film_thickness_hd_min(U,Q,Ep,Reff,ke,lub.mu_0,lub.alpha_pv,lub.K_th,lub.beta_temp)
Us = collect(range(5.0, 80.0, length=80))
wcsv("show_film.csv","U,hc_nm,hmin_nm",(Us, [hc(U)*1e9 for U in Us], [hm(U)*1e9 for U in Us]))

# ---- (D2a) AD vs finite-difference Jacobian of the full transient RHS ----
# Evaluate at a "warm" state a fraction into the transient: at the exact initial
# condition several relative velocities/slips are identically zero, i.e. sit on
# non-smooth points where BOTH AD and central differences are undefined.
println("AD Jacobian (274 DOF) ...")
res = run_simulation(geom,mat,lub,trac,cage, adore_config(t_end=2e-4, n_out=5))
pt=(res.params,res.ca_axes); u0=collect(res.u[end,:]); n=length(u0)
myrhs!(du,u)=(OpenTBEAD.ode_rhs!(ComponentArray(du,pt[2]),ComponentArray(u,pt[2]),pt,0.0); nothing)
JAD=ForwardDiff.jacobian(myrhs!, zeros(n), u0)
JFD=fill(NaN,n,n); h=1e-6
for j in 1:n
    up=copy(u0); um=copy(u0); s=max(abs(u0[j]),1.0)*h; up[j]+=s; um[j]-=s
    dp=zeros(n); dm=zeros(n); myrhs!(dp,up); myrhs!(dm,um)
    col=(dp.-dm)./(2s)
    all(isfinite,col) && (JFD[:,j]=col)
end
ad=Float64[]; fd=Float64[]
for j in 1:n, i in 1:n
    (isfinite(JFD[i,j]) && isfinite(JAD[i,j]) && abs(JFD[i,j])>1e-4) || continue
    push!(ad,JAD[i,j]); push!(fd,JFD[i,j])
end
relerr = maximum(abs.(ad.-fd)./(abs.(fd).+1e-12))
@printf("  n=%d  nnz(JAD)=%d  compared %d finite entries  max rel.err=%.2e\n",
        n, count(!iszero,JAD), length(ad), relerr)
# subsample for the parity plot
idx = unique(round.(Int, range(1, length(ad), length=min(700,length(ad)))))
wcsv("show_adfd.csv","FD,AD",(fd[idx], ad[idx]))
# sparsity pattern (row, col of nonzeros)
ri=Int[]; ci=Int[]
for j in 1:n, i in 1:n; iszero(JAD[i,j]) || (push!(ri,i); push!(ci,j)); end
wcsv("show_jac_spy.csv","col,row",(ci, ri))   # row plotted on y, col on x
open(joinpath(OUT,"show_jac_stats.txt"),"w") do io
    @printf(io,"n=%d nnz=%d relerr=%.2e\n", n, count(!iszero,JAD), relerr); end

# ---- (D2b) cage whirl orbit (radial y--z trajectory) ----
println("cage orbit ...")
ENV["OPENTBEAD_IR_CONSTRAIN"]="1"; OpenTBEAD.refresh_runtime_flags!()
rc = run_simulation(geom,mat,lub,trac,cage, adore_config(t_end=8e-3, n_out=400))
sL = rc.scales.L; nt=length(rc.t)
cy=Float64[]; cz=Float64[]; tm=Float64[]
for k in 1:nt
    u=ComponentArray(rc.u[k,:], rc.ca_axes...)
    push!(cy, u.cage.pos.y*sL*1e6); push!(cz, u.cage.pos.z*sL*1e6); push!(tm, rc.t[k]*1e3)
end
wcsv("show_cage_orbit.csv","t_ms,y_um,z_um",(tm,cy,cz))
@printf("  cage orbit: y in [%.2f,%.2f] um, z in [%.2f,%.2f] um over %.0f ms\n",
        minimum(cy),maximum(cy),minimum(cz),maximum(cz), tm[end])
println("DONE — CSVs in paper/figdata/")
