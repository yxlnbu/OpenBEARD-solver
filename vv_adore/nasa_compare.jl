include(joinpath(@__DIR__,"nasa_case.jl"))
using Statistics, Printf
qs=nasa_qs(); kr(x)=x*60/(2pi)/1000; m=mean
ai=deg2rad(m(qs.alpha_inner)); ao=deg2rad(m(qs.alpha_outer)); bpub=180-m(qs.beta); b=deg2rad(bpub)
sr(a)=abs(tan(deg2rad(a)+b))                         # spin/roll = tan(alpha+beta) (axial-frame proj.)
rows=[("Outer contact load (kN)", m(qs.Q_outer)/1e3, 7.257),
      ("Inner contact load (kN)", m(qs.Q_inner)/1e3, 3.525),
      ("Outer contact angle (deg)", m(qs.alpha_outer), 11.79),
      ("Inner contact angle (deg)", m(qs.alpha_inner), 24.87),
      ("Centrifugal force (kN)", m(qs.F_c)/1e3, 3.906),
      ("Outer contact stress (GPa)", m(qs.sigma_max_outer)/1e9, 1.922),
      ("Inner contact stress (GPa)", m(qs.sigma_max_inner)/1e9, 1.951),
      ("Ball ang. velocity (krpm)", kr(m(abs.(qs.omega_R))), 94.63),
      ("Spin-axis orientation (deg)", bpub, 169.59),
      ("Ball orbital vel. (krpm)", kr(m(qs.omega_m)), 11.14),
      ("Outer spin-roll ratio", sr(m(qs.alpha_outer)), 0.0),
      ("Inner spin-roll ratio", sr(m(qs.alpha_inner)), 0.2827)]
@printf("%-28s %10s %10s %7s\n","Quantity","OpenBEARD","Gupta","dev")
open(joinpath(@__DIR__,"..","paper","figdata","nasa_compare.csv"),"w") do io
  println(io,"quantity,OB,Gupta")
  for (n,o,g) in rows
    @printf("%-28s %10.3f %10.3f %6.1f%%\n",n,o,g, g==0 ? 0.0 : 100*abs(o-g)/abs(g))
    println(io, "$n,$o,$g")
  end
end
