# Apples-to-apples: slip-derived quantities at the DEVELOPED dynamic state
# (OpenBEARD transient steady window) vs ADORE-full step 100.
ENV["OPENTBEAD_IR_CONSTRAIN"] = "1"
include("adore_case.jl")
using ComponentArrays, Printf, Statistics
OpenTBEAD.refresh_runtime_flags!()

# ---- ADORE-full step100 per-ball (balls span all azimuths at this instant) ----
AD_maxslip_o = [2.209,2.025,1.956,1.826,2.204,2.372,2.543,2.560,2.414,2.194,1.952,1.669,1.562,1.895,2.089,2.232,2.318,2.312]
AD_maxslip_i = [3.710,3.678,4.636,4.757,4.270,4.282,4.459,4.327,4.883,5.433,5.129,5.083,5.686,4.197,4.307,4.373,4.113,3.560]
AD_trac_o = [7.388e-3,6.807e-3,7.720e-3,6.229e-3,8.656e-3,8.420e-3,9.030e-3,8.994e-3,8.331e-3,7.391e-3,6.421e-3,5.269e-3,4.703e-3,6.059e-3,6.712e-3,7.187e-3,7.517e-3,7.612e-3]
AD_trac_i = [9.297e-3,9.729e-3,1.255e-2,1.322e-2,1.120e-2,1.127e-2,1.257e-2,1.091e-2,1.154e-2,1.223e-2,1.127e-2,1.084e-2,1.160e-2,8.701e-3,8.947e-3,9.220e-3,8.879e-3,7.880e-3]
AD_film_o = [5.214,5.186,5.165,5.105,5.133,5.089,5.087,5.105,5.141,5.181,5.204,5.232,5.265,5.261,5.279,5.288,5.278,5.249].*1e-7
AD_film_i = [5.477,5.363,5.133,5.038,5.110,5.065,5.054,5.148,5.298,5.304,5.450,5.552,5.551,5.813,5.803,5.761,5.735,5.695].*1e-7
AD_loss_o = [16.20,14.57,20.85,16.29,24.22,24.06,27.47,26.98,22.64,17.32,13.02,9.961,9.047,10.67,12.73,14.88,16.60,17.09]
AD_loss_i = [11.72,15.84,27.02,33.45,31.65,34.90,35.33,30.16,23.16,19.70,14.06,10.92,12.49,5.363,5.347,5.909,6.055,7.292]
rng(v)=(minimum(v),maximum(v))

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac(); cage=adore_cage()
res = run_simulation(geom, mat, lub, trac, cage, adore_config(t_end=1.5e-3))
nt=length(res.t); Z=geom.n_balls; s=res.scales; p=res.params
k0=max(1,round(Int,0.7nt)); win=k0:nt

# collect (frame,ball) values over the steady window
tco=Float64[]; tci=Float64[]; ho=Float64[]; hi=Float64[]; flo=Float64[]; fli=Float64[]; mso=Float64[]; msi=Float64[]
for k in win
    u=ComponentArray(res.u[k,:],res.ca_axes...); ts=nondim_time(s,res.t[k]); ctx=OpenTBEAD.build_kinematic_context(u,p,ts)
    for j in 1:Z
        bp=u.ball[j].pos;bv=u.ball[j].vel
        r=OpenTBEAD.compute_ball_tehd_kinematics(ctx,bp,bv,OpenTBEAD.ball_omega(u,j,Z),j)
        push!(tco, abs(r.F_trac_o_dim)/max(r.Q_o_dim,1e-9)); push!(tci, abs(r.F_trac_i_dim)/max(r.Q_i_dim,1e-9))
        push!(ho, r.H_slide_o_dim+r.H_spin_o_dim); push!(hi, r.H_slide_i_dim+r.H_spin_i_dim)
        push!(flo, r.h_film_o_dim); push!(fli, r.h_film_i_dim)
        # max slip ~ spin slip at contact edge + rolling slip
        push!(mso, abs(r.omega_spin_o_dim)*r.a_o_dim + abs(r.u_roll_o_dim))
        push!(msi, abs(r.omega_spin_i_dim)*r.a_i_dim + abs(r.u_roll_i_dim))
    end
end

println("="^86)
@printf("%-26s | %-22s | %-22s\n","slip-derived qty (developed)","OpenBEARD steady [min,max]","ADORE step100 [min,max]")
println("="^86)
@printf("%-26s | [%6.4f, %6.4f]     | [%6.4f, %6.4f]\n","Traction coeff outer", rng(tco)..., rng(AD_trac_o)...)
@printf("%-26s | [%6.4f, %6.4f]     | [%6.4f, %6.4f]\n","Traction coeff inner", rng(tci)..., rng(AD_trac_i)...)
@printf("%-26s | [%6.1f, %6.1f]       | [%6.1f, %6.1f]\n","Contact heat outer [W]", rng(ho)..., rng(AD_loss_o)...)
@printf("%-26s | [%6.1f, %6.1f]       | [%6.1f, %6.1f]\n","Contact heat inner [W]", rng(hi)..., rng(AD_loss_i)...)
@printf("%-26s | [%6.0f, %6.0f]       | [%6.0f, %6.0f]\n","Lubricant film outer [nm]", (rng(flo).*1e9)..., (rng(AD_film_o).*1e9)...)
@printf("%-26s | [%6.0f, %6.0f]       | [%6.0f, %6.0f]\n","Lubricant film inner [nm]", (rng(fli).*1e9)..., (rng(AD_film_i).*1e9)...)
@printf("%-26s | [%6.2f, %6.2f]       | [%6.2f, %6.2f]\n","Max slip velocity outer [m/s]", rng(mso)..., rng(AD_maxslip_o)...)
@printf("%-26s | [%6.2f, %6.2f]       | [%6.2f, %6.2f]\n","Max slip velocity inner [m/s]", rng(msi)..., rng(AD_maxslip_i)...)
println("="^86)
@printf("OpenBEARD total contact loss (sum, steady mean) = %.0f W ; ADORE step100 contact-loss sum = %.0f W\n",
        (mean(ho)+mean(hi))*Z, sum(AD_loss_o)+sum(AD_loss_i))
