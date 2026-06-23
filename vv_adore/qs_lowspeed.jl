# Low-speed (1909 rpm) degenerate-consistency check vs fresh ADORE eval reference.
include("adore_case.jl")
using Printf, Statistics

# ADORE eval low-speed step0 (1909 rpm), per ball 1..18
const AO = [23.37,23.37,23.37,23.36,23.35,23.33,23.29,23.25,23.21,23.20,23.21,23.25,23.29,23.33,23.35,23.36,23.37,23.37]
const AI = [23.77,23.78,23.80,23.83,23.88,23.93,23.99,24.04,24.08,24.09,24.08,24.04,23.99,23.93,23.88,23.83,23.80,23.78]
const QO = [882.,865.,819.,749.,666.,581.,506.,447.,410.,397.,410.,447.,506.,581.,666.,749.,819.,865.]
const QI = [868.,851.,805.,735.,652.,568.,492.,433.,396.,384.,396.,433.,492.,568.,652.,735.,805.,851.]
const FC = fill(15.17,18)
const ORB = fill(835.0,18)

geom=adore_geom(); mat=adore_mat()
n_rpm=1909.0; omega_ir=n_rpm/60*2π
qs = solve_quasi_static(geom, mat; F_a=4500.0, F_rz=2000.0, n_rpm=n_rpm,
        rc_assumption=:outer, gyro_factor=0.0, centrifugal_expansion=true)
orb = qs.omega_m .* 60 ./ (2π)
pct(a,b)=100*(a-b)/abs(b); rms(a,b)=sqrt(mean(pct.(a,b).^2))

println("=== LOW-SPEED 1909 rpm: OpenBEARD QS vs ADORE eval step0 ===")
@printf("converged=%s  race=%s\n", qs.converged, qs.race_control)
@printf("%-3s | %14s | %14s | %14s | %14s | %12s\n","RE","alpha_o OB/AD","alpha_i OB/AD","Q_o OB/AD","Q_i OB/AD","F_c OB/AD")
for j in 1:18
    @printf("%-3d | %6.3f/%6.3f | %6.3f/%6.3f | %6.0f/%6.0f | %6.0f/%6.0f | %5.1f/%5.1f\n",
        j, qs.alpha_outer[j],AO[j], qs.alpha_inner[j],AI[j], qs.Q_outer[j],QO[j], qs.Q_inner[j],QI[j], qs.F_c[j],FC[j])
end
@printf("\n--- Envelopes (OB vs ADORE) ---\n")
@printf("alpha_o OB[%.2f,%.2f] AD[23.20,23.37]   alpha_i OB[%.2f,%.2f] AD[23.77,24.09]\n",
        minimum(qs.alpha_outer),maximum(qs.alpha_outer), minimum(qs.alpha_inner),maximum(qs.alpha_inner))
@printf("Q_o OB[%.0f,%.0f] AD[397,882]   Q_i OB[%.0f,%.0f] AD[384,868]\n",
        minimum(qs.Q_outer),maximum(qs.Q_outer), minimum(qs.Q_inner),maximum(qs.Q_inner))
@printf("F_c OB[%.1f,%.1f] AD~15.2   orbital OB %.0f AD 835  cage ratio OB %.4f AD %.4f\n",
        minimum(qs.F_c),maximum(qs.F_c), mean(orb), mean(qs.omega_m)/omega_ir, 835/1909)
@printf("\n--- RMS%% deviation ---\n")
@printf("alpha_o %.2f%%  alpha_i %.2f%%  Q_o %.2f%%  Q_i %.2f%%  F_c %.1f%%  orb %.2f%%\n",
        rms(qs.alpha_outer,AO),rms(qs.alpha_inner,AI),rms(qs.Q_outer,QO),rms(qs.Q_inner,QI),rms(qs.F_c,FC),rms(orb,ORB))
@printf("\nDEGENERATE CHECK: inner-outer angle split OB %.2f deg, AD %.2f deg (high-speed was ~22 deg)\n",
        mean(qs.alpha_inner)-mean(qs.alpha_outer), mean(AI)-mean(AO))
