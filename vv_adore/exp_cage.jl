include("adore_case.jl")
using ComponentArrays, Printf, Statistics

geom=adore_geom(); mat=adore_mat(); lub=adore_lub(); trac=adore_trac()
to_rpm = 30/pi

function run_case(label, cage; t_end=1.5e-3)
    config = adore_config(t_end=t_end)
    res = run_simulation(geom, mat, lub, trac, cage, config)
    nt = length(res.t)
    ir = extract_ir_data(res); cg = extract_cage_data(res)
    fo = extract_all_balls_field_data(res)
    ai = rad2deg.(fo.alpha_i); Qi=fo.Q_i; Qo=fo.Q_o
    println("\n######## $label  m_cage=$(round(cage.cage_mass,digits=3))kg  (retcode=$(res.retcode)) ########")
    @printf("%6s | IRx_um IRrad_um IRtilt_ur | cageWhirl_um cage_rpm | Qi_max Qo_max | ai_env(loaded-incl)\n","t[ms]")
    for frac in (0.0,0.25,0.5,0.75,1.0)
        k = max(1, round(Int, frac*(nt-1))+1)
        u = ComponentArray(res.u[k,:], res.ca_axes...)
        tilt = hypot(u.ir.pos.vgam_y, u.ir.pos.vgam_z)*1e6
        cgw = hypot(cg.x[k],cg.y[k],cg.z[k])*1e6
        @printf("%6.3f | %6.1f %7.1f %9.1f | %11.1f %8.0f | %6.0f %6.0f | %5.1f-%5.1f\n",
            res.t[k]*1e3, ir.x[k]*1e6, hypot(ir.y[k],ir.z[k])*1e6, tilt,
            cgw, cg.胃虈[k]*to_rpm, maximum(Qi[k,:]), maximum(Qo[k,:]),
            minimum(ai[k,:]), maximum(ai[k,:]))
    end
    return res
end

run_case("DEFAULT cage", default_cage())
run_case("ADORE cage", adore_cage())
println("\nADORE: IRrad~10um IRtilt~0 (constrained); ai 27.5-30.2; Qi_max~796 Qo_max~2550")
