# =====================================================================
# Config/parser.jl — TOML Configuration Parser for OpenTBEAD
# =====================================================================

using TOML

"""
    load_simulation_config(filepath::String)

Reads a TOML configuration file and constructs the 6 core simulation parameter structs:
`geom`, `mat`, `lub`, `trac`, `cage`, `config`
"""
function load_simulation_config(filepath::String)
    data = TOML.parsefile(filepath)

    # ── 1. Geometry ──
    if haskey(data, "geometry") && haskey(data["geometry"], "type")
        # Load from external TOML catalog if type is given
        gtype = string(data["geometry"]["type"])
        catalog_path = normpath(joinpath(@__DIR__, "../../inputs/bearings.toml"))
        if !isfile(catalog_path)
            error("Bearing catalog not found at $catalog_path")
        end
        catalogs = TOML.parsefile(catalog_path)
        if !haskey(catalogs, gtype)
            error("Unknown bearing geometry preset '$gtype' not found in catalog")
        end
        bg_cat = catalogs[gtype]["geometry"]
        geom = BearingGeometry(
            d=bg_cat["d"], n_balls=bg_cat["n_balls"],
            f_i=bg_cat["f_i"], f_o=bg_cat["f_o"],
            d_m=bg_cat["d_m"], alpha_0=bg_cat["alpha_0"],
            P_d=get(bg_cat, "P_d", 0.0), rho_ball=get(bg_cat, "rho_ball", 7800.0)
        )
        if haskey(catalogs[gtype], "material")
            mat_cat = catalogs[gtype]["material"]
            mat = MaterialParams(E=mat_cat["E"], nu=mat_cat["nu"])
        else
            mat = MaterialParams(E=2.08e11, nu=0.3)
        end
        # Overwrite specific keys if they are present
        bg_args = Dict{Symbol,Any}()
        for key in fieldnames(BearingGeometry)
            skey = string(key)
            if haskey(data["geometry"], skey)
                bg_args[key] = data["geometry"][skey]
            else
                bg_args[key] = getproperty(geom, key)
            end
        end
        geom = BearingGeometry(bg_args[:d], bg_args[:n_balls], bg_args[:f_i], bg_args[:f_o], bg_args[:d_m], bg_args[:alpha_0], bg_args[:P_d], bg_args[:rho_ball])
    else
        bg = data["geometry"]
        geom = BearingGeometry(
            d=bg["d"],
            n_balls=bg["n_balls"],
            f_i=bg["f_i"],
            f_o=bg["f_o"],
            d_m=bg["d_m"],
            alpha_0=bg["alpha_0"],
            P_d=get(bg, "P_d", 0.0),
            rho_ball=get(bg, "rho_ball", 7800.0)
        )
        mat = MaterialParams(E=2.08e11, nu=0.3)
    end

    # ── 2. Material ──
    if haskey(data, "material")
        dm = data["material"]
        mat = MaterialParams(
            E=get(dm, "E", mat.E),
            nu=get(dm, "nu", mat.nu)
        )
    end

    # ── 3. Lubricant ──
    if haskey(data, "lubricant") && get(data["lubricant"], "type", "") == "mil_l_23699"
        lub = lubricant_mil_l_23699()
    else
        lub_data = get(data, "lubricant", Dict())
        # Default to MIL-L-23699 baseline if not fully specified
        default_lub = lubricant_mil_l_23699()
        lub = LubricantParams(
            mu_0=get(lub_data, "mu_0", default_lub.mu_0),
            alpha_pv=get(lub_data, "alpha_pv", default_lub.alpha_pv),
            beta_temp=get(lub_data, "beta_temp", default_lub.beta_temp),
            Lambda_LSS=get(lub_data, "Lambda_LSS", default_lub.Lambda_LSS),
            T_0=get(lub_data, "T_0", default_lub.T_0),
            K_th=get(lub_data, "K_th", default_lub.K_th),
            rho_lub=get(lub_data, "rho_lub", default_lub.rho_lub),
            c_p=get(lub_data, "c_p", default_lub.c_p),
            sigma_rms=get(lub_data, "sigma_rms", default_lub.sigma_rms),
            mu_boundary=get(lub_data, "mu_boundary", default_lub.mu_boundary),
            tau_0_eyring=get(lub_data, "tau_0_eyring", default_lub.tau_0_eyring)
        )
    end

    # ── 4. Traction ──
    trac_data = get(data, "traction", Dict())
    default_trac = traction_params_default()
    trac = TractionParams(
        kappa_0=get(trac_data, "kappa_0", default_trac.kappa_0),
        kappa_inf=get(trac_data, "kappa_inf", default_trac.kappa_inf),
        kappa_m=get(trac_data, "kappa_m", default_trac.kappa_m),
        u_m=get(trac_data, "u_m", default_trac.u_m)
    )

    # ── 5. Cage ──
    cage_data = get(data, "cage", Dict())
    if get(cage_data, "auto_generate", true)
        cage = cage_from_bearing(geom;
            pocket_clearance_ratio=get(cage_data, "pocket_clearance_ratio", 0.01),
            pilot_clearance_ratio=get(cage_data, "pilot_clearance_ratio", 0.002),
            pilot_is_inner=get(cage_data, "pilot_is_inner", true))
    else
        cage = CageGeometry(
            pocket_radius=cage_data["pocket_radius"],
            pocket_clearance=cage_data["pocket_clearance"],
            n_pockets=cage_data["n_pockets"],
            cage_inner_radius=cage_data["cage_inner_radius"],
            cage_outer_radius=cage_data["cage_outer_radius"],
            pilot_clearance=cage_data["pilot_clearance"],
            pilot_is_inner=get(cage_data, "pilot_is_inner", true),
            cage_mass=cage_data["cage_mass"],
            cage_inertia_xx=cage_data["cage_inertia_xx"],
            cage_inertia_yy=cage_data["cage_inertia_yy"],
            stiffness_pocket=get(cage_data, "stiffness_pocket", 1e8),
            stiffness_pilot=get(cage_data, "stiffness_pilot", 1e9),
            mu_pocket=get(cage_data, "mu_pocket", 0.05),
            mu_pilot=get(cage_data, "mu_pilot", 0.03),
            c_damping=get(cage_data, "c_damping", 50.0)
        )
    end

    # ── 6. Simulation Config ──
    cfg = get(data, "operating_conditions", Dict())

    # Integrator
    int_data = get(data, "integrator", Dict())
    int_defaults = IntegratorConfig(max_steps=10_000_000)
    integrator = IntegratorConfig(
        rtol=get(int_data, "rtol", int_defaults.rtol),
        atol=get(int_data, "atol", int_defaults.atol),
        h_max=get(int_data, "h_max", int_defaults.h_max),
        max_steps=get(int_data, "max_steps", int_defaults.max_steps),
        eps_contact=get(int_data, "eps_contact", int_defaults.eps_contact),
        eps_cage_pocket=get(int_data, "eps_cage_pocket", int_defaults.eps_cage_pocket),
        eps_cage_pilot=get(int_data, "eps_cage_pilot", int_defaults.eps_cage_pilot),
        blockwise_atol=get(int_data, "blockwise_atol", int_defaults.blockwise_atol),
        atol_thermal=get(int_data, "atol_thermal", int_defaults.atol_thermal),
        atol_accum=get(int_data, "atol_accum", int_defaults.atol_accum)
    )

    # Dynamics/Operation
    inner_race_speed = get(cfg, "inner_race_speed_RPM", 0.0) * π / 30
    outer_race_speed = get(cfg, "outer_race_speed_RPM", 0.0) * π / 30

    churn_data = get(data, "churning", Dict())
    churn = ChurningParams(
        rho_oil=get(churn_data, "rho_oil", 860.0),
        rho_air=get(churn_data, "rho_air", 0.6),
        mu_oil=get(churn_data, "mu_oil", 5.0e-3),
        fill_fraction=get(churn_data, "fill_fraction", 0.02),
        cage_web=get(churn_data, "cage_web", 0.5e-3),
        drag_multiplier=get(churn_data, "drag_multiplier", 1.0),
        f_v_palmgren=get(churn_data, "f_v_palmgren", 2.0),
        cage_oil_multiplier=get(churn_data, "cage_oil_multiplier", 0.0)
    )

    therm_data = get(data, "thermal", Dict())
    # Backward compatibility: if old-style G values are specified explicitly,
    # default to "manual" mode; otherwise "auto"
    has_old_G = any(haskey(therm_data, k) for k in ("G_ir_ball", "G_or_ball", "G_ball_oil", "G_or_amb", "G_oil_amb"))
    default_G_mode = has_old_G ? "manual" : "auto"

    thermal = ThermalParams(
        T_ambient=get(therm_data, "T_ambient", 300.0),
        T_init=get(therm_data, "T_init", 350.0),
        T_ref=get(therm_data, "T_ref", 300.0),
        C_ir=get(therm_data, "C_ir", NaN),
        C_or=get(therm_data, "C_or", NaN),
        C_ball=get(therm_data, "C_ball", NaN),
        C_oil=get(therm_data, "C_oil", NaN),
        C_shaft=get(therm_data, "C_shaft", NaN),
        C_housing=get(therm_data, "C_housing", NaN),
        G_ir_ball=Float64(get(therm_data, "G_ir_ball", NaN)),
        G_or_ball=Float64(get(therm_data, "G_or_ball", NaN)),
        G_ball_oil=Float64(get(therm_data, "G_ball_oil", NaN)),
        G_ir_shaft=Float64(get(therm_data, "G_ir_shaft", NaN)),
        G_or_hsg=Float64(get(therm_data, "G_or_hsg", NaN)),
        G_shaft_amb=Float64(get(therm_data, "G_shaft_amb", NaN)),
        G_hsg_amb=Float64(get(therm_data, "G_hsg_amb", NaN)),
        G_or_oil=Float64(get(therm_data, "G_or_oil", NaN)),
        G_or_amb=Float64(get(therm_data, "G_or_amb", NaN)),
        G_oil_amb=Float64(get(therm_data, "G_oil_amb", NaN)),
        k_steel=get(therm_data, "k_steel", 46.0),
        h_ambient=get(therm_data, "h_ambient", 10.0),
        d_shaft=Float64(get(therm_data, "d_shaft", NaN)),
        d_housing=Float64(get(therm_data, "d_housing", NaN)),
        L_bearing=Float64(get(therm_data, "L_bearing", NaN)),
        oil_flow_rate=get(therm_data, "oil_flow_rate", 0.0),
        T_oil_inlet=Float64(get(therm_data, "T_oil_inlet", NaN)),
        T_shaft_init=Float64(get(therm_data, "T_shaft_init", NaN)),
        T_housing_init=get(therm_data, "T_housing_init", NaN),
        G_mode=get(therm_data, "G_mode", default_G_mode),
        th_accel=get(therm_data, "th_accel", 1.0),
        k_shaft_stiff=get(therm_data, "k_shaft_stiff", 1.0)  # free ring (ADORE-validated)
    )

    defect_data = get(cfg, "defects", Dict{String,Any}())
    defects = DefectConfig(
        active=get(defect_data, "active", false),
        is_inner=get(defect_data, "is_inner", true),
        depth=get(defect_data, "depth", 0.0),
        width_rad=get(defect_data, "width_rad", 0.05),
        theta_0=get(defect_data, "theta_0", 0.0)
    )

    gravity_vec = get(cfg, "gravity", [0.0, 0.0, 0.0])
    length(gravity_vec) == 3 || error("operating_conditions.gravity must be a 3-vector [gx, gy, gz] in m/s²")

    config = SimulationConfig(
        t_end=get(cfg, "t_end", 0.5),
        dt_output=get(cfg, "dt_output", 5e-3),
        inner_race_speed=inner_race_speed,
        outer_race_speed=outer_race_speed,
        F_axial=get(cfg, "F_axial", 0.0),
        F_radial=get(cfg, "F_radial", 0.0),
        M_y=get(cfg, "M_y", 0.0),
        M_z=get(cfg, "M_z", 0.0),
        gravity=(Float64(gravity_vec[1]), Float64(gravity_vec[2]), Float64(gravity_vec[3])),
        centrifugal_expansion=get(cfg, "centrifugal_expansion", false),
        t_ramp_end=get(cfg, "t_ramp_end", 0.1),
        mu_spin=get(cfg, "mu_spin", 0.06),
        c_structural=get(cfg, "c_structural", 0.0),
        zeta=get(cfg, "zeta", 0.10),
        alpha2_relax_time=get(cfg, "alpha2_relax_time", 2e-6),
        delta_r_thermal=get(cfg, "delta_r_thermal", 0.0),
        initial_cage_rpm=get(cfg, "initial_cage_rpm", NaN),
        integrator=integrator,
        churning=churn,
        thermal=thermal,
        defects=defects
    )

    return geom, mat, lub, trac, cage, config
end
