# =====================================================================
# Dynamics/state.jl — State vector layout and initialization (ASCII Pure)
# =====================================================================

using ComponentArrays
using LinearAlgebra
using Statistics: mean

# ── State layout constants ──────────────────────────────────────────
# Each ball: 7 pos (x, r, theta, q0, q1, q2, q3) + 6 vel (vx, vr, theta_dot, omega_x, omega_y, omega_z) = 13
const N_BALL_STATE = 13
const N_IR_POS = 5    # ir: x, y, z, vgam_y, vgam_z
const N_IR_VEL = 5    # ir: vx, vy, vz, vgam_y_dot, vgam_z_dot
const N_CAGE_POS = 6   # cage: x, y, z, theta, vgam_y, vgam_z
const N_CAGE_VEL = 6   # cage: vx, vy, vz, theta_dot_cage, vgam_y_dot, vgam_z_dot
const N_GUIDE_PATCH = 3 # guide_patch: hy, hz, activity
const N_THERMAL = 6    # thermal: T_i, T_o, T_b, T_oil, T_shaft, T_hsg
const N_ACCUM = 9      # heat: ir, or_, b, oil, Q_amb, Cp, W_drive, W_load, W_damp

"Total size of the dynamic state vector"
function n_state(geom::BearingGeometry)
    Z = geom.n_balls
    return N_IR_POS + N_IR_VEL + N_CAGE_POS + N_CAGE_VEL + Z * N_BALL_STATE + N_GUIDE_PATCH + N_THERMAL + N_ACCUM
end

"Number of position-level DOFs"
function n_pos_dofs(geom::BearingGeometry)
    Z = geom.n_balls
    return N_IR_POS + N_CAGE_POS + Z * 7
end

"Number of velocity-level DOFs"
function n_vel_dofs(geom::BearingGeometry)
    Z = geom.n_balls
    return N_IR_VEL + N_CAGE_VEL + Z * 6
end

# ── Property Accessors (High-Performance Views) ─────────────────────

"View ball j position [x, r, theta, q0, q1, q2, q3]"
@inline ball_pos_view(u, j, Z) = u.ball[j].pos

"View ball j velocity [vx, vr, theta_dot, omega_x, omega_y, omega_z]"
@inline ball_vel_view(u, j, Z) = u.ball[j].vel

"View inner race position [x, y, z, vgam_y, vgam_z]"
@inline ir_pos_view(u, Z) = u.ir.pos

"View inner race velocity [vx, vy, vz, vgam_y_dot, vgam_z_dot]"
@inline ir_vel_view(u, Z) = u.ir.vel

"View cage position [x, y, z, theta, vgam_y, vgam_z]"
@inline cage_pos_view(u, Z) = u.cage.pos

"View cage velocity [vx, vy, vz, theta_dot_cage, vgam_y_dot, vgam_z_dot]"
@inline cage_vel_view(u, Z) = u.cage.vel

"View thermal nodes [T_i, T_o, T_b, T_oil, T_shaft, T_hsg]"
@inline thermal_view(u, Z) = u.thermal

"View heat accumulators [ir, or_, b, oil, Q_amb, Cp, W_drive, W_load, W_damp]"
@inline heat_view(u, Z) = u.heat

@inline function ball_omega(u, j, Z)
    bv = u.ball[j].vel
    SVector{3,typeof(bv[1])}(bv.omega_x, bv.omega_y, bv.omega_z)
end

@inline function ball_quat(u, j, Z)
    bp = u.ball[j].pos
    SVector{4,typeof(bp[1])}(bp.q0, bp.q1, bp.q2, bp.q3)
end

# ── State initialization ────────────────────────────────────────────

"""
    init_state(geom, qs_result, config, lub) → u0

Build initial state vector from quasi-static solution.
Correctly maps QuasiStaticResult fields to the dynamic state vector.
"""
function init_state(geom::BearingGeometry, qs::QuasiStaticResult,
    config::SimulationConfig, lub::LubricantParams)
    
    Z = geom.n_balls
    vel_scale = 1.0 # d_m = geom.d_m

    D = geom.d
    f_i = geom.f_i
    R_i = (f_i - 0.5) * D

    alpha_f = alpha_free(geom)
    B_free = (f_i + geom.f_o - 1.0) * D
    
    ball_states = map(1:Z) do j
        # Ball azimuth (equidistant)
        psi_j = (j-1) * 2.0 * 3.141592653589793 / Z
        s_psi, c_psi = sincos(psi_j)
        
        # ── Back-compute ball position from QS groove geometry ──
        # Inner groove center-to-ball distance (deformed):
        L_i_j = R_i + qs.delta_inner[j]               # stretched: R_i + δ_i
        alpha_i_j = deg2rad(qs.alpha_inner[j])         # inner contact angle [rad]
        
        # True inner groove center absolute coordinate
        x_ci_rest = B_free * sin(alpha_f)
        r_ci_rest = R_i * cos(alpha_f)
        
        # Calculate full dynamic displacement of inner groove center at this azimuth
        delta_x_ir = qs.delta_a + ((D_i(geom) / 2.0) * (0.0 * c_psi - 0.0 * s_psi)) # qs vgam = 0
        # [IC sign fix] The quasi-static solver defines the radial groove position as
        # A_2 = base − delta_rz·cosψ + delta_ry·sinψ, i.e. with the OPPOSITE sign to
        # the dynamic kinematics' groove displacement (−y_ir·sinψ + z_ir·cosψ). The
        # consistent map is therefore z_ir = −delta_rz, y_ir = −delta_ry. The legacy
        # 1:1 map seeded the inner ring on the wrong radial side, so the dynamic ring
        # swung ~2× the radial displacement to its true equilibrium, ringing contact
        # loads to ~7× nominal before settling. Negating both restores a true
        # warm start (verified: dynamic settles at the IC, no startup swing).
        delta_r_ir = qs.delta_ry * s_psi - qs.delta_rz * c_psi  # = -y_ir·sinψ + z_ir·cosψ with y_ir=-δ_ry, z_ir=-δ_rz

        # [warm-start δr fix] The dynamic kernel shifts the inner groove center
        # outward by delta_r_cf = cf_exp_coeff·ω★² + delta_r_static (kinematics.jl),
        # and the QS equilibrium was solved with the same shift (qs.delta_r_op).
        # Ball positions must be reconstructed relative to the SHIFTED center,
        # or every ball starts delta_r_op (~66 µm at 25 krpm) over-penetrated
        # into the inner race and lifted off the outer race (7× load spike).
        x_ci = x_ci_rest + delta_x_ir
        r_ci = r_ci_rest + delta_r_ir + qs.delta_r_op
        
        # Ball center relative to inner groove center:
        # dx_i = x_ci - x_b  ==> x_b = x_ci - dx_i
        # dr_i = r_ci - r_b  ==> r_b = r_ci - dr_i
        x_b = x_ci - L_i_j * sin(alpha_i_j)     # axial [m] from outer-ring plane
        r_b = r_ci - L_i_j * cos(alpha_i_j)     # radial [m] from pitch circle
        
        # Project spin (omega_R, beta) into world XYZ
        omega_R = qs.omega_R[j]
        beta_rad = qs.beta[j] * 3.141592653589793 / 180.0

        # omega_R is in the (x, r) plane of the ball. The race-control pitch axis
        # tilts radially OUTWARD by β toward the controlling-race contact, so the
        # ball angular-velocity vector is ω_R·(cos β, −sin β) in (x, r): with the
        # retrograde ω_R < 0 this gives wx<0 AND wr>0. The legacy projection used
        # +sin β, flipping the radial spin component to wr<0 — the warm-started ball
        # was seeded at the MIRROR attitude, so it had a spurious spin at the
        # controlling (outer) race (ω_spin_o ≠ 0) and the spin/roll split was wrong
        # until the slow gyro/traction realignment (>2 ms, far beyond the steady
        # window) crept back. Matches ADORE's reported spin-axis Theta≈180°−β
        # (radially outward). Sign fixed 2026-06-20 (ADORE BallBrg V&V).
        wr_x =  omega_R * cos(beta_rad)
        wr_r = -omega_R * sin(beta_rad)
        
        # Projection factors from ball-local (x, r) to global (X, Y, Z)
        # s_psi = sin(psi_j), c_psi = cos(psi_j)
        # Y = -r * s_psi, Z = r * c_psi
        s_psi, c_psi = sincos(psi_j)
        
        (
            pos=(x=x_b, r=r_b, theta=psi_j, q0=1.0, q1=0.0, q2=0.0, q3=0.0),
            vel=(
                vx=0.0, vr=0.0, theta_dot=qs.omega_m[j], 
                omega_x=wr_x, 
                omega_y=wr_r * (-s_psi),   # Y projection
                omega_z=wr_r * c_psi       # Z projection
            )
        )
    end
    
    mean_x_b = mean([bs.pos.x for bs in ball_states])
    mean_y_b = mean([-bs.pos.r * sin(bs.pos.theta) for bs in ball_states])
    mean_z_b = mean([bs.pos.r * cos(bs.pos.theta) for bs in ball_states])

    cage_theta_dot0 = isfinite(config.initial_cage_rpm) ?
                      config.initial_cage_rpm * pi / 30.0 :
                      mean(qs.omega_m)

    u0_namedtuple = (
        ir = (pos=(x=qs.delta_a, y=-qs.delta_ry, z=-qs.delta_rz, vgam_y=0.0, vgam_z=0.0),  # [IC sign fix] z_ir=-δ_rz, y_ir=-δ_ry (QS↔dynamic radial convention)
              vel=(vx=0.0, vy=0.0, vz=0.0, vgam_y_dot=0.0, vgam_z_dot=0.0)),
        cage = (pos=(x=mean_x_b, y=mean_y_b, z=mean_z_b, theta=0.0, vgam_y=0.0, vgam_z=0.0), 
                vel=(vx=0.0, vy=0.0, vz=0.0, theta_dot_cage=cage_theta_dot0, vgam_y_dot=0.0, vgam_z_dot=0.0)),
        ball = ball_states,
        guide_patch = (hy=0.0, hz=1.0, activity=0.0),
        thermal = (T_i=config.thermal.T_init, T_o=config.thermal.T_init, T_b=config.thermal.T_init, T_oil=config.thermal.T_init,
                   T_shaft=isnan(config.thermal.T_shaft_init) ? config.thermal.T_init : config.thermal.T_shaft_init,
                   T_hsg=isnan(config.thermal.T_housing_init) ? config.thermal.T_ambient : config.thermal.T_housing_init),
        heat = (ir=0.0, or_=0.0, b=0.0, oil=0.0, Q_amb=0.0, Cp=0.0, W_drive=0.0, W_load=0.0, W_damp=0.0)
    )
    
    return ComponentArray(u0_namedtuple)
end
