# =====================================================================
# Transforms/frames.jl — Azimuth, contact, and reference frame rotations
# # Port of transforms.py::T_azimuth, T_ac, contact angle helpers
# =====================================================================

using StaticArrays

@inline function T_azimuth(theta)
    s_theta, c_theta = sincos(theta)
    @SMatrix [
        1.0   0.0   0.0;
        0.0  -s_theta    c_theta;
        0.0  -c_theta   -s_theta
    ]
end

@inline function T_ac(alpha1, alpha2)
    s1, c1 = sincos(alpha1)
    s2, c2 = sincos(alpha2)
    z = zero(typeof(s1))
    @SMatrix [
        s1 * c2   c1 * c2   s2;
       -c1        s1        z;
       -s1 * s2  -c1 * s2   c2
    ]
end

@inline function contact_basis_from_displacements(dx, dr, dtheta)
    L_plane = sqrt(dx^2 + dr^2 + 1e-30)
    L_3d = sqrt(dx^2 + dr^2 + dtheta^2 + 1e-30)
    
    s1 = dx / L_plane
    c1 = dr / L_plane
    s2 = dtheta / L_3d
    c2 = L_plane / L_3d 
    
    T = typeof(s1 * s2)
    z = zero(T)
    
    n_ac      = SVector{3,T}(s1 * c2,   c1 * c2,   s2)
    t_lat_ac  = SVector{3,T}(-c1,       s1,        z)
    t_roll_ac = SVector{3,T}(-s1 * s2, -c1 * s2,   c2)
    
    return n_ac, t_lat_ac, t_roll_ac
end


@inline function smooth_signed_saturate(x, limit)
    return limit * tanh(x / limit)
end

@inline function conservative_contact_pass_time(a_hz, b_hz, v_pass)
    l_eff = sqrt(a_hz^2 + b_hz^2 + 1e-24)
    return l_eff / sqrt(v_pass^2 + 1e-12)
end

function race_groove_center_pos(geom::BearingGeometry, theta, is_inner::Bool)
    if is_inner
        r_gc = D_i(geom) / 2.0
    else
        r_gc = D_o(geom) / 2.0
    end
    x_gc = 0.0
    return (x_gc, r_gc)
end

@inline function inertial_from_cylindrical(x, r, theta)
    s_theta, c_theta = sincos(theta)
    T = typeof(x * s_theta)
    SVector{3, T}(x, -r * s_theta, r * c_theta)
end

@inline function velocity_inertial_from_cylindrical(vx, vr, vtheta, r, theta)
    s_theta, c_theta = sincos(theta)
    T = typeof(vx * s_theta)
    SVector{3, T}(vx, -vr*s_theta - r*vtheta*c_theta, vr*c_theta - r*vtheta*s_theta)
end
