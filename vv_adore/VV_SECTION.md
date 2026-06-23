# Verification and Validation

Confidence in a transient bearing-dynamics solver rests on two distinct
questions: whether the governing equations are solved correctly
(*verification*), and whether those equations reproduce the physics of a real
bearing (*validation*). We address the first with the solver's built-in
conservation diagnostics and the second by cross-comparison against ADORE
(Advanced Dynamics of Rolling Elements), the proprietary rolling-element
dynamics code of P. K. Gupta, Inc., which has served as a community reference
for high-speed bearing simulation for over three decades [ADORE; Gupta,
*Advanced Dynamics of Rolling Elements*, Springer, 1984]. Reference solutions
were obtained from ADORE for an angular-contact ball bearing test case;
ADORE is a closed-source commercial product and is used here strictly as an
independent benchmark, with no reproduction of its source or proprietary
output.

## Verification: conservation audit

OpenTBEAD evaluates its right-hand side through a metriplectic decomposition
that separates the generalized forces into conservative (Poisson-bracket),
gyroscopic, and dissipative (metric-bracket) channels, enabling three
independent invariant checks to be evaluated at every output step without
perturbing the integration.

First, **energy closure** verifies the global balance
ΔE_mech − ΔW_ext + ΔH_gen ≈ 0, where E_mech is the total kinetic plus Hertzian
and cage elastic potential energy, W_ext is the work of the external drive and
applied loads, and H_gen is the integrated heat generation. For the high-speed
case described below, the closure residual over a full 1.5 ms transient was
2.5 × 10⁻² J, or 3.3 × 10⁻⁶ of the total mechanical energy
(E_mech ≈ 7.4 × 10³ J) — at the order of the integrator tolerance and free of
secular drift. Second, a **per-channel second-law audit** confirmed that every
dissipative channel (sliding and spin traction, squeeze-film damping, drag,
churning, cage-pocket and pilot contact) removed energy at all 151 output
steps, with zero instances of a channel injecting energy. Third, the
**gyroscopic power** — which must vanish identically for rigid bodies because
ω·(ω × Iω) ≡ 0 — was bounded by 8.5 × 10⁻²¹ W, confirming that the gyroscopic
coupling is implemented as a workless constraint. A complementary
instantaneous power-residual check, which compares the kinetic-energy rate
reconstructed from the integrator's own state derivative against the
force-power ledger (and is therefore sensitive to curvilinear-coordinate and
Coriolis bookkeeping errors that the integrated closure cannot detect),
remained below 26 W, i.e. 7 × 10⁻⁴ of the combined kinetic-rate and
dissipation scale. Together these diagnostics verify that the discrete solution
conserves energy, respects the second law channel-by-channel, and carries no
spurious work from the rotating-frame formulation.

## Validation against ADORE

### Benchmark configuration

The validation bearing is a high-speed angular-contact ball bearing
(18 balls, ball diameter 19.05 mm, pitch diameter 140 mm, free contact angle
25°, outer- and inner-groove conformities 0.52 and 0.54, 52100 bearing steel
with E = 197.75 GPa and ν = 0.276), lubricated by a synthetic ester oil
(reference viscosity 8.62 mPa·s and pressure–viscosity coefficient
1.08 × 10⁻⁸ Pa⁻¹ at 323 K) whose traction is described by the four-parameter
shear law κ = (A + Bu)e^(−Cu) + D with (A, B, C, D) = (−0.016, 0.0383, 1.718,
0.016). The bearing carries a combined thrust and radial load of 4500 N and
2000 N at an inner-ring speed of 20 000 rpm with a stationary outer ring. The
identical geometry, material, lubricant, traction, load, and thermal data were
supplied to both codes.

### Quasi-static equilibrium and centrifugal race-control split

The quasi-static Jones–Harris equilibrium computed by OpenTBEAD was compared
ball-by-ball against the ADORE initial-condition solution. At 20 000 rpm the
root-mean-square per-ball deviations were 0.23% in outer and 0.13% in inner
contact angle, and 0.20% and 0.15% in outer and inner contact load,
respectively. Reproducing this agreement required two speed-dependent
modifications to the operating clearance. The first is the centrifugal raceway
growth: the inner-ring raceway expands by 30.7 µm (radial) under rotation,
reducing the diametral clearance to an operating value of 1.527 × 10⁻⁴ m
against ADORE's 1.523 × 10⁻⁴ m. The second is the inner-ring interference fit,
whose raceway expansion is obtained from the Lamé thick-ring solution for a
solid same-material shaft, u_b = (I/2)·(a/b), giving 20.4 µm for the 50 µm
diametral interference and 100 mm shaft bore. Because the fit is progressively
relieved as the spinning ring grows off the shaft, the two contributions are
combined through a smooth maximum rather than a sum, so the fit governs the
clearance at low speed and the centrifugal growth at high speed.

To demonstrate that the agreement is not the product of single-point tuning,
the comparison was repeated at 10 000 rpm and 1909 rpm using independently
generated ADORE references, with the identical physical model. The defining
high-speed signature — the centrifugal *race-control split*, whereby the outer
contact angle flattens and the inner contact angle steepens as the balls are
flung outward — is tracked across the full range: the inner-minus-outer angle
split is 0.61°, 14.1°, and 22.75° in OpenTBEAD versus 0.64°, 12.3°, and 22.65°
in ADORE at 1909, 10 000, and 20 000 rpm, and the centrifugal force per ball is
15, 436, and 1829 N versus ADORE's 15, 430, and 1825 N. At the low-speed limit
the contact angles correctly degenerate toward a common value (≈ 23.5°) with
near-equal inner and outer loads, the expected behavior once centrifugal
effects vanish. The resulting per-ball deviations remain at or below 2.6% at all
three speeds — 0.2% at 20 000 rpm, 2.5% at 10 000 rpm, and 1.5% at 1909 rpm —
without any per-speed adjustment; neglecting the fit increases the 10 000 rpm
inner-angle deviation to 9%.

### Transient dynamics and outer-race control

For the transient comparison the inner ring was constrained to match ADORE's
boundary condition — axial and in-plane radial degrees of freedom load-
controlled, with the cross-radial translation and both misalignment rotations
held fixed, representing a rigid shaft mount. Under this condition the
OpenTBEAD transient settles to a steady state in close agreement with the
ADORE solution at t = 1.54 ms: the inner contact angle spans 27.5–30.4°
(ADORE 27.5–30.2°), the outer and inner contact loads agree to within
approximately 2–3%, and the cage-to-inner speed ratio is 0.4635 against
ADORE's 0.4577. The inner-ring gyroscopic tilting moment generated by the ball
complement under combined loading, −69.75 N·m, agrees with the moment reported
by ADORE on the inner race, −68.03 N·m, to 2.5%, confirming that the kernel's
load transfer is correct and that the boundary constraint reproduces ADORE's
reaction rather than masking a force imbalance.

The ball spin-to-roll behavior reproduces the **outer-race-control** regime
characteristic of high-speed angular-contact bearings, in which the ball rolls
essentially without spin on the controlling outer race while spinning at the
inner contact. The outer spin-to-roll ratio is ≈ 0.07 (nominally zero), and
the inner ratio, evaluated from the ball's spin-axis attitude, matches the
ADORE distribution to ~6% per ball at the quasi-static condition
(0.41–0.53 versus 0.38–0.51) and follows the same rising trend through the
transient.

## Discussion: transient evolution of the ball spin axis

The transient spin-to-roll ratio merits closer discussion, because it is the one
quantity whose dynamic evolution differs appreciably between the two codes, and
because the comparison is sensitive to the operating mode of ADORE. OpenTBEAD
integrates the fully generalized six-degree-of-freedom ball motion. ADORE's
bundled reference, by contrast, is run in its constrained-equilibrium mode
(mode 1), in which an axial–radial force balance is imposed on each ball at every
step and the ball angular-velocity vector is fixed by the race-control
hypothesis; the spin axis is therefore held, by construction, at its
quasi-static orientation. A like-for-like comparison requires ADORE's fully
generalized mode (mode 0), which we obtained from the same input deck.

In that mode both codes exhibit the same qualitative behaviour: starting from the
race-control initial condition, the ball spin axis relaxes to a **bounded,
oscillating quasi-steady state** rather than running away. Over a 13 ms (≈4
inner-race revolution) window, ADORE mode 0 holds the inner spin-to-roll ratio at
0.41–0.47 and the outer ratio within ±0.06 of zero. OpenTBEAD, after a larger
transient overshoot, relaxes more slowly; extending the integration to 35 ms
shows its inner ratio converging to a stable asymptote of ≈ 0.51 by ≈ 25 ms (the
drift over the final 10 ms is below 2×10⁻⁴ ms⁻¹), about 15% above the reference —
a genuine steady-state offset, not a runaway. Because a homogeneous sphere carries no gyroscopic
restoring torque, this steady tilt is set entirely by the balance of contact
friction moments. ADORE evaluates that moment under its race-control
constant-friction-coefficient assumption, which yields a stronger restoring
torque than OpenTBEAD's integration of the full thermal-EHL traction
distribution and therefore holds the attitude nearer the race-control value.
Substituting the constant-coefficient spin moment into OpenTBEAD was found to
overpredict the drilling torque on the controlling raceway — where the contact is
large but the spin is, by definition, nearly zero — and to break the energy
balance, so the more complete traction-distribution model is retained. The
residual affects only the spin-slip-derived quantities (contact heat and peak
slip); the contact loads, angles, stresses, film thickness, traction coefficient
and aggregate power loss are unaffected, and the comparison confirms that
OpenTBEAD's ball-attitude dynamics are stable and consistent with the reference.

## Limitations

Three limitations bound the present validation. First, OpenTBEAD models ball
bearings exclusively — its elliptical point-contact and spherical-element
kinematics do not represent the line contact of cylindrical or tapered rollers
— so the roller and tapered-roller benchmarks available in ADORE lie outside
its scope. Second, only the dominant inner-ring interference fit is modeled; the
outer-ring housing fit is neglected, and the speed-dependent relief of the inner
fit is approximated by a smooth maximum rather than the full shaft-growth
coupling. These approximations leave a residual per-ball deviation of order 1–2%
at low and intermediate speed. Third, as discussed above, the converged transient
spin-to-roll ratio settles ~15% above the fully-dynamic (mode 0) ADORE reference
because of the differing spin-friction-moment formulations; this is bounded and
stable and affects only the spin-slip-derived heat and peak-slip, so the
quasi-static comparison provides the more stringent test of the contact mechanics.
Finally, the solver's default ball-windage and viscous drag model, which ADORE's
test case excludes, inflates the absolute power loss without affecting the
equilibrium state or the conservation invariants, and can be disabled to match
the benchmark's frictional accounting.
