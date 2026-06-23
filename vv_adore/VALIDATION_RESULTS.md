# OpenTBEAD ↔ ADORE Cross-Validation Results

> **LICENSING NOTE (latest):** The ADORE *evaluation* build's EULA forbids publishing its outputs, so the 140 mm BallBrg results below are INTERNAL ONLY. The MDPI paper was re-baselined onto Gupta's *published* NASA 155 mm/15-ball bearing (Gupta 2020 Tribol. Trans. 63; Gupta-Oswald-Zaretsky 2015 Tribol. Trans. 58) -- see `vv_adore/nasa_compare.jl`. OpenBEARD reproduces the published values to <=2.5% (loads/angles), <=0.1% (kinematics), 5.5% (spin-roll), ~10% (stress).


**Reference code:** ADORE (Advanced Dynamics Of Rolling Elements), P. K. Gupta, Inc. —
full-feature transient version 5.70 (`AdoreQS_Windows/BallBrg.txt`) and the bundled
evaluation build (`AdoreEvaluationWin/.../bin/Adore.exe`, ≤1000 steps) for fresh references.
**Code under test:** OpenTBEAD v0.9.0 (Julia). All scripts in `vv_adore/`.

## Benchmark bearing (ADORE "BallBearingTestCase")
High-speed angular-contact ball bearing: Z=18, ball D=19.05 mm, pitch d_m=140 mm,
free contact angle α₀=25°, outer/inner groove conformity f_o=0.52 / f_i=0.54,
52100 steel (E=197.75 GPa, ν=0.27574, ρ=7827), MIL-L-7808 (μ₀=8.616e-3 Pa·s,
α_pv=1.0756e-8 /Pa @ 323 K), 4-parameter SKF traction (A=−0.016, B=0.0382896,
C=1.71782, D=0.016). Operating: inner 20000 rpm / outer 0, F_axial=4500 N + F_radial=2000 N,
T=323 K, gravity −9.81 ẑ. (ADORE echo lists f_o=0.52, f_i=0.54 — note these are
swapped relative to the original task brief.)

## 1. Quasi-static equilibrium vs ADORE step 0 (per-ball RMS %)

OpenTBEAD `solve_quasi_static` (outer-race control, gyroscopic moment neglected in
equilibrium per ADORE-QS, centrifugal inner-ring growth ON):

All three speeds use the physical press-fit model (50 µm inner interference,
100 mm shaft bore — see below); no per-case tuning.

| Inner speed | α_outer | α_inner | Q_outer | Q_inner | F_c | cage ratio |
|---|---|---|---|---|---|---|
| 20000 rpm | 0.23% | 0.13% | 0.20% | 0.15% | 0.31% | 0.4585 / 0.4577 |
| 10000 rpm | 1.15% | 2.49% | 1.22% | 2.60% | <2% | 0.4480 / 0.4447 |
| 1909 rpm | 1.38% | 1.42% | 1.49% | 1.55% | 0.8% | 0.4379 / 0.4374 |

Contact-angle split (α_inner−α_outer) vs ADORE, demonstrating centrifugal scaling:
0.61°/0.64° (1909) → 14.1°/12.3° (10k) → 22.75°/22.65° (20k).
Centrifugal force/ball: 15/15 → 436/430 → 1829/1825 N.

**Centrifugal operating-clearance collapse** (required for the high-speed match): the
inner-ring rotating-annulus growth Δr≈30.7 µm radial gives operating clearance 1.527e-4 m
vs ADORE's reported 1.523e-4 m.

**Press-fit model (now implemented).** At low and intermediate speed the operating
clearance is dominated by the inner ring's interference fit, which is relieved by
centrifugal ring growth at high speed. OpenTBEAD now computes the fit-induced raceway
growth directly from the interference and shaft-bore inputs via the Lamé thick-ring
solution for a solid same-material shaft, u_b = (I/2)·a/b (`press_fit_ring_growth`); for
the 50 µm diametral interference and 100 mm bore this gives u_b = 20.4 µm. The fit and the
centrifugal growth are combined through a C¹ smooth maximum (the fit is progressively
relieved as the ring lifts off the shaft), so the fit dominates at 1909 rpm (20.4 vs
0.28 µm), the centrifugal at 20 000 rpm (30.7 vs 20.4 µm). This single physical model,
with no per-speed tuning, brings all three speeds to ≤2.6% per ball; in particular the
10 krpm inner-angle deviation drops from 9.1% (centrifugal only) to 2.5%, and the high-speed
agreement is unchanged (fit fully relieved). With the fit disabled the model reproduces the
legacy centrifugal-only behavior exactly.

## 2. Transient dynamics vs ADORE step 100 (t=1.541 ms steady)

With the inner ring constrained to match ADORE's boundary condition (rigid shaft mount,
ADORE constraint code `0 1 0 1 1`: axial + radial-z load-controlled, radial-y + both tilts
fixed; OpenTBEAD `OPENTBEAD_IR_CONSTRAIN=1`), steady-window envelopes:

| Quantity | OpenTBEAD | ADORE step 100 |
|---|---|---|
| α_inner | 27.5–30.4° | 27.5–30.17° |
| α_outer | 3.0–7.6° | 4.07–8.29° |
| Q_outer | 2114–2587 N | 2071–2550 N |
| Q_inner | 271–775 N | 294–796 N |
| cage ratio | 0.4635 | 0.4577 |
| spin/roll inner (IC) | 0.407–0.526 | 0.38–0.51 (step0) |
| spin/roll inner (converged, 35 ms) | 0.48–0.54 (mean ≈0.51) | 0.41–0.49 |
| spin/roll outer | 0.067 (≈0) | ≈0 (outer-race control) |

Inner-ring gyroscopic tilting moment computed by the dynamic kernel: My=−69.75 N·m vs
ADORE's reported inner-race My=−68.03 N·m (2.5%) — the kernel forces are correct; the
constraint reproduces ADORE's reaction.

## 3. Conservation audit (built-in metriplectic diagnostics)

High-speed constrained transient, full 1.5 ms run:
- **Energy closure** |ΔE_mech − ΔW_ext + ΔH_gen| = 2.48e-2 J = **3.34e-6 of E_mech** (1e-6 order).
- **Second law:** 0/151 time points with any dissipative channel injecting energy.
- **Gyroscopic power:** max|P_gyro| = 8.5e-21 W ≈ 0 (rigid-sphere identity).
- **Item-1b power residual** (du vs force-power): max 25.5 W (7e-4 of |dT/dt|+|P_diss|).

## 4. Bugs found and fixed (root-caused)

1. **`Dynamics/state.jl` `init_state` — ball-spin radial-component sign error.**
   `wr_r = omega_R*sin(beta)` projected the race-control pitch axis toward −r, the mirror
   of the physical +r attitude (ADORE spin-axis Theta≈172.6°). Every warm-started ball had
   a spurious spin at the controlling (outer) race; outer-race control was only restored by
   a slow >2 ms gyro/traction realignment, far beyond the comparison window. Fixed to
   `-omega_R*sin(beta)`. After fix the IC spin/roll matches ADORE step 0 per-ball to ~6%.
   Regression: pure-axial symmetry preserved (all Q equal, IR centred).

2. **Free-floating inner ring vs ADORE's constrained inner race (boundary condition).**
   OpenTBEAD's 5-DOF inner ring has no shaft support, so it tilts ~0.12° under the (correct,
   ADORE-matching) gyroscopic moment, spreading contact angles to 18–37°. Added opt-in
   `OPENTBEAD_IR_CONSTRAIN` (rigid shaft mount holding radial-y + both tilts) reproducing
   ADORE's constraint set. Not a force bug — the moment matches ADORE.

3. **Press-fit raceway expansion now modeled (capability added).** Previously the operating
   clearance accounted only for thermal and centrifugal growth, so at low/intermediate speed —
   where the inner-ring interference fit dominates and is not yet relieved by ring growth —
   the contact angle was up to ~10% high. Added `press_fit_ring_growth` (Lamé thick-ring,
   u_b = (I/2)·a/b) with `fit_inner`/`fit_bore_diameter` config inputs, combined with the
   centrifugal term via a C¹ smooth maximum (speed-dependent fit relief) in both the quasi-
   static solver and the dynamic kernel (warm-start consistent). Reduces the 10 krpm inner-angle
   deviation 9.1%→2.5% with no high-speed regression and exact `fit_inner=0` backward compatibility.

## 5. Limitations / scope

- **Ball bearings only.** OpenTBEAD uses elliptical point-contact Hertz and sphere inertia;
  it has no line-contact/roller kinematics, so ADORE's `Roller.txt` / `TaperedRoller.txt`
  cannot be reproduced. Multi-type coverage is out of scope for this solver.
- **Outer-ring fit neglected.** Only the dominant inner-ring fit is modeled; the outer-ring
  housing fit (10 µm here) is omitted. Its raceway effect is small for the thick outer ring
  (the high-speed clearance is matched by centrifugal growth alone), leaving a ≤1.6% residual
  at low speed. The inner-ring fit relief is approximated by a smooth maximum rather than the
  full shaft-growth coupling, which suffices over the validated speed range.
- **Ball windage/Palmgren drag** (~7.8 kW orbital) is included by default; ADORE's case has
  churning loss fraction 0. Drag does not affect the equilibrium or the drift (verified
  on/off identical) but inflates absolute power loss; set `drag_multiplier=0` to match ADORE.
- **Transient ball spin-axis attitude** (see Discussion in `VV_SECTION.md`). ADORE's BallBrg.txt
  is its constrained mode 1 (race-control hypothesis holds the spin axis fixed). Against the
  like-for-like fully-dynamic ADORE **mode 0** (`adore_runs/ball_mode0_long/`, 1000 steps/13 ms),
  both codes relax the spin axis to a **bounded, stable, oscillating** quasi-steady state (no
  runaway): ADORE mode 0 holds inner spin/roll 0.41–0.47, outer ±0.06; OpenTBEAD, after a
  larger overshoot, **converges to a stable ≈0.51 by ≈25 ms** (verified by extending the run to
  35 ms; last-10 ms drift slope −0.0002/ms, i.e. flat) — ~15% higher, a genuine asymptote not a
  runaway. Per-5 ms-window inner mean: 0.527→0.517→0.512→0.510→0.509 (10→35 ms). Root cause: for a sphere (no
  gyroscopic restoring) the steady tilt is set by the contact-friction-moment balance; ADORE's
  race-control constant-μ spin moment is stronger than OpenTBEAD's full integrated-TEHD value.
  Forcing the constant-μ moment onto OpenTBEAD over-predicts the controlling-race drilling torque
  (large Q·a, near-zero spin) and breaks the energy closure (→1e-3), so the more complete TEHD
  model is retained. Affects only spin-slip-derived heat / peak-slip; all primary quantities agree.
