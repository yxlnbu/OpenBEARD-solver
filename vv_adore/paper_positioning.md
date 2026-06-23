# Positioning paragraph — OpenTBEAD relative to ADORE

> Drop-in paragraph for the paper. Best placed at the **end of the Introduction**
> (contribution statement) or as the **opening of the Discussion** (positioning).
> Replace `[Gupta, 1984]` with the ADORE reference entry from your bibliography.
> Tone: neutral/objective, evidence-grounded; no hyperbole.

---

**Positioning relative to established solvers.** The reference code used here, ADORE
[Gupta, *Advanced Dynamics of Rolling Elements*, Springer, 1984], is a mature,
proprietary solver that has served as an industry benchmark for rolling-bearing
dynamics for over three decades, and the agreement reported in Section X
establishes that OpenTBEAD reproduces its validated contact mechanics and
kinematics — contact angles, loads, stresses, contact-ellipse geometry,
centrifugal force, cage speed and the centrifugal race-control split — to within
~0.3% across a 1909–20000 rpm speed sweep. Rather than competing on the underlying
quasi-static physics, the present solver is positioned as an open, extensible, and
verifiable complement that adds capabilities absent from traditional engineering
codes. First, it is released as open source in a modern high-level language
(Julia), making every constitutive model inspectable and replaceable, in contrast
to a closed-source executable. Second, it embeds a metriplectic conservation audit
— independent energy-closure, per-channel second-law, and gyroscopic-power checks
evaluated at every output step — providing an intrinsic, quantitative measure of
physical correctness (here, an energy-closure residual of order 10⁻⁶ with no
second-law violations) that a conventional solver cannot supply; this same audit
localized two implementation errors during development. Third, the entire
zero-allocation right-hand side is automatic-differentiation–compatible, enabling
gradient-based sensitivity analysis, design optimization, and inverse
identification of clearances or defects that are impractical with a
non-differentiable Fortran kernel. Fourth, the solver integrates the fully
generalized six-degree-of-freedom element motion with modern adaptive implicit
stiff integrators and a full-multigrid elastohydrodynamic solver, resolving the
high-frequency contact vibration and the dynamic ball-attitude evolution that the
reference's default constrained-equilibrium mode suppresses. These properties make
OpenTBEAD a research platform on which bearing-dynamics models can be verified,
differentiated, and extended, while remaining quantitatively consistent with an
established benchmark. We note that ADORE retains advantages in maturity and in
supported element types — notably cylindrical and tapered rollers, which lie
outside the present ball-bearing scope.

---

## Evidence cross-references (for your own use; not for the paragraph)

- ~0.3% QS speed-sweep agreement, conservation 1e-6, 0 second-law violations:
  `VALIDATION_RESULTS.md`, `final_verification.jl`.
- Two implementation errors found via the audit / cross-validation:
  (1) `init_state` ball-spin radial sign; (2) inner-ring constraint vs free float
  (boundary condition). See `VALIDATION_RESULTS.md` §4.
- Fully-generalized vs constrained mode: ADORE BallBrg.txt is mode 1; like-for-like
  mode-0 comparison in `VV_SECTION.md` (Discussion) and `adore_runs/ball_mode0_long/`.
- AD-compatibility, multigrid EHL, metriplectic audit: architecture in
  `OpenTBEAD_程序功能分析.md` (repo root).
