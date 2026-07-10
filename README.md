# OpenBEARD

**An open-source, differentiable, and self-auditing solver for transient
rolling-element bearing dynamics.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Julia](https://img.shields.io/badge/Julia-%E2%89%A51.10-9558B2.svg)](https://julialang.org)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20805935.svg)](https://doi.org/10.5281/zenodo.20805935)

OpenBEARD (Julia package `OpenTBEAD`) is a fully transient multibody-dynamics
solver for angular-contact ball bearings (deep-groove bearings being the
zero-contact-angle special case). It advances a `40 + 13Z`-component state — the
inner ring, the cage, and each of the `Z` balls with quaternion attitude, plus
guide-patch, lumped-thermal, and energy-audit states — under coupled Hertzian
contact, Hamrock–Dowson and full-multigrid elastohydrodynamic lubrication,
thermal-elastohydrodynamic traction, and centrifugal / press-fit clearance
models, with nondimensionalized implicit stiff time integration.

It is designed to be quantitatively consistent with the established (proprietary)
benchmark **ADORE** while adding the three capabilities such solvers lack:

1. **Open source** — every constitutive model is plain, inspectable Julia code.
2. **Differentiable** — the entire zero-allocation right-hand side is
   automatic-differentiation compatible, so the exact Jacobian is assembled by
   forward-mode AD, enabling gradient-based sensitivity analysis, optimization,
   and inverse identification.
3. **Self-auditing** — a built-in metriplectic conservation audit checks energy
   closure, the second law per dissipation channel, and the gyroscopic-power
   identity at every output step.

## Status

Version `0.9.0`. Cross-verified against two published ADORE references of Gupta
(a high-speed NASA angular-contact thrust bearing, and the caged
*BallBearingTestCase* under combined load): the quasi-static contact loads,
angles, stresses, and centrifugal force agree to within ~0.3 %, and the
built-in energy-closure residual stays of order 1e-5 with no second-law
violations. The accompanying manuscript (currently under peer review) reports
the full V&V; it will be added to this repository upon publication.

## Installation

Requires [Julia](https://julialang.org/downloads/) ≥ 1.10.

```julia
julia> using Pkg
julia> Pkg.activate(".")     # in the repository root
julia> Pkg.instantiate()     # installs the exact versions pinned in Manifest.toml
```

## Quick start

The validation drivers under [`vv_adore/`](vv_adore/) build the canonical
benchmark cases and run them end to end. For example, the quasi-static per-ball
comparison against the published *BallBearingTestCase* reference:

```bash
julia --project=. vv_adore/full_compare.jl
```

To reproduce the caged-bearing transient comparison (rigid inner-ring mount
matching the reference boundary condition):

```bash
# constrain the inner ring to the ADORE held-race boundary condition
OPENTBEAD_IR_CONSTRAIN=1  julia --project=. vv_adore/dyn_compare.jl 25
```

The first call pays a one-time just-in-time compilation cost (~30–60 s);
a 13 ms transient of the `Z = 18` caged bearing then integrates in on the order
of ten seconds on a single desktop core.

## Repository layout

| Path | Contents |
|------|----------|
| `src/` | The `OpenTBEAD` package: `Config`, `Physics` (Hertz, EHL, traction, thermal, kinematics), `Transforms`, `Scales`, `QuasiStatic`, `Dynamics`, `IO`, and the conservation audit. |
| `vv_adore/` | Verification & validation drivers and analysis scripts. |
| `paper_reproduction/` | Archived figure data, plotting programs, TikZ schematics, table-generation scripts, and a one-command reproduction runner for every paper figure and table. |
| `Project.toml`, `Manifest.toml` | Julia environment (exact, reproducible dependency versions). |

## A note on ADORE

ADORE (Advanced Dynamics of Rolling Elements, P. K. Gupta) is **proprietary**
and is **not** included in this repository. All ADORE reference values used for
cross-verification are taken from published, peer-reviewed sources cited in the
manuscript; no ADORE binaries or raw ADORE output are redistributed here.

## Citation

If you use OpenBEARD in your research, please cite the accompanying paper
(in preparation) and the archived software release:

> Yu, X. OpenBEARD: An Open-Source, Differentiable, and Self-Auditing Solver
> for Transient Rolling-Element Bearing Dynamics, Cross-Verified against ADORE.
> 2026.

Software (v0.9.0) archived on Zenodo:
[10.5281/zenodo.20805936](https://doi.org/10.5281/zenodo.20805936)
(concept DOI, all versions: [10.5281/zenodo.20805935](https://doi.org/10.5281/zenodo.20805935)).

## License

Released under the [MIT License](LICENSE). © 2026 Xinlu Yu.
