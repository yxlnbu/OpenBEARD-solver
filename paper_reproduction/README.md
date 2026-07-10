# Paper figure and table reproduction

This directory contains the public scripts and archived numerical data used to
regenerate every figure and table in the OpenBEARD paper. It intentionally does
not contain the proprietary ADORE executables. Published ADORE comparison values
are archived as compact CSV inputs or as explicitly documented arrays.

## Quick reproduction

From the repository root:

```bash
python -m pip install -r paper_reproduction/requirements.txt
python paper_reproduction/reproduce_all.py
```

The command rebuilds the plotted panels into `paper_reproduction/figures/` and
compiles the three native TikZ schematics when `pdflatex` is available. To rerun
the OpenBEARD simulations before plotting, use:

```bash
python paper_reproduction/reproduce_all.py --refresh-data
```

The refresh path uses the repository's Julia environment and can take several
minutes. The archived CSV files make the plotting layer independently auditable
without rerunning the transient solver.

## Figure map

| Paper figure | Reproduction source |
|---|---|
| Figure 1, solver architecture | `schematics/fig01_architecture.tex` |
| Figure 2, bearing geometry and frames | `schematics/fig02_bearing_frames.tex` |
| Figure 3, conservation-audit structure | `schematics/fig_energy_audit.tex` |
| Figures 4--5, energy ledger, closure, channels, power residual | `figdata/render_audit.py`; `fig_ledger_100ms.csv`; `channels_100ms.csv` |
| Figure 6, transient time history | `figdata/render_dyn_ts.py`; `ob_timehistory_irc1.csv` |
| Figure 7, azimuthal comparison | `figdata/render_dyn_split.py`; `fig_dyn_*.csv` |
| Figure 8, contact-scale constitutive models | `figdata/render_discussion.py`; `show_*.csv` |
| Figure 9, differentiability and dynamics | `figdata/render_discussion.py`; `show_*.csv` |
| Figure 10, speed dependence | `figdata/render_speed_dependence.py`; `openbeard_qs_scan.csv` |
| Figure 11, interference-fit relief | `figdata/render_discussion.py`; `fig7*.csv` |
| Figure 12, transient spin/roll | `figdata/render_spinroll.py`; `fig10_spinroll.csv` |
| Figure 13, race-control emergence | `figdata/render_emergence.py`; `fig_emergence.csv` |

`figdata/export_figdata.jl` and `figdata/export_showcase.jl` regenerate the
OpenBEARD-derived CSV inputs. `figdata/render_dyn.py` is also retained as the
single-page four-panel alternative to the two-part production layout.

## Table map

| Paper table | Reproduction source |
|---|---|
| Table 1, benchmark inputs | `tables/table1_data.jl` and `vv_adore/adore_case.jl` / `vv_adore/nasa_case.jl` |
| Table 2, conservation audit | `tables/make_audit_tables.jl`, `tables/make_fig_ledger_100ms.jl`, and `tables/channels_100ms.jl` |
| Table 3, quasi-static and transient comparison | `tables/make_section32.jl` and `figdata/export_figdata.jl` |
| Table 4, deterministic sensitivity screen | `tables/review2_q5_large_sensitivity_scan.jl`; archived summary CSV files in `tables/` |

All Julia scripts should be launched from the repository root with
`julia --project=.` so that they use the pinned `Project.toml` and
`Manifest.toml` environment.
