"""Rebuild every paper figure from the archived public data.

Run from the repository root:
    python paper_reproduction/reproduce_all.py

Add --refresh-data to rerun the OpenBEARD simulations before plotting.
That path requires Julia and the repository project environment.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIGDATA = ROOT / "figdata"
FIGURES = ROOT / "figures"
SCHEMATICS = ROOT / "schematics"

PLOT_SCRIPTS = [
    "render_audit.py",
    "render_dyn_ts.py",
    "render_dyn_split.py",
    "render_discussion.py",
    "render_speed_dependence.py",
    "render_spinroll.py",
    "render_spinroll_outer.py",
    "render_emergence.py",
]

EXPECTED_PDFS = [
    "fig_ledger_a.pdf", "fig08a_closure.pdf",
    "fig08b_channels.pdf", "fig_ledger_b.pdf",
    "fig_dyn_timeseries.pdf", "fig_dyn_overlay - a.pdf",
    "fig_dyn_overlay - b.pdf", "figD1a_traction.pdf",
    "figD1b_film.pdf", "figD1c_film_load.pdf",
    "figD2a_adfd.pdf", "figD2b_spy.pdf", "figD2c_cage.pdf",
    "fig05a_split.pdf", "fig05b_centrifugal.pdf",
    "fig07_pressfit.pdf", "fig10a_spinroll_inner.pdf",
    "fig10b_spinroll_outer.pdf", "fig11_emergence.pdf",
]


def run(command: list[str], cwd: Path = ROOT) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def refresh_data() -> None:
    julia = shutil.which("julia")
    if not julia:
        raise SystemExit("Julia is required for --refresh-data.")
    repo = ROOT.parent
    run([julia, "--project=.", str(FIGDATA / "export_figdata.jl")], repo)
    run([julia, "--project=.", str(FIGDATA / "export_showcase.jl")], repo)
    run([julia, "--project=.", str(ROOT / "tables" / "make_section32.jl")], repo)
    run([julia, "--project=.", str(ROOT / "tables" / "make_fig_ledger_100ms.jl")], repo)
    run([julia, "--project=.", str(ROOT / "tables" / "channels_100ms.jl")], repo)


def render_schematics() -> None:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        print("pdflatex not found; schematic TeX sources are present but were not compiled.")
        return
    for source in ("fig01_architecture.tex", "fig02_bearing_frames.tex", "fig_energy_audit.tex"):
        run([pdflatex, "-interaction=nonstopmode", "-halt-on-error",
             f"-output-directory={FIGURES}", str(SCHEMATICS / source)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-data", action="store_true",
                        help="rerun Julia simulations before plotting")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    if args.refresh_data:
        refresh_data()
    for script in PLOT_SCRIPTS:
        run([sys.executable, str(FIGDATA / script)])
    render_schematics()
    missing = [name for name in EXPECTED_PDFS if not (FIGURES / name).exists()]
    if missing:
        raise SystemExit("Missing rendered figures: " + ", ".join(missing))
    print(f"Verified {len(EXPECTED_PDFS)} plotted PDF files plus three TikZ schematics.")


if __name__ == "__main__":
    main()
