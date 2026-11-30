"""Analysis: WHAM PMFs and geometric-route free-energy assembly.

Mirrors the ``US_protocol_template`` analysis (geometric route + umbrella
sampling + WHAM), deliberately not a3fe's alchemical MBAR. WHAM turns each
stage's window histograms into a PMF (:mod:`gluebind.analysis.wham`); the PMFs
are averaged across replicates (:mod:`gluebind.analysis.pmf`); and the
geometric-route integrals (:mod:`gluebind.analysis.free_energy`) turn each PMF
into a contribution, summed into the standard-state binding free energy.
"""

from __future__ import annotations

from gluebind.analysis.context import (
    ANALYSIS_DIRNAME,
    PLOT_SUFFIXES,
    AnalysisContext,
    WindowSeries,
    best_effort,
    clear_plots,
)
from gluebind.analysis.free_energy import (
    binding_free_energy,
    boresch_contribution,
    combine_errors,
    integrands,
    rmsd_contribution,
    separation_contribution,
    standard_state_correction,
)
from gluebind.analysis.overlap import (
    coverage_gap,
    overlap_coefficient,
    report_cv_overlap,
)
from gluebind.analysis.pmf import average_pmfs, detect_equilibration, pmf_minimum
from gluebind.analysis.provider import WhamPmfProvider, wham_units
from gluebind.analysis.red_times import red_discard_rows, report_red_times
from gluebind.analysis.wham import (
    build_wham_command,
    load_pmf,
    run_wham,
    write_metafile,
)

__all__ = [
    "rmsd_contribution",
    "boresch_contribution",
    "separation_contribution",
    "standard_state_correction",
    "integrands",
    "binding_free_energy",
    "combine_errors",
    "average_pmfs",
    "detect_equilibration",
    "pmf_minimum",
    "write_metafile",
    "build_wham_command",
    "run_wham",
    "load_pmf",
    "WhamPmfProvider",
    "wham_units",
    "ANALYSIS_DIRNAME",
    "PLOT_SUFFIXES",
    "AnalysisContext",
    "WindowSeries",
    "best_effort",
    "clear_plots",
    "red_discard_rows",
    "report_red_times",
    "coverage_gap",
    "overlap_coefficient",
    "report_cv_overlap",
]
