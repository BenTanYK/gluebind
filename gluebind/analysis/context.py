"""Shared plumbing for the analysis steps: where their inputs and outputs live.

:class:`Calculation` builds one :class:`AnalysisContext` and hands it to each
analysis step, so a step is a pure function of ``(context, output_dir)`` and can
be unit-tested against a fixture directory with no calculation, backend or
scheduler behind it.

A step locates a window's CV samples through :class:`WindowSeries` rather than
by walking the run directory or by re-reading the WHAM metafiles.
:class:`~gluebind.analysis.provider.WhamPmfProvider` already resolves exactly
which file each window contributes, so recording that is both cheaper and
impossible to drift out of sync with what WHAM actually consumed. It also keeps
the steps working across the directory-layout changes that older runs predate.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import warnings
from collections.abc import Generator, Iterator, Sequence

ANALYSIS_DIRNAME = "analysis"
"""Everything the analysis writes lives under this directory in the run root.

Keeping it in one place is what makes ``clear_plotting()`` safe: it can delete
the plots the analysis made without reaching the prep artefacts (the RMSF
reports and the Boresch distribution figures) that live under ``prep/``.
"""


PLOT_SUFFIXES = (".png",)
"""Figure extensions :func:`clear_plots` removes. Data files are never touched."""


def clear_plots(analysis_dir: str | pathlib.Path) -> list[pathlib.Path]:
    """Delete the figures under ``analysis_dir``, returning what was removed.

    Only files whose suffix is in :data:`PLOT_SUFFIXES` go; ``analysis.json``
    and the QC tables stay, being small and expensive to recompute.

    A directory emptied by the removal is pruned, and so is its parent if that
    leaves it empty in turn, up to but never including ``analysis_dir``. A
    directory that was already empty is left alone: this only tidies up after
    itself, rather than cleaning the tree generally.

    Confinement to one directory is the safety property here: the RMSF reports
    and Boresch distribution figures under ``prep/`` are preparation artefacts,
    not analysis output, so a glob over the whole run would delete things no
    re-analysis would put back.
    """
    analysis_dir = pathlib.Path(analysis_dir)
    removed: list[pathlib.Path] = []
    if not analysis_dir.is_dir():
        return removed

    for path in sorted(analysis_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in PLOT_SUFFIXES:
            path.unlink()
            removed.append(path)

    # Deepest first, walking up from each directory a removal emptied, so a
    # directory left holding only now-empty directories goes too.
    touched = {path.parent for path in removed}
    for directory in sorted(touched, key=lambda p: len(p.parts), reverse=True):
        current = directory
        while (
            current != analysis_dir and current.is_dir() and not any(current.iterdir())
        ):
            current.rmdir()
            current = current.parent
    return removed


@dataclasses.dataclass(frozen=True)
class WindowSeries:
    """Where one window's CV samples live, as WHAM consumed them.

    ``centre`` and ``force_constant`` are in the config's units (Å for RMSD, nm
    for separation, rad for Boresch) rather than the nm/rad WHAM works in, so a
    step reporting them speaks the same units as the user's YAML.
    """

    stage_name: str
    cv_type: str
    dof: str | None
    replicate: int
    label: str
    centre: float
    force_constant: float
    raw_path: pathlib.Path
    """The window's full CV timeseries, before any RED truncation."""
    used_path: pathlib.Path
    """What WHAM read: the RED-truncated copy, or ``raw_path`` when RED is off."""
    red_method: str = "none"
    """How the cut was chosen: ``"none"``, ``"detected"`` or ``"fallback"``.

    The discard alone cannot tell these apart - a fallback truncation looks
    exactly like a detection of the same length - and they mean very different
    things about the window.
    """

    @property
    def red_applied(self) -> bool:
        """Whether RED truncation produced a separate file for this window."""
        return self.used_path != self.raw_path


@dataclasses.dataclass(frozen=True)
class StagePmf:
    """One stage's PMFs, as the free energy was computed from them.

    Recorded in memory while :meth:`Calculation.free_energy` iterates, rather
    than re-read from ``pmf_runNN.txt`` afterwards: it then works for any PMF
    provider, including ones that never write a file, and cannot disagree with
    the numbers that produced ΔG°.

    ``cv`` is in WHAM units - nm for RMSD and separation, rad for Boresch - and
    the free energies are kcal/mol. ``per_replicate`` is aligned with
    ``replicates``, and is empty when the provider returned only a mean PMF.
    """

    stage_name: str
    cv_type: str
    dof: str | None
    cv: Sequence[float]
    mean: Sequence[float]
    replicates: Sequence[int]
    per_replicate: Sequence[Sequence[float]]


class AnalysisContext:
    """Everything an analysis step needs, resolved once by the calculation.

    ``stages`` is a sequence of ``(group, stage)`` pairs as
    ``Calculation._iter_stages`` yields them. They are held structurally rather
    than imported, so this module stays independent of ``gluebind.runners``.

    ``restraint_minima`` is ``{replicate: {dof: rad}}``: the centre each Boresch
    restraint was applied at, which every Boresch term is integrated about.
    """

    def __init__(
        self,
        run_dir: str | pathlib.Path,
        config,
        stages: Sequence[tuple[object, object]] = (),
        *,
        series: dict[tuple[str, int], list[WindowSeries]] | None = None,
        pmfs: dict[str, StagePmf] | None = None,
        restraint_minima: dict[int, dict[str, float]] | None = None,
    ) -> None:
        self.run_dir = pathlib.Path(run_dir)
        self.config = config
        self.stages = list(stages)
        self.series = series if series is not None else {}
        self.pmfs = pmfs if pmfs is not None else {}
        self.restraint_minima = restraint_minima if restraint_minima is not None else {}

    @property
    def analysis_dir(self) -> pathlib.Path:
        """The run's ``analysis/`` directory, created on demand."""
        path = self.run_dir / ANALYSIS_DIRNAME
        path.mkdir(parents=True, exist_ok=True)
        return path

    def subdir(self, name: str) -> pathlib.Path:
        """A named directory under ``analysis/``, created on demand."""
        path = self.analysis_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def series_for(self, stage_name: str, replicate: int) -> list[WindowSeries]:
        """The windows of one stage and replicate, ordered as WHAM saw them."""
        return list(self.series.get((stage_name, replicate), ()))

    def all_series(self) -> Iterator[WindowSeries]:
        """Every recorded window, across all stages and replicates."""
        for entries in self.series.values():
            yield from entries

    def stage_names(self) -> list[str]:
        """The stage names that have recorded samples, in first-seen order."""
        seen: dict[str, None] = {}
        for stage_name, _replicate in self.series:
            seen.setdefault(stage_name, None)
        return list(seen)


@contextlib.contextmanager
def best_effort(step: str) -> Generator[None]:
    """Run one analysis step, warning instead of raising if it fails.

    The free energy is the result the user cannot afford to lose, so a QC step
    that cannot read its inputs - or a plotting backend that will not import -
    must never take ``analyse()`` down with it.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - a QC step must not lose the dG
        warnings.warn(
            f"analysis step {step!r} failed and was skipped: {exc!r}",
            stacklevel=3,
        )
