"""How much equilibration each window shed, and where it went.

Two different discards reduce a window's recorded samples to what WHAM reads,
and they stack rather than being alternatives:

* ``equil_discard_ns`` is stepped *before recording begins*, so it never reaches
  a file and is only knowable from the config.
* RED truncation happens at analysis, writing a shortened copy into ``RED/``
  beside the raw timeseries.

RED's cut index is not persisted, but it does not need to be. A timeseries is
``[sample_index, cv_value]`` rows, and the truncated copy keeps the original
indices, so the first index in the ``RED/`` file *is* the number of samples
discarded. That costs one line of each file rather than a full parse, and keeps
the whole of this step inside the analysis package with no change to the
sampling path.
"""

from __future__ import annotations

import csv
import pathlib

RED_TIMES_FILENAME = "red_times.csv"
RED_TIMES_PLOT_FILENAME = "red_times.png"

FIELDNAMES = (
    "stage",
    "cv_type",
    "dof",
    "replicate",
    "window",
    "centre",
    "red_applied",
    "samples_recorded",
    "samples_discarded",
    "samples_used",
    "red_discard_ns",
    "fixed_discard_ns",
    "total_discard_ns",
)


def ns_per_sample(config) -> float:
    """Simulated time between consecutive CV samples, in ns."""
    sampling = config.sampling
    return sampling.sample_interval_steps * sampling.timestep_fs * 1e-6


def first_sample_index(path: str | pathlib.Path) -> int | None:
    """The first sample index in a timeseries, read without parsing the file.

    ``None`` when the file holds no data rows.
    """
    with open(path) as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                return int(float(stripped.split()[0]))
    return None


def count_samples(path: str | pathlib.Path) -> int:
    """Data rows in a timeseries. Sequential read, no float parsing."""
    with open(path) as handle:
        return sum(
            1 for line in handle if line.strip() and not line.strip().startswith("#")
        )


def red_discard_rows(context) -> list[dict]:
    """One row per window describing what was discarded before WHAM saw it."""
    per_sample = ns_per_sample(context.config)
    rows: list[dict] = []
    for series in context.all_series():
        schedule = context.config.sampling.for_cv(series.cv_type, series.stage_name)
        recorded = count_samples(series.raw_path)
        if series.red_applied:
            start = first_sample_index(series.used_path)
            raw_start = first_sample_index(series.raw_path) or 0
            discarded = 0 if start is None else start - raw_start
        else:
            discarded = 0
        red_ns = discarded * per_sample
        fixed_ns = float(schedule.equil_discard_ns)
        rows.append(
            {
                "stage": series.stage_name,
                "cv_type": series.cv_type,
                "dof": series.dof or "",
                "replicate": series.replicate,
                "window": series.label,
                "centre": series.centre,
                "red_applied": series.red_applied,
                "samples_recorded": recorded,
                "samples_discarded": discarded,
                "samples_used": recorded - discarded,
                "red_discard_ns": red_ns,
                "fixed_discard_ns": fixed_ns,
                # The two stack: the window dropped fixed_discard_ns before
                # recording, and RED then truncated what was recorded.
                "total_discard_ns": red_ns + fixed_ns,
            }
        )
    return rows


def write_red_times(rows, path: str | pathlib.Path) -> pathlib.Path:
    """Write the discard rows as CSV."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_red_times(axes, rows) -> None:
    """Histogram RED's discarded time onto ``axes``, one per CV type."""
    by_cv: dict[str, list[float]] = {}
    for row in rows:
        if row["red_applied"]:
            by_cv.setdefault(row["cv_type"], []).append(row["red_discard_ns"])

    for ax, (cv_type, values) in zip(axes, sorted(by_cv.items()), strict=False):
        ax.hist(values, bins=min(20, max(5, len(values) // 2)), color="tab:blue")
        ax.set_title(f"{cv_type} ({len(values)} windows)")
        ax.set_xlabel("RED discard (ns)")
        ax.set_ylabel("windows")


def plot_red_times(rows, path: str | pathlib.Path) -> pathlib.Path | None:
    """Render the RED discard distributions, or ``None`` if RED ran nowhere."""
    from matplotlib.figure import Figure  # lazy: plotting is optional

    cv_types = sorted({row["cv_type"] for row in rows if row["red_applied"]})
    if not cv_types:
        return None

    from gluebind.analysis.plots import FIGURE_DPI

    path = pathlib.Path(path)
    fig = Figure(figsize=(4.2 * len(cv_types), 3.6), layout="constrained")
    axes = fig.subplots(1, len(cv_types), squeeze=False)[0]
    draw_red_times(axes, rows)
    fig.suptitle("Equilibration removed by RED")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    return path


def report_red_times(context, output_dir: str | pathlib.Path | None = None) -> dict:
    """Write ``red_times.csv`` and its histogram; return what was produced."""
    out = pathlib.Path(output_dir) if output_dir is not None else context.analysis_dir
    rows = red_discard_rows(context)
    return {
        "rows": rows,
        "csv": write_red_times(rows, out / RED_TIMES_FILENAME),
        "plot": plot_red_times(rows, out / RED_TIMES_PLOT_FILENAME),
    }


__all__ = [
    "RED_TIMES_FILENAME",
    "RED_TIMES_PLOT_FILENAME",
    "FIELDNAMES",
    "ns_per_sample",
    "first_sample_index",
    "count_samples",
    "red_discard_rows",
    "write_red_times",
    "draw_red_times",
    "plot_red_times",
    "report_red_times",
]
