"""GPU time per stage, recovered from what the MD workers already report.

Every MD worker attaches an OpenMM ``StateDataReporter`` with ``speed=True``,
so each job's log ends with the rate it sustained. The GPU time for a job is
then ``simulated_ns / speed_ns_per_day * 24``, which needs no new instrument
and works on runs that already finished.

What it does not cover, deliberately:

* **Queue time is excluded** - this is time on the GPU, not turnaround.
* **Minimisation reports no speed**, so it contributes nothing. Neither do
  system build and solvation, which are short and not GPU-bound anyway.
* **One GPU per job is assumed**, which is the configured default. With more,
  these are node-hours rather than GPU-hours.

The reporters currently write to stdout, so the numbers land in whatever file
the scheduler captures. That couples this to the scheduler's naming, so the
parser prefers a ``state_data.csv`` written beside the job and falls back to
the capture file - which is what makes it work on existing runs.
"""

from __future__ import annotations

import csv
import pathlib

GPU_HOURS_FILENAME = "gpu_hours.csv"
GPU_HOURS_PLOT_FILENAME = "gpu_hours.png"
STATE_DATA_FILENAME = "state_data.csv"

CAPTURE_GLOBS = ("state_data.csv", "slurm-*.out", "*.o[0-9]*", "*.out")
"""Where a job's state data might live, best first.

``state_data.csv`` is the reporter's own file; the rest are scheduler stdout
captures - Slurm, then Grid Engine, then anything else.
"""

SPEED_COLUMN = "Speed (ns/day)"
TIME_COLUMN = "Time (ps)"

FIELDNAMES = (
    "group",
    "stage",
    "replicate",
    "job",
    "simulated_ns",
    "speed_ns_per_day",
    "gpu_hours",
)


def _split(line: str, separator: str) -> list[str]:
    return [field.strip().strip('"') for field in line.rstrip("\n").split(separator)]


def parse_state_data(path: str | pathlib.Path) -> list[dict] | None:
    """Rows of the last state-data block in a log, or ``None`` if it has none.

    The header is found by name rather than by position: window, production and
    steered-MD jobs report different column sets, and the header is not the
    first line - workers print their own notes before it.
    """
    text = pathlib.Path(path).read_text(errors="replace")
    header: list[str] | None = None
    separator = "\t"
    rows: list[dict] = []
    for line in text.splitlines():
        if SPEED_COLUMN in line and TIME_COLUMN in line:
            # A requeued job can hold several blocks; the last one wins.
            separator = "\t" if line.count("\t") >= line.count(",") else ","
            header = _split(line.lstrip("#"), separator)
            rows = []
            continue
        if header is None or not line.strip() or line.startswith("#"):
            continue
        fields = _split(line, separator)
        if len(fields) != len(header):
            continue
        rows.append(dict(zip(header, fields, strict=True)))
    return rows or None


def gpu_hours_for_job(path: str | pathlib.Path) -> dict | None:
    """``{simulated_ns, speed_ns_per_day, gpu_hours}`` for one job's log.

    Taken from the last row, where the reported speed is a settled average
    rather than the zero the first row always carries.
    """
    rows = parse_state_data(path)
    if not rows:
        return None
    for row in reversed(rows):
        try:
            speed = float(row[SPEED_COLUMN])
            simulated_ns = float(row[TIME_COLUMN]) / 1000.0
        except (KeyError, ValueError):
            continue
        if speed > 0.0:
            return {
                "simulated_ns": simulated_ns,
                "speed_ns_per_day": speed,
                "gpu_hours": simulated_ns / speed * 24.0,
            }
    return None


def find_job_log(job_dir: pathlib.Path) -> pathlib.Path | None:
    """The state-data file for one job directory, preferring the reporter's."""
    for pattern in CAPTURE_GLOBS:
        matches = sorted(job_dir.glob(pattern))
        if matches:
            return matches[-1]  # the most recent attempt
    return None


def describe_job(run_dir: pathlib.Path, job_dir: pathlib.Path) -> dict:
    """Which stage a job directory belongs to, from its path."""
    from gluebind.replicate import replicate_dirname

    parts = job_dir.relative_to(run_dir).parts
    group = parts[0] if parts else ""
    replicate: int | None = None
    for part in parts:
        for candidate in range(1, 100):
            if part == replicate_dirname(candidate):
                replicate = candidate
                break
        if replicate is not None:
            break
    # "rmsd/target_bulk" rather than "rmsd": the per-CV stages are what a user
    # compares, and lumping them loses that. A replicate directory is not a
    # stage, so "smd/run_01" stays "smd".
    second = parts[1] if len(parts) > 1 else ""
    named = second and second != replicate_dirname(replicate or 0) and group != "prep"
    stage = f"{group}/{second}" if named else group
    return {"group": group, "stage": stage, "replicate": replicate}


def gpu_hours_rows(run_dir: str | pathlib.Path) -> list[dict]:
    """One row per MD job that reported a speed."""
    run_dir = pathlib.Path(run_dir)
    seen: set[pathlib.Path] = set()
    rows: list[dict] = []
    for pattern in CAPTURE_GLOBS:
        for log in sorted(run_dir.rglob(pattern)):
            job_dir = log.parent
            if job_dir in seen or "analysis" in job_dir.relative_to(run_dir).parts:
                continue
            measured = gpu_hours_for_job(log)
            if measured is None:
                continue
            seen.add(job_dir)
            rows.append(
                {
                    **describe_job(run_dir, job_dir),
                    "job": str(job_dir.relative_to(run_dir)),
                    **measured,
                }
            )
    return rows


def aggregate_by_stage(rows) -> list[dict]:
    """Total GPU hours and job count per stage, most expensive first."""
    totals: dict[str, dict] = {}
    for row in rows:
        entry = totals.setdefault(
            row["stage"],
            {"stage": row["stage"], "group": row["group"], "jobs": 0, "gpu_hours": 0.0},
        )
        entry["jobs"] += 1
        entry["gpu_hours"] += row["gpu_hours"]
    return sorted(totals.values(), key=lambda e: -e["gpu_hours"])


def write_gpu_hours(rows, path) -> pathlib.Path:
    """Write the per-job rows as CSV."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_gpu_hours(ax, totals) -> None:
    """Horizontal bars of GPU hours per stage, most expensive at the top."""
    from gluebind.analysis.plots import REPLICATE_COLOURS

    labels = [entry["stage"] for entry in totals][::-1]
    values = [entry["gpu_hours"] for entry in totals][::-1]
    groups = [entry["group"] for entry in totals][::-1]
    order = sorted(set(groups))
    colours = [
        REPLICATE_COLOURS[order.index(g) % len(REPLICATE_COLOURS)] for g in groups
    ]

    ax.barh(labels, values, color=colours)
    for index, value in enumerate(values):
        ax.text(value, index, f" {value:.1f}", va="center", fontsize=9)
    ax.set_xlabel("GPU hours")
    ax.set_xlim(0, max(values) * 1.15 if values else 1.0)


def plot_gpu_hours(totals, path) -> pathlib.Path | None:
    """Render the per-stage breakdown, or ``None`` if nothing reported a speed."""
    if not totals:
        return None
    from matplotlib.figure import Figure  # lazy: plotting is optional

    from gluebind.analysis.plots import FIGURE_DPI

    path = pathlib.Path(path)
    height = max(2.4, 0.38 * len(totals) + 1.2)
    fig = Figure(figsize=(7.0, height), layout="constrained")
    ax = fig.subplots()
    draw_gpu_hours(ax, totals)
    total = sum(entry["gpu_hours"] for entry in totals)
    jobs = sum(entry["jobs"] for entry in totals)
    fig.suptitle(f"GPU hours by stage - {total:.1f} h over {jobs} jobs")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    return path


def report_gpu_hours(context, output_dir: str | pathlib.Path | None = None) -> dict:
    """Write ``gpu_hours.csv`` and its per-stage chart."""
    out = pathlib.Path(output_dir) if output_dir is not None else context.analysis_dir
    rows = gpu_hours_rows(context.run_dir)
    totals = aggregate_by_stage(rows)
    return {
        "rows": rows,
        "totals": totals,
        "total_gpu_hours": sum(entry["gpu_hours"] for entry in totals),
        "csv": write_gpu_hours(rows, out / GPU_HOURS_FILENAME),
        "plot": plot_gpu_hours(totals, out / GPU_HOURS_PLOT_FILENAME),
    }


__all__ = [
    "GPU_HOURS_FILENAME",
    "GPU_HOURS_PLOT_FILENAME",
    "STATE_DATA_FILENAME",
    "CAPTURE_GLOBS",
    "FIELDNAMES",
    "parse_state_data",
    "gpu_hours_for_job",
    "find_job_log",
    "describe_job",
    "gpu_hours_rows",
    "aggregate_by_stage",
    "write_gpu_hours",
    "draw_gpu_hours",
    "plot_gpu_hours",
    "report_gpu_hours",
]
