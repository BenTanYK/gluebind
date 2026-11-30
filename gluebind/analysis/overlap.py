"""Whether the windows of a stage actually cover the CV axis they sample.

WHAM stitches per-window histograms into one PMF, and can only do so where
windows put samples. A stretch of the axis nobody sampled is a stretch where
the PMF is invented rather than measured.

The checks here were calibrated against 150 healthy stages of the lenalidomide
benchmark [1]

**Order adjacent pairs by sampled mean, not by configured centre.** RMSD
restraints are soft relative to the free-energy gradient, so sampled means do
not follow the centres and can even reverse. By centre, a healthy stage shows
pairs at 0.03 overlap; by mean, its worst is 0.44.

1] B. Tan, A. Ciulli and J. Michel, J. Chem. Theory Comput., (2026),
22(21), 11662-11675.
"""

from __future__ import annotations

import csv
import pathlib
import warnings

from gluebind.analysis.provider import wham_units

CV_HISTOGRAM_DIRNAME = "cv_histograms"
OVERLAP_FILENAME = "overlap_quality.csv"

OVL_BINS = 50
"""Bins for one pair's overlap coefficient.
"""

GAP_BIN_FRACTION = 0.25
"""Coverage-gap bin width, as a fraction of the median window sd.

Scaling to the window width rather than fixing a bin count is what makes the
metric independent of how many windows a stage has. On a fixed 199-bin grid a
healthy 5-window Boresch stage shows a 7-bin gap purely because fewer windows
spread fewer samples over the same bins.
"""

GAP_WARN_SD = 1.0
"""Longest empty run, in median window sd, that triggers the coverage warning.

Healthy benchmark stages reach 0.25 sd and are 0.00 throughout CRBN; the two
genuine failures score 33.0 and 71.2. The threshold sits in a wide empty margin,
so it needs no tuning.
"""

ROBUST_PERCENTILES = (0.1, 99.9)
"""Range the gap is measured over, so one stray frame cannot manufacture a gap."""

FIELDNAMES = (
    "stage",
    "cv_type",
    "replicate",
    "window",
    "centre",
    "n_samples",
    "mean",
    "sd",
    "sd_ratio",
    "ovl_to_next",
)


def overlap_coefficient(a, b, bins: int = OVL_BINS) -> float:
    """Shared area of two normalised histograms, from 0 (disjoint) to 1.

    Reads directly as the fraction of overlapping area. A Gaussian closed form
    would avoid binning but assumes unimodality, and a window stuck in a second
    basin is exactly what this is meant to expose.
    """
    import numpy as np

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    if hi <= lo:
        return 1.0  # both windows sat on a single value, and the same one
    edges = np.linspace(lo, hi, bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    return float(np.minimum(pa, pb).sum() * (edges[1] - edges[0]))


def coverage_gap(samples) -> float:
    """Longest run of unsampled CV, in units of the median window sd.

    ``samples`` is one array per window. Returns 0.0 when the stage is too
    degenerate to assess - a single window, or windows with no spread.
    """
    import numpy as np

    arrays = [np.asarray(s, dtype=float) for s in samples]
    arrays = [a[np.isfinite(a)] for a in arrays]
    arrays = [a for a in arrays if a.size > 1]
    if len(arrays) < 2:
        return 0.0

    sd = float(np.median([a.std(ddof=1) for a in arrays]))
    if not np.isfinite(sd) or sd <= 0.0:
        return 0.0

    pooled = np.concatenate(arrays)
    lo, hi = np.percentile(pooled, ROBUST_PERCENTILES)
    if hi <= lo:
        return 0.0
    pooled = pooled[(pooled >= lo) & (pooled <= hi)]

    width = sd * GAP_BIN_FRACTION
    counts, _ = np.histogram(pooled, bins=np.arange(lo, hi + width, width))
    longest = run = 0
    for count in counts:
        run = run + 1 if count == 0 else 0
        longest = max(longest, run)
    return longest * width / sd


def window_samples(series):
    """The CV values WHAM read for one window."""
    import numpy as np

    data = np.loadtxt(series.used_path)
    if data.ndim == 1:  # a single row survives as 1-D
        data = data.reshape(1, -1)
    return data[:, 1]


def stage_overlap(series_list, samples_by_window) -> tuple[list[dict], dict]:
    """Per-window rows and a stage summary, for one stage and replicate."""
    import numpy as np

    ordered = sorted(
        zip(series_list, samples_by_window, strict=True),
        key=lambda pair: float(np.mean(pair[1])) if len(pair[1]) else np.inf,
    )
    sds = [
        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        for _series, values in ordered
    ]
    median_sd = float(np.median(sds)) if sds else 0.0

    rows = []
    for index, (series, values) in enumerate(ordered):
        following = ordered[index + 1][1] if index + 1 < len(ordered) else None
        rows.append(
            {
                "stage": series.stage_name,
                "cv_type": series.cv_type,
                "replicate": series.replicate,
                "window": series.label,
                # In WHAM units, so it is comparable with the samples: an RMSD
                # centre is Å in the config but its timeseries is nm.
                "centre": wham_units(
                    series.cv_type, series.centre, series.force_constant
                )[0],
                "n_samples": int(len(values)),
                "mean": float(np.mean(values)) if len(values) else float("nan"),
                "sd": sds[index],
                "sd_ratio": sds[index] / median_sd if median_sd > 0 else float("nan"),
                "ovl_to_next": (
                    overlap_coefficient(values, following)
                    if following is not None
                    else float("nan")
                ),
            }
        )

    first = series_list[0]
    centres = [row["centre"] for row in rows]
    means = [row["mean"] for row in rows if np.isfinite(row["mean"])]
    worst = max(rows, key=lambda row: row["sd_ratio"]) if rows else None
    gap = coverage_gap(samples_by_window)
    summary = {
        "stage": first.stage_name,
        "cv_type": first.cv_type,
        "replicate": first.replicate,
        "n_windows": len(rows),
        "gap_sd": gap,
        "gap_warned": gap > GAP_WARN_SD,
        "widest_window": worst["window"] if worst else None,
        "widest_sd_ratio": worst["sd_ratio"] if worst else float("nan"),
        "configured_min": min(centres) if centres else float("nan"),
        "configured_max": max(centres) if centres else float("nan"),
        "sampled_min": min(means) if means else float("nan"),
        "sampled_max": max(means) if means else float("nan"),
    }
    return rows, summary


def warn_about_coverage(summary) -> None:
    """Warn when a stage leaves a stretch of its CV axis unsampled."""
    if not summary["gap_warned"]:
        return
    warnings.warn(
        f"stage {summary['stage']!r} {summary['replicate']:02d} leaves a gap of "
        f"{summary['gap_sd']:.1f} window widths in its sampled range, so WHAM "
        "extrapolates the PMF across it rather than measuring it. The widest "
        f"window is {summary['widest_window']!r} at "
        f"{summary['widest_sd_ratio']:.0f}x the typical spread, which is the "
        "likely cause - check whether it stayed intact. "
        "See analysis/cv_histograms/overlap_quality.csv.",
        stacklevel=2,
    )


def write_overlap_quality(rows, path: str | pathlib.Path) -> pathlib.Path:
    """Write the per-window overlap rows as CSV."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_cv_histograms(ax, series_list, samples_by_window) -> None:
    """Draw one stage's per-window sample histograms on a shared axis."""
    import numpy as np

    from gluebind.analysis.plots import REPLICATE_COLOURS, cv_axis_label

    for index, (_series, values) in enumerate(
        zip(series_list, samples_by_window, strict=True)
    ):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        ax.hist(
            values,
            bins=40,
            density=True,
            histtype="stepfilled",
            alpha=0.45,
            color=REPLICATE_COLOURS[index % len(REPLICATE_COLOURS)],
            lw=0,
        )
    ax.set_xlabel(cv_axis_label(series_list[0].cv_type))
    ax.set_ylabel("density")
    ax.set_yticks([])


def plot_cv_histograms(
    series_list, samples_by_window, summary, path: str | pathlib.Path
) -> pathlib.Path:
    """Render one stage and replicate's window histograms."""
    from matplotlib.figure import Figure  # lazy: plotting is optional

    from gluebind.analysis.plots import FIGURE_DPI

    path = pathlib.Path(path)
    fig = Figure(figsize=(7.2, 3.8), layout="constrained")
    ax = fig.subplots()
    draw_cv_histograms(ax, series_list, samples_by_window)
    title = (
        f"{summary['stage']} run_{summary['replicate']:02d} - "
        f"{summary['n_windows']} windows"
    )
    if summary["gap_warned"]:
        title += f" - GAP {summary['gap_sd']:.1f} widths"
    ax.set_title(title, color="tab:red" if summary["gap_warned"] else "black")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    return path


def report_cv_overlap(context, output_dir: str | pathlib.Path | None = None) -> dict:
    """Histogram each stage's CV samples and check its coverage.

    Computed per replicate, never pooled: replicates that equilibrated
    independently have their own window centres.
    """
    out = (
        pathlib.Path(output_dir)
        if output_dir is not None
        else context.subdir(CV_HISTOGRAM_DIRNAME)
    )
    rows: list[dict] = []
    summaries: list[dict] = []
    plots: list[pathlib.Path] = []

    for (stage_name, replicate), series_list in sorted(context.series.items()):
        if not series_list:
            continue
        samples = [window_samples(series) for series in series_list]
        stage_rows, summary = stage_overlap(series_list, samples)
        rows.extend(stage_rows)
        summaries.append(summary)
        warn_about_coverage(summary)
        plots.append(
            plot_cv_histograms(
                series_list,
                samples,
                summary,
                out / f"{stage_name}_run{replicate:02d}.png",
            )
        )

    return {
        "rows": rows,
        "summaries": summaries,
        "csv": write_overlap_quality(rows, out / OVERLAP_FILENAME),
        "plots": plots,
    }


__all__ = [
    "CV_HISTOGRAM_DIRNAME",
    "OVERLAP_FILENAME",
    "OVL_BINS",
    "GAP_BIN_FRACTION",
    "GAP_WARN_SD",
    "FIELDNAMES",
    "overlap_coefficient",
    "coverage_gap",
    "window_samples",
    "stage_overlap",
    "warn_about_coverage",
    "write_overlap_quality",
    "draw_cv_histograms",
    "plot_cv_histograms",
    "report_cv_overlap",
]
