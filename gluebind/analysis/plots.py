"""Figures for the analysis pipeline.

Every figure is drawn through ``matplotlib.figure.Figure`` rather than pyplot,
matching :mod:`gluebind.stage_centres` and :mod:`gluebind.selection.rmsf`: no
global backend state to configure, nothing to close, and it works on a headless
compute node without an ``Agg`` incantation. matplotlib is imported lazily, so
``import gluebind`` stays cheap and a missing plotting stack costs only the
plots.

The conventions here are followed by the later QC figures. One file per stage;
replicates drawn individually with the mean over them, because the spread
between independent repeats is the most informative convergence diagnostic
available at no cost; axis labels carrying units; and a title naming the stage.
"""

from __future__ import annotations

import pathlib

PMF_DIRNAME = "pmfs"
FIGURE_DPI = 130
"""Matches the prep figures, so every PNG in a run is the same resolution."""

# One per replicate, cycled. Deliberately not a sequential colormap: replicates
# are exchangeable, so nothing should suggest an ordering between them.
REPLICATE_COLOURS = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:brown",
)
MEAN_COLOUR = "0.15"
"""Near-black, legible against every replicate colour in light and dark."""
SEM_COLOUR = "0.5"
SEM_ALPHA = 0.2


def pmf_sem(per_replicate):
    """Standard error of the mean across replicates, or ``None`` for one.

    The spread between independent repeats, matching how ``dg_bind_sem`` is
    defined. A single replicate has no spread to report, so the band is omitted
    rather than drawn as zero, which would suggest a precision never measured.

    Bins that are ``inf`` in any replicate - below ``window_min``, where no
    window sampled - yield a non-finite SEM, and matplotlib leaves those out of
    the band rather than drawing it to infinity.
    """
    import numpy as np

    if len(per_replicate) < 2:
        return None
    values = np.asarray(per_replicate, dtype=float)
    with np.errstate(invalid="ignore"):
        # inf - inf in the unsampled bins is expected, and gives nan there.
        return values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])


def cv_axis_label(cv_type: str) -> str:
    """The x-axis label for a CV, with the units its PMF is computed in."""
    if cv_type == "boresch":
        return "collective variable (rad)"
    if cv_type == "rmsd":
        return "RMSD (nm)"
    if cv_type == "separation":
        return "separation (nm)"
    raise ValueError(f"unknown cv_type {cv_type!r}")


def draw_pmf(ax, stage_pmf) -> None:
    """Draw one stage's PMF onto ``ax``, replicates overlaid on their mean.

    Separate from :func:`plot_pmf` so the content can be asserted against a real
    axes without rendering a file.
    """
    import numpy as np

    cv = np.asarray(stage_pmf.cv, dtype=float)
    mean = np.asarray(stage_pmf.mean, dtype=float)
    multiple = len(stage_pmf.per_replicate) > 1

    # Behind everything else, so no curve is obscured by it.
    sem = pmf_sem(stage_pmf.per_replicate)
    if sem is not None:
        ax.fill_between(
            cv,
            mean - sem,
            mean + sem,
            color=SEM_COLOUR,
            alpha=SEM_ALPHA,
            lw=0,
            label="± SEM",
        )

    for index, (replicate, values) in enumerate(
        zip(stage_pmf.replicates, stage_pmf.per_replicate, strict=False)
    ):
        ax.plot(
            cv,
            np.asarray(values, dtype=float),
            color=REPLICATE_COLOURS[index % len(REPLICATE_COLOURS)],
            lw=1.0,
            alpha=0.75,
            label=f"run_{replicate:02d}",
        )

    # Drawn last so it reads on top of the replicates. With a single replicate
    # this is the only curve, and labelling it "mean" would overstate it.
    ax.plot(
        cv,
        mean,
        color=MEAN_COLOUR,
        lw=2.0,
        label="mean" if multiple else None,
    )

    title = stage_pmf.stage_name
    if stage_pmf.dof is not None and stage_pmf.dof != stage_pmf.stage_name:
        title = f"{stage_pmf.stage_name} ({stage_pmf.dof})"
    ax.set_title(title)
    ax.set_xlabel(cv_axis_label(stage_pmf.cv_type))
    ax.set_ylabel("PMF (kcal/mol)")
    if multiple:
        ax.legend(frameon=False, fontsize=9)


def plot_pmf(stage_pmf, path: str | pathlib.Path) -> pathlib.Path:
    """Render one stage's PMF to ``path``, returning it."""
    from matplotlib.figure import Figure  # lazy: plotting is optional

    path = pathlib.Path(path)
    fig = Figure(figsize=(6.4, 4.2), layout="constrained")
    draw_pmf(fig.subplots(), stage_pmf)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    return path


def plot_pmfs(
    context, output_dir: str | pathlib.Path | None = None
) -> list[pathlib.Path]:
    """Draw every recorded stage PMF, returning the files written.

    Returns an empty list when nothing has been analysed, rather than raising:
    a run with no PMFs has nothing to plot, which is not an error.
    """
    out = (
        pathlib.Path(output_dir)
        if output_dir is not None
        else context.subdir(PMF_DIRNAME)
    )
    written = []
    for stage_name, stage_pmf in context.pmfs.items():
        written.append(plot_pmf(stage_pmf, out / f"{stage_name}.png"))
    return written


__all__ = [
    "PMF_DIRNAME",
    "FIGURE_DPI",
    "REPLICATE_COLOURS",
    "MEAN_COLOUR",
    "SEM_COLOUR",
    "SEM_ALPHA",
    "cv_axis_label",
    "pmf_sem",
    "draw_pmf",
    "plot_pmf",
    "plot_pmfs",
]
