"""How the complex behaved while it was pulled apart.

Steered MD writes one ``.rst7`` per snapshot target, and those frames are the
exact structures that seed the separation windows - so anything wrong with them
is wrong with the umbrella sampling that follows. Nothing extra needs recording
during the pull: the frames already on disk carry everything plotted here.

Two things are worth knowing about what is measured:

* **The separation is recomputed from each frame, not taken from the target it
  was aimed at.** The gap between aimed and achieved is the instability signal.
  A real pull shows this: a frame aimed at 0.9 nm can sit at 1.16 nm, because
  the compression phase never reached its target.
* **Centroids are mass-weighted**, matching ``CustomCentroidBondForce``, which
  defaults to mass weighting when a group is added without weights. Geometric
  centroids are consistently ~0.007 nm short of the CV the pull actually
  restrained.
"""

from __future__ import annotations

import csv
import json
import pathlib
import warnings

SMD_DIRNAME = "smd"
SMD_TRACE_FILENAME = "smd_trace.csv"
GLUE_SELECTION = "resname MOL and not name H*"
"""Glue heavy atoms. The glue residue is named MOL by construction."""

FIELDNAMES = (
    "replicate",
    "target_nm",
    "separation_nm",
    "deviation_nm",
    "receptor_rmsd_nm",
    "target_rmsd_nm",
    "glue_rmsd_nm",
)


def open_frame(topology, coordinates):
    """A Universe for one SMD frame.

    Both formats are named explicitly: MDAnalysis infers neither ``.prm7`` nor
    ``.rst7`` from the extension.
    """
    import MDAnalysis as mda

    return mda.Universe(
        str(topology),
        str(coordinates),
        topology_format="PARM7",
        format="RESTRT",
    )


def load_frames(result_path) -> dict[float, pathlib.Path]:
    """``{target_nm: frame}`` from an SMD ``result.json``, by ascending target."""
    raw = json.loads(pathlib.Path(result_path).read_text())
    ordered = sorted(raw.items(), key=lambda kv: float(kv[0]))
    return {float(k): pathlib.Path(v) for k, v in ordered}


def missing_targets(targets, tolerance: float = 0.5) -> list[tuple[float, float]]:
    """Gaps in the snapshot grid, as ``(before, after)`` pairs.

    A frame is only written when the pull crosses its target, so a gap means the
    pull never reached it - which is a finding about the pull, not a reason to
    quietly plot fewer points. Detected against the grid's own modal spacing, so
    the SMD settings need not be consulted.
    """
    import numpy as np

    values = np.asarray(sorted(targets), dtype=float)
    if values.size < 3:
        return []
    steps = np.diff(values)
    spacing = float(np.median(steps))
    if spacing <= 0:
        return []
    return [
        (float(values[i]), float(values[i + 1]))
        for i, step in enumerate(steps)
        if step > spacing * (1.0 + tolerance) + 1e-9
    ]


def separation_nm(universe, rec_group, lig_group) -> float:
    """Mass-weighted centroid distance, minimum image, in nm."""
    import numpy as np
    from MDAnalysis.lib.distances import calc_bonds

    a = universe.atoms[list(rec_group)].center_of_mass()
    b = universe.atoms[list(lig_group)].center_of_mass()
    # Periodic: the two groups can sit in different images once pulled apart.
    distance = calc_bonds(
        np.asarray([a], dtype=np.float32),
        np.asarray([b], dtype=np.float32),
        box=universe.dimensions,
    )[0]
    return float(distance) / 10.0  # Å -> nm


def _rmsd_nm(mobile, reference, *, superposition: bool) -> float:
    from MDAnalysis.analysis.rms import rmsd

    return float(rmsd(mobile, reference, superposition=superposition)) / 10.0


def frame_metrics(universe, reference, groups) -> dict:
    """Separation and RMSDs for one frame, against the reference frame."""
    metrics = {
        "separation_nm": separation_nm(
            universe, groups["rec_group"], groups["lig_group"]
        )
    }
    for name in ("receptor", "target"):
        atoms = groups["protein_atoms"].get(name)
        if not atoms:
            metrics[f"{name}_rmsd_nm"] = float("nan")
            continue
        metrics[f"{name}_rmsd_nm"] = _rmsd_nm(
            universe.atoms[atoms].positions,
            reference.atoms[atoms].positions,
            superposition=True,
        )

    glue = groups["glue_atoms"]
    if glue:
        # Superimposed on the protein the glue is assigned to, not on itself:
        # the question is whether the glue stayed in its pocket during the pull,
        # not whether it changed shape.
        anchor = groups["protein_atoms"].get(groups["glue_assign_to"]) or []
        if anchor:
            from MDAnalysis.analysis.align import rotation_matrix

            mobile_com = universe.atoms[anchor].center_of_mass()
            ref_com = reference.atoms[anchor].center_of_mass()
            matrix, _ = rotation_matrix(
                universe.atoms[anchor].positions - mobile_com,
                reference.atoms[anchor].positions - ref_com,
            )
            # Superimposes the whole frame; safe because each frame gets its own
            # Universe, so nothing else sees the moved coordinates.
            universe.atoms.translate(-mobile_com)
            universe.atoms.rotate(matrix)
            universe.atoms.translate(ref_com)
        metrics["glue_rmsd_nm"] = _rmsd_nm(
            universe.atoms[glue].positions,
            reference.atoms[glue].positions,
            superposition=False,
        )
    else:
        metrics["glue_rmsd_nm"] = float("nan")
    return metrics


def resolve_groups(restraint_context, universe) -> dict:
    """Atom groups for the trace, from one replicate's restraint context."""
    ctx = restraint_context
    # The regions the pull actually held, so the trace reports the drift of what
    # was restrained rather than of the configured CV regions, which under the
    # custom-CV scheme are a different (smaller) set.
    bound = ctx["smd_hold"]
    glue = universe.select_atoms(GLUE_SELECTION).ix.tolist()
    glue_set = set(glue)
    # The glue rides in its assigned protein's RMSD group; split it back out so
    # the two are plotted separately.
    protein_atoms = {
        name: [i for i in atoms if i not in glue_set] for name, atoms in bound.items()
    }
    return {
        "rec_group": ctx["rec_group"],
        "lig_group": ctx["lig_group"],
        "protein_atoms": protein_atoms,
        "glue_atoms": glue,
        "glue_assign_to": ctx.get("glue_assign_to", "receptor"),
    }


def smd_trace(topology, frames, restraint_context, replicate: int = 1) -> list[dict]:
    """One row per SMD frame, measured against the first one."""
    targets = sorted(frames)
    if not targets:
        return []
    reference = open_frame(topology, frames[targets[0]])
    groups = resolve_groups(restraint_context, reference)

    rows = []
    for target in targets:
        universe = open_frame(topology, frames[target])
        metrics = frame_metrics(universe, reference, groups)
        rows.append(
            {
                "replicate": replicate,
                "target_nm": target,
                "deviation_nm": metrics["separation_nm"] - target,
                **metrics,
            }
        )
    return rows


def warn_about_pull(gaps, replicate: int) -> None:
    """Warn when the pull did not do what it was asked to."""
    if gaps:
        described = ", ".join(f"{a:g}-{b:g} nm" for a, b in gaps[:3])
        warnings.warn(
            f"steered MD for run_{replicate:02d} wrote no frames across "
            f"{described}: a frame is only written when the pull crosses its "
            "target, so the pull never reached these. Separation windows there "
            "start from a more distant frame than intended.",
            stacklevel=2,
        )


def write_smd_trace(rows, path) -> pathlib.Path:
    """Write the per-frame trace as CSV."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_smd_trace(axes, rows) -> None:
    """Draw the separation and RMSD panels for one pull."""
    import numpy as np

    targets = np.asarray([r["target_nm"] for r in rows], dtype=float)
    measured = np.asarray([r["separation_nm"] for r in rows], dtype=float)

    top, bottom = axes
    # Markers, not a line: each point is one captured frame, and a frame the
    # pull never reached shows as a gap here but would be invisible inside a
    # connecting line. The aimed trace stays a line - it is the continuous
    # reference the pull was asked to follow.
    top.plot(targets, targets, color="0.6", lw=1.0, ls="--", label="aimed", zorder=1)
    top.plot(
        targets,
        measured,
        color="tab:blue",
        marker="o",
        ms=4.0,
        ls="none",
        alpha=0.8,
        label="achieved",
        zorder=2,
    )
    top.set_ylabel("separation (nm)")
    top.legend(frameon=False, fontsize=9)

    for name, colour, label in (
        ("receptor_rmsd_nm", "tab:green", "receptor"),
        ("target_rmsd_nm", "tab:purple", "target"),
        # Qualified in the legend: the proteins are measured on their restraint
        # atoms while the glue is measured on all of its heavy atoms.
        ("glue_rmsd_nm", "tab:orange", "glue (heavy atom)"),
    ):
        values = np.asarray([r[name] for r in rows], dtype=float)
        if np.isfinite(values).any():
            bottom.plot(targets, values, color=colour, lw=1.2, label=label)
    bottom.set_xlabel("pull target (nm)")
    bottom.set_ylabel("Backbone RMSD (nm)")
    bottom.legend(frameon=False, fontsize=9)


def plot_smd_trace(rows, path, replicate: int = 1) -> pathlib.Path:
    """Render one pull's behaviour."""
    from matplotlib.figure import Figure  # lazy: plotting is optional

    from gluebind.analysis.plots import FIGURE_DPI

    path = pathlib.Path(path)
    fig = Figure(figsize=(6.8, 5.4), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    draw_smd_trace(axes, rows)
    fig.suptitle(f"Steered MD, run_{replicate:02d}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI)
    return path


def find_pulls(run_dir) -> dict[int, pathlib.Path]:
    """``{replicate: result.json}`` for every pull in a run directory."""
    run_dir = pathlib.Path(run_dir)
    pulls: dict[int, pathlib.Path] = {}
    for result in sorted(run_dir.glob("smd/run_*/result.json")):
        try:
            replicate = int(result.parent.name.split("_")[-1])
        except ValueError:  # not a run_NN directory
            continue
        pulls[replicate] = result
    return pulls


def restraint_context_for(run_dir, replicate: int) -> dict | None:
    """The resolved restraint context a pull was built from, if present."""
    from gluebind.replicate import replicate_dirname

    run_dir = pathlib.Path(run_dir)
    candidates = [
        run_dir / "prep" / replicate_dirname(replicate) / "restraint_context.json",
        run_dir / "prep" / "restraint_context.json",
    ]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text())["context"]
    return None


def report_smd(context, output_dir: str | pathlib.Path | None = None) -> dict:
    """Trace and plot every pull in the run."""
    out = (
        pathlib.Path(output_dir)
        if output_dir is not None
        else context.subdir(SMD_DIRNAME)
    )
    rows: list[dict] = []
    plots: list[pathlib.Path] = []
    summaries: list[dict] = []

    for replicate, result_path in find_pulls(context.run_dir).items():
        restraint_context = restraint_context_for(context.run_dir, replicate)
        if restraint_context is None:
            continue
        frames = {
            target: path
            for target, path in load_frames(result_path).items()
            if path.is_file()
        }
        if not frames:
            continue
        gaps = missing_targets(frames)
        warn_about_pull(gaps, replicate)
        pull_rows = smd_trace(
            restraint_context["complex_topology"], frames, restraint_context, replicate
        )
        rows.extend(pull_rows)
        summaries.append(
            {
                "replicate": replicate,
                "n_frames": len(pull_rows),
                "gaps": gaps,
                "max_deviation_nm": max(
                    (abs(r["deviation_nm"]) for r in pull_rows), default=float("nan")
                ),
            }
        )
        plots.append(
            plot_smd_trace(pull_rows, out / f"smd_run{replicate:02d}.png", replicate)
        )

    return {
        "rows": rows,
        "summaries": summaries,
        "csv": write_smd_trace(rows, out / SMD_TRACE_FILENAME),
        "plots": plots,
    }


__all__ = [
    "SMD_DIRNAME",
    "SMD_TRACE_FILENAME",
    "GLUE_SELECTION",
    "FIELDNAMES",
    "open_frame",
    "load_frames",
    "missing_targets",
    "separation_nm",
    "frame_metrics",
    "resolve_groups",
    "smd_trace",
    "warn_about_pull",
    "write_smd_trace",
    "draw_smd_trace",
    "plot_smd_trace",
    "find_pulls",
    "restraint_context_for",
    "report_smd",
]
