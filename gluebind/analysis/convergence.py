"""Has each leg of the free energy stopped moving as more data arrives?

Follows the retrospective convergence protocol of Tan et al., *J. Chem. Theory
Comput.* (2026), doi:10.1021/acs.jctc.6c01541 - the same construction the
published molecular-glue work used, so results here are comparable with it.

The x-axis is **total window sampling time in ns**, not a fraction of the data.
That is the quantity a user sets, so a curve flattening at 18 ns reads directly
as "this stage needed 18 ns per window". Because RED removes a different amount
of equilibration from every window, a window at total time ``t`` contributes
``t - equilibration_time`` of its truncated timeseries: taken from the start
going **forward**, and from the end going **reverse**.

A repeat passes when its forward and reverse estimates agree to within
:data:`CONVERGENCE_TOLERANCE_KCAL` at
:data:`CONVERGENCE_CHECK_FRACTION` of the window sampling time, which is the
criterion the published work applied. The check is deliberately made short of
the full time: there both directions read the whole timeseries and agree
exactly, so the comparison would pass whatever the sampling was doing. Repeats
that fail are starred in the figures and flagged in
``convergence_verdicts.csv``.

Spread between repeats is a separate matter from convergence. Every repeat can
pass while they disagree by more than any of them is individually uncertain -
that spread is the real error bar, and only more repeats reduce it.

Contributions are summed per CV family rather than reported per stage, because
that is the quantity entering ΔG°: the bound and bulk RMSD legs largely cancel,
so four separately drifting stages can have a flat sum.

This is opt-in rather than part of :meth:`Calculation.analyse`, like
:meth:`Calculation.mmgbsa`, because it costs one WHAM run per stage, replicate,
sampling time and direction.
"""

from __future__ import annotations

import csv
import math
import pathlib
import warnings

from gluebind.analysis.free_energy import (
    boresch_contribution,
    rmsd_contribution,
    separation_contribution,
)
from gluebind.analysis.provider import wham_units
from gluebind.analysis.red_times import first_sample_index, ns_per_sample
from gluebind.analysis.wham import load_pmf, run_wham, write_metafile

CONVERGENCE_DIRNAME = "convergence"
CONVERGENCE_FILENAME = "convergence.csv"
FAMILY_FILENAME = "dg_convergence.csv"
VERDICT_FILENAME = "convergence_verdicts.csv"

SAMPLING_POINTS = 6
"""Points per curve, from half the configured window time up to all of it.

Six points means a spacing of a tenth of the total, so the 80% mark the
convergence criterion is judged at always lands exactly on a point. Changing
this is fine - the criterion falls back to the nearest point - but a multiple
that keeps 80% on the grid avoids judging it on an interpolated value.
"""

CONVERGENCE_CHECK_FRACTION = 0.8
"""Where forward and reverse are compared, as a fraction of the window time.

Not at the full time: there both directions read the whole timeseries and agree
exactly, so the comparison would be vacuous.
"""

CONVERGENCE_TOLERANCE_KCAL = 1.0
"""Largest forward/reverse gap at the check point that still counts as converged.

From the published protocol (doi:10.1021/acs.jctc.6c01541), where repeats
failing this were marked and excluded.
"""

DIRECTIONS = ("forward", "reverse")

FIELDNAMES = (
    "stage",
    "cv_type",
    "replicate",
    "direction",
    "sampling_time_ns",
    "n_samples",
    "contribution",
)
FAMILY_FIELDNAMES = (
    "cv_type",
    "replicate",
    "direction",
    "sampling_time_ns",
    "dg_kcal_mol",
)
VERDICT_FIELDNAMES = (
    "cv_type",
    "replicate",
    "check_time_ns",
    "forward",
    "reverse",
    "gap_kcal_mol",
    "converged",
)

# Forward solid with squares, reverse dotted with circles, one colour per
# repeat - matching the published figures.
FORWARD_STYLE = {"ls": "-", "marker": "s", "ms": 4.5}
REVERSE_STYLE = {"ls": ":", "marker": "o", "ms": 4.5}


def sampling_time_grid(total_ns: float, points: int = SAMPLING_POINTS) -> list[float]:
    """Window sampling times to evaluate, ending at the configured total."""
    import numpy as np

    if total_ns <= 0:
        return []
    return [round(float(t), 4) for t in np.linspace(total_ns / 2.0, total_ns, points)]


def equilibration_ns(series, per_sample: float) -> float:
    """How much RED removed from one window, in ns.

    Recovered by differencing, as :mod:`gluebind.analysis.red_times` does: the
    truncated copy keeps the original sample indices, so its first index is the
    number of samples dropped.
    """
    if not series.red_applied:
        return 0.0
    start = first_sample_index(series.used_path)
    return 0.0 if start is None else start * per_sample


def window_slice(series, sampling_time_ns: float, per_sample: float, direction: str):
    """One window's samples at a total window time, or ``None`` if it has none.

    ``sampling_time_ns`` is the total including the equilibration RED removed,
    so this window contributes ``sampling_time_ns - equilibration_ns`` of its
    truncated timeseries.
    """
    import numpy as np

    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")

    effective = sampling_time_ns - equilibration_ns(series, per_sample)
    if effective <= 0:
        return None  # RED removed more than the requested total
    wanted = int(round(effective / per_sample))
    data = np.atleast_2d(np.loadtxt(series.used_path))
    if wanted < 2 or wanted > len(data):
        return None  # not enough recorded data to honour this point
    return data[:wanted] if direction == "forward" else data[-wanted:]


def _num_bins(cv_type: str) -> int:
    from gluebind.analysis.provider import WhamPmfProvider

    return WhamPmfProvider._DEFAULT_NUM_BINS[cv_type]


def pmf_at_sampling_time(
    series_list,
    sampling_time_ns: float,
    direction: str,
    work_dir,
    *,
    per_sample: float,
    wham_binary: str,
    temperature_K: float,
    hist_margin: float = 0.1,
    tol: float = 1e-6,
    numpad: int = 0,
):
    """Re-run WHAM over each window's slice, returning ``(cv, fe, n_samples)``.

    The histogram range comes from the full window centres rather than the
    truncated data, so every point on a curve shares a grid.
    """
    import numpy as np

    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    centres = []
    kept = 0
    for series in series_list:
        centre, force_constant = wham_units(
            series.cv_type, series.centre, series.force_constant
        )
        centres.append(centre)
        chunk = window_slice(series, sampling_time_ns, per_sample, direction)
        if chunk is None:
            continue
        kept += len(chunk)
        path = work_dir / f"{series.label}.dat"
        np.savetxt(path, chunk)
        entries.append((str(path), centre, force_constant))

    if len(entries) < 2:
        raise ValueError(
            f"only {len(entries)} window(s) have data at {sampling_time_ns:g} ns"
        )

    params = [
        min(centres) - hist_margin,
        max(centres) + hist_margin,
        _num_bins(series_list[0].cv_type),
        tol,
        temperature_K,
        numpad,
    ]
    metafile = write_metafile(entries, work_dir / "metafile.txt")
    pmf_out = work_dir / "pmf.txt"
    run_wham(wham_binary, params, metafile, pmf_out, log=f"{pmf_out}.log")
    cv, fe = load_pmf(pmf_out)
    return cv, fe, kept


def stage_contribution(cv, fe, cv_type, *, is_bulk, config, r_star_nm, theta_0=None):
    """One stage's contribution, in the sign convention of the free-energy sum.

    A Boresch stage needs ``theta_0``, the centre its restraint was applied at
    (rad), so every time slice is released against the same restraint as the
    full analysis rather than against its own PMF minimum.
    """
    sampling = config.sampling
    temperature = sampling.temperature_K
    if cv_type == "boresch":
        if theta_0 is None:
            raise ValueError(
                "a Boresch contribution needs the centre its restraint was "
                "applied at; run free_energy() first"
            )
        return boresch_contribution(
            cv,
            fe,
            theta_0,
            sampling.boresch.force_constant,
            temperature=temperature,
        )
    if cv_type == "rmsd":
        return rmsd_contribution(
            cv,
            fe,
            sampling.rmsd.force_constant * 100.0,  # Å^-2 -> nm^-2
            unbound=is_bulk,
            temperature=temperature,
        )
    _, k_sep = wham_units("separation", 0.0, sampling.separation.force_constant)
    return separation_contribution(
        cv, fe, r_star_nm, force_constant=k_sep, temperature=temperature
    )


def _default_r_star(series_list) -> float:
    """Just inside the outermost separation window, as free_energy() does."""
    centres = [
        wham_units(s.cv_type, s.centre, s.force_constant)[0] for s in series_list
    ]
    return max(centres) - 0.01


def convergence_rows(
    context,
    *,
    points: int = SAMPLING_POINTS,
    sampling_times_ns=None,
    wham_binary: str = "wham",
    r_star_nm: float | None = None,
    work_root=None,
) -> list[dict]:
    """Recompute every stage's contribution over growing window sampling times."""
    import shutil

    resolved = shutil.which(wham_binary) or wham_binary
    per_sample = ns_per_sample(context.config)
    stage_info = {
        stage.name: (group.cv_type, getattr(stage, "is_bulk", False))
        for group, stage in context.stages
    }
    work_root = pathlib.Path(
        work_root if work_root is not None else context.subdir(CONVERGENCE_DIRNAME)
    )

    rows: list[dict] = []
    for (stage_name, replicate), series_list in sorted(context.series.items()):
        if not series_list:
            continue
        cv_type, is_bulk = stage_info.get(
            stage_name, (series_list[0].cv_type, "bulk" in stage_name)
        )
        # A Boresch stage is named after its DoF.
        dof = series_list[0].dof or stage_name
        theta_0 = context.restraint_minima.get(replicate, {}).get(dof)
        schedule = context.config.sampling.for_cv(cv_type, stage_name)
        times = (
            list(sampling_times_ns)
            if sampling_times_ns is not None
            else sampling_time_grid(schedule.sampling_time_ns, points)
        )
        star = r_star_nm if r_star_nm is not None else _default_r_star(series_list)

        for direction in DIRECTIONS:
            for sampling_time in times:
                work = (
                    work_root
                    / "wham"
                    / f"{stage_name}_run{replicate:02d}"
                    / f"{direction}_{sampling_time:g}ns"
                )
                # One point failing must not cost the other stages their curves:
                # a short total can leave RED's discard longer than the window,
                # or r* outside the sampled PMF.
                kept = 0
                contribution = float("nan")
                try:
                    cv, fe, kept = pmf_at_sampling_time(
                        series_list,
                        sampling_time,
                        direction,
                        work,
                        per_sample=per_sample,
                        wham_binary=resolved,
                        temperature_K=context.config.sampling.temperature_K,
                    )
                    contribution = stage_contribution(
                        cv,
                        fe,
                        cv_type,
                        is_bulk=is_bulk,
                        config=context.config,
                        r_star_nm=star,
                        theta_0=theta_0,
                    )
                except Exception as exc:  # noqa: BLE001 - reported, not raised
                    warnings.warn(
                        f"convergence point {stage_name!r} run_{replicate:02d} "
                        f"{direction} {sampling_time:g} ns failed and is "
                        f"reported as nan: {exc!r}",
                        stacklevel=2,
                    )
                rows.append(
                    {
                        "stage": stage_name,
                        "cv_type": cv_type,
                        "replicate": replicate,
                        "direction": direction,
                        "sampling_time_ns": sampling_time,
                        "n_samples": kept,
                        "contribution": contribution,
                    }
                )
    return rows


def summarise_families(rows) -> list[dict]:
    """Sum each CV family's stages, per replicate, direction and sampling time.

    The family total is what enters ΔG°, and the RMSD legs largely cancel
    between bound and bulk - so a family can be flat while its stages are not.
    A stage missing from a point makes that total unknown, not smaller, so it
    is reported as nan.
    """
    totals: dict[tuple, dict] = {}
    for row in rows:
        key = (
            row["cv_type"],
            row["replicate"],
            row["direction"],
            row["sampling_time_ns"],
        )
        entry = totals.setdefault(
            key,
            {
                "cv_type": row["cv_type"],
                "replicate": row["replicate"],
                "direction": row["direction"],
                "sampling_time_ns": row["sampling_time_ns"],
                "dg_kcal_mol": 0.0,
                "_incomplete": False,
            },
        )
        if math.isnan(row["contribution"]):
            entry["_incomplete"] = True
        else:
            entry["dg_kcal_mol"] += row["contribution"]
    out = []
    for key in sorted(totals):
        entry = totals[key]
        if entry.pop("_incomplete"):
            entry["dg_kcal_mol"] = float("nan")
        out.append(entry)
    return out


def convergence_verdicts(
    family_rows,
    *,
    fraction: float = CONVERGENCE_CHECK_FRACTION,
    tolerance: float = CONVERGENCE_TOLERANCE_KCAL,
) -> list[dict]:
    """Judge each repeat of each family against the published criterion.

    Forward and reverse must agree to within ``tolerance`` at ``fraction`` of
    the window sampling time. The comparison is deliberately not made at the
    full time, where both directions read the whole timeseries and so agree
    exactly whatever the sampling was doing.

    The criterion is judged at the nearest evaluated time, and warns when that
    is not the intended fraction: the default grid lands on it exactly, but a
    different ``points`` need not, and judging at 75% instead of 80% is a
    different test from the published one.
    """
    by_family: dict[tuple[str, int], dict[str, dict[float, float]]] = {}
    for row in family_rows:
        key = (row["cv_type"], row["replicate"])
        by_family.setdefault(key, {"forward": {}, "reverse": {}})[row["direction"]][
            row["sampling_time_ns"]
        ] = row["dg_kcal_mol"]

    verdicts = []
    off_target: set[tuple[float, str]] = set()
    for (cv_type, replicate), directions in sorted(by_family.items()):
        times = sorted(set(directions["forward"]) & set(directions["reverse"]))
        if not times:
            continue
        target = max(times) * fraction
        check = min(times, key=lambda t: abs(t - target))
        off_target.add((check / max(times), cv_type))
        forward = directions["forward"][check]
        reverse = directions["reverse"][check]
        gap = abs(forward - reverse)
        verdicts.append(
            {
                "cv_type": cv_type,
                "replicate": replicate,
                "check_time_ns": check,
                "forward": forward,
                "reverse": reverse,
                "gap_kcal_mol": gap,
                "converged": bool(gap <= tolerance) if not math.isnan(gap) else False,
            }
        )

    strayed = sorted(
        {actual for actual, _cv in off_target if abs(actual - fraction) > 1e-6}
    )
    if strayed:
        described = ", ".join(f"{actual:.0%}" for actual in strayed)
        vacuous = any(abs(actual - 1.0) <= 1e-6 for actual in strayed)
        detail = (
            " At the full sampling time both directions read the whole "
            "timeseries and agree exactly, so every repeat passes however it "
            "sampled: these verdicts carry no information."
            if vacuous
            else " This is a different test from the published one."
        )
        warnings.warn(
            f"the convergence criterion was judged at {described} of the window "
            f"sampling time rather than {fraction:.0%}, because no evaluated "
            f"time lands on that fraction.{detail} Use a points count where "
            f"{fraction:.0%} falls on the grid - the default does - or pass "
            "sampling_times_ns containing it.",
            stacklevel=2,
        )
    return verdicts


def warn_about_convergence(verdicts, tolerance: float = CONVERGENCE_TOLERANCE_KCAL):
    """Warn for repeats whose forward and reverse estimates disagree."""
    failed = [v for v in verdicts if not v["converged"]]
    if not failed:
        return
    described = ", ".join(
        f"{v['cv_type']} repeat {v['replicate']} ({v['gap_kcal_mol']:.2f})"
        for v in failed[:6]
    )
    warnings.warn(
        f"{len(failed)} repeat(s) failed the convergence criterion: forward and "
        f"reverse estimates differ by more than {tolerance:g} kcal/mol at "
        f"{CONVERGENCE_CHECK_FRACTION:.0%} of the window sampling time - "
        f"{described}. These are starred in the figures. Sample the affected "
        "windows for longer before trusting their contribution.",
        stacklevel=2,
    )


def write_rows(rows, path, fieldnames) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_family_convergence(ax, family_rows, cv_type: str, verdicts=None) -> None:
    """Forward and reverse curves for one CV family, repeats overlaid.

    A star marks a repeat that **failed** the convergence criterion, following
    the published protocol. It is a flag on a repeat not to trust, not a
    marker of the final estimate.
    """
    import numpy as np

    from gluebind.analysis.plots import REPLICATE_COLOURS

    if verdicts is None:
        verdicts = convergence_verdicts(family_rows)
    failed = {
        v["replicate"]
        for v in verdicts
        if v["cv_type"] == cv_type and not v["converged"]
    }
    replicates = sorted({row["replicate"] for row in family_rows})
    for index, replicate in enumerate(replicates):
        colour = REPLICATE_COLOURS[index % len(REPLICATE_COLOURS)]
        for direction, style in (
            ("forward", FORWARD_STYLE),
            ("reverse", REVERSE_STYLE),
        ):
            selected = sorted(
                (
                    row
                    for row in family_rows
                    if row["replicate"] == replicate and row["direction"] == direction
                ),
                key=lambda row: row["sampling_time_ns"],
            )
            if not selected:
                continue
            times = [row["sampling_time_ns"] for row in selected]
            values = [row["dg_kcal_mol"] for row in selected]
            ax.plot(
                times,
                values,
                color=colour,
                label=f"repeat {replicate} {direction}",
                **style,
            )
            # A repeat that failed the criterion is starred, so the eye lands
            # on the ones not to trust rather than on every final value.
            if (
                direction == "forward"
                and replicate in failed
                and np.isfinite(values[-1])
            ):
                ax.plot(
                    times[-1],
                    values[-1],
                    marker="*",
                    ms=16,
                    color=colour,
                    markeredgecolor="0.3",
                    linestyle="none",
                    label=f"repeat {replicate} unconverged",
                )

    ax.set_xlabel("Window sampling time (ns)")
    ax.set_ylabel("Free energy estimate (kcal/mol)")
    ax.set_title(f"{cv_type} forward/reverse convergence")
    ax.legend(frameon=False, fontsize=8)


def plot_family_convergence(family_rows, out_dir, verdicts=None) -> list[pathlib.Path]:
    """One figure per CV family, as the published protocol presents them."""
    from matplotlib.figure import Figure  # lazy: plotting is optional

    from gluebind.analysis.plots import FIGURE_DPI

    if verdicts is None:
        verdicts = convergence_verdicts(family_rows)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cv_type in sorted({row["cv_type"] for row in family_rows}):
        selected = [row for row in family_rows if row["cv_type"] == cv_type]
        fig = Figure(figsize=(5.6, 4.2), layout="constrained")
        draw_family_convergence(fig.subplots(), selected, cv_type, verdicts)
        path = out_dir / f"{cv_type}_convergence.png"
        fig.savefig(path, dpi=FIGURE_DPI)
        written.append(path)
    return written


def report_convergence(
    context,
    *,
    points: int = SAMPLING_POINTS,
    sampling_times_ns=None,
    wham_binary: str = "wham",
    r_star_nm: float | None = None,
    output_dir=None,
) -> dict:
    """Run the convergence analysis and write its tables and figures."""
    out = (
        pathlib.Path(output_dir)
        if output_dir is not None
        else context.subdir(CONVERGENCE_DIRNAME)
    )
    rows = convergence_rows(
        context,
        points=points,
        sampling_times_ns=sampling_times_ns,
        wham_binary=wham_binary,
        r_star_nm=r_star_nm,
        work_root=out,
    )
    families = summarise_families(rows)
    verdicts = convergence_verdicts(families)
    warn_about_convergence(verdicts)
    return {
        "rows": rows,
        "families": families,
        "verdicts": verdicts,
        "converged": all(v["converged"] for v in verdicts),
        "csv": write_rows(rows, out / CONVERGENCE_FILENAME, FIELDNAMES),
        "family_csv": write_rows(families, out / FAMILY_FILENAME, FAMILY_FIELDNAMES),
        "verdict_csv": write_rows(verdicts, out / VERDICT_FILENAME, VERDICT_FIELDNAMES),
        "plots": plot_family_convergence(families, out, verdicts),
    }


__all__ = [
    "CONVERGENCE_DIRNAME",
    "CONVERGENCE_FILENAME",
    "FAMILY_FILENAME",
    "VERDICT_FILENAME",
    "SAMPLING_POINTS",
    "CONVERGENCE_CHECK_FRACTION",
    "CONVERGENCE_TOLERANCE_KCAL",
    "DIRECTIONS",
    "FIELDNAMES",
    "FAMILY_FIELDNAMES",
    "VERDICT_FIELDNAMES",
    "sampling_time_grid",
    "equilibration_ns",
    "window_slice",
    "pmf_at_sampling_time",
    "stage_contribution",
    "convergence_rows",
    "summarise_families",
    "convergence_verdicts",
    "warn_about_convergence",
    "write_rows",
    "draw_family_convergence",
    "plot_family_convergence",
    "report_convergence",
]
