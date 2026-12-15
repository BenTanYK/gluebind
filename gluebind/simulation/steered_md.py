"""Steered MD to generate separation-window starting frames.

Ports the template's ``SMD.py`` pulling scheme onto the tested restraint builders:
with all RMSD and Boresch restraints in place, the interface-CoM distance is
steered outward by a moving harmonic potential, and a frame is saved whenever the
measured distance first crosses each target window centre. Those frames seed the
separation umbrella-sampling windows.

Like the equilibration stages, the MD itself runs as a **backend job** (never on
the driver): :func:`run_smd` is the self-contained compute entry point (reads an
:class:`SmdSpec` from a working directory), and :func:`make_steered_md_runner`
returns the ``callable(boresch_eq_values)`` the runner invokes - it writes the
spec, submits one job, and waits. The window-target scheduling is pure and
tested; OpenMM/ParmEd are imported lazily inside the MD functions.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import pathlib
import sys
from collections.abc import Callable, Mapping

import pydantic

from gluebind.replicate import replicate_dirname

SMD_SPEC_FILENAME = "smd.json"
SMD_RESULT_FILENAME = "result.json"
SMD_PERIODIC_IMAGES_FILENAME = "periodic_images.json"

PERIODIC_IMAGE_WARNING_ANGSTROM = 15.0
"""Warn when an SMD frame's solute comes closer than this to its own periodic
image: separation windows started from such frames may include interactions
between the partners and their periodic copies (an under-sized box)."""


def separation_window_targets(centres) -> list[float]:
    """Sorted, de-duplicated window centres (nm) to snapshot during the pull."""
    return sorted({round(float(c), 4) for c in centres})


def smd_pull_plan(
    start_nm: float,
    targets,
    *,
    compression_margin: float,
    pull_margin: float,
    n_pull_increments: int,
) -> tuple[float, float, int]:
    """The steering-centre schedule: compress, then pull the partners apart.

    The centre ``r0`` starts at the measured separation ``start_nm`` and moves
    down by ``step`` per increment, for ``n_compress`` increments, to
    ``compressed`` (the smallest target minus ``compression_margin``). It then
    moves up by ``step`` for ``n_pull_increments`` increments, ending
    ``pull_margin`` beyond the largest target, so every target is crossed on the
    way out. Compression uses the outward rate, and is skipped if the start is
    already at or below ``compressed``.

    Returns ``(compressed, step, n_compress)`` in nm.
    """
    targets = separation_window_targets(targets)
    compressed = min(start_nm, targets[0] - compression_margin)
    step = (targets[-1] + pull_margin - compressed) / n_pull_increments
    n_compress = math.ceil((start_nm - compressed) / step - 1e-9)
    return compressed, step, n_compress


def smd_frame_path(frames_dir: str | pathlib.Path, centre: float) -> pathlib.Path:
    """Path of the SMD snapshot that seeds the separation window at ``centre`` nm."""
    return pathlib.Path(frames_dir) / f"{centre:.4g}nm.rst7"


def missing_frames(frames_dir: str | pathlib.Path, centres) -> list[float]:
    """The ``centres`` (nm) whose SMD snapshot is absent or empty, sorted."""
    return [
        c
        for c in separation_window_targets(centres)
        if not smd_frame_path(frames_dir, c).is_file()
        or smd_frame_path(frames_dir, c).stat().st_size == 0
    ]


def closest_periodic_image(positions, box_vectors, atoms) -> tuple[float, int, int]:
    """Closest approach of ``atoms`` to any of their periodic images.

    ``positions`` is an ``(n_atoms, 3)`` array and ``box_vectors`` the three
    triclinic box vectors (rows), in the same length unit. Returns
    ``(distance, i, j)``: atom ``j`` comes within ``distance`` of a periodic copy
    (a non-zero lattice translation) of atom ``i``. Pairs within the same cell are
    ignored; translations of up to two cells along each box vector are searched.
    """
    import itertools

    import numpy as np
    from scipy.spatial import KDTree

    atoms = np.asarray(atoms, dtype=int)
    xyz = np.asarray(positions, dtype=float)[atoms]
    lattice = np.asarray(box_vectors, dtype=float)
    tree = KDTree(xyz)
    best = (float("inf"), -1, -1)
    for shift in itertools.product(range(-2, 3), repeat=3):
        if not any(shift):
            continue
        distances, nearest = tree.query(xyz + np.asarray(shift) @ lattice)
        k = int(np.argmin(distances))
        if distances[k] < best[0]:
            best = (float(distances[k]), int(atoms[k]), int(atoms[nearest[k]]))
    return best


def periodic_image_warning(
    periodic_images: dict,
    window_centres=(),
    threshold_A: float = PERIODIC_IMAGE_WARNING_ANGSTROM,
) -> str | None:
    """Warning text for SMD frames whose solute is within ``threshold_A`` of its
    periodic image, or ``None`` if every frame is clear.

    ``periodic_images`` is the ``{centre_nm: {distance_A, atoms}}`` report written
    by :func:`run_smd`; ``window_centres`` marks which frames seed separation
    windows in the current schedule (the rest were captured for later windows).
    """
    close = sorted(
        (float(c), float(v["distance_A"]))
        for c, v in periodic_images.items()
        if float(v["distance_A"]) < threshold_A
    )
    if not close:
        return None
    windows = {round(float(c), 4) for c in window_centres}
    used = [c for c, _ in close if round(c, 4) in windows]
    centre, distance = min(close, key=lambda item: item[1])
    message = (
        f"steered MD: the solute comes within {threshold_A:g} A of its own periodic "
        f"image in {len(close)} frame(s) between {close[0][0]:g} and "
        f"{close[-1][0]:g} nm (closest {distance:.1f} A at {centre:g} nm). "
    )
    if used:
        message += (
            f"Separation windows at {', '.join(f'{c:g}' for c in used)} nm start "
            "from these frames and may include periodic-image interactions; "
        )
    else:
        message += "No current separation window starts from these frames; "
    return message + "increase prep.box_padding_angstrom before sampling there."


def smd_snapshot_targets(schedule, window_min: float | None = None) -> list[float]:
    """Dense SMD snapshot grid (nm) from a separation :class:`WindowSampling`.

    Snapshots are saved from ``window_min`` to ``smd_capture_max`` at
    ``smd_snapshot_spacing`` - finer than, and independent of, the US window
    schedule. The US windows are a subset of this grid, so windows can be added
    later (up to ``smd_capture_max``) without re-running steered MD.
    ``window_min`` overrides the schedule's, e.g. with the value ``"auto"``
    resolved to during restraint resolution.
    """
    lo = schedule.window_min if window_min is None else window_min
    if lo == "auto":
        raise ValueError(
            "window_min 'auto' must be resolved (restraint resolution) before the "
            "SMD snapshot grid can be built"
        )
    if (
        lo is None
        or schedule.smd_snapshot_spacing is None
        or schedule.smd_capture_max is None
    ):
        raise ValueError(
            "separation schedule needs window_min, smd_snapshot_spacing and "
            "smd_capture_max to build the SMD snapshot grid"
        )
    hi, step = schedule.smd_capture_max, schedule.smd_snapshot_spacing
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 4) for i in range(n + 1)]


class SmdSpec(pydantic.BaseModel):
    """Everything one steered-MD run needs, self-contained (serialisable to JSON).

    Carries the restraint geometry (interface groups, Boresch anchors, the RMSD
    regions to hold rigid), the Boresch equilibrium values determined by the
    upstream Boresch stages, the target window centres to snapshot, and the MD
    parameters - so the compute node needs nothing but this file and the
    referenced structures.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    topology: str
    coordinates: str
    out_dir: str
    """Directory the per-centre ``<centre>nm.rst7`` frames are written to (this is
    the ``smd_frames_dir`` the spec builder reads for the separation windows)."""

    rec_group: list[int]
    lig_group: list[int]
    anchors: dict[str, int]
    smd_hold: dict[str, list[int]]
    """``receptor``/``target`` → the whole-protein atoms held rigid for the pull."""
    boresch_eq_values: dict[str, float]
    window_centres: list[float]

    # MD parameters (from the sampling config)
    hmr_factor: float
    pme_cutoff_nm: float
    timestep_fs: float
    temperature_K: float

    # Steered-MD force constants / schedule (the published protocol's values;
    # stiffer than US): kcal/mol/Å² for the separation and RMSD restraints,
    # kcal/mol/rad² for the Boresch restraints.
    k_smd: float = 100.0
    k_rmsd: float = 100.0
    k_boresch: float = 200.0
    smd_compression_margin: float = 0.1
    """Distance (nm) below the smallest snapshot target to compress to, from the
    measured starting separation, before pulling outward."""
    smd_pull_margin: float = 0.5
    """Distance (nm) to steer past the furthest snapshot target so it is reached."""
    total_steps: int = 750_000
    increment_steps: int = 100
    state_data_interval_steps: int = 10000
    """Live progress-report interval, in MD steps."""
    platform: str = "CUDA"

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "SmdSpec":
        return cls.model_validate_json(pathlib.Path(path).read_text())


def smd_launch_command(python: str = "python") -> list[str]:
    """The command a backend runs (inside the SMD work dir) to execute it."""
    code = "from gluebind.simulation.steered_md import run_smd; run_smd('.')"
    return [python, "-c", code]


@dataclasses.dataclass(frozen=True)
class SmdPlan:
    """One replicate's pull: everything about it that the others don't share.

    With ensemble SMD each replicate pulls from its own equilibrated structure,
    under its own restraint geometry, into its own frame directory - and, when
    its separation windows were resolved from its own trajectory, towards its own
    centres.
    """

    work_dir: pathlib.Path
    out_dir: pathlib.Path
    topology: str
    coordinates: str
    rec_group: list[int]
    lig_group: list[int]
    anchors: dict[str, int]
    smd_hold: dict[str, list[int]]
    snapshot_centres: tuple[float, ...]
    """The dense snapshot grid to capture, finer than the window schedule."""
    window_centres: tuple[float, ...] = ()
    """The separation windows that must end up with a frame."""


def make_steered_md_runner(
    *,
    scheduler_factory,
    plans: Mapping[int, SmdPlan],
    sampling,
    platform: str = "CUDA",
    handle_recorder: Callable[[str, str], None] | None = None,
    warn: Callable[[str], None] | None = None,
):
    """Return the ``callable(boresch_eq_values, replicates)`` the runner invokes
    between the Boresch and separation stages.

    One pull per replicate in ``plans``, all submitted as a single batch (so N
    pulls cost one pull of wall-clock, not N). Each writes an :class:`SmdSpec`
    into its own work directory and runs as a backend job, never on the driver;
    the job writes the per-centre frames into that replicate's ``out_dir``, which
    the replicate's spec builder then reads for its separation windows.
    ``snapshot_centres`` (from :func:`smd_snapshot_targets`) is saved
    independently of, and finer than, the US window schedule, so windows can be
    added later without re-pulling.

    ``boresch_eq_values`` maps a replicate to its own equilibrium values;
    ``replicates`` selects which plans to run (default: all of them), so a resume
    repeats only the pulls that are missing. Afterwards the callable raises if a
    job produced no result or no frame for any of its ``window_centres``, so a
    failed pull is never taken as complete. ``warn`` (default: this module's
    logger) reports spare snapshots that were not captured, and frames whose
    solute comes within :data:`PERIODIC_IMAGE_WARNING_ANGSTROM` of its periodic
    image.
    """
    from gluebind.backend.base import JobSpec, JobState

    plans = dict(plans)

    def _write_spec(plan: SmdPlan, boresch_eq_values: dict, name: str) -> JobSpec:
        plan.work_dir.mkdir(parents=True, exist_ok=True)
        SmdSpec(
            topology=plan.topology,
            coordinates=plan.coordinates,
            out_dir=str(plan.out_dir),
            rec_group=plan.rec_group,
            lig_group=plan.lig_group,
            anchors=plan.anchors,
            smd_hold=plan.smd_hold,
            boresch_eq_values=dict(boresch_eq_values),
            window_centres=separation_window_targets(plan.snapshot_centres),
            hmr_factor=sampling.hmr_factor,
            pme_cutoff_nm=sampling.pme_cutoff_nm,
            timestep_fs=sampling.timestep_fs,
            temperature_K=sampling.temperature_K,
            state_data_interval_steps=sampling.state_data_interval_steps,
            smd_pull_margin=sampling.separation.smd_pull_margin or 0.5,
            smd_compression_margin=(
                sampling.separation.smd_compression_margin
                if sampling.separation.smd_compression_margin is not None
                else 0.1
            ),
            platform=platform,
        ).dump(plan.work_dir / SMD_SPEC_FILENAME)
        # A re-run must not be judged by an earlier run's outputs.
        (plan.work_dir / SMD_RESULT_FILENAME).unlink(missing_ok=True)
        (plan.work_dir / SMD_PERIODIC_IMAGES_FILENAME).unlink(missing_ok=True)
        return JobSpec(
            command=smd_launch_command(), work_dir=str(plan.work_dir), name=name
        )

    def _collect(plan: SmdPlan, state) -> dict[float, str]:
        if state is not JobState.FINISHED:
            raise RuntimeError(f"steered MD did not finish (state={state})")
        # Slurm reports a crashed job as finished too: judge by the outputs.
        result_path = plan.work_dir / SMD_RESULT_FILENAME
        if not result_path.exists():
            raise RuntimeError(
                f"steered MD produced no result; inspect its job log in {plan.work_dir}"
            )
        missing = missing_frames(plan.out_dir, plan.window_centres)
        if missing:
            raise RuntimeError(
                "steered MD produced no starting frame for the separation window(s) "
                f"at {', '.join(f'{c:g}' for c in missing)} nm (the pull may not "
                f"have reached them); inspect its job log in {plan.work_dir}"
            )
        log_warning = warn or logging.getLogger(__name__).warning
        windows = set(separation_window_targets(plan.window_centres))
        spare = [
            c
            for c in missing_frames(plan.out_dir, plan.snapshot_centres)
            if c not in windows
        ]
        if spare:
            log_warning(
                "steered MD did not capture the spare snapshot(s) at "
                f"{', '.join(f'{c:g}' for c in spare)} nm; separation windows cannot "
                "be added there without re-running steered MD."
            )
        images_path = plan.work_dir / SMD_PERIODIC_IMAGES_FILENAME
        if images_path.exists():
            message = periodic_image_warning(
                json.loads(images_path.read_text()), plan.window_centres
            )
            if message is not None:
                log_warning(message)
        return {float(k): v for k, v in json.loads(result_path.read_text()).items()}

    def _generate(
        boresch_eq_values: Mapping[int, dict], replicates=None
    ) -> dict[int, dict[float, str]]:
        selected = sorted(plans if replicates is None else replicates)
        names = [f"steered_md_{replicate_dirname(r)}" for r in selected]
        jobs = [
            _write_spec(plans[r], boresch_eq_values.get(r, {}), name)
            for r, name in zip(selected, names, strict=True)
        ]
        states = scheduler_factory().run(
            jobs,
            on_submit=(
                (lambda index, handle: handle_recorder(names[index], handle))
                if handle_recorder is not None
                else None
            ),
        )
        return {
            r: _collect(plans[r], state)
            for r, state in zip(selected, states, strict=True)
        }

    return _generate


def run_smd(work_dir: str | pathlib.Path) -> None:
    """Run the steered MD whose spec is at ``work_dir/smd.json`` (backend entry point).

    Writes the per-centre ``<centre>nm.rst7`` frames into ``spec.out_dir``, a
    ``result.json`` mapping centre -> path, and ``periodic_images.json`` (each
    frame's closest solute approach to its periodic image) into ``work_dir``.
    Raises on failure.
    """
    work_dir = pathlib.Path(work_dir)
    spec = SmdSpec.load(work_dir / SMD_SPEC_FILENAME)
    import openmm as mm

    periodic_images: dict = {}
    frames = run_steered_md(
        topology=spec.topology,
        coordinates=spec.coordinates,
        out_dir=spec.out_dir,
        rec_group=spec.rec_group,
        lig_group=spec.lig_group,
        anchors=spec.anchors,
        smd_hold=spec.smd_hold,
        boresch_eq_values=spec.boresch_eq_values,
        window_centres=spec.window_centres,
        hmr_factor=spec.hmr_factor,
        pme_cutoff_nm=spec.pme_cutoff_nm,
        timestep_fs=spec.timestep_fs,
        temperature_K=spec.temperature_K,
        k_smd=spec.k_smd,
        k_rmsd=spec.k_rmsd,
        k_boresch=spec.k_boresch,
        smd_compression_margin=spec.smd_compression_margin,
        smd_pull_margin=spec.smd_pull_margin,
        total_steps=spec.total_steps,
        increment_steps=spec.increment_steps,
        state_data_interval_steps=spec.state_data_interval_steps,
        platform=mm.Platform.getPlatformByName(spec.platform),
        periodic_images=periodic_images,
    )
    (work_dir / SMD_PERIODIC_IMAGES_FILENAME).write_text(
        json.dumps(periodic_images, indent=2)
    )
    (work_dir / SMD_RESULT_FILENAME).write_text(json.dumps(frames, indent=2))


def run_steered_md(
    *,
    topology,
    coordinates,
    out_dir: str | pathlib.Path,
    rec_group: list[int],
    lig_group: list[int],
    anchors: dict[str, int],
    smd_hold: dict[str, list[int]],
    boresch_eq_values: dict,
    window_centres,
    hmr_factor: float,
    pme_cutoff_nm: float,
    timestep_fs: float,
    temperature_K: float,
    k_smd: float = 100.0,
    k_rmsd: float = 100.0,
    k_boresch: float = 200.0,
    smd_compression_margin: float = 0.1,
    smd_pull_margin: float = 0.5,
    total_steps: int = 750_000,
    increment_steps: int = 100,
    state_data_interval_steps: int = 10000,
    platform=None,
    periodic_images: dict | None = None,
) -> dict[float, str]:
    """Steer the interface separation, saving an rst7 per window centre.

    The steering centre starts at the measured separation, first compresses the
    partners to ``smd_compression_margin`` below the smallest target, then pulls
    them apart to ``smd_pull_margin`` beyond the largest, saving each target's
    frame the first time it is reached on the way out (:func:`smd_pull_plan`);
    ``total_steps`` covers the outward pull. Returns ``{centre_nm: rst7_path}``.
    Reuses the shared system builder and restraint modules so the geometry is
    identical to sampling.

    If ``periodic_images`` is given, it is filled with ``{centre_nm: {distance_A,
    atoms}}``: each saved frame's closest approach of the solute to its own
    periodic image (:func:`closest_periodic_image`).
    """
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    from gluebind.restraints import boresch as boresch_mod
    from gluebind.restraints import rmsd as rmsd_mod
    from gluebind.restraints import separation as separation_mod
    from gluebind.restraints import system_builder as sb

    # Checked first, before a system is built or a GPU claimed: an unrestrained
    # pull looks exactly like a normal run while ruining every frame it captures,
    # so there is no safe way to continue without something to hold.
    if not any(smd_hold.values()):
        raise ValueError(
            "the SMD pull has no regions to hold rigid (smd_hold is empty): "
            "pulling without RMSD restraints would tear the bound state apart "
            "and every captured frame with it; re-resolve the restraint context"
        )
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = separation_window_targets(window_centres)

    prmtop, system = sb.build_system(
        topology, hmr_factor=hmr_factor, pme_cutoff_nm=pme_cutoff_nm
    )
    solute_atoms = sorted(i for m in sb.solute_molecules(prmtop.topology) for i in m)
    positions, box = sb.load_coordinates(coordinates)
    simulation, integrator = sb.build_simulation(
        prmtop, system, timestep_fs=timestep_fs, platform=platform
    )
    simulation.context.setPeriodicBoxVectors(*box)
    simulation.context.setPositions(positions)

    # Fixed RMSD + Boresch restraints reference the equilibrated *input* structure and
    # are applied BEFORE minimisation/heating, so the regions are held rigid throughout
    # - rather than referencing a post-heat snapshot the structure has already drifted
    # into (matches run_window and the production run).
    #
    # Both whole proteins are held, not the configured RMSD regions: the pull only
    # has to hand each separation window a frame that still looks like the bound
    # state, and which parts of the protein are CVs is a decision about making the
    # thermodynamic cycle cancel - SMD is not a leg of it. Reading that decision
    # here once left everything outside the CV regions (i.e. whatever always_on
    # covers) free to drift for the whole pull.
    reference = positions
    for region, atoms in smd_hold.items():
        rmsd_mod.add_rmsd_restraint(
            system, atoms, reference, k_rmsd, name=region, centre=None
        )
    points = boresch_mod.points_from_groups(rec_group, lig_group, anchors)
    for dof, eq_value in boresch_eq_values.items():
        boresch_mod.add_fixed_restraint(system, dof, points, eq_value, k_boresch)
    simulation.context.reinitialize(preserveState=True)
    sb.minimise_and_heat(simulation, integrator, target_temperature_K=temperature_K)

    # The moving separation bias, added after heating the restrained bound state.
    # Its centre starts at the measured separation, so steering begins smoothly.
    cv = separation_mod.make_cv(rec_group, lig_group)
    steer = mm.CustomCVForce("0.5*k_smd*(cv-r0)^2")
    steer.addGlobalParameter(
        "k_smd", k_smd * unit.kilocalories_per_mole / unit.angstrom**2
    )
    steer.addGlobalParameter("r0", 0.0)  # nm; set before the first step
    steer.addCollectiveVariable("cv", cv)
    system.addForce(steer)
    simulation.context.reinitialize(preserveState=True)
    start = steer.getCollectiveVariableValues(simulation.context)[0]

    n_pull = total_steps // increment_steps
    compressed, step, n_compress = smd_pull_plan(
        start,
        targets,
        compression_margin=smd_compression_margin,
        pull_margin=smd_pull_margin,
        n_pull_increments=n_pull,
    )
    print(
        f"steered MD: starting separation {start:.3f} nm; compressing to "
        f"{compressed:.3f} nm, then pulling to {targets[-1] + smd_pull_margin:.3f} nm",
        flush=True,
    )
    simulation.reporters.append(
        app.StateDataReporter(
            sys.stdout,
            state_data_interval_steps,
            step=True,
            time=True,
            potentialEnergy=True,
            temperature=True,
            density=True,
            speed=True,
            progress=True,
            remainingTime=True,
            totalSteps=(n_compress + n_pull) * increment_steps,
            separator="\t",
        )
    )

    def steer_to(r0: float) -> float:
        """Move the steering centre to ``r0`` (nm), run one increment, and
        return the measured separation (nm)."""
        simulation.context.setParameter(
            "r0",
            r0 * unit.nanometers,  # ty: ignore[unresolved-attribute]
        )
        simulation.step(increment_steps)
        return steer.getCollectiveVariableValues(simulation.context)[0]

    # Compress: bring the partners together to below the smallest target.
    closest = start
    for k in range(1, n_compress + 1):
        closest = min(closest, steer_to(max(start - k * step, compressed)))
    print(
        f"steered MD: closest separation reached while compressing: {closest:.3f} nm",
        flush=True,
    )

    # Pull outward past the furthest target, snapshotting each target the first
    # time the measured distance reaches it.
    frames: dict[float, str] = {}
    remaining = list(targets)
    for k in range(1, n_pull + 1):
        if not remaining:
            break
        current = steer_to(compressed + k * step)
        while remaining and current >= remaining[0]:
            target = remaining.pop(0)
            state = simulation.context.getState(getPositions=True)
            out_path = smd_frame_path(out_dir, target)
            sb.save_rst7(
                topology, state.getPositions(), state.getPeriodicBoxVectors(), out_path
            )
            frames[target] = str(out_path)
            if periodic_images is not None:
                distance, i, j = closest_periodic_image(
                    state.getPositions(asNumpy=True).value_in_unit(unit.angstrom),
                    state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
                        unit.angstrom
                    ),
                    solute_atoms,
                )
                periodic_images[target] = {"distance_A": distance, "atoms": [i, j]}

    return frames
