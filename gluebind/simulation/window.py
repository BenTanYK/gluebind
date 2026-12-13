"""The single-window compute entry point.

:func:`run_window` is the unit of work: it reads a :class:`WindowSpec` (plus the
topology/coordinates it references) from a working directory, builds the OpenMM
system with the window's restraints, samples for the configured time, and writes
the CV timeseries and a validatable ``result.json`` back into that directory. It
raises on failure (so a subprocess exits non-zero).

It is deliberately submission-agnostic - no S3, no environment variables, no
scheduler knowledge - so the same function backs every execution path:

* the **local** and **SLURM** backends run it via :func:`window_launch_command`
  (a ``python -c`` invocation) inside the window's working directory;
* a downstream **AWS Batch runner** stages ``window.json`` + structures into a
  directory, calls ``run_window(dir)``, then uploads the outputs - exactly the
  shape of openfe-runner, minus the CLI subprocess.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Literal

import pydantic

from gluebind.fileio import atomic_write_text

WINDOW_SPEC_FILENAME = "window.json"
CV_TIMESERIES_FILENAME = "cv_timeseries.dat"
RESULT_FILENAME = "result.json"

CVType = Literal["boresch", "rmsd", "separation"]


def remap_periodic_values(values, reference: float):
    """Map angular values to the nearest 2π-periodic image around ``reference``."""
    import numpy as np

    values = np.asarray(values, dtype=float)
    return reference + np.arctan2(
        np.sin(values - reference), np.cos(values - reference)
    )


class WindowSpec(pydantic.BaseModel):
    """Everything one umbrella-sampling window needs to run, self-contained.

    Serialisable and shareable across the replicates of a window (only
    ``replicate`` differs), analogous to openfe's ``transformation.json``. The
    ``restraints`` mapping carries the resolved restraint context - the Boresch
    equilibrium values, the RMSD CV region atom selections, and any always-on
    restraints - so the worker needs nothing but this file and the referenced
    structures.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    cv_type: CVType
    stage_name: str
    cv_centre: float
    replicate: int
    dof: str | None = None
    """For a Boresch window, which DoF is sampled (``thetaA``…``phiC``)."""

    topology: str
    """Path or URI to the AMBER prm7 for this window's system."""
    coordinates: str
    """Path or URI to the starting coordinates (rst7 / steered-MD frame)."""
    reference_coordinates: str
    """Path or URI to the RMSD reference structure: the equilibrated bound complex
    for every window, including bulk windows (whose RMSD entries map their atoms
    into it via ``reference_atoms``). Never the window's own starting frame, so the
    restrained state is the same conformation in every leg of the cycle."""

    force_constant: float
    sampling_time_ns: float
    equil_discard_ns: float = 0.0
    window_heating_ns: float = 0.0
    timestep_fs: float = 4.0
    hmr_factor: float = 1.5
    pme_cutoff_nm: float = 1.0
    temperature_K: float = 300.0
    sample_interval_steps: int = 125
    state_data_interval_steps: int = 10000
    trajectory_interval_steps: int = 2500
    save_trajectory: bool = False
    """Whether this window writes a DCD; decided per replicate by the spec
    builder from ``sampling.trajectory_replicates``."""
    trajectory_solute_atoms: int | None = None
    """When set, the DCD holds only these leading atoms - the solute of whichever
    topology this window runs in, read with that topology's ``*_solute.prm7``."""

    restraints: dict = pydantic.Field(default_factory=dict)
    """Resolved restraint context (atom indices already resolved against the
    topology by the runner). Recognised keys:

    * ``rmsd``: list of ``{name, atoms, reference_atoms, force_constant,
      centre|None, sampled}`` - every RMSD restraint on the system; the one with
      ``sampled=True`` is the window's biased CV (for ``cv_type == "rmsd"``).
      ``reference_atoms`` are the ``atoms``' indices in ``reference_coordinates``.
    * ``boresch``: ``{rec_group, lig_group, anchors:{b,c,B,C}, force_constant,
      fixed:{dof: eq_value}}`` - groups/anchors and the DoFs held fixed.
    * ``separation``: ``{rec_group, lig_group}`` - the interface groups whose
      distance is biased (for ``cv_type == "separation"``).
    """

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "WindowSpec":
        return cls.model_validate_json(pathlib.Path(path).read_text())


def require_samples(spec: "WindowSpec", n_samples: int) -> None:
    """Refuse to record a window that sampled nothing.

    A window shorter than one sample interval runs to completion and writes an
    empty timeseries. Letting it write a result would mark it complete like any
    other, and the gap would surface much later as an unsampled bin in the
    middle of a PMF - by which point nothing points back to this window. The
    config rejects such a schedule up front; this catches a hand-written
    ``window.json`` that slipped past it.
    """
    if n_samples > 0:
        return
    raise RuntimeError(
        f"window {spec.stage_name!r} at {spec.cv_centre} recorded no CV samples: "
        f"sampling_time_ns={spec.sampling_time_ns} is shorter than one sample "
        f"interval of {spec.sample_interval_steps} steps "
        f"({spec.sample_interval_steps * spec.timestep_fs * 1e-6:g} ns). "
        "Nothing was written, so re-run this window with a longer time."
    )


def window_launch_command(python: str = "python") -> list[str]:
    """The command a backend runs (inside the window's work dir) to execute it.

    Reads ``window.json`` from the current directory and runs the window there,
    so a backend only has to set the job's working directory - no arguments to
    thread through. This is the ``python -c`` seam that keeps v1 free of any CLI.
    """
    code = "from gluebind.simulation.window import run_window; run_window('.')"
    return [python, "-c", code]


def run_window(work_dir: str | pathlib.Path) -> None:
    """Run the umbrella-sampling window whose spec is at ``work_dir/window.json``.

    Builds the OpenMM system, applies the context restraints and the biased CV
    for this window's ``cv_type``, samples, and writes ``cv_timeseries.dat`` (the
    ``[sample_index, cv_value]`` array WHAM consumes) and a validatable
    ``result.json`` into ``work_dir``. Raises on failure.
    """
    import json

    import numpy as np
    import openmm.app as app

    # OpenMM-dependent imports are local so importing this module stays cheap.
    from gluebind.restraints import boresch, rmsd, separation
    from gluebind.restraints import system_builder as sb

    work_dir = pathlib.Path(work_dir)
    spec = WindowSpec.load(work_dir / WINDOW_SPEC_FILENAME)
    ctx = spec.restraints

    prmtop, system = sb.build_system(
        spec.topology, hmr_factor=spec.hmr_factor, pme_cutoff_nm=spec.pme_cutoff_nm
    )
    positions, box_vectors = sb.load_coordinates(spec.coordinates)
    simulation, integrator = sb.build_simulation(
        prmtop, system, timestep_fs=spec.timestep_fs
    )
    simulation.context.setPeriodicBoxVectors(*box_vectors)
    simulation.context.setPositions(positions)
    # Every RMSD restraint references the equilibrated bound complex (not this
    # window's starting frame, e.g. an SMD snapshot or a bulk structure), and is
    # applied BEFORE minimisation/heating so it holds the structure throughout.
    reference_source, _ = sb.load_coordinates(spec.reference_coordinates)

    bias = None  # the force whose collective variable we record

    # Context RMSD restraints (fixed partners + optionally the sampled RMSD CV).
    for entry in ctx.get("rmsd", []):
        force = rmsd.add_rmsd_restraint(
            system,
            entry["atoms"],
            sb.reference_positions(
                system.getNumParticles(),
                entry["atoms"],
                entry["reference_atoms"],
                reference_source,
            ),
            entry["force_constant"],
            name=entry["name"],
            centre=entry.get("centre"),
        )
        simulation.context.reinitialize(preserveState=True)
        if entry.get("sampled"):
            bias = force

    # Fixed Boresch restraints (context for Boresch and separation windows).
    bore = ctx.get("boresch")
    if bore:
        points = boresch.points_from_groups(
            bore["rec_group"], bore["lig_group"], bore["anchors"]
        )
        for dof, eq_value in bore.get("fixed", {}).items():
            boresch.add_fixed_restraint(
                system, dof, points, eq_value, bore["force_constant"]
            )
        simulation.context.reinitialize(preserveState=True)

    # The biased CV for this window.
    if spec.cv_type == "boresch":
        if spec.dof is None:
            raise ValueError("a Boresch window requires spec.dof")
        bias = boresch.add_bias(
            system, spec.dof, points, spec.cv_centre, spec.force_constant
        )
        simulation.context.reinitialize(preserveState=True)
    elif spec.cv_type == "separation":
        sep = ctx["separation"]
        bias = separation.add_bias(
            system,
            sep["rec_group"],
            sep["lig_group"],
            spec.cv_centre,
            spec.force_constant,
        )
        simulation.context.reinitialize(preserveState=True)
    elif spec.cv_type == "rmsd":
        if bias is None:
            raise ValueError(
                "an RMSD window requires a restraint entry with sampled=True"
            )

    # Minimise with restraints in place, then optionally reheat each window
    # before equilibration and CV recording. Heating is outside
    # collect_cv_samples(), so it is never written to cv_timeseries.dat.
    ns_per_step = spec.timestep_fs * 1e-6
    heating_steps = int(spec.window_heating_ns / ns_per_step)
    if heating_steps:
        sb.minimise_and_heat(
            simulation,
            integrator,
            target_temperature_K=spec.temperature_K,
            heating_steps=heating_steps,
        )
    else:
        sb.minimise_and_set_temperature(
            simulation, integrator, target_temperature_K=spec.temperature_K
        )

    # State data is streamed only to stdout so detached Slurm jobs expose live
    # progress in their job logs. The reporter is attached before the
    # equilibration discard so the complete window history is available.
    equil_steps = int(spec.equil_discard_ns / ns_per_step)
    sampling_steps = int(spec.sampling_time_ns / ns_per_step)
    state_reporter_kwargs = {
        "step": True,
        "time": True,
        "potentialEnergy": True,
        "kineticEnergy": True,
        "totalEnergy": True,
        "temperature": True,
        "volume": True,
        "density": True,
        "speed": True,
        "progress": True,
        "remainingTime": True,
        "totalSteps": equil_steps + sampling_steps,
        "separator": "\t",
    }
    simulation.reporters.append(
        app.StateDataReporter(
            sys.stdout,
            spec.state_data_interval_steps,
            **state_reporter_kwargs,
        )
    )
    if spec.save_trajectory:
        # Continuous coordinates so the complex is never split across periodic
        # images (see production.py).
        path = str(work_dir / "trajectory.dcd")
        if spec.trajectory_solute_atoms is None:
            reporter = app.DCDReporter(
                path, spec.trajectory_interval_steps, enforcePeriodicBox=False
            )
        else:
            from gluebind.simulation.reporters import SoluteDCDReporter

            reporter = SoluteDCDReporter(
                path,
                spec.trajectory_interval_steps,
                simulation.topology,
                spec.trajectory_solute_atoms,
                simulation.integrator.getStepSize(),
            )
        simulation.reporters.append(reporter)

    samples = sb.collect_cv_samples(
        simulation,
        bias,
        equil_steps=equil_steps,
        sampling_steps=sampling_steps,
        record_steps=spec.sample_interval_steps,
    )

    from gluebind.boresch_geometry import DIHEDRAL_DOFS

    if spec.cv_type == "boresch" and spec.dof in DIHEDRAL_DOFS:
        samples[:, 1] = remap_periodic_values(samples[:, 1], spec.cv_centre)
    n_samples = int(samples.shape[0])
    require_samples(spec, n_samples)
    # The timeseries lands first, so a result file on disk always implies the
    # samples it describes are there to read.
    np.savetxt(work_dir / CV_TIMESERIES_FILENAME, samples)
    result = {
        "cv_type": spec.cv_type,
        "stage_name": spec.stage_name,
        "dof": spec.dof,
        "cv_centre": spec.cv_centre,
        "replicate": spec.replicate,
        "force_constant": spec.force_constant,
        "sampling_time_ns": spec.sampling_time_ns,
        "window_heating_ns": spec.window_heating_ns,
        "n_samples": n_samples,
        "mean_cv": float(samples[:, 1].mean()) if samples.size else None,
    }
    atomic_write_text(work_dir / RESULT_FILENAME, json.dumps(result, indent=2))
