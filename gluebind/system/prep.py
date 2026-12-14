"""BioSimSpace preparation front-end.

Dispatches raw-input system construction (glue parameterisation, assembly and
solvation) and equilibration to a backend. Construction writes the solvated
AMBER inputs; equilibration is one job per stage: minimisation -> NVT heat ->
NPT through BioSimSpace (:func:`run_equilibration_stages`,
:mod:`gluebind.simulation.prep_stage`), then the long NVT production through the
direct OpenMM worker (:mod:`gluebind.simulation.production`). The isolated bulk
species are likewise
equilibrated through the backend. It then writes a
:class:`PreparedSystem` manifest - the hand-off to Phase 4
(selection) and the runner's ``spec_builder``. A single equilibration run is
used; the paper found triplicate equilibration trajectories to be essentially
identical.

The MD-running functions require BioSimSpace + a working MD engine, so they are
verified in integration (Phase 7), not the unit suite; BSS is imported lazily.
The pure helpers (force-field validation, box sizing, the manifest) are unit
tested. Equilibration runs at the paper's 300 K; the US production temperature is
a separate, config-driven value used later.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from collections.abc import Callable, Sequence

import pydantic

from gluebind.config.calculation import CalculationConfig
from gluebind.config.prep import PrepConfig
from gluebind.replicate import equilibration_replicates, replicate_dirname
from gluebind.system.inputs import (
    ComponentLayout,
    compute_layout,
    count_molecules,
    load_glue,
    load_system,
    load_waters,
)
from gluebind.system.topology import solute_topology_path

PREPARED_FILENAME = "prepared.json"
PREPARED_SCHEMA_VERSION = 1
COMPLEX_PRODUCTION_DIR = pathlib.Path("equilibration") / "04_production"
"""The complex production run, relative to the prep directory."""
PRODUCTION_TEMPERATURE_K = 300.0


# ---- pure helpers ----------------------------------------------------------


def normalise_ff_name(name: str) -> str:
    """Normalise a force-field name to a BSS.Parameters attribute form."""
    return name.replace("-", "_").replace(".", "_")


def validate_forcefield(name: str, available: Sequence[str]) -> str:
    """Return the normalised name if available, else raise with the options."""
    norm = normalise_ff_name(name)
    if norm not in {normalise_ff_name(a) for a in available}:
        raise ValueError(
            f"force field {name!r} is not available; choose from {sorted(available)}"
        )
    return norm


def box_length(box_min, box_max, padding):
    """Cubic box edge = largest molecule dimension + 2 * padding.

    Works with plain floats or BSS length Quantities (any type supporting
    subtraction and ``max``).
    """
    dims = [hi - lo for lo, hi in zip(box_min, box_max, strict=False)]
    return max(dims) + 2 * padding


class PreparedReplicate(pydantic.BaseModel):
    """The equilibrated structures one replicate is built from.

    This is the unit every downstream consumer works with: restraint resolution,
    ``build_restraint_context`` and ``stage_centres`` all take one of these, never
    the whole manifest. With ``sampling.ensemble_from="equilibration"`` each
    replicate has its own; otherwise all replicates share one.

    The component layout is carried here rather than on the manifest so that a
    replicate is self-contained - it is what gets hashed into
    ``restraint_context.json``, so replicate 1's context must not be invalidated
    by replicate 3 being added later.
    """

    complex_prm7: str
    complex_rst7: str
    complex_trajectory: str | None = None
    complex_trajectory_topology: str | None = None
    """The topology matching ``complex_trajectory`` when it is not
    ``complex_prm7`` - i.e. the stripped one, under ``strip_solvent: all``. Read
    it through :attr:`trajectory_topology` so no caller has to know which."""
    target_bulk_prm7: str
    target_bulk_rst7: str
    receptor_bulk_prm7: str
    receptor_bulk_rst7: str
    # Atoms before solvation, one per topology above: the leading atoms of that
    # topology are everything solvation did not add (see
    # ``SolvatedSystem.solute_atoms``). A stripped trajectory keeps exactly
    # these, so no atom index ever has to be renumbered.
    complex_solute_atoms: int
    target_bulk_solute_atoms: int
    receptor_bulk_solute_atoms: int
    glue_assign_to: str | None = None
    target_molecules: list[int]
    receptor_molecules: list[int]
    glue_molecule: int | None = None

    @property
    def trajectory_topology(self) -> str:
        """The topology that reads ``complex_trajectory``.

        The stripped topology when the trajectory was stripped, the full one
        otherwise - so every reader opens a matching pair without consulting
        ``strip_solvent`` itself.
        """
        return self.complex_trajectory_topology or self.complex_prm7


class PreparedSystem(pydantic.BaseModel):
    """Manifest of the prepared structures - the Phase 3 → Phase 4 hand-off.

    Holds one :class:`PreparedReplicate` per independently equilibrated
    replicate, keyed by 1-based replicate number. Outside
    ``ensemble_from="equilibration"`` there is exactly one entry, shared by every
    replicate.
    """

    schema_version: int = PREPARED_SCHEMA_VERSION
    replicates: dict[int, PreparedReplicate]

    @property
    def is_ensemble(self) -> bool:
        return len(self.replicates) > 1

    def for_replicate(self, replicate: int) -> PreparedReplicate:
        """The structures seeding ``replicate``.

        Falls back to the single shared entry when equilibration was not fanned
        out, so callers never branch on the mode.
        """
        if replicate in self.replicates:
            return self.replicates[replicate]
        if self.is_ensemble:
            raise KeyError(
                f"no prepared structures for replicate {replicate}; this run has "
                f"{sorted(self.replicates)}"
            )
        return self.replicates[next(iter(self.replicates))]

    def dump(self, run_dir: str | pathlib.Path) -> pathlib.Path:
        run_dir = pathlib.Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / PREPARED_FILENAME
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, run_dir: str | pathlib.Path) -> "PreparedSystem":
        path = pathlib.Path(run_dir) / PREPARED_FILENAME
        raw = json.loads(path.read_text())
        if raw.get("schema_version") != PREPARED_SCHEMA_VERSION:
            raise ValueError(
                f"Prepared-system manifest at {path} has "
                f"schema_version={raw.get('schema_version')!r}, but GlueBind "
                f"requires v{PREPARED_SCHEMA_VERSION}. Start a fresh run."
            )
        return cls.model_validate(raw)


class SolvatedSystem(pydantic.BaseModel):
    """The output and component layout of raw-input system construction."""

    solvated_prm7: str
    solvated_rst7: str
    solute_atoms: int
    """Atoms of the assembled system before solvation.

    Solvation only appends, so these are the leading ``solute_atoms`` of the
    solvated topology - everything except the water and ions solvation added,
    with any crystal waters kept."""
    glue_assign_to: str | None = None
    target_molecules: list[int]
    receptor_molecules: list[int]
    glue_molecule: int | None = None

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "SolvatedSystem":
        return cls.model_validate_json(pathlib.Path(path).read_text())


# ---- BioSimSpace operations (integration-verified) -------------------------


def available_forcefields() -> list[str]:
    import BioSimSpace as BSS

    return BSS.Parameters.forceFields()


def parameterise_glue(
    path: str | pathlib.Path,
    forcefield: str,
    *,
    ligand_charge: int | str = "auto",
):
    """Parameterise the glue small molecule with the named force field."""
    import inspect

    import BioSimSpace as BSS

    norm = validate_forcefield(forcefield, available_forcefields())
    molecule = load_glue(path)
    parameteriser = getattr(BSS.Parameters, norm)
    kwargs = {}
    if ligand_charge != "auto":
        parameters = inspect.signature(parameteriser).parameters
        if "net_charge" not in parameters and not any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            raise ValueError(
                f"force field {forcefield!r} does not support an explicit "
                "net_charge; use ligand_charge='auto'"
            )
        kwargs["net_charge"] = ligand_charge
    return parameteriser(molecule, **kwargs).getMolecule()


def assemble_and_solvate(target, receptor, glue, waters, prep_config: PrepConfig):
    """Combine glue (MOL) + receptor + target (+ optional crystal waters) and solvate.

    Assembly order is glue first, then receptor, then target, then any
    user-supplied crystal ``waters`` - so the glue is molecule 0, each protein
    occupies a contiguous atom block at the *front* (which the input->complex atom
    map relies on, see :mod:`gluebind.system.atom_map`), and the crystal waters go
    last as solvent, never perturbing those blocks. ``waters`` may be ``None``.

    Returns ``(solvated, solute_atoms)``, where ``solute_atoms`` is the atom count
    of the assembled system *before* solvation, i.e. xtal waters are retained."""
    import BioSimSpace as BSS

    # Convert all components to Molecule objects to preserve ordering
    rec_mols = receptor.getMolecules()
    target_mols = target.getMolecules()
    mols = glue if glue is not None else rec_mols
    for mol in rec_mols if glue is not None else ():
        mols += mol
    for mol in target_mols:
        mols += mol
    if waters is not None:
        for mol in waters.getMolecules():
            mols += mol
    system = mols.toSystem()

    box_min, box_max = system.getAxisAlignedBoundingBox()
    padding = prep_config.box_padding_angstrom * BSS.Units.Length.angstrom
    length = box_length(box_min, box_max, padding)
    box, angles = BSS.Box.generateBoxParameters(prep_config.box_type, length)
    solvated = BSS.Solvent.solvate(
        prep_config.water_model,
        molecule=system,
        box=box,
        angles=angles,
        is_neutral=prep_config.neutralise,
        ion_conc=prep_config.ion_concentration_M,
    )
    return solvated, system.nAtoms()


def equilibration_stage_plan(
    prep_config: PrepConfig, temperature_K: float = PRODUCTION_TEMPERATURE_K
) -> list[dict]:
    """The ordered equilibration stages as plain dicts - no BioSimSpace.

    ``temperature_K`` is the production temperature every stage after
    minimisation runs at, and the one the heating ramp climbs to. Callers pass
    ``sampling.temperature_K``, so the structure is equilibrated at the
    temperature it will later be sampled and analysed at.

    Four stages, each dispatched as its own backend job by
    :func:`run_equilibration_stages`:

    1. **minimisation**
    2. **nvt_heat** - NVT ramp 0 K -> production T, backbone-restrained
    3. **npt** - NPT equilibration at production T, backbone-restrained (relaxes
       the box volume)
    4. **equilibration** - long NVT production run at production T (the trajectory
       used for RMSF/anchor selection and Boresch distributions, and the source of
       the bound-state structure). Stages 1-3 run through BioSimSpace; this stage
       always runs through the direct OpenMM production worker
       (:mod:`gluebind.simulation.production`), with any always-on restraints
       applied, so this dict only supplies its runtime/temperature.

    Pure and unit-testable; the keys match :class:`PrepStageSpec`'s fields.
    """
    t = temperature_K
    return [
        {
            "stage": "minimisation",
            "kind": "minimisation",
            "minimisation_steps": prep_config.minimisation_steps,
        },
        {
            "stage": "nvt_heat",
            "kind": "equilibration",
            "runtime_ns": prep_config.nvt_heat_ns,
            "temperature_start_K": 10.0,
            "temperature_end_K": t,
            "pressure": False,
            "restraint": "backbone",
        },
        {
            "stage": "npt",
            "kind": "equilibration",
            "runtime_ns": prep_config.npt_ns,
            "temperature_start_K": t,
            "temperature_end_K": t,
            "pressure": True,
            "restraint": "backbone",
        },
        {
            "stage": "equilibration",
            "kind": "equilibration",
            "runtime_ns": prep_config.equilibration_ns,
            "temperature_start_K": t,
            "temperature_end_K": t,
            "pressure": False,
            "restraint": "none",
        },
    ]


def run_equilibration_stages(
    solvated_prm7: str | pathlib.Path,
    solvated_rst7: str | pathlib.Path,
    plan: list[dict],
    work_dir: str | pathlib.Path,
    backend,
    *,
    platform: str = "CUDA",
    poll_interval: float = 30.0,
    save_trajectory: bool = True,
    solute_atoms: int | None = None,
    handle_recorder: Callable[[str, str], None] | None = None,
    handle_label_prefix: str = "",
    submission_guard=None,
) -> tuple[str, str, str | None]:
    """Run the equilibration ``plan`` as one backend job per stage.

    Each stage runs in its own ``NN_<stage>/`` subdirectory (own SLURM log) and
    writes ``output.prm7`` / ``.rst7`` (and ``.dcd`` for MD stages), which chain
    into the next stage's input. Returns ``(final_prm7, final_rst7, trajectory)``
    where ``trajectory`` is the last MD stage's ``.dcd`` (or ``None`` if not
    produced). Blocks on each stage before submitting the next - the stages are a
    strict sequential dependency chain.
    """
    from gluebind.backend.base import JobSpec, JobState
    from gluebind.backend.scheduler import Scheduler
    from gluebind.simulation.prep_stage import (
        PREP_STAGE_OUTPUT_PREFIX,
        PREP_STAGE_SPEC_FILENAME,
        PrepStageSpec,
        prep_stage_launch_command,
    )

    work_dir = pathlib.Path(work_dir).resolve()
    scheduler = Scheduler(
        backend,
        poll_interval=poll_interval,
        submission_guard=submission_guard,
    )
    input_prm7 = str(pathlib.Path(solvated_prm7).resolve())
    input_rst7 = str(pathlib.Path(solvated_rst7).resolve())
    trajectory: str | None = None

    for i, entry in enumerate(plan, start=1):
        stage_dir = work_dir / f"{i:02d}_{entry['stage']}"
        prefix = stage_dir / PREP_STAGE_OUTPUT_PREFIX
        out_prm7, out_rst7 = f"{prefix}.prm7", f"{prefix}.rst7"

        # Resume: a stage whose output structures already exist is skipped, so an
        # interrupted prep (or an auto-prepare on a resumed run) never re-runs
        # completed equilibration stages.
        already_done = (
            pathlib.Path(out_prm7).exists() and pathlib.Path(out_rst7).exists()
        )
        if not already_done:
            stage_dir.mkdir(parents=True, exist_ok=True)
            spec = PrepStageSpec(
                input_prm7=input_prm7,
                input_rst7=input_rst7,
                platform=platform,
                save_trajectory=save_trajectory,
                # Only the last stage's topology is used downstream, so only it
                # needs a stripped counterpart.
                solute_atoms=solute_atoms if i == len(plan) else None,
                **entry,
            )
            spec.dump(stage_dir / PREP_STAGE_SPEC_FILENAME)
            job = JobSpec(
                command=prep_stage_launch_command(),
                work_dir=str(stage_dir),
                name=f"prep_{entry['stage']}",
            )
            label = f"{handle_label_prefix}{entry['stage']}"
            (state,) = scheduler.run(
                [job],
                on_submit=(
                    (
                        lambda _index, handle, _label=label: handle_recorder(
                            _label, handle
                        )
                    )
                    if handle_recorder is not None
                    else None
                ),
            )
            if (
                state is not JobState.FINISHED
                or not pathlib.Path(out_prm7).exists()
                or not pathlib.Path(out_rst7).exists()
            ):
                raise RuntimeError(
                    f"prep stage {entry['stage']!r} did not produce outputs "
                    f"(state={state}); inspect {stage_dir}"
                )

        input_prm7, input_rst7 = out_prm7, out_rst7
        if entry["kind"] == "equilibration" and prefix.with_suffix(".dcd").exists():
            trajectory = str(prefix.with_suffix(".dcd"))

    return input_prm7, input_rst7, trajectory


def _resolve_always_on_for_production(
    config: CalculationConfig, complex_prm7: str
) -> list[dict]:
    """Resolve the always-on restraints to atom indices in ``complex_prm7`` for the
    production run (via the same verified map + mode the US windows use)."""
    from gluebind.spec_builder import _ComplexMap, resolve_always_on
    from gluebind.system.mdanalysis import load_amber_universe

    cmap = _ComplexMap(
        load_amber_universe(complex_prm7),
        load_amber_universe(config.inputs.target.prm7),
        load_amber_universe(config.inputs.receptor.prm7),
        has_glue=config.inputs.glue is not None,
    )
    return [
        {"name": ao.name, "atoms": ao.atoms, "force_constant": ao.force_constant}
        for ao in resolve_always_on(config, cmap)
    ]


PRODUCTION_FRAME_WARNING_MIN = 100
"""Warn below this many production-trajectory frames.

Anchor selection, the RMSF reports, the Boresch DoF distributions and the
``window_min: auto`` equilibrium separation are all resolved from that one
trajectory; the Boresch peak finding in particular runs a kernel density
estimate, which is noise on a few dozen frames. A warning rather than an error,
because a deliberately short run (the integration fixture) is legitimate."""


def production_frame_count(
    runtime_ns: float, timestep_fs: float, interval_steps: int
) -> int:
    """Frames the production trajectory will hold at this write interval."""
    steps = int(round(runtime_ns / (timestep_fs * 1e-6)))
    return steps // interval_steps


def _warn_if_sparse_production_trajectory(
    config: CalculationConfig, runtime_ns: float
) -> None:
    interval = config.sampling.production_trajectory_interval_steps
    frames = production_frame_count(runtime_ns, config.sampling.timestep_fs, interval)
    if frames >= PRODUCTION_FRAME_WARNING_MIN:
        return
    ps_per_frame = interval * config.sampling.timestep_fs / 1000.0
    warnings.warn(
        f"the production equilibration trajectory will hold only {frames} "
        f"frame(s): {runtime_ns:g} ns at one frame per {ps_per_frame:g} ps. "
        "Restraint resolution reads this trajectory for the Boresch anchors, "
        "the RMSF reports, the DoF distributions and the equilibrium "
        "separation, which are unreliable on so few frames. Lower "
        "sampling.production_trajectory_interval_steps or raise "
        "prep.equilibration_ns.",
        stacklevel=2,
    )


def _run_production_stage(
    config: CalculationConfig,
    input_prm7,
    input_rst7,
    stage: dict,
    out_dir,
    backend,
    *,
    platform: str,
    poll_interval: float,
    handle_recorder: Callable[[str, str], None] | None = None,
    handle_label: str = "production",
    submission_guard=None,
    solute_atoms: int | None = None,
    strip_trajectory: bool = False,
) -> tuple[str, str, str | None]:
    """Run the OpenMM production stage (with constant restraints) as a backend job.

    ``solute_atoms`` asks the job to write the stripped counterpart of its output
    topology as well, and ``strip_trajectory`` to strip its own trajectory to
    those atoms. Resumable: if the output structures already exist the stage is
    skipped.
    """
    from gluebind.backend.base import JobSpec
    from gluebind.backend.scheduler import Scheduler
    from gluebind.simulation.production import (
        PRODUCTION_OUTPUT_PREFIX,
        PRODUCTION_SPEC_FILENAME,
        ProductionSpec,
        production_launch_command,
    )

    out_dir = pathlib.Path(out_dir)
    prefix = out_dir / PRODUCTION_OUTPUT_PREFIX
    out_prm7, out_rst7 = f"{prefix}.prm7", f"{prefix}.rst7"

    if not (pathlib.Path(out_prm7).exists() and pathlib.Path(out_rst7).exists()):
        out_dir.mkdir(parents=True, exist_ok=True)
        _warn_if_sparse_production_trajectory(config, stage["runtime_ns"])
        spec = ProductionSpec(
            topology=input_prm7,
            coordinates=input_rst7,
            restraints=_resolve_always_on_for_production(config, input_prm7),
            runtime_ns=stage["runtime_ns"],
            timestep_fs=config.sampling.timestep_fs,
            hmr_factor=config.sampling.hmr_factor,
            pme_cutoff_nm=config.sampling.pme_cutoff_nm,
            trajectory_interval_steps=(
                config.sampling.production_trajectory_interval_steps
            ),
            solute_atoms=solute_atoms,
            strip_trajectory=strip_trajectory,
            state_data_interval_steps=config.sampling.state_data_interval_steps,
            temperature_K=stage["temperature_end_K"],
            platform=platform,
        )
        spec.dump(out_dir / PRODUCTION_SPEC_FILENAME)
        job = JobSpec(
            command=production_launch_command(),
            work_dir=str(out_dir),
            name="prep_production",
        )
        (state,) = Scheduler(
            backend,
            poll_interval=poll_interval,
            submission_guard=submission_guard,
        ).run(
            [job],
            on_submit=(
                (lambda _index, handle: handle_recorder(handle_label, handle))
                if handle_recorder is not None
                else None
            ),
        )
        # Success comes from the artifacts, never the scheduler's verdict: a job
        # can exit cleanly without writing them. That matters most here, because
        # this trajectory is what every anchor and window grid is derived from,
        # and a missing one would otherwise surface as a puzzle much later.
        missing = [
            str(path)
            for path in (
                pathlib.Path(out_prm7),
                pathlib.Path(out_rst7),
                pathlib.Path(f"{prefix}.dcd"),
            )
            if not path.exists()
        ]
        if missing:
            raise RuntimeError(
                f"the production stage did not write {', '.join(missing)} "
                f"(the scheduler reported {state}). Inspect the job output in "
                f"{out_dir}, then re-run to resume."
            )

    dcd = f"{prefix}.dcd"
    trajectory = dcd if pathlib.Path(dcd).exists() else None
    return out_prm7, out_rst7, trajectory


def _save(system, prefix: pathlib.Path) -> tuple[str, str]:
    """Write a BioSimSpace system as a prm7/rst7 pair, solute in one image.

    BioSimSpace images each molecule into the primary box independently, so a
    complex placed across a box face by solvation is written as two pieces a
    lattice vector apart. Re-imaging here, at the head of the chain, means every
    later stage inherits a whole complex.
    """
    import BioSimSpace as BSS

    from gluebind.system.imaging import make_solute_whole

    BSS.IO.saveMolecules(str(prefix), system, ["prm7", "rst7"])
    prm7, rst7 = f"{prefix}.prm7", f"{prefix}.rst7"
    if make_solute_whole(prm7, rst7):
        print(f"gluebind: re-imaged the solute of {rst7} into one unit", flush=True)
    return prm7, rst7


def build_solvated_system(
    config: CalculationConfig, output_dir: str | pathlib.Path
) -> SolvatedSystem:
    """Parameterise glue, assemble, solvate, and write complex AMBER inputs.

    This intentionally contains all BioSimSpace construction work so
    :func:`run_system_build` can execute it as one standard backend job.
    """
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = config.inputs

    target = load_system(inputs.target.prm7, inputs.target.rst7)
    receptor = load_system(inputs.receptor.prm7, inputs.receptor.rst7)
    glue = None
    assign_to = None
    if inputs.glue is not None:
        glue_path = inputs.glue.sdf or inputs.glue.mol2
        if glue_path is None:
            raise RuntimeError("glue input must provide an SDF or MOL2 path")
        glue = parameterise_glue(
            glue_path,
            config.prep.glue_forcefield,
            ligand_charge=config.prep.ligand_charge,
        )
        assign_to = inputs.glue.assign_to
    waters = None
    if inputs.waters is not None:
        waters = load_waters(inputs.waters.prm7, inputs.waters.rst7)

    layout = compute_layout(
        count_molecules(target), count_molecules(receptor), glue is not None
    )
    solvated, solute_atoms = assemble_and_solvate(
        target, receptor, glue, waters, config.prep
    )
    solvated_prm7, solvated_rst7 = _save(solvated, output_dir / "solvated")
    return SolvatedSystem(
        solvated_prm7=solvated_prm7,
        solvated_rst7=solvated_rst7,
        solute_atoms=solute_atoms,
        glue_assign_to=assign_to,
        target_molecules=layout.target,
        receptor_molecules=layout.receptor,
        glue_molecule=layout.glue,
    )


def _bulk_indices(
    layout: ComponentLayout, component: str, assign_to: str | None
) -> list[int]:
    indices = list(getattr(layout, component))
    if layout.glue is not None and assign_to == component:
        indices.append(layout.glue)
    return indices


def _build_and_equilibrate_bulk(
    *,
    component: str,
    complex_prm7: str,
    complex_rst7: str,
    indices: list[int],
    prep_config: PrepConfig,
    out_dir: str | pathlib.Path,
    backend,
    platform: str,
    poll_interval: float,
    handle_recorder: Callable[[str, str], None] | None = None,
    label_prefix: str = "",
    submission_guard=None,
    strip_solvent: bool = False,
    temperature_K: float = PRODUCTION_TEMPERATURE_K,
) -> tuple[str, str, int]:
    """Build one bulk reference through the backend, then equilibrate it.

    ``temperature_K`` is the production temperature, so each bulk reference is
    equilibrated at the same temperature as the complex and the windows.

    Returns ``(prm7, rst7, solute_atoms)`` - the equilibrated bulk topology and
    coordinates, and the atom count of the extracted component before it was
    solvated.

    ``label_prefix`` distinguishes the recorded job handles when equilibration is
    fanned out, so each replicate's bulk jobs are separately cancellable.

    The BioSimSpace/Sire extraction and solvation live entirely in the
    ``bulk_build`` worker.  The driver only writes a small serialisable spec,
    waits for its result manifest, and schedules the existing MD stages.
    """
    from gluebind.backend.base import JobSpec, JobState
    from gluebind.backend.scheduler import Scheduler
    from gluebind.simulation.bulk_build import (
        BULK_BUILD_RESULT_FILENAME,
        BULK_BUILD_SPEC_FILENAME,
        BulkBuildResult,
        BulkBuildSpec,
        bulk_build_launch_command,
    )

    out_dir = pathlib.Path(out_dir)
    build_dir = out_dir / "build"
    result_path = build_dir / BULK_BUILD_RESULT_FILENAME
    try:
        built = BulkBuildResult.load(result_path)
        if not (
            pathlib.Path(built.solvated_prm7).exists()
            and pathlib.Path(built.solvated_rst7).exists()
        ):
            raise FileNotFoundError(result_path)
    except FileNotFoundError:
        build_dir.mkdir(parents=True, exist_ok=True)
        BulkBuildSpec(
            complex_prm7=complex_prm7,
            complex_rst7=complex_rst7,
            molecule_indices=indices,
            prep=prep_config,
            output_dir=str(out_dir),
        ).dump(build_dir / BULK_BUILD_SPEC_FILENAME)
        job = JobSpec(
            command=bulk_build_launch_command(),
            work_dir=str(build_dir),
            name=f"{component}_bulk_build",
        )
        (state,) = Scheduler(
            backend,
            poll_interval=poll_interval,
            submission_guard=submission_guard,
        ).run(
            [job],
            on_submit=(
                (
                    lambda _index, handle: handle_recorder(
                        f"{label_prefix}{component}_bulk_build", handle
                    )
                )
                if handle_recorder is not None
                else None
            ),
        )
        if state is not JobState.FINISHED or not result_path.exists():
            raise RuntimeError(
                f"{component}-bulk build job did not produce its result; inspect "
                f"{build_dir}"
            ) from None
        built = BulkBuildResult.load(result_path)
        if not (
            pathlib.Path(built.solvated_prm7).exists()
            and pathlib.Path(built.solvated_rst7).exists()
        ):
            raise RuntimeError(
                f"{component}-bulk build result references missing solvated inputs"
            ) from None

    bulk_plan = equilibration_stage_plan(prep_config, temperature_K)[:3]
    final_prm7, final_rst7, _traj = run_equilibration_stages(
        built.solvated_prm7,
        built.solvated_rst7,
        bulk_plan,
        out_dir / "equilibration",
        backend,
        platform=platform,
        poll_interval=poll_interval,
        save_trajectory=False,
        # the bulk RMSD windows run in this topology, so their stripped
        # trajectories are read with its stripped counterpart
        solute_atoms=built.solute_atoms if strip_solvent else None,
        handle_recorder=handle_recorder,
        handle_label_prefix=f"{label_prefix}{component}_bulk_",
        submission_guard=submission_guard,
    )
    return final_prm7, final_rst7, built.solute_atoms


def prepare(
    config: CalculationConfig,
    work_dir: str | pathlib.Path,
    backend,
    *,
    platform: str = "CUDA",
    poll_interval: float = 30.0,
    handle_recorder: Callable[[str, str], None] | None = None,
    submission_guard=None,
) -> PreparedSystem:
    """Full preparation: build, equilibrate, extract bulk, and write a manifest.

    Raw-input construction is a single backend job, followed by the complex and
    bulk-build/equilibration jobs. The final long complex NVT stage always uses the
    direct OpenMM production worker; all other equilibration stages use the
    BioSimSpace worker. Consequently Slurm uses one standard GPU allocation for
    glue charges, assembly, solvation, and all MD.

    Writes ``solvated.*``, ``equilibration/NN_<stage>/output.*``,
    ``{target,receptor}_bulk/{build/result.json,solvated.*,
    equilibration/NN_<stage>/output.*}`` and
    the ``prepared.json`` manifest into ``work_dir``, and returns the manifest.
    """
    from gluebind.backend.base import JobSpec, JobState
    from gluebind.backend.scheduler import Scheduler
    from gluebind.simulation.system_build import (
        SYSTEM_BUILD_RESULT_FILENAME,
        SYSTEM_BUILD_SPEC_FILENAME,
        SystemBuildSpec,
        system_build_launch_command,
    )

    work_dir = pathlib.Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    build_dir = work_dir / "build"
    build_result_path = build_dir / SYSTEM_BUILD_RESULT_FILENAME
    try:
        built = SolvatedSystem.load(build_result_path)
    except FileNotFoundError:
        build_dir.mkdir(parents=True, exist_ok=True)
        SystemBuildSpec(config=config, output_dir=str(work_dir)).dump(
            build_dir / SYSTEM_BUILD_SPEC_FILENAME
        )
        job = JobSpec(
            command=system_build_launch_command(),
            work_dir=str(build_dir),
            name="prep_system_build",
        )
        (state,) = Scheduler(
            backend,
            poll_interval=poll_interval,
            submission_guard=submission_guard,
        ).run(
            [job],
            on_submit=(
                (lambda _index, handle: handle_recorder("system_build", handle))
                if handle_recorder is not None
                else None
            ),
        )
        if state is not JobState.FINISHED or not build_result_path.exists():
            raise RuntimeError(
                "system-build job did not produce its result "
                f"(state={state}); inspect {build_dir}"
            ) from None
        built = SolvatedSystem.load(build_result_path)

    layout = ComponentLayout(
        target=built.target_molecules,
        receptor=built.receptor_molecules,
        glue=built.glue_molecule,
    )
    solvated_prm7, solvated_rst7 = built.solvated_prm7, built.solvated_rst7
    assign_to = built.glue_assign_to

    plan = equilibration_stage_plan(config.prep, config.sampling.temperature_K)
    # Keep minimisation, heating, and NPT as BioSimSpace stages, then always run
    # the final long NVT stage through the direct OpenMM production worker.
    npt_prm7, npt_rst7, _ = run_equilibration_stages(
        solvated_prm7,
        solvated_rst7,
        plan[:3],
        work_dir / "equilibration",
        backend,
        platform=platform,
        poll_interval=poll_interval,
        handle_recorder=handle_recorder,
        handle_label_prefix="complex_",
        submission_guard=submission_guard,
    )
    replicates: dict[int, PreparedReplicate] = {}
    for replicate in equilibration_replicates(config.sampling):
        run_dir = work_dir / replicate_dirname(replicate)
        label = f"{replicate_dirname(replicate)}_"
        complex_prm7, complex_rst7, trajectory = _run_production_stage(
            config,
            npt_prm7,
            npt_rst7,
            plan[3],
            run_dir / COMPLEX_PRODUCTION_DIR,
            backend,
            platform=platform,
            poll_interval=poll_interval,
            handle_recorder=handle_recorder,
            handle_label=f"{label}complex_production",
            submission_guard=submission_guard,
            # Written whenever anything will be stripped: the window
            # trajectories of this system need it even under "windows", where
            # the production trajectory itself is kept whole.
            solute_atoms=(
                built.solute_atoms if config.sampling.strip_solvent != "none" else None
            ),
            strip_trajectory=config.sampling.strip_solvent == "all",
        )

        # Each bulk extraction/solvation is an isolated backend worker. This keeps
        # BioSimSpace/Sire entirely out of concurrent CalcSet driver threads.
        target_bulk = _build_and_equilibrate_bulk(
            component="target",
            complex_prm7=complex_prm7,
            complex_rst7=complex_rst7,
            indices=_bulk_indices(layout, "target", assign_to),
            prep_config=config.prep,
            out_dir=run_dir / "target_bulk",
            backend=backend,
            platform=platform,
            poll_interval=poll_interval,
            handle_recorder=handle_recorder,
            label_prefix=label,
            submission_guard=submission_guard,
            strip_solvent=config.sampling.strip_solvent != "none",
            temperature_K=config.sampling.temperature_K,
        )
        receptor_bulk = _build_and_equilibrate_bulk(
            component="receptor",
            complex_prm7=complex_prm7,
            complex_rst7=complex_rst7,
            indices=_bulk_indices(layout, "receptor", assign_to),
            prep_config=config.prep,
            out_dir=run_dir / "receptor_bulk",
            backend=backend,
            platform=platform,
            poll_interval=poll_interval,
            handle_recorder=handle_recorder,
            label_prefix=label,
            submission_guard=submission_guard,
            strip_solvent=config.sampling.strip_solvent != "none",
            temperature_K=config.sampling.temperature_K,
        )

        replicates[replicate] = PreparedReplicate(
            complex_prm7=complex_prm7,
            complex_rst7=complex_rst7,
            complex_trajectory=trajectory,
            target_bulk_prm7=target_bulk[0],
            target_bulk_rst7=target_bulk[1],
            receptor_bulk_prm7=receptor_bulk[0],
            receptor_bulk_rst7=receptor_bulk[1],
            complex_trajectory_topology=(
                str(solute_topology_path(complex_prm7))
                if config.sampling.strip_solvent == "all"
                else None
            ),
            complex_solute_atoms=built.solute_atoms,
            target_bulk_solute_atoms=target_bulk[2],
            receptor_bulk_solute_atoms=receptor_bulk[2],
            glue_assign_to=assign_to,
            target_molecules=layout.target,
            receptor_molecules=layout.receptor,
            glue_molecule=layout.glue,
        )

    prepared = PreparedSystem(replicates=replicates)
    prepared.dump(work_dir)
    return prepared
