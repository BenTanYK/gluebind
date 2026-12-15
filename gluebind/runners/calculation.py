"""Calculation runner: the top-level driver.

Builds the ``Group → Stage → Window`` tree from a :class:`CalculationConfig`,
submits each window replicate through a :class:`~gluebind.backend.base.Backend`
(via the :class:`~gluebind.backend.scheduler.Scheduler`), tracks opaque handles
in ``.gluebind-state.json``, resumes by skipping replicates already complete on
disk, and aggregates the per-stage PMFs into the standard-state binding free
energy.

Two seams are injected because they belong to other phases:

* ``spec_builder`` - produces a fully-resolved :class:`WindowSpec` for a window
  (topology, coordinates, resolved restraint atom indices). Phase 3 (BioSimSpace
  prep) + Phase 4 (selection) supply the real one; tests supply a trivial one.
* ``pmf_provider`` (to :meth:`free_energy`) - returns ``(cv, pmf)`` for a stage,
  normally by running WHAM over the stage's windows and averaging replicates.

The Boresch stages are sequential (each DoF's equilibrium value is the previous
PMF's minimum); ``stage_centres`` supplies their window centres (from the
unrestrained-MD distribution) and separation's (from the SMD frames), while RMSD
window centres come from the sampling schedule.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import pathlib
import tempfile
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence

from gluebind.analysis.context import (
    ANALYSIS_DIRNAME,
    AnalysisContext,
    StagePmf,
    best_effort,
    clear_plots,
)
from gluebind.analysis.convergence import (
    SAMPLING_POINTS,
)
from gluebind.analysis.convergence import (
    report_convergence as _report_convergence,
)
from gluebind.analysis.free_energy import (
    binding_free_energy,
    boresch_contribution,
    contribution_converged,
    rmsd_contribution,
    separation_contribution,
    separation_plateau_reached,
    standard_state_correction,
)
from gluebind.analysis.gpu_hours import report_gpu_hours as _report_gpu_hours
from gluebind.analysis.mmgbsa import MmgbsaSettings
from gluebind.analysis.overlap import report_cv_overlap as _report_cv_overlap
from gluebind.analysis.plots import plot_pmfs as _plot_pmfs
from gluebind.analysis.pmf import pmf_minimum
from gluebind.analysis.provider import wham_units
from gluebind.analysis.red_times import report_red_times as _report_red_times
from gluebind.analysis.smd import report_smd as _report_smd
from gluebind.backend.base import Backend, JobSpec, JobState
from gluebind.backend.scheduler import Scheduler, SlotPool
from gluebind.boresch_geometry import DOFS as BORESCH_DOFS
from gluebind.config.calculation import CalculationConfig
from gluebind.config.scheduler import SchedulerConfig
from gluebind.logutil import add_console_handler, add_file_handler, get_logger
from gluebind.replicate import (
    equilibration_replicates,
    replicate_dirname,
    smd_replicates,
    source_replicate,
    window_replicates,
)
from gluebind.runners.base import SimulationRunner
from gluebind.runners.group import Group
from gluebind.runners.stage import Stage
from gluebind.runners.window import SpecBuilder, Window, enumerate_centres
from gluebind.simulation.window import window_launch_command
from gluebind.state import RunState, now_utc_iso, state_lock
from gluebind.stop import StopController, StopRequested

# Force constants live in the config in Å^-2, but the WHAM PMFs (and hence the
# free-energy integrals) work in nm. 1 Å^-2 = 100 nm^-2.
_A2_TO_NM2 = 100.0
# Relative to the run's analysis/ directory, not its root.
ANALYSIS_RESULT_FILENAME = "analysis.json"
# The default r* sits this far inside the outermost separation window centre, so
# W(r*) is always read from a grid point within the sampled windows rather than
# depending on exactly where WHAM's bins fall relative to that centre.
R_STAR_BUFFER_NM = 0.01
# Held exclusively by the process driving a calculation (run/prepare), so a second
# driver on the same directory fails instead of submitting duplicate jobs.
RUN_LOCK_FILENAME = ".gluebind-run.lock"

PmfProvider = Callable[[Stage], "tuple"]


def _sem(values) -> float:
    """Standard error of the mean (ddof=1); 0 for fewer than two samples."""
    import numpy as np

    a = np.asarray(values, dtype=float)
    n = a.size
    return float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def _write_analysis_result(run_dir: pathlib.Path, result: dict) -> pathlib.Path:
    """Atomically persist the calculation-level analysis result.

    Written into ``analysis/`` alongside everything else the analysis produces,
    so one directory holds the whole of it and ``clear_plotting()`` has a single
    tree to work within.
    """
    out_dir = run_dir / ANALYSIS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ANALYSIS_RESULT_FILENAME
    payload = json.dumps(result, indent=2, allow_nan=False)
    # Staged in the same directory as the target: os.replace is only atomic
    # within one filesystem.
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".analysis.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return path


class Calculation(SimulationRunner):
    """Run one ternary-complex absolute binding-free-energy calculation.

    A calculation owns one self-contained run workspace. It can prepare the
    solvated system, equilibrate the complex and bulk reference systems, select
    restraint geometry, generate separation snapshots, run umbrella-sampling
    windows, and analyse their PMFs into a binding free-energy estimate.

    Parameters
    ----------
    base_dir
        Top-level run workspace. Gluebind writes the resolved configuration,
        persistent state, preparation outputs, SMD frames, and the ``boresch/``,
        ``rmsd/``, and ``separation/`` sampling directories beneath it.
    config
        Validated calculation settings: molecular inputs, system-preparation
        settings, restraint definitions, and sampling schedules.
    backend
        Execution backend used for all compute jobs. Use ``LocalBackend`` for
        direct local execution or ``SlurmBackend`` for cluster submission.
    spec_builder
        Optional advanced/testing hook that creates a fully resolved
        ``WindowSpec`` for each umbrella window. Normal user workflows should
        leave this as ``None`` and construct the calculation with
        :meth:`from_config`; :meth:`prepare` then supplies it automatically.
    scheduler_config
        Optional scheduler settings used for queue throttling and polling.
    command_factory
        Advanced/testing hook that supplies the command executed for each
        umbrella window.
    stage_centres
        Optional precomputed umbrella centres. In a normal configured run,
        these are derived automatically from the equilibrated trajectory and
        steered-MD snapshots.
    steered_md_runner
        Optional advanced/testing hook for producing the separation-window
        starting structures.
    platform
        OpenMM platform requested by compute jobs, currently on ``"CUDA"`` is
        supported.
    poll_interval
        Seconds between backend status checks when no scheduler-specific interval
        is configured.

    Notes
    -----
    ``run()`` is resumable: completed outputs are reused and submitted job
    handles are stored in ``.gluebind-state.json``. ``kill()`` requests
    cancellation of all recorded jobs without deleting the workspace.
    """

    def __init__(
        self,
        base_dir: str | pathlib.Path,
        config: CalculationConfig,
        backend: Backend,
        spec_builder: SpecBuilder | None = None,
        *,
        scheduler_config: SchedulerConfig | None = None,
        command_factory: Callable[[], list[str]] = window_launch_command,
        stage_centres: dict[int, dict[str, list[float]]] | None = None,
        steered_md_runner: Callable[[Mapping[int, dict], Sequence[int]], object]
        | None = None,
        platform: str = "CUDA",
        poll_interval: float = 30.0,
        stop_paths: Sequence[str | pathlib.Path] = (),
        log_to_console: bool = True,
    ) -> None:
        super().__init__(base_dir)
        self.config = config
        self.backend = backend
        # One spec builder per window replicate. A single injected builder (tests
        # and advanced use) serves every replicate; prepare() replaces these with
        # one per replicate, built from that replicate's restraint context.
        self.spec_builders: dict[int, SpecBuilder] = (
            dict.fromkeys(window_replicates(config.sampling), spec_builder)
            if spec_builder is not None
            else {}
        )
        self.scheduler_config = scheduler_config
        self.command_factory = command_factory
        self.stage_centres = dict(stage_centres or {})
        # Generates the separation-window SMD frames from the Boresch equilibrium
        # values; invoked automatically between the Boresch and separation stages.
        self.steered_md_runner = steered_md_runner
        self.platform = platform
        self.poll_interval = poll_interval
        # Set False when embedding gluebind in an application that attaches its
        # own handlers to the "gluebind" logger.
        self.log_to_console = log_to_console
        self._stop_marker = StopController.marker_path(self.base_dir)
        self._stop = StopController((self._stop_marker, *stop_paths))
        # Set while this instance is inside _driver_session. flock denies a
        # second descriptor on the same file even to the process already
        # holding it, so the driver lock cannot be probed to tell "someone else
        # is driving" from "I am"; this flag is what separates the two.
        self._holds_driver_lock = False
        self.prepared = None
        # Per-calculation child logger: keeps each run's gluebind.log isolated while
        # still propagating up to any root handler (e.g. a CalcSet aggregate log).
        self._log = get_logger(f"calc.{self.base_dir.name}")
        # When built via from_config the wiring is deferred to prepare(); with a
        # spec_builder supplied directly (tests / advanced use) the tree is built now.
        self.groups = self._build_groups() if spec_builder is not None else []
        self.sub_runners = list(self.groups)
        # Published by free_energy(); the QC steps read it through
        # _analysis_context(), which computes one on demand.
        self._analysis: AnalysisContext | None = None

    @classmethod
    def from_config(
        cls,
        config: "CalculationConfig | str | pathlib.Path",
        backend: Backend,
        *,
        base_dir: str | pathlib.Path | None = None,
        scheduler_config: SchedulerConfig | None = None,
        command_factory: Callable[[], list[str]] = window_launch_command,
        platform: str = "CUDA",
        poll_interval: float = 30.0,
        stop_paths: Sequence[str | pathlib.Path] = (),
        log_to_console: bool = True,
    ) -> "Calculation":
        """Create a calculation from a validated configuration or YAML file.

        This is the recommended public constructor. It defers system preparation and
        restraint selection until :meth:`run` or :meth:`prepare`, so construction
        itself does not submit jobs or require BioSimSpace/OpenMM execution.

        Parameters
        ----------
        config
            A :class:`CalculationConfig`, or a path to a YAML configuration file.
            Relative molecular-input paths in a YAML file are resolved relative to
            that file.
        backend
            Execution backend for preparation and sampling jobs; normally
            ``SlurmBackend(slurm)`` on a cluster or ``LocalBackend()`` for direct
            local execution.
        base_dir
            Top-level run workspace. Defaults to ``outputs/`` beside the YAML file
            when ``config`` is a path, so every command given the same config finds
            the same run wherever it is started from; for a config object there is
            no file, and it defaults to ``Path.cwd() / "outputs"``. Choose a fresh
            directory for a new calculation; reuse an existing directory only to
            resume that calculation.
        scheduler_config
            Optional scheduler settings, including queue throttling and polling.
            Pass the same configuration used to construct the cluster backend.
        command_factory
            Advanced/testing hook for the umbrella-window command.
        platform
            OpenMM platform requested by compute jobs, normally ``"CUDA"``.
        poll_interval
            Fallback seconds between job-status checks when ``scheduler_config`` does
            not set ``queue_check_interval``.
        log_to_console
            Echo progress to stderr as well as to ``gluebind.log`` (the default).
            Set ``False`` when embedding gluebind in an application that attaches
            its own handlers.

        Examples
        --------
        A minimal cluster submission::

            slurm = SlurmConfig(partition="main")
            calc = Calculation.from_config(
                "1FAP_config.yaml",
                SlurmBackend(slurm),
                scheduler_config=slurm,
            )
            calc.run()
            result = calc.analyse()

        Notes
        -----
        The directory is made and the resolved configuration is written when the
        calculation runs. Calling :meth:`run` again resumes incomplete work in
        ``base_dir``; calling :meth:`kill` requests cancellation of its recorded
        jobs.
        """
        default_parent = pathlib.Path.cwd()
        if not isinstance(config, CalculationConfig):
            config_path = pathlib.Path(config)
            config = CalculationConfig.load(config_path).with_resolved_input_paths(
                config_path.parent
            )
            default_parent = config_path.resolve().parent
        if base_dir is None:
            base_dir = default_parent / "outputs"
        return cls(
            base_dir,
            config,
            backend,
            scheduler_config=scheduler_config,
            command_factory=command_factory,
            platform=platform,
            poll_interval=poll_interval,
            stop_paths=stop_paths,
            log_to_console=log_to_console,
        )

    def _attach_log_handlers(self) -> None:
        """Make this calculation's progress visible, on disk and on screen.

        Called at the head of every entry point that does real work, so a
        caller that starts with run(), prepare() or an analysis step all get
        the same logging. Both handlers are idempotent, so repeating the call
        costs nothing.
        """
        add_file_handler(self.base_dir, logger_name=self._log.name)
        if self.log_to_console:
            add_console_handler()

    def prepare(self, *, resolve_restraints: bool = True):
        """Prepare and equilibrate the system, then resolve restraint metadata.

        Existing preparation artifacts are reused when valid. Otherwise, the
        preparation and equilibration stages are submitted through the configured
        backend. Restraint resolution then selects or validates Boresch anchors,
        writes the resolved restraint context, RMSF reports, and Boresch DoF
        distributions, and wires the calculation tree.

        With ``resolve_restraints=False`` it stops after equilibration and only
        writes the per-protein CA RMSF reports (``prep/run_NN/rmsf_receptor.dat``
        and ``rmsf_target.dat``, one pair per equilibration replicate, since
        hand-picked anchors have to be stable in all of them). This is the
        manual-anchor workflow: inspect the
        reports, set the anchors in the configuration, then call :meth:`run`. No
        anchors are selected or persisted, so configuring them afterwards is safe.

        This method does not submit umbrella-sampling windows. It is idempotent and
        may be called before :meth:`run`.

        Parameters
        ----------
        resolve_restraints
            Resolve the restraint geometry and wire the calculation tree (the
            default), or stop after equilibration and the RMSF reports.

        Returns
        -------
        PreparedSystem
            The prepared system manifest loaded from ``prep/prepared.json``.

        Raises
        ------
        RuntimeError
            If another process is driving this calculation, or jobs recorded by an
            earlier driver are still queued or running.
        """
        with self._driver_session():
            return self._prepare(resolve_restraints=resolve_restraints)

    def _prepare(self, *, resolve_restraints: bool = True):
        """:meth:`prepare` without the driver session, for callers that hold it."""
        from gluebind.system.prep import PreparedSystem
        from gluebind.system.prep import prepare as prepare_system

        self._stop.raise_if_requested()
        self._attach_log_handlers()
        prep_dir = self.base_dir / "prep"
        try:
            prepared = PreparedSystem.load(prep_dir)  # resume: prep already complete
            self._log.info(
                "prepare %s: reusing existing prepared system", self.base_dir.name
            )
        except FileNotFoundError:
            self._log.info(
                "prepare %s: building and equilibrating system", self.base_dir.name
            )
            prepared = prepare_system(
                self.config,
                prep_dir,
                self.backend,
                platform=self.platform,
                poll_interval=self._effective_poll_interval,
                handle_recorder=self._record_auxiliary_handle,
                submission_guard=self._stop.submission_permit,
            )
        if not resolve_restraints:
            # One report per equilibration replicate: each has its own trajectory,
            # and hand-picked anchors have to be stable in all of them.
            for replicate in equilibration_replicates(self.config.sampling):
                report = self._submit_rmsf_report(prepared, replicate)
                self._log.info(
                    "prepare %s: RMSF report for manual anchor selection -> %s",
                    self.base_dir.name,
                    ", ".join(report.values()),
                )
            return prepared
        self._resolve_restraint_context(prepared)
        self._wire(prepared)
        return prepared

    def _submit_rmsf_report(self, prepared, replicate: int = 1) -> dict[str, str]:
        """Generate manual-anchor RMSF reports through the normal backend."""
        import json

        from gluebind.backend.scheduler import Scheduler
        from gluebind.simulation.restraint_resolution import (
            RMSF_REPORT_RESULT_FILENAME,
            RMSF_REPORT_SPEC_FILENAME,
            RmsfReportSpec,
            rmsf_report_launch_command,
        )

        prep_dir = self.base_dir / "prep"
        replicate_dir = self._replicate_prep_dir(replicate)
        work_dir = replicate_dir / "rmsf_report"
        result_path = work_dir / RMSF_REPORT_RESULT_FILENAME
        report_complete = False
        if result_path.exists():
            try:
                report = json.loads(result_path.read_text())
                report_complete = all(
                    pathlib.Path(report[protein]).exists()
                    for protein in ("receptor", "target")
                )
            except (OSError, KeyError, TypeError, ValueError):
                report_complete = False
        if not report_complete:
            work_dir.mkdir(parents=True, exist_ok=True)
            RmsfReportSpec(
                config=self.config,
                prep_dir=str(prep_dir),
                output_dir=str(replicate_dir),
                replicate=replicate,
            ).dump(work_dir / RMSF_REPORT_SPEC_FILENAME)
            (job_state,) = Scheduler(
                self.backend,
                poll_interval=self._effective_poll_interval,
                submission_guard=self._stop.submission_permit,
            ).run(
                [
                    JobSpec(
                        command=rmsf_report_launch_command(),
                        work_dir=str(work_dir),
                        name=f"rmsf_report_{replicate_dirname(replicate)}",
                    )
                ],
                on_submit=lambda _index, handle: self._record_auxiliary_handle(
                    f"rmsf_report_{replicate_dirname(replicate)}", handle
                ),
            )
            if job_state is not JobState.FINISHED or not result_path.exists():
                raise RuntimeError(
                    f"RMSF-report job did not produce its result; inspect {work_dir}"
                )
        return json.loads(result_path.read_text())

    def _load_prepared(self):
        """Return the on-disk :class:`PreparedSystem`, or ``None`` if not prepared."""
        from gluebind.system.prep import PreparedSystem

        try:
            return PreparedSystem.load(self.base_dir / "prep")
        except FileNotFoundError:
            return None

    def _smd_frames_dir(self, replicate: int) -> pathlib.Path:
        """``smd_frames/run_NN``: the starting frames one pull produced."""
        return self.base_dir / "smd_frames" / replicate_dirname(replicate)

    def _replicate_prep_dir(self, replicate: int) -> pathlib.Path:
        """``prep/run_NN``: one replicate's equilibration and restraint artefacts."""
        return self.base_dir / "prep" / replicate_dirname(replicate)

    def _restraint_context_path(self, replicate: int = 1) -> pathlib.Path:
        from gluebind.restraint_context import RESTRAINT_CONTEXT_FILENAME

        return self._replicate_prep_dir(replicate) / RESTRAINT_CONTEXT_FILENAME

    def _load_resolved_restraint_context(self, prepared, replicate: int = 1):
        """Load a valid compute-node restraint-resolution result, if available.

        Each replicate equilibrates independently, so each resolves its own
        context against its own trajectory; the hashes tie one context to one
        replicate's prepared system."""
        from gluebind.restraint_context import ResolvedRestraintContext, prepared_hash

        path = self._restraint_context_path(replicate)
        try:
            resolved = ResolvedRestraintContext.load(path)
        except FileNotFoundError:
            return None
        expected = prepared_hash(prepared.for_replicate(replicate))
        if (
            resolved.config_hash != self.config.config_hash
            or resolved.prepared_hash != expected
        ):
            return None
        return resolved

    def _resolve_restraint_context(self, prepared) -> None:
        """Submit the MDAnalysis-heavy restraint-resolution worker if needed.

        This uses the calculation's normal backend unchanged.  On
        Slurm, the short resolution job therefore inherits the user's complete
        ``SlurmConfig`` (including ``gres=gpu:1``), avoiding assumptions about
        whether a site's GPU partition permits CPU-only jobs.
        """
        state = self._load_or_init_state()
        replicates = equilibration_replicates(self.config.sampling)
        outstanding: list[int] = []
        for replicate in replicates:
            replicate_dir = self._replicate_prep_dir(replicate)
            if self._load_resolved_restraint_context(prepared, replicate) is not None:
                if not all(
                    (replicate_dir / f"rmsf_{protein}.dat").exists()
                    for protein in ("receptor", "target")
                ):
                    self._submit_rmsf_report(prepared, replicate)
                self._log.info(
                    "prepare %s: reusing resolved restraint context for %s",
                    self.base_dir.name,
                    replicate_dirname(replicate),
                )
                self._warn_boresch_diagnostics(replicate)
                continue
            outstanding.append(replicate)

        if self.config.restraints.boresch.anchors != "auto_shared":
            self._resolve_restraint_batch(prepared, state, outstanding)
            return

        # "auto_shared": replicate 1 chooses the anchors and the others reuse
        # them, so it has to resolve first and alone. Everything else - the
        # interface groups, the window centres, the equilibrium values - still
        # comes from each replicate's own trajectory.
        first, rest = replicates[0], [r for r in outstanding if r != replicates[0]]
        if first in outstanding:
            self._resolve_restraint_batch(prepared, state, [first])
        if not rest:
            return
        anchors = self._resolved_anchors(prepared, first)
        self._resolve_restraint_batch(prepared, state, rest, shared_anchors=anchors)

    def _resolved_anchors(self, prepared, replicate: int) -> dict[str, int]:
        """The anchors a replicate resolved, as complex atom indices."""
        from gluebind.restraint_context import context_from_data

        resolved = self._load_resolved_restraint_context(prepared, replicate)
        if resolved is None:
            raise RuntimeError(
                f"cannot share anchors: {replicate_dirname(replicate)} has no "
                "resolved restraint context"
            )
        return dict(context_from_data(resolved.context).anchors)

    def _resolve_restraint_batch(
        self,
        prepared,
        state: RunState,
        replicates: Sequence[int],
        *,
        shared_anchors: dict[str, int] | None = None,
    ) -> None:
        """Resolve these replicates' restraint geometry as one batch of jobs."""
        from gluebind.backend.scheduler import Scheduler
        from gluebind.simulation.restraint_resolution import (
            RESTRAINT_RESOLUTION_RESULT_FILENAME,
            RESTRAINT_RESOLUTION_SPEC_FILENAME,
            RestraintResolutionSpec,
            restraint_resolution_launch_command,
        )

        if not replicates:
            return
        pending: list[tuple[int, pathlib.Path]] = []
        for replicate in replicates:
            work_dir = self._replicate_prep_dir(replicate) / "restraint_resolution"
            work_dir.mkdir(parents=True, exist_ok=True)
            RestraintResolutionSpec(
                config=self.config,
                prep_dir=str(self.base_dir / "prep"),
                replicate_dir=str(self._replicate_prep_dir(replicate)),
                replicate=replicate,
                config_hash=self.config.config_hash,
                # anchors recorded by an earlier wiring win, so a resumed run
                # keeps the geometry it already sampled against
                anchors_override=state.anchors.get(replicate) or shared_anchors,
            ).dump(work_dir / RESTRAINT_RESOLUTION_SPEC_FILENAME)
            pending.append((replicate, work_dir))

        self._log.info(
            "prepare %s: resolving restraint geometry on the backend for %s",
            self.base_dir.name,
            ", ".join(replicate_dirname(replicate) for replicate, _ in pending),
        )
        names = [
            f"restraint_resolution_{replicate_dirname(replicate)}"
            for replicate, _ in pending
        ]
        job_states = Scheduler(
            self.backend,
            poll_interval=self._effective_poll_interval,
            submission_guard=self._stop.submission_permit,
        ).run(
            [
                JobSpec(
                    command=restraint_resolution_launch_command(),
                    work_dir=str(work_dir),
                    name=name,
                )
                for name, (_replicate, work_dir) in zip(names, pending, strict=True)
            ],
            on_submit=lambda index, handle: self._record_auxiliary_handle(
                names[index], handle
            ),
        )
        for job_state, (replicate, work_dir) in zip(job_states, pending, strict=True):
            if (
                job_state is not JobState.FINISHED
                or not (work_dir / RESTRAINT_RESOLUTION_RESULT_FILENAME).exists()
                or self._load_resolved_restraint_context(prepared, replicate) is None
            ):
                raise RuntimeError(
                    "restraint-resolution job did not produce a valid context; "
                    f"inspect {work_dir}"
                )
            self._warn_boresch_diagnostics(replicate)

    def _warn_boresch_diagnostics(self, replicate: int = 1) -> None:
        """Warn about Boresch DoFs whose equilibration distribution is multimodal or
        unusually wide (recorded by restraint resolution in the distributions'
        metadata): both can mean a weakly bound interface."""
        from gluebind.stage_centres import (
            BORESCH_DISTRIBUTION_DIRNAME,
            BORESCH_DISTRIBUTION_METADATA,
        )

        path = (
            self._replicate_prep_dir(replicate)
            / BORESCH_DISTRIBUTION_DIRNAME
            / BORESCH_DISTRIBUTION_METADATA
        )
        try:
            diagnostics = json.loads(path.read_text()).get("diagnostics", {})
        except (OSError, ValueError):
            return  # e.g. explicit Boresch centres: no distributions were written
        for dof_diagnostics in diagnostics.values():
            for message in dof_diagnostics.get("warnings", []):
                self._log.warning("prepare %s: %s", self.base_dir.name, message)
                warnings.warn(message, stacklevel=2)

    def _wire(self, prepared) -> None:
        """Build the restraint contexts, window centres, spec builders and
        steered-MD hook from a prepared system, and construct the group tree.

        One context per window replicate: with ensemble equilibration each comes
        from that replicate's own trajectory, and otherwise every replicate reads
        the single shared one - so the rest of the driver never branches on
        ``ensemble_from``. Resolution is always loaded from the compute-node
        artifact, so trajectory analysis never runs in the driver. Shared by
        :meth:`prepare` and the re-wiring :meth:`free_energy` does in a fresh
        process."""
        from gluebind.restraint_context import context_from_data
        from gluebind.spec_builder import SpecBuilder

        state = self._load_or_init_state()
        upstream = equilibration_replicates(self.config.sampling)
        contexts = {}
        for replicate in window_replicates(self.config.sampling):
            source = source_replicate(replicate, upstream)
            resolved = self._load_resolved_restraint_context(prepared, source)
            if resolved is None:
                raise RuntimeError(
                    "cannot wire calculation: no valid resolved restraint context "
                    f"at {self._restraint_context_path(source)}; run prepare() or "
                    "run() first"
                )
            contexts[replicate] = (context_from_data(resolved.context), resolved)
        self.stage_centres = {
            replicate: resolved.stage_centres
            for replicate, (_context, resolved) in contexts.items()
        }
        # Windows added after resolution are folded in here, so they arrive
        # through the normal construction path: the stages are built with them,
        # resume skips the ones already complete, and r* sees the extended
        # range. The resolved context is never rewritten, so this is the only
        # record of them.
        self._merge_extra_centres(state)
        # Record both configured and automatically selected anchors immediately,
        # before any downstream SMD or umbrella jobs are submitted.
        anchors = {
            replicate: dict(context.anchors)
            for replicate, (context, _resolved) in contexts.items()
        }
        if self._driver_active():
            # A driver is running and recorded these same anchors on its way
            # past this point - they come from the resolved contexts on disk,
            # which are never rewritten. Wiring here is only to rebuild the
            # group tree for an analysis, so leave its state alone.
            self._log.debug(
                "%s: wiring alongside an active driver; not writing run state",
                self.base_dir.name,
            )
        else:
            with self._state_update() as state:
                state.anchors = anchors
        # Each window replicate starts its separation windows from the frames of
        # the pull it belongs to - its own under ensemble SMD, the shared one
        # otherwise.
        pulls = smd_replicates(self.config.sampling)
        self.spec_builders = {
            replicate: SpecBuilder(
                context,
                self.config,
                smd_frames_dir=self._smd_frames_dir(source_replicate(replicate, pulls)),
            )
            for replicate, (context, _resolved) in contexts.items()
        }
        if self.config.sampling.run_separation_us:
            from gluebind.simulation.steered_md import (
                SmdPlan,
                make_steered_md_runner,
                smd_snapshot_targets,
            )

            # SMD saves a dense snapshot grid (decoupled from - and finer than -
            # the US window schedule), so windows can be added later without
            # re-running SMD. With window_min "auto" the grid starts at the value
            # restraint resolution resolved it to (the smallest separation window).
            sep_schedule = self.config.sampling.for_cv("separation", "separation")
            plans = {}
            for replicate in pulls:
                context, _resolved = contexts[replicate]
                centres = self.stage_centres[replicate].get(
                    "separation"
                ) or enumerate_centres(sep_schedule)
                plans[replicate] = SmdPlan(
                    work_dir=self.base_dir / "smd" / replicate_dirname(replicate),
                    out_dir=self._smd_frames_dir(replicate),
                    topology=context.complex_topology,
                    coordinates=context.complex_coordinates,
                    rec_group=context.rec_group,
                    lig_group=context.lig_group,
                    anchors=context.anchors,
                    rmsd_atoms_bound=context.rmsd_atoms_bound,
                    snapshot_centres=tuple(
                        smd_snapshot_targets(
                            sep_schedule,
                            window_min=(
                                min(centres)
                                if sep_schedule.window_min == "auto"
                                else None
                            ),
                        )
                    ),
                    window_centres=tuple(centres),
                )
            self.steered_md_runner = make_steered_md_runner(
                scheduler_factory=self._default_scheduler,
                plans=plans,
                sampling=self.config.sampling,
                platform=self.platform,
                handle_recorder=self._record_auxiliary_handle,
                warn=self._log.warning,
            )
        else:
            self.steered_md_runner = None
        self.prepared = prepared
        self.groups = self._build_groups()
        self.sub_runners = list(self.groups)

    # ---- tree construction -------------------------------------------------

    def _build_groups(self) -> list[Group]:
        if not self.spec_builders:
            raise RuntimeError("cannot build groups before wiring the calculation")
        groups: list[Group] = []
        for cv_type, stage_specs in self._stage_layout().items():
            stages = [
                Stage(
                    self.base_dir / cv_type / name,
                    cv_type=cv_type,
                    name=name,
                    dof=dof,
                    centres=centres,
                    spec_builders=self.spec_builders,
                    command_factory=self.command_factory,
                )
                for name, dof, centres in stage_specs
            ]
            groups.append(
                Group(self.base_dir / cv_type, cv_type=cv_type, stages=stages)
            )
        return groups

    def _replicate_centres(self, name: str) -> dict[int, list[float]]:
        """``replicate -> centres`` for a stage whose centres were resolved from a
        trajectory, requiring every replicate to have them."""
        missing = [
            replicate
            for replicate, centres in self.stage_centres.items()
            if name not in centres
        ]
        if missing:
            raise RuntimeError(
                f"no resolved window centres for stage {name!r} in replicate(s) "
                f"{', '.join(map(str, missing))}; re-run prepare() so every "
                "replicate resolves its restraint context"
            )
        return {
            replicate: list(centres[name])
            for replicate, centres in self.stage_centres.items()
        }

    def _separation_window_centres(self) -> list[float]:
        """Every separation window centre across replicates, sorted - what steered
        MD has to cover, since each replicate's windows start from a frame."""
        return sorted(
            {
                centre
                for centres in self.stage_centres.values()
                for centre in centres.get("separation", [])
            }
        )

    def _stage_layout(self) -> dict[str, list[tuple[str, str | None, dict]]]:
        """Return ``cv_type -> [(stage_name, dof, {replicate: centres})]``."""
        layout: dict[str, list] = {"boresch": [], "rmsd": [], "separation": []}
        replicates = window_replicates(self.config.sampling)

        # Boresch: five sequential DoFs; centres must be supplied (each
        # replicate's own MD distribution).
        for dof in BORESCH_DOFS:
            if any(dof in centres for centres in self.stage_centres.values()):
                layout["boresch"].append((dof, dof, self._replicate_centres(dof)))

        # RMSD: one stage per (region, state). Centres come from the sampling
        # schedule, the same for every replicate. Resolution never records RMSD
        # centres, so any stage_centres entry holds only windows added later
        # (add_windows), and those extend the schedule rather than replace it.
        for name in self._rmsd_stage_names():
            schedule = enumerate_centres(self.config.sampling.for_cv("rmsd", name))
            centres = {}
            for replicate in replicates:
                added = self.stage_centres.get(replicate, {}).get(name, ())
                centres[replicate] = sorted(set(schedule) | set(added))
            layout["rmsd"].append((name, None, centres))

        # Separation: single stage; centres from the SMD frames.
        if self.config.sampling.run_separation_us and any(
            "separation" in centres for centres in self.stage_centres.values()
        ):
            layout["separation"].append(
                ("separation", None, self._replicate_centres("separation"))
            )

        return {cv: stages for cv, stages in layout.items() if stages}

    def _rmsd_stage_names(self) -> list[str]:
        # Separation-PMF-only mode: skip the RMSD US *stages* only. The RMSD atom
        # groups are still resolved by build_restraint_context, so the fixed RMSD
        # restraints remain in the Boresch/SMD/separation windows - we just don't
        # sample (or score) ΔG_c^bound/ΔG_c^bulk.
        if not self.config.sampling.run_rmsd_us:
            return []
        restraints = self.config.restraints
        if restraints.uses_default_all_ca:
            regions = [("receptor", ("bound", "bulk")), ("target", ("bound", "bulk"))]
        else:
            regions = [(cv.name, tuple(cv.states)) for cv in restraints.rmsd_cvs]
        names: list[str] = []
        for region, states in regions:
            names += [f"{region}_{state}" for state in states]
        return names

    # ---- iteration helpers -------------------------------------------------

    def _iter_stages(self) -> Iterator[tuple[Group, Stage]]:
        for group in self.groups:
            for stage in group.stages:
                yield group, stage

    def _iter_windows(self) -> Iterator[Window]:
        for _group, stage in self._iter_stages():
            yield from stage.all_windows()

    # ---- run ---------------------------------------------------------------

    def setup(self) -> None:
        """Override SimulationRunner.setup() because we need to dump resolved config"""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.config.dump_resolved(self.base_dir)
        for group in self.groups:
            group.setup()

    @contextlib.contextmanager
    def _state_update(self) -> Generator[RunState, None, None]:
        """Re-read the run state, hand it over to be mutated, then save it -
        all under an exclusive lock on the state file.

        Every write to ``.gluebind-state.json`` goes through here. A driver
        holds its state object for the length of a run, so saving that object
        directly would stamp the whole file from a snapshot taken before
        another process wrote to it - an ``add-windows`` call, or an analysis
        re-wiring - silently discarding the added centres, anchors or Boresch
        minima it had recorded meanwhile. Re-reading inside the lock means each
        write merges into whatever is on disk now, and touches only the fields
        the caller actually changes.

        The yielded state is the freshly loaded one, so a caller holding a
        longer-lived reference must rebind to it. Nothing is written if the
        body raises.
        """
        with state_lock(self.base_dir):
            state, _adopted = self._read_state()
            yield state
            state.save(self.base_dir)

    def _load_or_init_state(self) -> RunState:
        """Read the run state, persisting a config hash newly adopted from the
        manual-anchor workflow.

        Call this from anywhere *outside* the state lock. :meth:`_state_update`
        reads through :meth:`_read_state` instead, since re-entering the lock
        to persist the adoption would deadlock - and its own save persists it
        anyway.
        """
        state, adopted = self._read_state()
        if not adopted:
            return state
        with self._state_update() as fresh:
            fresh.config_hash = self.config.config_hash
        return fresh

    def _read_state(self) -> tuple[RunState, bool]:
        """Read the run state, or build a fresh one if none has been written.

        Returns it together with whether a changed config hash was adopted -
        a change the caller is responsible for persisting.
        """
        try:
            state = RunState.load(self.base_dir)
        except FileNotFoundError:
            return (
                RunState(
                    calc_id=self.base_dir.name,
                    submitted_at=now_utc_iso(),
                    config_hash=self.config.config_hash,
                    anchorless_config_hash=self.config.anchorless_config_hash,
                    config_path=str(self.base_dir),
                ),
                False,
            )
        if state.config_hash == self.config.config_hash:
            return state, False
        if self._only_unused_anchors_changed(state):
            # The manual-anchor workflow: prepared without restraints, then the
            # anchors were set by hand. Nothing so far depended on them.
            self._log.info(
                "%s: Boresch anchors changed before any were used; adopting the "
                "new config",
                self.base_dir.name,
            )
            state.config_hash = self.config.config_hash
            return state, True
        raise ValueError(
            "config_hash mismatch: the config changed since this run was "
            "submitted; resume aborted. Start a fresh run directory or restore "
            "the original config."
        )

    def _only_unused_anchors_changed(self, state: RunState) -> bool:
        """Whether the config differs from ``state``'s only in Boresch anchors
        that nothing has used yet.

        The prepared system never depends on the anchors, but resolved anchors,
        Boresch minima and every window do; once any is recorded, a change of
        anchors is config drift like any other. A stale restraint context needs
        no check here: it carries the full config_hash and is resolved again.
        """
        return (
            state.anchorless_config_hash == self.config.anchorless_config_hash
            and not state.anchors
            and not state.boresch_eq_values
            and not state.handles
            and not state.extra_centres
        )

    def _record_auxiliary_handle(self, label: str, handle: str) -> None:
        """Persist a non-window backend handle as soon as it is submitted.

        This is intentionally independent of an in-memory :class:`RunState`:
        preparation happens before :meth:`run` initialises its state, and a
        separate driver process must be able to call :meth:`kill` meanwhile.
        """
        with self._state_update() as state:
            handles = state.auxiliary_handles.setdefault(label, [])
            if handle not in handles:
                handles.append(handle)

    @staticmethod
    def _recorded_handles(state: RunState) -> list[str]:
        """Every backend handle recorded in ``state``, de-duplicated, in order."""
        window_handles = (
            handle
            for per_stage in state.handles.values()
            for per_replicate in per_stage.values()
            for handle in per_replicate.values()
        )
        auxiliary = (
            handle for handles in state.auxiliary_handles.values() for handle in handles
        )
        return list(
            dict.fromkeys(
                handle
                for handle in (*window_handles, *auxiliary, *state.superseded_handles)
                if handle
            )
        )

    @contextlib.contextmanager
    def _driver_session(self) -> Generator[None, None, None]:
        """Be the only process driving this calculation, with no stray jobs.

        Holds an exclusive lock on the run directory for the duration, so a second
        driver (another process, or another ``Calculation`` on the same directory)
        fails immediately instead of submitting duplicate jobs. The operating
        system releases the lock if the driver dies. ``kill()`` does not take this
        lock and can still stop an active driver.

        Then refuses to start while any job recorded by an earlier driver is still
        queued or running: resuming would otherwise submit it again into the same
        directory. Backends that cannot see jobs submitted by another process
        (``LocalBackend``) report them as finished.

        Having passed both, this calculation's own stop request is cleared, so a
        killed run is resumed by running it again rather than by calling
        :meth:`clear_stop_request` first. The order is what makes that safe: the
        marker exists to stop an *active* driver, and reaching this point proves
        there is none and that no earlier job is still live. Clearing on entry
        instead would let a second process lift a ``kill()`` and leave the driver
        it was aimed at still submitting. A parent set's marker is never touched,
        so ``CalcSet.kill()`` still holds.
        """
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with (self.base_dir / RUN_LOCK_FILENAME).open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    f"another process is already driving the calculation in "
                    f"{self.base_dir}; wait for it to finish, or stop it with kill()"
                ) from None
            try:
                self._raise_if_recorded_jobs_live()
                self._stop.clear_own_stop(self._stop_marker)
                self._holds_driver_lock = True
                yield
            finally:
                self._holds_driver_lock = False
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _driver_active(self) -> bool:
        """Whether a *different* driver is running this calculation right now.

        Probed by trying the run lock without blocking. This instance's own
        driver is excluded through ``_holds_driver_lock``: flock would deny the
        probe its own lock and make a driver look like a competitor to itself.
        A failure to open the lock file is reported as no driver - the probe
        guards against a race, and must not turn a permissions problem into a
        refusal to analyse.
        """
        if self._holds_driver_lock:
            return False
        lock_path = self.base_dir / RUN_LOCK_FILENAME
        if not lock_path.exists():
            return False
        try:
            with lock_path.open("a+") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        except OSError:
            return False
        return False

    def _raise_if_recorded_jobs_live(self) -> None:
        """Raise if any job recorded in the run state is still queued or running."""
        try:
            state = RunState.load(self.base_dir)
        except FileNotFoundError:
            return
        handles = self._recorded_handles(state)
        if not handles:
            return
        states = self.backend.poll(handles)
        live = [h for h in handles if not states[h].is_terminal]
        if live:
            shown = ", ".join(live[:5]) + (", ..." if len(live) > 5 else "")
            raise RuntimeError(
                f"{len(live)} job(s) recorded by an earlier run of this calculation "
                f"are still queued or running ({shown}). Resuming now would submit "
                "them again into the same directories. Wait for them to finish, or "
                "cancel them with kill(), then run again."
            )

    def kill(self, *, force: bool = False) -> list[str]:
        """Stop further submission and cancel every recorded job for this calculation.

        The run in ``base_dir`` must have been submitted with this calculation's
        config: a directory given by mistake may hold another calculation, whose
        jobs this would otherwise cancel. On a ``config_hash`` mismatch nothing is
        written or cancelled unless ``force`` is set - for a run whose config has
        been edited since it was submitted.

        A persistent stop marker is then written before the handles are read,
        preventing an active driver in another process from submitting later
        stages. Submitted work is left on disk, and :meth:`run` or :meth:`prepare`
        resumes it - each clears this calculation's marker once it holds the driver
        session. A calculation stopped through its parent :class:`CalcSet` stays
        stopped until that set clears its own request.

        Returns the de-duplicated handles passed to the backend, or an empty
        list when this workspace has never submitted a job.

        Raises
        ------
        ValueError
            If the run was submitted with a different config and ``force`` is not
            set.
        """
        try:
            state = RunState.load(self.base_dir)
        except FileNotFoundError:
            state = None
        if (
            state is not None
            and not force
            and state.config_hash != self.config.config_hash
        ):
            raise ValueError(
                f"the run at {self.base_dir} was submitted with a different config "
                "(config_hash mismatch), so it may be another calculation; nothing "
                "was cancelled. Check the config and run directory, or force the "
                "kill to cancel its jobs anyway."
            )
        self._stop.request_stop(self._stop_marker)
        # Read the handles again now that the marker is down: a driver may have
        # submitted between the identity check and the marker.
        try:
            state = RunState.load(self.base_dir)
        except FileNotFoundError:
            self._log.info("kill %s: no submitted jobs recorded", self.base_dir.name)
            return []

        handles = self._live_handles(self._recorded_handles(state))
        failed = []
        for handle in handles:
            try:
                self.backend.cancel(handle)
            except Exception as exc:  # noqa: BLE001 - cancellation is best-effort
                failed.append(handle)
                self._log.warning("could not cancel job %s: %s", handle, exc)
        self._log.info(
            "kill %s: requested cancellation of %d job(s)%s",
            self.base_dir.name,
            len(handles),
            f"; {len(failed)} could not be cancelled: {', '.join(failed)}"
            if failed
            else "",
        )
        return handles

    def _live_handles(self, handles: list[str]) -> list[str]:
        """Those of ``handles`` that are still queued or running.

        A run records every job it ever submits, so most handles are long
        finished by the time anything is killed - a completed system holds a few
        hundred. Cancelling them all would be several hundred serial ``scancel``
        calls before kill() returns, and, since cancelling a finished job exits
        non-zero, it would bury a cancellation that genuinely failed under a
        warning for every job that merely already ended.

        One poll decides it. If the poll itself fails the backend cannot be
        asked, so every handle is cancelled rather than none: a kill that over-
        reaches still stops the work, one that under-reaches does not.
        """
        if not handles:
            return []
        try:
            states = self.backend.poll(list(handles))
        except Exception as exc:  # noqa: BLE001 - fall back to cancelling everything
            self._log.warning(
                "could not poll job states (%s); cancelling every recorded job", exc
            )
            return handles
        return [h for h in handles if not states.get(h, JobState.RUNNING).is_terminal]

    def clear_stop_request(self) -> None:
        """Clear this calculation's stop request without starting a driver.

        Rarely needed: :meth:`run` and :meth:`prepare` clear it themselves once
        they hold the driver session. Use this to lift a :meth:`kill` without
        resuming - to inspect the state first, say.

        If this calculation belongs to a stopped :class:`CalcSet`, clear the
        set-level request through ``CalcSet.clear_stop_request()`` instead.
        """
        self._stop.clear_own_stop(self._stop_marker)
        if self._stop.requested():
            raise RuntimeError(
                "a parent CalcSet stop request is still active; clear it on the "
                "CalcSet before resuming this calculation"
            )

    def _default_scheduler(self, job_slots: SlotPool | None = None) -> Scheduler:
        return Scheduler(
            self.backend,
            queue_len_lim=self.scheduler_config.queue_len_lim
            if self.scheduler_config
            else 2000,
            poll_interval=(self._effective_poll_interval),
            slots=job_slots,
            submission_guard=self._stop.submission_permit,
        )

    @property
    def _effective_poll_interval(self) -> float:
        """The scheduler setting, with the explicit runner value as fallback."""
        return (
            self.scheduler_config.queue_check_interval
            if self.scheduler_config is not None
            else self.poll_interval
        )

    def _group(self, cv_type: str) -> Group | None:
        for group in self.groups:
            if group.cv_type == cv_type:
                return group
        return None

    def _merge_extra_centres(self, state: RunState) -> None:
        """Fold windows added after resolution into the stage grids."""
        for replicate, stages in state.extra_centres.items():
            centres_by_stage = self.stage_centres.setdefault(replicate, {})
            for stage_name, centres in stages.items():
                merged = set(centres_by_stage.get(stage_name, ())) | set(centres)
                centres_by_stage[stage_name] = sorted(merged)

    def _record_extra_centres(self, stage_name: str, centres, replicates) -> None:
        """Persist added centres so a fresh process rebuilds the same windows."""
        with self._state_update() as state:
            for replicate in replicates:
                stages = state.extra_centres.setdefault(replicate, {})
                merged = set(stages.get(stage_name, ())) | {float(c) for c in centres}
                stages[stage_name] = sorted(merged)
        # Keep this process consistent with what was just written: r* is read
        # from stage_centres, so without this an extended separation range would
        # not take effect until the next wire.
        self._merge_extra_centres(state)

    def add_windows(self, cv_type: str, stage_name: str, centres) -> list[Window]:
        """Add umbrella-sampling windows to a stage, then re-``run``/re-``analyse``.

        Returns the windows actually added, one per replicate for each new
        centre; a centre the stage already has is skipped.

        For the extensibility workflow: after analysing, if a stage has poor
        overlap (or a separation PMF that has not plateaued), add intermediate or
        extended ``centres`` here, call :meth:`run` (which resumes - only the new
        windows are submitted), then :meth:`analyse` (which now includes them).

        For **separation**, each centre must already have an SMD snapshot frame
        (snapshots are saved on a dense grid up to ``smd_capture_max``); a centre
        off that grid raises, since it has no starting structure - rerun SMD with
        bespoke spacing/range for that.

        For a **Boresch** stage whose minimum is already stored, that minimum is
        kept: it holds every later stage, SMD and separation window, so changing
        it would invalidate them. The added windows are sampled with the same
        preceding restraints as the originals and only refine this DoF's own
        contribution.

        The added centres are recorded in the run state, never in the config.
        They cannot be: window centres are part of ``config_hash``, so writing
        them back would make the next resume abort as config drift against its
        own run directory. ``config_resolved.yaml`` therefore will not list
        them - read ``.gluebind-state.json`` to see what a run actually
        sampled, and set ``sampling.<cv>.centres`` by hand to make an extended
        grid the protocol for *future* runs.
        """
        if self._driver_active():
            # The driver built its stage tree before these centres existed, so
            # it would neither submit them nor see them when it marks the stage
            # done - and its own state writes would race these.
            raise RuntimeError(
                f"a driver is running the calculation in {self.base_dir}, so "
                "windows added now would not be sampled by it. Wait for it to "
                "finish, or stop it with kill(), then add the windows and run "
                "again."
            )
        if not self.spec_builders:
            # Re-wire from the persisted artifacts, as free_energy() does: this
            # is normally called in a fresh process, after analysing a finished
            # run showed a stage needs more windows.
            prepared = self._load_prepared()
            if prepared is None:
                raise RuntimeError(
                    "cannot add windows: the system is not prepared "
                    "(no prep/prepared.json); run() first"
                )
            self._wire(prepared)
        group = self._group(cv_type)
        stage = (
            next((s for s in group.stages if s.name == stage_name), None)
            if group
            else None
        )
        if stage is None:
            raise ValueError(f"no {cv_type!r} stage named {stage_name!r}")

        if cv_type == "separation":
            from gluebind.simulation.steered_md import smd_frame_path

            sep = self.config.sampling.for_cv("separation", "separation")
            # The window is added to every replicate, so every pull that seeds
            # one must already have captured that centre.
            for pull in smd_replicates(self.config.sampling):
                for centre in centres:
                    frame = smd_frame_path(self._smd_frames_dir(pull), float(centre))
                    if not frame.exists():
                        raise ValueError(
                            f"no SMD snapshot for a separation window at {centre} nm "
                            f"({replicate_dirname(pull)}/{frame.name}). Snapshots are "
                            f"saved on a {sep.smd_snapshot_spacing} nm grid up to "
                            f"{sep.smd_capture_max} nm; "
                            "to sample a separation off that grid or beyond it, rerun "
                            "SMD with bespoke spacing/range."
                        )

        added = stage.add_windows(centres)
        self._record_extra_centres(stage_name, centres, stage.replicates)
        return added

    def run(
        self,
        *,
        scheduler: Scheduler | None = None,
        pmf_provider: PmfProvider | None = None,
        job_slots: SlotPool | None = None,
    ) -> RunState:
        """Run or resume the calculation.

        On the first call, prepare the system and resolve the restraint context if
        needed. The calculation is then executed in dependency order: RMSD
        umbrella-sampling stages, sequential Boresch stages, and finally the
        steered-MD -> separation stages.

        The run is resumable. Completed preparation stages, windows, and Boresch
        stages with persisted equilibrium values are reused; only incomplete work
        is submitted. A persistent stop request prevents further submissions and
        returns the current state with ``stage_status["_control"] == "stopped"``.

        Parameters
        ----------
        scheduler
            Optional scheduler instance. If omitted, one is built from the configured
            backend and scheduler settings.
        pmf_provider
            Optional callable used to analyse Boresch PMFs during sequential
            execution. The default WHAM provider is used when needed.
        job_slots
            Optional shared concurrency limiter for running multiple calculations.

        Returns
        -------
        RunState
            The persisted calculation state after completion or a clean stop.

        Raises
        ------
        RuntimeError
            If a submitted stage produces missing or incomplete window outputs with
            no stop pending, if another process is driving this calculation, or if
            jobs recorded by an earlier driver are still queued or running. A stop
            is never reported this way: it returns the state with
            ``stage_status["_control"] == "stopped"``.
        ValueError
            If the persisted state is incompatible with the current configuration.
        """
        with self._driver_session():
            try:
                return self._run_impl(
                    scheduler=scheduler,
                    pmf_provider=pmf_provider,
                    job_slots=job_slots,
                )
            except StopRequested:
                with self._state_update() as state:
                    state.stage_status["_control"] = "stopped"
                self._log.info(
                    "run %s: stopped by persistent stop request", self.base_dir.name
                )
                return state

    def _run_impl(
        self,
        *,
        scheduler: Scheduler | None = None,
        pmf_provider: PmfProvider | None = None,
        job_slots: SlotPool | None = None,
    ) -> RunState:
        """Run the whole calculation, honouring the stage dependencies.

        Order: the independent RMSD stages; then the **sequential** Boresch stages
        (each DoF's equilibrium value is the minimum of its PMF, fed forward as a
        fixed restraint to the next DoF and, when enabled, separation); then the
        optional steered-MD/separation leg. Idempotent and resumable: replicates
        already complete on disk are
        skipped, and Boresch DoFs whose equilibrium value is already recorded in
        the state are not re-run - so an interrupted run continues mid-sequence.

        ``pmf_provider(stage) -> (cv, pmf)`` is required whenever there are Boresch
        stages still to analyse (their equilibrium values are their PMF minima).
        ``job_slots`` is a shared :class:`SlotPool` used when several calculations
        run concurrently (a parallel ``CalcSet``) to cap total in-flight jobs.
        """
        self._attach_log_handlers()
        self._log.info(
            "run %s: starting (backend=%s)",
            self.base_dir.name,
            type(self.backend).__name__,
        )
        if not self.spec_builders:
            # Auto-prepare: a from_config calculation runs end to end
            # from run() alone; prep is skipped if already complete on disk. The
            # private _prepare: run() already holds the driver session.
            self._prepare()
        self._stop.raise_if_requested()
        self.setup()
        state = self._load_or_init_state()
        scheduler = scheduler or self._default_scheduler(job_slots)

        # 1. RMSD stages - independent of the Boresch equilibrium values.
        rmsd_group = self._group("rmsd")
        if rmsd_group:
            for stage in rmsd_group.stages:
                self._stop.raise_if_requested()
                state = self._run_stage(stage, {}, scheduler)

        # 2. Boresch stages - sequential, feeding each PMF minimum forward. The
        # DoF loop stays outermost and the replicates fan out within it: every
        # replicate's windows for one DoF go in as a single batch, then each
        # replicate's own PMF minimum is fed forward independently.
        boresch_group = self._group("boresch")
        if boresch_group:
            unanalysed = [
                s for s in boresch_group.stages if not self._dof_resolved(s, state)
            ]
            if unanalysed and pmf_provider is None:
                # Self-default so a from_config calculation runs end to end from a
                # single run() (symmetric with analyse()); the Boresch feedback
                # needs PMFs. WHAM runs locally on the driver (fast, CPU) by
                # default; a slurm/backed provider can still be injected.
                from gluebind.analysis.provider import WhamPmfProvider

                pmf_provider = WhamPmfProvider(self.config)
            for stage in boresch_group.stages:
                self._stop.raise_if_requested()
                if self._dof_resolved(stage, state):
                    # Its minimum already holds every later stage, so it is kept;
                    # windows added since (add_windows) are still sampled, with
                    # the same preceding restraints as the originals.
                    state = self._run_stage(stage, state.boresch_eq_values, scheduler)
                    continue
                state = self._run_stage(stage, state.boresch_eq_values, scheduler)
                if pmf_provider is None:
                    raise RuntimeError("a PMF provider is required for Boresch stages")
                if stage.dof is None:
                    raise RuntimeError(
                        f"Boresch stage {stage.name!r} has no degree of freedom"
                    )
                cv, mean, *rest = pmf_provider(stage)
                # A provider that returns per-replicate PMFs gives each replicate
                # its own minimum; one that returns only the mean (a test hook)
                # feeds the same value to all of them.
                per_replicate = rest[0] if rest else None
                minima = {}
                for index, replicate in enumerate(stage.replicates):
                    pmf = mean if per_replicate is None else per_replicate[index]
                    try:
                        minima[replicate] = pmf_minimum(cv, pmf)
                    except ValueError as exc:
                        # Nothing is recorded for this DoF, so a resume once the
                        # windows are fixed derives its minimum afresh.
                        raise ValueError(
                            f"Boresch stage {stage.name!r} "
                            f"{replicate_dirname(replicate)}: {exc}; check its "
                            "windows' cv_timeseries.dat and the WHAM output"
                        ) from exc
                with self._state_update() as state:
                    for replicate, minimum in minima.items():
                        state.boresch_eq_values.setdefault(replicate, {})[stage.dof] = (
                            minimum
                        )

        # 3. Steered MD then separation - both need every Boresch equilibrium value.
        separation_group = self._group("separation")
        if separation_group:
            self._stop.raise_if_requested()
            pending_pulls = [
                replicate
                for replicate in smd_replicates(self.config.sampling)
                if not self._smd_frames_ready(state, separation_group, replicate)
            ]
            if self.steered_md_runner is not None and pending_pulls:
                # Generate the separation-window starting frames with the resolved
                # Boresch restraints in place, one pull per replicate in a single
                # batch. Recorded in state so a resumed run doesn't repeat the
                # (expensive) steering.
                self.steered_md_runner(state.boresch_eq_values, pending_pulls)
                with self._state_update() as state:
                    for replicate in pending_pulls:
                        state.stage_status[self._smd_status_key(replicate)] = "done"
            for stage in separation_group.stages:
                self._stop.raise_if_requested()
                state = self._run_stage(stage, state.boresch_eq_values, scheduler)

        self._log.info("run %s: all stages complete", self.base_dir.name)
        return state

    @staticmethod
    def _dof_resolved(stage: Stage, state: RunState) -> bool:
        """Whether every replicate of a Boresch stage has its equilibrium value."""
        return all(
            stage.dof in state.boresch_eq_values.get(replicate, {})
            for replicate in stage.replicates
        )

    @staticmethod
    def _smd_status_key(replicate: int) -> str:
        return f"steered_md_{replicate_dirname(replicate)}"

    def _smd_frames_ready(
        self, state: RunState, separation_group: Group, replicate: int
    ) -> bool:
        """Whether this replicate's pull is done and every separation window it
        seeds has its frame.

        A pull recorded as done is not trusted on its own: if any window's
        starting frame is missing (a crashed or truncated pull), it is run again
        rather than leaving every separation window to fail.
        """
        if state.stage_status.get(self._smd_status_key(replicate)) != "done":
            return False
        from gluebind.simulation.steered_md import missing_frames

        missing = missing_frames(
            self._smd_frames_dir(replicate),
            [
                window.centre
                for stage in separation_group.stages
                for seeded in self._replicates_seeded_by(replicate)
                for window in stage.windows_for(seeded)
            ],
        )
        if missing:
            self._log.warning(
                "steered MD for %s is recorded as done but the frames for "
                "separation window(s) at %s nm are missing; running it again",
                replicate_dirname(replicate),
                ", ".join(f"{c:g}" for c in missing),
            )
            return False
        return True

    def _replicates_seeded_by(self, pull: int) -> list[int]:
        """The window replicates whose separation windows start from this pull."""
        pulls = smd_replicates(self.config.sampling)
        return [
            replicate
            for replicate in window_replicates(self.config.sampling)
            if source_replicate(replicate, pulls) == pull
        ]

    def _run_stage(
        self,
        stage: Stage,
        boresch_eq_values: Mapping[int, dict],
        scheduler: Scheduler,
    ) -> RunState:
        """Write a stage's specs (each replicate with its own Boresch eq values),
        submit the not-yet-complete windows, and record handles/status in the
        state.

        Returns the state as it stands once the stage is done, for the caller to
        carry forward: every write here reloads from disk, so a state object
        held from before the stage is stale afterwards.
        """
        stage.write_specs(boresch_eq_values)
        windows = list(stage.all_windows())
        pending: list[Window] = [w for w in windows if not w.is_complete()]
        specs = [window.job_spec() for window in pending]
        if pending:
            self._log.info(
                "stage %s: submitting %d window(s) across %d replicate(s)",
                stage.name,
                len(pending),
                len(stage.replicates),
            )
        else:
            self._log.info("stage %s: already complete, skipping", stage.name)

        def on_submit(index: int, handle: str) -> None:
            window = pending[index]
            # A detached backend may outlive this driver; persist every handle
            # immediately so another process can inspect or cancel it.
            with self._state_update() as state:
                per_replicate = state.handles.setdefault(stage.name, {}).setdefault(
                    window.replicate, {}
                )
                previous = per_replicate.get(window.label)
                if previous and previous != handle:
                    # Keep the earlier job's handle so kill() can still reach it.
                    state.superseded_handles.append(previous)
                per_replicate[window.label] = handle
                state.stage_status[stage.name] = "running"

        states = scheduler.run(
            specs,
            on_submit=on_submit,
            submission_guard=self._stop.submission_permit,
        )

        # A stop is checked before the failure scan below, because cancelling a
        # job leaves exactly the trace of one that died: no result file. Scanning
        # first would report every cancelled window as a failure, mark the stage
        # failed and raise RuntimeError, which run() cannot tell from a crash - so
        # a deliberate stop would exit non-zero. A real failure that coincides with
        # a stop is therefore not reported here; the run is resumable and it
        # resurfaces on the next run, when no stop is pending.
        self._stop.raise_if_requested()

        # Surface failures here, with a pointer to the dead window/replicate, rather
        # than letting them resurface downstream as a cryptic missing-file crash in
        # WHAM or the PMF provider. A submitted replicate that produced no result is
        # a failure whatever the scheduler reported (a crash, or a job that exited 0
        # without writing its result) - the scheduler state is carried for context.
        failures = [
            f"{replicate_dirname(window.replicate)}/{window.label} "
            f"(job {states[i].value})"
            for i, window in enumerate(pending)
            if not window.is_complete()
        ]

        # Named once, then both logged and raised. The traceback goes to stderr,
        # which a detached run need not keep; the log is what survives, so it is
        # the one that has to name the dead windows rather than only count them.
        failure_message = (
            f"stage {stage.name!r}: {len(failures)} window replicate(s) "
            f"produced no result: {', '.join(failures)}. Inspect the job logs "
            "(run_NN/<window>/*.out, or the SLURM job output) under the stage "
            "directory, then re-run to resume the remaining work."
        )

        if all(window.is_complete() for window in windows):
            status = "done"
            self._log.info("stage %s: complete", stage.name)
        elif failures:
            status = "failed"
            self._log.error("%s", failure_message)
        else:
            status = None
        with self._state_update() as state:
            if status is not None:
                state.stage_status[stage.name] = status

        if failures:
            raise RuntimeError(failure_message)
        return state

    # ---- analyse -----------------------------------------------------------

    def free_energy(
        self,
        pmf_provider: PmfProvider | None = None,
        *,
        r_star_nm: float | None = None,
        theta_a_min: float | None = None,
        theta_b_min: float | None = None,
    ) -> dict:
        """Aggregate per-stage PMFs into the standard-state binding free energy.

        This is the free energy on its own, with no plots and no QC reports:
        cheap, repeatable and safe to call per system from :class:`CalcSet`.
        :meth:`analyse` wraps it with the rest of the analysis pipeline.

        Each replicate is analysed as a complete calculation of its own - its own
        legs, its own ``r*`` and its own analytical correction - because
        replicates that equilibrated independently have different anchors and a
        different ``window_min``. ``dg_bind`` is the mean over those, and
        ``dg_bind_sem`` their SEM; ``dg_per_replicate`` carries each one.

        With no arguments, everything is resolved from the run: ``pmf_provider``
        defaults to a local WHAM provider, each replicate's ``theta_*`` minima
        come from its Boresch equilibrium values in the run state, and its
        ``r_star_nm`` is its outermost separation window centre minus
        :data:`R_STAR_BUFFER_NM` (0.01 nm). Any of them may be passed explicitly,
        which overrides it for every replicate.

        ``pmf_provider(stage)`` returns ``(cv, mean_pmf)`` or, to enable the
        uncertainty estimate, ``(cv, mean_pmf, [pmf_per_replicate, ...])`` ordered
        as ``stage.replicates``. Returning only the mean PMF describes a single
        calculation, which is then treated as the one replicate: ``dg_bind_sem``
        is ``None`` and ``stage_sems`` (per-CV SEMs that flag the least-converged
        stage) are zero.

        In separation-PMF-only mode (``sampling.run_rmsd_us=False``) there are no
        RMSD stages, so ``dg_bind`` is ``ΔG_sep + ΔG_boresch + ΔG_corr`` - a ranking
        estimate that omits ΔG_c^bound/ΔG_c^bulk. This is signalled by
        ``rmsd_included=False`` in the returned dict.

        Works in a fresh process (the detached submit → come back later → analyse
        workflow): if the calculation isn't wired, it re-wires from the persisted
        restraint context (rebuilding the stage tree without trajectory analysis)
        so the stages are actually iterated. Raises if the system was never prepared.
        """
        if not self.config.sampling.run_separation_us:
            raise ValueError(
                "cannot calculate a binding free energy because separation umbrella "
                "sampling is disabled; enable sampling.run_separation_us and resume "
                "the calculation first"
            )

        if not self.spec_builders:
            prepared = self._load_prepared()
            if prepared is None:
                raise RuntimeError(
                    "cannot analyse: the system is not prepared "
                    "(no prep/prepared.json); run() first"
                )
            self._wire(prepared)

        if pmf_provider is None:
            from gluebind.analysis.provider import WhamPmfProvider

            pmf_provider = WhamPmfProvider(self.config)
        state = self._load_or_init_state()

        overrides = {"thetaA": theta_a_min, "thetaB": theta_b_min}
        # replicate -> dof -> the restraint centre each Boresch term used (rad);
        # published on the analysis context for the convergence curves.
        restraint_minima: dict[int, dict[str, float]] = {}

        def theta_min(replicate: int, dof: str) -> float:
            """The centre this replicate's ``dof`` restraint was applied at: its
            stored minimum, or the thetaA/thetaB override. Both the release
            integral and the analytical correction use it, so they always refer
            to the restraint every later stage was sampled with."""
            value = overrides.get(dof)
            if value is None:
                value = state.boresch_eq_values.get(replicate, {}).get(dof)
            if value is None:
                raise ValueError(
                    f"cannot derive the {dof} minimum for "
                    f"{replicate_dirname(replicate)}: run the Boresch stages first"
                    + (
                        ", or pass theta_a_min/theta_b_min explicitly"
                        if dof in overrides
                        else ""
                    )
                )
            restraint_minima.setdefault(replicate, {})[dof] = value
            return value

        def r_star(replicate: int) -> float:
            if r_star_nm is not None:
                return r_star_nm
            centres = self.stage_centres.get(replicate, {}).get("separation")
            if not centres:  # e.g. constructed directly with empty stage_centres
                centres = enumerate_centres(
                    self.config.sampling.for_cv("separation", "separation")
                )
            return max(centres) - R_STAR_BUFFER_NM

        k_boresch = self.config.sampling.boresch.force_constant  # kcal/mol/rad^2
        _, k_sep = wham_units(
            "separation", 0.0, self.config.sampling.separation.force_constant
        )  # -> kcal/mol/nm^2
        k_rmsd = (
            self.config.sampling.rmsd.force_constant * _A2_TO_NM2
        )  # -> kcal/mol/nm^2
        # The WHAM PMFs are produced at the sampling temperature, so the β in every
        # free-energy integral must use the same temperature (not the 300 K default).
        temp = self.config.sampling.temperature_K

        def _check_convergence(cv_type, stage, replicate, cv, fe, theta_0) -> None:
            """Warn when one replicate's PMF looks unconverged.

            Judged per replicate, on the same PMF, centre and r* as its
            contribution: the mean PMF is infinite wherever any replicate is
            unsampled, so it can fail a check every replicate passes."""
            where = f"stage {stage.name!r} {replicate_dirname(replicate)}"
            if cv_type == "boresch":
                converged = contribution_converged(
                    cv,
                    fe,
                    cv_type="boresch",
                    force_constant=k_boresch,
                    theta_0=theta_0,
                    temperature=temp,
                )
            elif cv_type == "rmsd":
                converged = contribution_converged(
                    cv, fe, cv_type="rmsd", force_constant=k_rmsd, temperature=temp
                )
            else:
                reached, gradient = separation_plateau_reached(cv, fe)
                if not reached:
                    warnings.warn(
                        f"separation PMF for {where} has not plateaued "
                        f"(gradient {gradient:.2f} kcal/mol/nm over the final 0.4 nm); "
                        "run windows to larger separation (the SMD snapshots extend to "
                        "the capture range) - or extend the SMD capture beyond it.",
                        stacklevel=3,
                    )
                converged = contribution_converged(
                    cv,
                    fe,
                    cv_type="separation",
                    force_constant=0.0,
                    r_star=r_star(replicate),
                    temperature=temp,
                )
            if not converged:
                warnings.warn(
                    f"contribution for {where} may be unconverged: the "
                    "integrand does not decay to <1% of its maximum at the CV "
                    "extremes (<98% captured). Add windows at the offending extreme "
                    "and re-analyse.",
                    stacklevel=3,
                )

        def _warn_if_minimum_moved(stage, replicate, cv, fe, theta_0) -> None:
            """Say when this PMF's minimum is more than a bin from the applied
            centre. Informational: the contribution stays exact."""
            current = pmf_minimum(cv, fe)
            bin_width = abs(float(cv[1] - cv[0])) if len(cv) > 1 else 0.0
            if abs(current - theta_0) > bin_width + 1e-9:
                warnings.warn(
                    f"stage {stage.name!r} {replicate_dirname(replicate)}: the "
                    f"restraint was applied at {theta_0:.3f} rad but the current "
                    f"PMF minimum is {current:.3f} rad; its contribution is "
                    "integrated about the applied value, which every later stage "
                    "was sampled with.",
                    stacklevel=2,
                )

        def _stage_contribution(cv_type, stage, cv, fe, theta_0, replicate):
            """One stage's contribution to one replicate's ΔG°."""
            if cv_type == "boresch":
                return boresch_contribution(
                    cv, fe, theta_0, k_boresch, temperature=temp
                )
            if cv_type == "rmsd":
                return rmsd_contribution(
                    cv, fe, k_rmsd, unbound=stage.is_bulk, temperature=temp
                )
            return separation_contribution(
                cv, fe, r_star(replicate), force_constant=k_sep, temperature=temp
            )

        # Every leg is computed per replicate, because a replicate that
        # equilibrated independently has its own anchors (so its own thetaA/thetaB
        # minima) and its own window_min, hence its own r* and its own analytical
        # correction. The point estimate is then the mean over the replicates'
        # complete ΔG°, and the SEM is exactly the spread of those.
        legs: dict[int, dict[str, float]] = {}
        # stage name -> (cv_type, [contribution per replicate]) - convergence only
        per_repeat: dict[str, tuple[str, list[float]]] = {}
        # Kept for the QC steps, which then plot exactly the PMFs that produced
        # ΔG° rather than re-reading pmf_runNN.txt (which a custom provider need
        # not have written at all).
        stage_pmfs: dict[str, StagePmf] = {}

        for group, stage in self._iter_stages():
            cv, pmf, *rest = pmf_provider(stage)
            replicate_pmfs = rest[0] if rest else None
            # A provider that returns only a mean PMF describes one calculation,
            # which is then the single replicate.
            if not replicate_pmfs:
                pairs = [(1, pmf)]
            elif len(replicate_pmfs) != len(stage.replicates):
                raise RuntimeError(
                    f"the PMF provider returned {len(replicate_pmfs)} PMFs for "
                    f"stage {stage.name!r}, which has {len(stage.replicates)} "
                    "replicate(s); they must correspond one to one"
                )
            else:
                pairs = list(zip(stage.replicates, replicate_pmfs, strict=True))

            stage_pmfs[stage.name] = StagePmf(
                stage_name=stage.name,
                cv_type=group.cv_type,
                dof=stage.dof,
                cv=cv,
                mean=pmf,
                replicates=[replicate for replicate, _fe in pairs],
                per_replicate=[fe for _replicate, fe in pairs],
            )

            contributions = []
            for replicate, fe in pairs:
                theta_0 = 0.0
                if group.cv_type == "boresch":
                    # Released about the centre it was applied at, not wherever
                    # this PMF's minimum now falls (a re-analysis with apply_red
                    # toggled, say). The integral is exact for any centre.
                    if stage.dof is None:
                        raise RuntimeError(
                            f"Boresch stage {stage.name!r} has no degree of freedom"
                        )
                    theta_0 = theta_min(replicate, stage.dof)
                # The contribution first, so an r* outside this replicate's
                # sampled range raises from the integral itself. Its errors
                # say nothing of where they came from, so name the stage here.
                try:
                    if group.cv_type == "boresch":
                        _warn_if_minimum_moved(stage, replicate, cv, fe, theta_0)
                    value = _stage_contribution(
                        group.cv_type, stage, cv, fe, theta_0, replicate
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"stage {stage.name!r} {replicate_dirname(replicate)}: {exc}"
                    ) from exc
                _check_convergence(group.cv_type, stage, replicate, cv, fe, theta_0)
                totals = legs.setdefault(
                    replicate, {"boresch": 0.0, "rmsd": 0.0, "separation": 0.0}
                )
                totals[group.cv_type] += value
                contributions.append(value)
            per_repeat[stage.name] = (group.cv_type, contributions)

        if not legs:
            raise RuntimeError(
                "cannot analyse: no stages produced a PMF; run() the calculation first"
            )
        # Keyed by the on-disk run name, so analysis.json round-trips through JSON
        # and reads the way the directories do.
        per_replicate = {
            replicate_dirname(replicate): {
                **contributions,
                "dg_corr": standard_state_correction(
                    r_star(replicate),
                    theta_min(replicate, "thetaA"),
                    theta_min(replicate, "thetaB"),
                    k_boresch,
                    temperature=temp,
                ),
                "r_star_nm": r_star(replicate),
            }
            for replicate, contributions in sorted(legs.items())
        }
        for values in per_replicate.values():
            values["dg_bind"] = binding_free_energy(
                values["rmsd"],
                values["boresch"],
                values["separation"],
                values["dg_corr"],
            )

        def _mean(key: str) -> float:
            values = [v[key] for v in per_replicate.values()]
            return sum(values) / len(values)

        dg_bind = _mean("dg_bind")
        # Per-stage SEM flags the least-converged CV; the overall SEM is the spread
        # of the replicates' complete ΔG° (not a quadrature of per-stage SEMs).
        stage_sems = {name: _sem(vals) for name, (_cv, vals) in per_repeat.items()}
        dg_bind_sem = (
            _sem([v["dg_bind"] for v in per_replicate.values()])
            if len(per_replicate) > 1
            else None
        )

        self._log.info(
            "analyse %s: dG_bind%s = %.2f%s kcal/mol",
            self.base_dir.name,
            "" if self._group("rmsd") is not None else " (partial: no RMSD US)",
            dg_bind,
            f" +/- {dg_bind_sem:.2f}" if dg_bind_sem is not None else "",
        )
        result = {
            "dg_bind": dg_bind,
            "dg_bind_sem": dg_bind_sem,  # over independent repeats; None if < 2
            "dg_rmsd": _mean("rmsd"),
            "dg_boresch": _mean("boresch"),
            "dg_sep": _mean("separation"),
            "dg_corr": _mean("dg_corr"),
            "r_star_nm": _mean("r_star_nm"),
            # Each replicate's complete, self-consistent ΔG° and its legs: with
            # ensemble equilibration they differ in r* and dg_corr too, not only
            # in sampling noise.
            "dg_per_replicate": per_replicate,
            "stage_sems": stage_sems,  # {stage: SEM} - flags the least-converged CV
            # False in separation-PMF-only mode: dg_bind then omits ΔG_c^bound/bulk
            # and is a ranking estimate, not a rigorous standard-state ΔG_bind°.
            "rmsd_included": self._group("rmsd") is not None,
        }
        # Published only once the free energy is complete, so a failed analysis
        # cannot leave the QC steps reading a half-built record.
        self._analysis = AnalysisContext(
            self.base_dir,
            self.config,
            list(self._iter_stages()),
            series=getattr(pmf_provider, "series", None),
            pmfs=stage_pmfs,
            restraint_minima=restraint_minima,
        )
        _write_analysis_result(self.base_dir, result)
        return result

    def _analysis_context(self) -> AnalysisContext:
        """The context from the last :meth:`free_energy`, computing one if needed.

        A QC step called on its own resolves its inputs the same way
        :meth:`run` auto-calls :meth:`prepare`, so ``calc.plot_pmfs()`` works in
        a fresh process without the caller having to know what it depends on.
        """
        if self._analysis is None:
            self.free_energy()
        context = self._analysis
        if context is None:
            # free_energy() publishes the context or raises, so reaching here
            # means it was replaced by something that does neither.
            raise RuntimeError(
                "no analysis context was published; free_energy() must either "
                "publish one or raise"
            )
        return context

    def plot_pmfs(self) -> list[pathlib.Path]:
        """Plot every stage's PMF into ``analysis/pmfs/``, one file per stage.

        Each replicate is drawn individually with their mean over the top: the
        spread between independent repeats is the most informative convergence
        diagnostic available here, so it is shown rather than averaged away.
        """
        written = _plot_pmfs(self._analysis_context())
        self._log.info(
            "plot_pmfs %s: wrote %d figure(s)", self.base_dir.name, len(written)
        )
        return written

    def report_red_times(self) -> dict:
        """Report how much equilibration each window shed, into ``analysis/``.

        Writes ``red_times.csv`` and a histogram of RED's discarded time per CV
        type. The fixed ``equil_discard_ns`` and RED's truncation are reported
        in separate columns because they stack: a window drops the fixed amount
        before recording begins, and RED then truncates what was recorded.
        """
        report = _report_red_times(self._analysis_context())
        self._log.info(
            "report_red_times %s: %d window(s)",
            self.base_dir.name,
            len(report["rows"]),
        )
        return report

    def plot_cv_histograms(self) -> dict:
        """Histogram each stage's CV samples and check its coverage.

        Writes one figure per stage and replicate to ``analysis/cv_histograms/``
        plus ``overlap_quality.csv``, and warns when a stage leaves a stretch of
        its CV axis unsampled - the one condition where WHAM extrapolates the
        PMF rather than measuring it.
        """
        report = _report_cv_overlap(self._analysis_context())
        gaps = [s for s in report["summaries"] if s["gap_warned"]]
        self._log.info(
            "plot_cv_histograms %s: %d stage(s), %d with a coverage gap",
            self.base_dir.name,
            len(report["summaries"]),
            len(gaps),
        )
        return report

    def report_smd(self) -> dict:
        """Trace how the complex behaved while it was pulled apart.

        Writes one figure per pull to ``analysis/smd/`` plus ``smd_trace.csv``:
        the separation achieved against the separation aimed at, and the
        per-protein and glue RMSDs. The SMD frames are the structures that seed
        the separation windows, so an instability here is an instability in the
        umbrella sampling that follows.
        """
        report = _report_smd(self._analysis_context())
        self._log.info(
            "report_smd %s: %d pull(s), %d frame(s)",
            self.base_dir.name,
            len(report["summaries"]),
            len(report["rows"]),
        )
        return report

    def report_gpu_hours(self) -> dict:
        """Break down GPU time per stage, into ``analysis/``.

        Recovered from the speed each MD worker already reports, so it needs no
        new instrumentation and works on runs that are already finished. Queue
        time is excluded and minimisation contributes nothing, having no speed
        to report; one GPU per job is assumed.
        """
        report = _report_gpu_hours(self._analysis_context())
        self._log.info(
            "report_gpu_hours %s: %.1f GPU h over %d job(s)",
            self.base_dir.name,
            report["total_gpu_hours"],
            len(report["rows"]),
        )
        return report

    def analyse(
        self,
        pmf_provider: PmfProvider | None = None,
        *,
        r_star_nm: float | None = None,
        theta_a_min: float | None = None,
        theta_b_min: float | None = None,
    ) -> dict:
        """Run the analysis pipeline and return the binding free energy.

        :meth:`free_energy` computes ΔG° and writes ``analysis/analysis.json``; the QC
        steps that follow write their plots and reports under ``analysis/``.
        The return value is :meth:`free_energy`'s, unchanged, so this stays a
        drop-in for callers that only want the number.

        Each QC step runs best-effort: one that cannot read its inputs warns and
        is skipped rather than taking the free energy down with it. Use
        :meth:`free_energy` directly to skip them altogether, which is what
        :meth:`CalcSet.analyse` does so that a benchmark does not regenerate
        every system's plots on each re-analysis.
        """
        result = self.free_energy(
            pmf_provider,
            r_star_nm=r_star_nm,
            theta_a_min=theta_a_min,
            theta_b_min=theta_b_min,
        )
        with best_effort("plot_pmfs"):
            self.plot_pmfs()
        with best_effort("report_red_times"):
            self.report_red_times()
        with best_effort("plot_cv_histograms"):
            self.plot_cv_histograms()
        with best_effort("report_smd"):
            self.report_smd()
        with best_effort("report_gpu_hours"):
            self.report_gpu_hours()
        return result

    def clear_plotting(self) -> list[pathlib.Path]:
        """Delete the figures the analysis produced, returning what was removed.

        The analysis writes a lot of plots, and they are cheap to regenerate by
        re-running :meth:`analyse`. The reports they accompany are not deleted:
        ``analysis/analysis.json`` and the QC tables stay.

        Only ``analysis/`` is touched. The RMSF reports and Boresch distribution
        figures under ``prep/`` are preparation artefacts that no re-analysis
        would put back, so they are left alone.
        """
        removed = clear_plots(self.base_dir / ANALYSIS_DIRNAME)
        self._log.info(
            "clear_plotting %s: removed %d plot(s)", self.base_dir.name, len(removed)
        )
        return removed

    def convergence(
        self,
        *,
        points: int = SAMPLING_POINTS,
        sampling_times_ns=None,
        wham_binary: str = "wham",
        r_star_nm: float | None = None,
    ) -> dict:
        """Check whether each leg has stopped moving as more data arrives.

                Follows the retrospective convergence protocol of Tan et al., J. Chem.
                Theory Comput. (2026), doi:10.1021/acs.jctc.6c01541, so the curves are
                comparable with the published molecular-glue work.

                Each stage's contribution is recomputed at a series of **total window
                sampling times**, taking each window's data from the start (forward)
                and from the end (reverse). Because RED removes a different amount of
                equilibration from every window, a window at total time ``t``
                contributes ``t - equilibration_time`` of its truncated timeseries.

        A repeat passes when forward and reverse agree to within 1 kcal/mol at 80%
                of the window sampling time - the criterion of the published work.
                Repeats that fail are starred in the figures, listed in
                ``convergence_verdicts.csv``, and warned about. The check is made short
                of the full time because both directions read the whole timeseries
                there and so agree whatever the sampling was doing.

                Contributions are summed per CV family, which is what enters ΔG°: the
                bound and bulk RMSD legs largely cancel, so four separately drifting
                stages can have a flat sum.

                An optional end-point analysis, run the same way :meth:`mmgbsa` is,
                because it costs one WHAM run per stage, replicate, sampling time and
                direction. Outputs go to ``analysis/convergence/``: per-stage
                contributions, the per-family totals, and one figure per family.

                The analytical standard-state correction is not recomputed, depending
                on ``r*`` and the Boresch equilibrium values rather than on how much of
                a timeseries was read.
        """
        report = _report_convergence(
            self._analysis_context(),
            points=points,
            sampling_times_ns=sampling_times_ns,
            wham_binary=wham_binary,
            r_star_nm=r_star_nm,
        )
        self._log.info(
            "convergence %s: %d WHAM run(s) over %d famil(ies)",
            self.base_dir.name,
            len(report["rows"]),
            len({row["cv_type"] for row in report["rows"]}),
        )
        return report

    def mmgbsa(
        self,
        settings: MmgbsaSettings | None = None,
        *,
        ion_concentration_M: float | None = None,
    ) -> dict:
        """MM/GBSA estimate from the production equilibration trajectory.

        An optional end-point analysis, separate from :meth:`run` and
        :meth:`analyse`: frames of every ``prep/run_NN/equilibration/04_production``
        trajectory the run has are scored
        with AmberTools' ``MMPBSA.py`` in a backend job. Only preparation needs to be
        complete. The production files are read from this run directory, so a run
        prepared on one machine can be analysed on another from a copy of it.

        All outputs go to ``mmgbsa/`` in the run directory, with the result in
        ``mmgbsa/result.json``. Each call runs the analysis afresh (it takes
        minutes), overwriting a previous result with a warning; the settings used
        are recorded in the result.

        Parameters
        ----------
        settings
            Frame window, GB model and salt; defaults to :class:`MmgbsaSettings`.
        ion_concentration_M
            GB salt concentration (mol L^-1) for scoring. Defaults to the system's
            ``prep.ion_concentration_M``; set it to score at a different ionic
            strength from the one the trajectory was sampled at (e.g. sampled with
            no added salt, scored at 0.15 M). The frames themselves are unchanged.

        Returns
        -------
        dict
            The job's ``result.json``: ``dg_mmgbsa`` and its block-averaged
            ``dg_mmgbsa_sem`` (kcal/mol), per-term means and SEMs, the per-frame
            binding energy, the masks and the settings.

        Raises
        ------
        ValueError
            If ``ion_concentration_M`` is negative, or conflicts with a salt
            concentration also given in ``settings``.
        RuntimeError
            If the system is not prepared, the job fails, another process is
            driving this calculation, or jobs recorded by an earlier driver are
            still queued or running.

        References
        ------
        Miller, B. R. I.; McGee, T. D. J.; Swails, J. M.; Homeyer,N.;
        Gohlke, H.; Roitberg, A. E. MMPBSA.py: An Efficient Program for
        End-State Free Energy Calculations. Journal of Chemical Theory and
        Computation 2012, 8, 3314-3321.
        """
        settings = settings or MmgbsaSettings()
        if ion_concentration_M is not None:
            if settings.saltcon_M not in (None, ion_concentration_M):
                raise ValueError(
                    f"ion_concentration_M={ion_concentration_M} conflicts with "
                    f"settings.saltcon_M={settings.saltcon_M}; give one of them"
                )
            # Re-validate rather than model_copy, so a negative value is rejected.
            settings = MmgbsaSettings.model_validate(
                {**settings.model_dump(), "saltcon_M": ion_concentration_M}
            )
        with self._driver_session():
            return self._mmgbsa(settings)

    def _mmgbsa(self, settings: MmgbsaSettings) -> dict:
        from gluebind.simulation.mmgbsa import (
            MMGBSA_RESULT_FILENAME,
            MMGBSA_SPEC_FILENAME,
            MmgbsaSpec,
            aggregate_replicates,
            mmgbsa_launch_command,
        )
        from gluebind.simulation.production import (
            PRODUCTION_OUTPUT_PREFIX,
            PRODUCTION_SPEC_FILENAME,
            ProductionSpec,
        )
        from gluebind.system.prep import COMPLEX_PRODUCTION_DIR
        from gluebind.system.topology import solute_topology_path

        self._stop.raise_if_requested()
        self._attach_log_handlers()
        prepared = self._load_prepared()
        # The production files are found relative to this run directory, not via
        # the absolute paths saved in prep/prepared.json, so a run prepared on one
        # machine can be analysed on another; the manifest supplies only the
        # molecule layout.
        # Every production trajectory this run has is scored. With ensemble
        # equilibration that is one per replicate
        runs = []
        if prepared is not None:
            for replicate in sorted(prepared.replicates):
                directory = (
                    self.base_dir
                    / "prep"
                    / replicate_dirname(replicate)
                    / COMPLEX_PRODUCTION_DIR
                ).resolve()
                # Pair the trajectory with the topology that matches it: a
                # stripped trajectory needs the stripped topology, and the
                # solute molecules keep their indices in both. Derived from this
                # directory rather than read from the manifest, so a run copied
                # from the machine that produced it still analyses.
                topology = directory / f"{PRODUCTION_OUTPUT_PREFIX}.prm7"
                if self.config.sampling.strip_solvent == "all":
                    topology = solute_topology_path(topology)
                trajectory = directory / f"{PRODUCTION_OUTPUT_PREFIX}.dcd"
                if topology.is_file() and trajectory.is_file():
                    runs.append((replicate, directory, topology, trajectory))
        if not runs:
            searched = (
                self.base_dir / "prep" / replicate_dirname(1) / COMPLEX_PRODUCTION_DIR
            )
            raise RuntimeError(
                "cannot run MM/GBSA: the system is not prepared (needs "
                f"prep/prepared.json and a production run, e.g. {searched}); "
                "run prepare() first"
            )
        layout = prepared.for_replicate(runs[0][0])
        saltcon = settings.saltcon_M
        if saltcon is None:  # use the system's ionic strength
            saltcon = self.config.prep.ion_concentration_M
        settings = settings.model_copy(update={"saltcon_M": saltcon})
        work_dir = self.base_dir / "mmgbsa"
        result_path = work_dir / MMGBSA_RESULT_FILENAME
        if result_path.exists():
            # The job clears its earlier outputs before it starts.
            message = f"overwriting the previous MM/GBSA result in {work_dir}"
            warnings.warn(message, stacklevel=3)  # points at the caller's mmgbsa()
            self._log.warning("mmgbsa %s: %s", self.base_dir.name, message)

        # One job per trajectory, submitted together: they are independent, so
        # there is no reason to serialise them behind one another.
        jobs, job_dirs = [], {}
        for replicate, directory, topology, trajectory in runs:
            job_dir = work_dir / replicate_dirname(replicate)
            job_dirs[replicate] = job_dir
            production = ProductionSpec.load(directory / PRODUCTION_SPEC_FILENAME)
            MmgbsaSpec(
                topology=str(topology),
                trajectory=str(trajectory),
                ps_per_frame=production.trajectory_interval_steps
                * production.timestep_fs
                / 1000.0,
                receptor_molecules=layout.receptor_molecules,
                target_molecules=layout.target_molecules,
                glue_molecule=layout.glue_molecule,
                glue_assign_to=layout.glue_assign_to,
                saltcon_M=saltcon,
                settings=settings,
            ).dump(job_dir / MMGBSA_SPEC_FILENAME)
            jobs.append(
                JobSpec(
                    command=mmgbsa_launch_command(),
                    work_dir=str(job_dir),
                    name=f"mmgbsa_{replicate_dirname(replicate)}",
                )
            )
        self._log.info(
            "mmgbsa %s: submitting %d trajector%s (%s)",
            self.base_dir.name,
            len(jobs),
            "y" if len(jobs) == 1 else "ies",
            work_dir,
        )
        states = Scheduler(
            self.backend,
            poll_interval=self._effective_poll_interval,
            submission_guard=self._stop.submission_permit,
        ).run(
            jobs,
            on_submit=lambda index, handle: self._record_auxiliary_handle(
                f"mmgbsa_{replicate_dirname(runs[index][0])}", handle
            ),
        )
        per_replicate = {}
        for (replicate, *_), job_state in zip(runs, states, strict=True):
            path = job_dirs[replicate] / MMGBSA_RESULT_FILENAME
            if job_state is not JobState.FINISHED or not path.exists():
                raise RuntimeError(
                    f"MM/GBSA job for {replicate_dirname(replicate)} did not produce "
                    f"its result; inspect the logs in {job_dirs[replicate]}"
                )
            per_replicate[replicate] = json.loads(path.read_text())

        result = aggregate_replicates(per_replicate)
        tmp = result_path.with_name(f".{result_path.name}.tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        os.replace(tmp, result_path)
        self._log.info(
            "mmgbsa %s: dG = %.2f +/- %.2f kcal/mol (%d frames over %d trajector%s, "
            "SEM over %s)",
            self.base_dir.name,
            result["dg_mmgbsa"],
            result["dg_mmgbsa_sem"],
            result["n_frames"],
            result["n_replicates"],
            "y" if result["n_replicates"] == 1 else "ies",
            result["sem_source"],
        )
        return result
