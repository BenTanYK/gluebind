"""Umbrella-sampling protocol configuration.

Holds the global MD parameters and, per collective-variable type (Boresch /
RMSD / separation), a :class:`WindowSampling` schedule. Defaults reproduce the
published protocol, so a typical user overrides little or nothing.

A :class:`WindowSampling` is the *single source of truth* for its force
constant: both the OpenMM bias potential and the WHAM metadata file read ``k``
from here, which structurally prevents the simulation/analysis unit mismatch
that affected the original template scripts.

Force-constant units are per-CV-type:

* Boresch angles/dihedrals - kcal/mol/rad²
* RMSD and separation - kcal/mol/Å²
"""

from __future__ import annotations

from typing import Literal

import pydantic

_CONFIG = pydantic.ConfigDict(extra="forbid", validate_assignment=True)

DEFAULT_WINDOW_MIN_AUTO_OFFSET_NM = 0.3
"""Offset (nm) below the equilibrium separation used by ``window_min: auto`` when
``window_min_auto_offset`` is unset."""


class WindowSampling(pydantic.BaseModel):
    """Sampling schedule and bias strength for one collective variable."""

    model_config = _CONFIG

    force_constant: float
    sampling_time_ns: float
    equil_discard_ns: float = 0.0
    apply_red: bool = True
    """Whether RED detects and removes this CV's equilibration at analysis.

    ``False`` passes the complete recorded timeseries to WHAM: no detection, and
    no ``red_fallback_ns`` discard either, since that fallback only covers RED
    failing or being unavailable while it is switched on. Off for Boresch by
    default, which uses the fixed ``equil_discard_ns`` instead.

    Independent of ``equil_discard_ns``, which discards before recording even
    begins, so the two stack rather than being alternatives: with both set, a
    window drops its first ``equil_discard_ns`` and RED then truncates what was
    recorded. Preferring this one keeps the choice reversible - the raw file
    stays on disk and the truncation is re-derived on every ``analyse()``,
    whereas a sampling-time discard is gone for good."""
    window_spacing: float | None = None
    """Spacing between window centres. ``None`` when ``centres`` is given, or
    when the range is derived at runtime (e.g. Boresch from the unrestrained-MD
    distribution, separation from steered-MD save points)."""
    window_min: float | Literal["auto"] | None = None
    """Smallest window centre. For the separation CV, ``"auto"`` places it
    ``window_min_auto_offset`` below the equilibrium separation measured over the
    equilibration trajectory, rounded down to the ``window_spacing`` grid; it is
    resolved during restraint resolution."""
    window_min_auto_offset: float | None = None
    """(separation) Distance (nm) below the measured equilibrium separation at
    which ``window_min: auto`` starts the windows, so the inner wall of the PMF is
    covered. Unset: :data:`DEFAULT_WINDOW_MIN_AUTO_OFFSET_NM`."""
    window_max: float | None = None
    coarse_from: float | None = None
    """Transition point beyond which ``coarse_spacing`` replaces ``window_spacing``
    (the separation CV's two-phase schedule: fine near contact, coarse further
    out)."""
    coarse_spacing: float | None = None
    """Wider window spacing applied beyond ``coarse_from``."""
    smd_snapshot_spacing: float | None = None
    """(separation) Spacing (nm) of the SMD snapshot grid. Saved densely - finer
    than the US window schedule - so windows can be added later (up to
    ``smd_capture_max``) without re-running steered MD. US window centres must fall
    on this grid."""
    smd_capture_max: float | None = None
    """(separation) Largest separation (nm) SMD captures snapshots for (US windows
    can then be extended out to here on demand)."""
    smd_pull_margin: float | None = None
    """(separation) Extra distance (nm) SMD steers past ``smd_capture_max`` to
    guarantee the final snapshot is reached."""
    smd_compression_margin: float | None = None
    """(separation) Before pulling the partners apart, SMD first steers the
    separation from its measured starting value down to ``window_min`` minus this
    distance (nm), then pulls outward, capturing each window's frame on the way
    out. Sets the compression depth (0 compresses to exactly ``window_min``)."""
    centres: list[float] | dict[str, list[float]] | None = None
    """Explicit window centres - an escape hatch overriding spacing/range.

    For Boresch schedules, a mapping may provide centres for individual DoFs
    (``thetaA``, ``thetaB``, ``phiA``, ``phiB``, ``phiC``); unspecified DoFs are
    still derived from the equilibration trajectory.
    """
    overrides: dict[str, dict] = pydantic.Field(default_factory=dict)
    """Per-stage overrides of the schedule fields, keyed by stage name (e.g.
    ``"BD1_bulk"``). ``force_constant`` cannot be overridden: see
    :meth:`_no_force_constant_override`."""

    @pydantic.field_validator("overrides")
    @classmethod
    def _no_force_constant_override(cls, v: dict[str, dict]) -> dict[str, dict]:
        # One k per CV type: it is both the umbrella strength and the strength of
        # the restraint held in every later leg (and in the free-energy integrals
        # and standard-state correction), so a per-stage value would break the
        # thermodynamic cycle or desynchronise WHAM from the simulated bias.
        stages = sorted(name for name, o in v.items() if "force_constant" in o)
        if stages:
            raise ValueError(
                "force_constant cannot be overridden per stage (found for "
                f"{', '.join(stages)}); set it once on the CV schedule instead"
            )
        return v

    @pydantic.field_validator("force_constant", "sampling_time_ns")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("must be > 0")
        return v

    @pydantic.field_validator("equil_discard_ns")
    @classmethod
    def _non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("equil_discard_ns must be >= 0")
        return v

    @pydantic.field_validator(
        "window_spacing",
        "coarse_spacing",
        "smd_snapshot_spacing",
        "smd_capture_max",
        "smd_pull_margin",
        "window_min_auto_offset",
    )
    @classmethod
    def _positive_optional(cls, v: float | None) -> float | None:
        if v is not None and v <= 0:
            raise ValueError("must be > 0 when set")
        return v

    @pydantic.field_validator("smd_compression_margin")
    @classmethod
    def _non_negative_optional(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError("must be >= 0 when set")
        return v

    def resolved(self, stage_name: str) -> "WindowSampling":
        """Return this schedule with any per-stage override merged in.

        Unknown override keys raise (the merged dict is re-validated with
        ``extra="forbid"``), so a typo in an override is an error, not a
        silent no-op.
        """
        override = self.overrides.get(stage_name)
        if not override:
            return self
        data = self.model_dump()
        data.update(override)
        data["overrides"] = {}
        return WindowSampling.model_validate(data)


def _boresch_default() -> WindowSampling:
    # 1 ns unrecorded equilibration + 5 ns recorded sampling (the paper protocol);
    # RED is not applied to Boresch - this fixed discard is used instead.
    return WindowSampling(
        force_constant=100.0,
        window_spacing=0.1,
        sampling_time_ns=5.0,
        equil_discard_ns=1.0,
        apply_red=False,
    )


def _rmsd_default() -> WindowSampling:
    return WindowSampling(
        force_constant=5.0,
        window_spacing=0.2,
        window_min=0.0,
        window_max=2.2,
        sampling_time_ns=20.0,
    )


def _separation_default() -> WindowSampling:
    # Two-phase schedule (nm): 0.05 nm windows from window_min to 2.10 nm (fine,
    # near contact), then 0.10 nm beyond up to window_max. window_min is "auto":
    # 0.3 nm below the measured equilibrium separation (the deepest the inner PMF
    # wall was sampled across benchmark systems was ~0.3 nm), on the 0.05 nm grid.
    # The windows fall on the 0.05 nm SMD snapshot grid, so windows can be added
    # later without re-running SMD. window_max defaults to 3.0 nm (compute-saving);
    # the plateau check flags if more windows (up to the 4.0 nm SMD capture range)
    # are needed.
    return WindowSampling(
        force_constant=10.0,
        window_min="auto",
        window_min_auto_offset=DEFAULT_WINDOW_MIN_AUTO_OFFSET_NM,
        window_max=3.0,
        window_spacing=0.05,
        coarse_from=2.10,
        coarse_spacing=0.10,
        smd_snapshot_spacing=0.05,
        smd_capture_max=4.0,
        smd_pull_margin=0.5,
        smd_compression_margin=0.1,
        sampling_time_ns=30.0,
    )


class SamplingConfig(pydantic.BaseModel):
    """Global MD parameters plus the three per-CV sampling schedules."""

    model_config = _CONFIG

    timestep_fs: float = 4.0
    window_heating_ns: float = 0.0
    """Heating-ramp duration before each umbrella-sampling window (ns)."""
    hmr_factor: float = 1.5
    pme_cutoff_nm: float = 1.0
    temperature_K: float = 300.0
    """Uniform production temperature (K) used for the MD, WHAM and the
    free-energy integrals - kept consistent throughout (the paper protocol)."""
    sample_interval_steps: int = 125
    """Integration steps between recorded CV samples."""
    state_data_interval_steps: int = 10000
    """Integration steps between live StateDataReporter records."""
    trajectory_interval_steps: int = 2500
    """Integration steps between DCD trajectory frames."""
    strip_solvent: Literal["none", "windows", "all"] = "none"
    """Which saved trajectories keep only the solute.

    ``none`` writes every trajectory in full; ``windows`` strips the US window
    trajectories; ``all`` strips the production equilibration trajectory too.
    What is kept is everything solvation did not add - crystal waters included -
    so the atom indices are unchanged and a stripped trajectory is read with the
    ``*_solute.prm7`` written beside its source topology."""
    trajectory_replicates: int = 0
    """How many replicates write a DCD trajectory for each of their US windows:
    0 for none, 1 for ``run_01`` only, ``ensemble_size`` for all of them.

    The first N replicates are taken rather than a sample, so a saved trajectory
    always belongs with that replicate's own equilibration, anchors and SMD
    frames."""
    production_trajectory_interval_steps: int = 25000
    """Integration steps between frames of the production equilibration
    trajectory, which is always written (25000 steps is 100 ps at the default
    4 fs timestep).
    """
    ensemble_size: int = 3
    """Number of independent replicate simulations per window."""
    ensemble_from: Literal["windows", "smd", "equilibration"] = "windows"
    """The pipeline stage at which the ``ensemble_size`` replicates become
    independent. Everything from this stage onward runs once per replicate;
    everything before it runs once and is shared.

    * ``windows`` (default) - one production MD, one SMD, replicates diverge
    only at the umbrella-sampling windows.
    * ``smd`` - as above, but each replicate gets its own SMD.
    * ``equilibration`` - individual production MD replicates.
    """
    run_rmsd_us: bool = True
    """Whether to run the RMSD umbrella-sampling stages (ΔG_c^bound/ΔG_c^bulk). Set
    ``False`` for the restrained-separation-PMF-only mode: the RMSD restraints are
    still applied (held fixed) in the Boresch/SMD/separation windows, but their US
    stages are skipped, giving the cheaper ranking estimate
    ΔG_sep + ΔG_o^bound + ΔG_corr° (a stability discriminator, not a rigorous
    ΔG_bind° - see the analyse() ``rmsd_included`` flag).

    Excluded from the config hash, so a separation-only run can be *upgraded* to
    the full cycle later by flipping this to ``True`` and re-running: the run
    resumes and adds only the RMSD stages (the already-sampled Boresch/SMD/
    separation windows are unaffected by this flag). Ideal for running N systems
    cheaply, then completing the RMSD leg for a promising subset."""
    run_separation_us: bool = True
    """Whether to run steered MD and separation umbrella sampling.

    Set ``False`` together with ``run_rmsd_us=False`` for the
    equilibration-plus-Boresch workflow. GlueBind still selects anchors and runs
    all sequential Boresch DoFs, including PMF-minimum feedback, but does not
    launch SMD or construct separation windows. This is a staging workflow, not
    a binding-free-energy calculation; it can later be upgraded by setting this
    field to ``True`` and resuming the same run.
    """

    boresch: WindowSampling = pydantic.Field(default_factory=_boresch_default)
    rmsd: WindowSampling = pydantic.Field(default_factory=_rmsd_default)
    separation: WindowSampling = pydantic.Field(default_factory=_separation_default)

    @pydantic.field_validator(
        "timestep_fs", "hmr_factor", "pme_cutoff_nm", "temperature_K"
    )
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("must be > 0")
        return v

    @pydantic.field_validator("window_heating_ns")
    @classmethod
    def _non_negative_heating(cls, v: float) -> float:
        if v < 0:
            raise ValueError("window_heating_ns must be >= 0")
        return v

    @pydantic.model_validator(mode="after")
    def _auto_window_min_only_for_separation(self):
        # The equilibrium value that "auto" is measured from only exists for the
        # separation CV.
        for name in ("boresch", "rmsd"):
            if getattr(self, name).window_min == "auto":
                raise ValueError(
                    f"{name}.window_min cannot be 'auto'; only the separation "
                    "schedule supports it"
                )
        return self

    @pydantic.field_validator(
        "sample_interval_steps",
        "state_data_interval_steps",
        "trajectory_interval_steps",
        "production_trajectory_interval_steps",
        "ensemble_size",
    )
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be > 0")
        return v

    @pydantic.model_validator(mode="after")
    def _windows_record_at_least_one_sample(self):
        """Reject a window too short to record a single CV sample.

        Such a window runs, costs its queue time and finishes without error,
        having written nothing. The gap then surfaces far downstream as an
        unsampled bin in the middle of a PMF, where its cause is no longer
        visible. The interval is checked against the per-stage overrides too,
        since that is where a one-off short window is usually set.
        """
        interval_ns = self.sample_interval_steps * self.timestep_fs * 1e-6
        for cv_type in ("boresch", "rmsd", "separation"):
            schedule: WindowSampling = getattr(self, cv_type)
            candidates = {None: schedule.sampling_time_ns}
            for stage_name in schedule.overrides:
                candidates[stage_name] = schedule.resolved(stage_name).sampling_time_ns
            for stage_name, time_ns in candidates.items():
                if time_ns >= interval_ns:
                    continue
                where = (
                    f"{cv_type}.overrides.{stage_name}"
                    if stage_name is not None
                    else cv_type
                )
                raise ValueError(
                    f"{where}.sampling_time_ns={time_ns} is shorter than one "
                    f"sample interval ({interval_ns:g} ns = "
                    f"{self.sample_interval_steps} steps x {self.timestep_fs} fs), "
                    "so the window would record no samples"
                )
        return self

    @pydantic.model_validator(mode="after")
    def _ensemble_stage_needs_replicates(self):
        # Cannot have ensemble equilibration with only one repeat
        if self.ensemble_from != "windows" and self.ensemble_size < 2:
            raise ValueError(
                f"ensemble_from={self.ensemble_from!r} requires ensemble_size > 1; "
                "with a single replicate there is nothing to fan out"
            )
        return self

    @pydantic.model_validator(mode="after")
    def _trajectory_replicates_within_the_ensemble(self):
        if not 0 <= self.trajectory_replicates <= self.ensemble_size:
            raise ValueError(
                f"trajectory_replicates={self.trajectory_replicates} must be "
                f"between 0 and ensemble_size={self.ensemble_size}; it is a count "
                "of replicates that save trajectories, not a flag"
            )
        return self

    @property
    def ensemble_equilibration(self) -> bool:
        """Whether production equilibration, bulk extraction and restraint
        resolution run once per replicate."""
        return self.ensemble_from == "equilibration"

    @property
    def ensemble_smd(self) -> bool:
        """Whether steered MD runs once per replicate.

        Implied by ``ensemble_from="equilibration"``: a replicate with its own
        equilibrated structure must pull from that structure.
        """
        return self.ensemble_from in ("smd", "equilibration")

    def for_cv(self, cv_type: str, stage_name: str) -> WindowSampling:
        """Resolve the sampling schedule for a stage of a given CV type.

        ``cv_type`` is one of ``"boresch"``, ``"rmsd"``, ``"separation"``.
        """
        if cv_type not in ("boresch", "rmsd", "separation"):
            raise ValueError(f"unknown cv_type {cv_type!r}")
        base: WindowSampling = getattr(self, cv_type)
        return base.resolved(stage_name)
