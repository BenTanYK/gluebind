"""Persistent run state - ``.gluebind-state.json``.

Record a single JSON file at the calculation base directory, written by the
orchestrator and read back by any fresh process so the driver can be
reconstructed and a run resumed after the terminal / IDE / SSH session closes.
It holds the *pointers* (job handles) and the mid-run *determined values* that
later stages depend on.

Completion is deliberately *not* stored as truth here: a replicate is complete
when its result file exists on disk. The recorded handles are used to cancel
jobs (``Calculation.kill``) and to refuse to resume while jobs from an earlier
driver are still queued or running; they are not used to adopt such jobs.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import os
import pathlib
import tempfile
from collections.abc import Generator

import pydantic

STATE_FILENAME = ".gluebind-state.json"
# Guards a read-modify-write of the state file. Separate from the driver lock,
# which one process holds for a whole run.
STATE_LOCK_FILENAME = ".gluebind-state.lock"

# Bump when adding/removing/renaming a load-bearing field. Older artifacts are
# deliberately rejected: GlueBind does not migrate run state across schemas.
SCHEMA_VERSION = 1


class RunState(pydantic.BaseModel):
    """What must survive between setup / run / analyse invocations."""

    model_config = pydantic.ConfigDict(validate_assignment=True)

    schema_version: int = SCHEMA_VERSION
    calc_id: str
    submitted_at: str
    config_hash: str
    # config_hash without the Boresch anchors: lets a run that has only been
    # prepared take hand-picked anchors (CalculationConfig.anchorless_config_hash).
    anchorless_config_hash: str
    config_path: str

    # Determined mid-run and reused by later stages. Both are per replicate:
    # with ensemble equilibration a replicate resolves its own anchors from its
    # own trajectory, and therefore its own Boresch equilibrium values.
    anchors: dict[int, dict[str, int]] = pydantic.Field(default_factory=dict)
    boresch_eq_values: dict[int, dict[str, float]] = pydantic.Field(
        default_factory=dict
    )
    stage_status: dict[str, str] = pydantic.Field(default_factory=dict)

    # Opaque backend job handles: stage name -> replicate -> window label -> id.
    handles: dict[str, dict[int, dict[str, str]]] = pydantic.Field(default_factory=dict)
    # Non-window jobs (prep, restraint resolution, steered MD, MM/GBSA), by label.
    auxiliary_handles: dict[str, list[str]] = pydantic.Field(default_factory=dict)
    # Handles replaced by a re-submission, kept only so kill() can still reach
    # the earlier job.
    superseded_handles: list[str] = pydantic.Field(default_factory=list)

    # Windows added after the stage grid was resolved, by replicate and stage
    # name. The resolved restraint context records the centres chosen at
    # resolution time and is never rewritten, so without this an added window
    # would vanish from the stage tree in a fresh process - leaving its
    # completed sampling on disk but out of the PMF.
    extra_centres: dict[int, dict[str, list[float]]] = pydantic.Field(
        default_factory=dict
    )

    # Per-backend escape hatch: e.g. an AWS Batch backend can stash its batch ID
    # and S3 prefix here so a fresh process can reconstruct where outputs live.
    # This data is opaque to the core workflow.
    backend_extra: dict = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("anchors", mode="before")
    @classmethod
    def _valid_anchors(cls, value: object) -> object:
        """Reject malformed persisted Boresch-anchor mappings.

        One mapping per replicate; each must name all four anchors, since a
        partially resolved set would silently change the restraint geometry.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("anchors must map a replicate to its anchor mapping")
        expected = {"b", "c", "B", "C"}
        for anchors in value.values():
            if not isinstance(anchors, dict) or set(anchors) != expected:
                raise ValueError(
                    f"each replicate's anchors must have exactly keys "
                    f"{sorted(expected)}"
                )
            if any(
                not isinstance(index, int) or isinstance(index, bool)
                for index in anchors.values()
            ):
                raise ValueError("all persisted anchor indices must be integers")
        return value

    @pydantic.field_validator("extra_centres", mode="before")
    @classmethod
    def _valid_extra_centres(cls, value: object) -> object:
        """Reject malformed persisted window centres.

        These rebuild windows on every wire, so a malformed entry would
        silently produce a stage with the wrong grid rather than fail.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("extra_centres must map a replicate to its stage centres")
        for stages in value.values():
            if not isinstance(stages, dict):
                raise ValueError("each replicate must map stage names to centres")
            for centres in stages.values():
                if not isinstance(centres, list) or any(
                    isinstance(c, bool) or not isinstance(c, (int, float))
                    for c in centres
                ):
                    raise ValueError("every stage's centres must be a list of numbers")
        return value

    def save(self, run_dir: str | pathlib.Path) -> pathlib.Path:
        """Atomically write the state file into ``run_dir``.

        Writes to a temporary file in the same directory, fsyncs, then
        ``os.replace`` - so an interrupted write can never leave a truncated
        state file.
        """
        run_dir = pathlib.Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / STATE_FILENAME
        payload = json.dumps(self.model_dump(), indent=2)

        fd, tmp = tempfile.mkstemp(
            dir=run_dir, prefix=".gluebind-state.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        return path

    @classmethod
    def load(cls, run_dir: str | pathlib.Path) -> "RunState":
        """Load a state file with the exact supported schema version."""
        path = pathlib.Path(run_dir) / STATE_FILENAME
        if not path.exists():
            raise FileNotFoundError(
                f"No state file at {path}. Has this calculation been submitted?"
            )
        with open(path) as f:
            raw = json.load(f)

        on_disk = raw.get("schema_version")
        if on_disk != SCHEMA_VERSION:
            raise ValueError(
                f"State file at {path} has schema_version={on_disk!r}, but this "
                f"gluebind build requires v{SCHEMA_VERSION}. Start a fresh run."
            )

        try:
            return cls.model_validate(raw)
        except pydantic.ValidationError as e:
            raise ValueError(
                f"Could not load {path} as RunState v{SCHEMA_VERSION}. The file may be "
                "from an incompatible schema that was never migrated - delete it and "
                f"resubmit, or inspect it by hand.\n\nUnderlying error:\n{e}"
            ) from e


@contextlib.contextmanager
def state_lock(run_dir: str | pathlib.Path) -> Generator[None, None, None]:
    """Make sure only one process at a time changes ``run_dir``'s state file.

    Wraps a load-change-save of the state. Two processes doing that at once
    would interleave, and the second to save would overwrite the first one's
    change with a version read before it. A caller that finds the lock taken
    waits for it, which is fine because holders let go within milliseconds.

    This is a different file from the driver lock. A driver holds that one for
    the whole of a run, so using it here would mean nothing else could write to
    the state until the run ended.

    Never call this from inside another one. The second call would wait for a
    lock this process already holds, and so would wait forever.
    """
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / STATE_LOCK_FILENAME).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def now_utc_iso() -> str:
    """Current UTC time as an ISO-8601 string (seconds resolution)."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
