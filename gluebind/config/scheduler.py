"""Common, cluster-scoped settings used by scheduler backends."""

from __future__ import annotations

import pathlib
from typing import TypeVar

import pydantic
import yaml

T = TypeVar("T", bound="SchedulerConfig")


class SchedulerConfig(pydantic.BaseModel):
    """Settings consumed by GlueBind's backend-neutral job scheduler."""

    model_config = pydantic.ConfigDict(extra="forbid", validate_assignment=True)

    queue_check_interval: int = pydantic.Field(
        30, ge=1, description="Seconds between scheduler queue polls."
    )
    job_submission_wait: int = pydantic.Field(
        300,
        ge=1,
        description="Seconds to wait for a submitted job to appear in the queue.",
    )
    queue_len_lim: int = pydantic.Field(
        2000,
        ge=1,
        description="Maximum number of jobs allowed in the scheduler queue at once.",
    )
    poll_retries: int = pydantic.Field(
        5,
        ge=1,
        description=(
            "Attempts at a queue-status query (squeue/qstat) before giving up, so "
            "a transient controller error does not stop the driver."
        ),
    )
    poll_retry_wait_s: float = pydantic.Field(
        30.0,
        gt=0,
        description=(
            "Seconds to wait before the first retry of a failed queue-status query; "
            "each further retry waits twice as long."
        ),
    )

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        """Write this configuration to a YAML file, making its parent if needed.

        ``path`` names the file, as it does for every other ``dump`` in the
        package - the caller joins any conventional filename itself
        (``SLURM_CONFIG_FILENAME``, ``GRID_ENGINE_CONFIG_FILENAME``).
        """
        path = pathlib.Path(path)
        if path.is_dir():
            raise IsADirectoryError(
                f"{path} is a directory; dump() writes one file, so name it - "
                "e.g. path / SLURM_CONFIG_FILENAME"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))
        return path

    @classmethod
    def load(cls: type[T], path: str | pathlib.Path) -> T:
        """Load this configuration from a YAML file.

        A file, not a directory: it is what the user wrote, what the CLI's
        ``--backend`` flag takes, and the only form that works for a YAML under
        any name of the user's choosing.

        An empty file is refused rather than read as "every default": a
        truncated or half-written scheduler config would otherwise resolve
        quietly to a default partition and submit there.
        """
        path = pathlib.Path(path)
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(
                f"{path} does not hold a scheduler configuration: expected a "
                f"YAML mapping, found {type(data).__name__}"
            )
        return cls(**data)
