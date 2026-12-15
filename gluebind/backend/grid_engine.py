"""Grid Engine execution backend."""

from __future__ import annotations

import getpass
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable

from gluebind.backend.base import (
    Backend,
    JobHandle,
    JobSpec,
    JobState,
    run_status_query,
)
from gluebind.config.grid_engine import GridEngineConfig
from gluebind.logutil import get_logger

logger = get_logger("backend.grid_engine")


class GridEngineBackend(Backend):
    """Submit detached GlueBind jobs with Grid Engine's ``qsub`` command."""

    detached = True

    def __init__(
        self,
        config: GridEngineConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._clock = clock
        self._sleep = sleep  # waits between retries of a failed qstat
        self._submitted_at: dict[JobHandle, float] = {}
        self._seen: set[JobHandle] = set()
        # Handles already deleted by _discard_errored, so a later poll that still
        # sees them (qstat lags qdel) does not report the reason a second time.
        self._errored: set[JobHandle] = set()
        self._lock = threading.Lock()

    def submit(self, spec: JobSpec) -> JobHandle:
        cmd = shlex.join(spec.command)
        submission = self.config.get_submission_cmds(
            cmd, spec.work_dir, job_name=spec.name
        )
        try:
            proc = subprocess.run(
                submission,
                cwd=spec.work_dir,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Grid Engine submission failed for job {spec.name!r}.\n"
                f"stdout:\n{exc.stdout or exc.output or ''}\n"
                f"stderr:\n{exc.stderr or ''}"
            ) from exc
        handle = self._parse_job_id(proc.stdout)
        with self._lock:
            self._submitted_at[handle] = self._clock()
        return handle

    @staticmethod
    def _parse_job_id(qsub_stdout: str) -> JobHandle:
        """Extract a job ID from normal or ``-terse`` qsub output."""
        terse = re.fullmatch(r"\s*(\d+)\s*", qsub_stdout)
        normal = re.search(r"\bYour job\s+(\d+)\b", qsub_stdout)
        match = terse or normal
        if match is None:
            raise RuntimeError(
                f"could not parse job id from qsub output: {qsub_stdout!r}"
            )
        return match.group(1)

    def poll(self, handles: list[JobHandle]) -> dict[JobHandle, JobState]:
        """Report visible Grid Engine states, with a submission visibility grace.

        A job reported ``FAILED`` is also deleted from the queue. Grid Engine
        leaves a launch-failed job sitting in ``Eqw`` indefinitely - it has not
        finished and it will not start again without ``qmod -cj`` - so calling it
        terminal while leaving it in the queue is a claim the queue does not
        support: the driver writes the window off, a later run resubmits it, and
        whoever clears the old job by hand then has two processes writing one
        directory. Deleting it makes the verdict true.
        """
        visible = self._visible_job_states()
        now = self._clock()
        result: dict[JobHandle, JobState] = {}
        to_discard: list[JobHandle] = []
        with self._lock:
            for handle in handles:
                if handle in visible:
                    self._seen.add(handle)
                    result[handle] = visible[handle]
                    if (
                        visible[handle] is JobState.FAILED
                        and handle not in self._errored
                    ):
                        self._errored.add(handle)
                        to_discard.append(handle)
                elif handle in self._seen:
                    result[handle] = JobState.FINISHED
                elif (
                    handle in self._submitted_at
                    and now - self._submitted_at[handle]
                    < self.config.job_submission_wait
                ):
                    result[handle] = JobState.RUNNING
                else:
                    result[handle] = JobState.FINISHED
        # Outside the lock: these shell out, and nothing above depends on them.
        for handle in to_discard:
            self._discard_errored(handle)
        return result

    def _discard_errored(self, handle: JobHandle) -> None:
        """Log why a job errored, then delete it from the queue.

        The reason is read first because ``qdel`` takes it with the job - and it
        is usually the whole diagnosis (an unwritable output path, a resource
        request no queue can satisfy), which the job's own ``*.out`` cannot hold
        because the job never started. Both commands are best-effort: a backend
        poll must not raise over a job that has already failed.
        """
        reason = self._error_reason(handle)
        logger.error(
            "grid engine job %s failed to launch and has been deleted from the queue%s",
            handle,
            f": {reason}" if reason else "",
        )
        try:
            subprocess.run(["qdel", handle], check=False, capture_output=True)
        except OSError:  # qdel missing or not executable
            logger.exception("could not run qdel for job %s", handle)

    @staticmethod
    def _error_reason(handle: JobHandle) -> str:
        """The ``error reason`` lines of ``qstat -j`` for one job, or ``""``."""
        try:
            proc = subprocess.run(
                ["qstat", "-j", handle],
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            return ""
        lines = [
            line.strip()
            for line in proc.stdout.splitlines()
            if "error reason" in line.lower()
        ]
        return " ".join(lines)

    def _visible_job_states(self) -> dict[JobHandle, JobState]:
        stdout = run_status_query(
            ["qstat", "-u", getpass.getuser()],
            retries=self.config.poll_retries,
            wait_s=self.config.poll_retry_wait_s,
            sleep=self._sleep,
        )
        return self._parse_qstat(stdout)

    @staticmethod
    def _parse_qstat(qstat_stdout: str) -> dict[JobHandle, JobState]:
        """Parse ordinary ``qstat -u USER`` output into backend states."""
        states: dict[JobHandle, JobState] = {}
        for line in qstat_stdout.splitlines():
            fields = line.split()
            if len(fields) < 5 or not re.fullmatch(r"\d+", fields[0]):
                continue
            handle, ge_state = fields[0], fields[4]
            # Eqw is the usual explicit error state. Treat any state containing
            # an error flag conservatively as FAILED as well.
            if "E" in ge_state:
                states[handle] = JobState.FAILED
            elif "q" in ge_state or "h" in ge_state or "w" in ge_state:
                states[handle] = JobState.PENDING
            else:
                # r, t, s, d, dr and site-specific visible active states all
                # remain live until they leave qstat.
                states[handle] = JobState.RUNNING
        return states

    def cancel(self, handle: JobHandle) -> None:
        """Cancel one job, raising if ``qdel`` refuses.

        Reported rather than swallowed, for the same reason as the Slurm
        backend: a stop that silently did nothing is the worst outcome.
        """
        proc = subprocess.run(
            ["qdel", handle], check=False, capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"qdel {handle} exited {proc.returncode}: {(proc.stderr or '').strip()}"
            )
