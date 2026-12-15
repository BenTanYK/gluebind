"""Tests for the Grid Engine configuration and backend."""

from __future__ import annotations

import subprocess
import threading
import types

import pytest

from gluebind.backend import GridEngineBackend, JobSpec, JobState
from gluebind.config import GridEngineConfig
from gluebind.config.grid_engine import GRID_ENGINE_CONFIG_FILENAME


def test_grid_engine_config_roundtrip(tmp_path):
    config = GridEngineConfig(queue="accelerated", resources={"gpu": "2"})
    path = config.dump(tmp_path / GRID_ENGINE_CONFIG_FILENAME)
    assert GridEngineConfig.load(path) == config


def test_grid_engine_render_script(tmp_path):
    config = GridEngineConfig(
        queue="gpu",
        time="02:00:00",
        memory="24G",
        resources={"gpu": "1", "cuda": "12"},
        output="logs/job.out",
        shell="/bin/bash",
        preamble=[". /etc/profile.d/modules.sh", "module load cuda"],
        extra_directives=["-P chemistry", "-pe sharedmem 4"],
    )
    path = config.write_submission_script("python -c pass", tmp_path, "window")
    assert path == tmp_path / "gluebind.sh"
    script = path.read_text()
    for directive in (
        "#$ -cwd",
        "#$ -N window",
        "#$ -q gpu",
        "#$ -l h_rt=02:00:00",
        "#$ -l h_vmem=24G",
        "#$ -l gpu=1",
        "#$ -l cuda=12",
        "#$ -o logs/job.out",
        "#$ -j y",
        "#$ -S /bin/bash",
        "#$ -P chemistry",
        "#$ -pe sharedmem 4",
        ". /etc/profile.d/modules.sh",
        "module load cuda",
        "python -c pass",
    ):
        assert directive in script


@pytest.mark.parametrize("field,value", [("queue", "gpu\n#$ -l x=1")])
def test_grid_engine_rejects_newline_directives(field, value):
    with pytest.raises(ValueError, match="must not contain newlines"):
        GridEngineConfig(**{field: value})
    with pytest.raises(ValueError, match="must not contain newlines"):
        GridEngineConfig(extra_directives=["-P project\n#$ -j n"])


@pytest.mark.parametrize(
    "job_name", ["../outside", "/tmp/outside", "bad/name", "bad\nname"]
)
def test_grid_engine_rejects_unsafe_job_names(tmp_path, job_name):
    with pytest.raises(ValueError, match="job names must contain only"):
        GridEngineConfig().write_submission_script("echo ok", tmp_path, job_name)


def test_grid_engine_submit_quotes_and_uses_work_dir(tmp_path, monkeypatch):
    calls = []

    class Completed:
        stdout = 'Your job 12345 ("quoted") has been submitted\n'

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return Completed()

    monkeypatch.setattr("gluebind.backend.grid_engine.subprocess.run", fake_run)
    spec = JobSpec(
        command=["python", "-c", "print('hello world')"],
        work_dir=str(tmp_path),
        name="quoted",
    )
    assert GridEngineBackend(GridEngineConfig()).submit(spec) == "12345"
    assert calls[0][0][0][0] == "qsub"
    assert calls[0][1]["cwd"] == str(tmp_path)
    assert "'hello world'" in (tmp_path / "gluebind.sh").read_text()


def test_grid_engine_submit_reports_qsub_stderr(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, ["qsub"], output="submission rejected", stderr="invalid queue"
        )

    monkeypatch.setattr("gluebind.backend.grid_engine.subprocess.run", fail)
    spec = JobSpec(command=["echo", "hello"], work_dir=str(tmp_path), name="broken")
    with pytest.raises(RuntimeError, match="invalid queue"):
        GridEngineBackend(GridEngineConfig()).submit(spec)


def test_grid_engine_visible_states_runs_qstat_for_current_user(monkeypatch):
    calls = []

    class Completed:
        stdout = "1 0.1 running user r 09/07/2026 10:00:00 queue@host 1\n"

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return Completed()

    monkeypatch.setattr("gluebind.backend.grid_engine.getpass.getuser", lambda: "user")
    monkeypatch.setattr("gluebind.backend.base.subprocess.run", fake_run)
    assert GridEngineBackend(GridEngineConfig())._visible_job_states() == {
        "1": JobState.RUNNING
    }
    assert calls == [
        (
            (["qstat", "-u", "user"],),
            {"capture_output": True, "text": True, "check": True, "timeout": 60.0},
        )
    ]


def test_grid_engine_qstat_retries_transient_failures(monkeypatch):
    import subprocess

    attempts = []

    class Completed:
        stdout = "1 0.1 running user r 09/07/2026 10:00:00 queue@host 1\n"

    def flaky_run(cmd, **kwargs):
        attempts.append(cmd)
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, cmd, stderr="qmaster unreachable")
        return Completed()

    monkeypatch.setattr("gluebind.backend.base.subprocess.run", flaky_run)
    waits = []
    backend = GridEngineBackend(
        GridEngineConfig(poll_retries=2, poll_retry_wait_s=5.0), sleep=waits.append
    )
    assert backend._visible_job_states() == {"1": JobState.RUNNING}
    assert waits == [5.0]


@pytest.mark.parametrize(
    "output,handle",
    [("12345\n", "12345"), ('Your job 12345 ("name") has been submitted\n', "12345")],
)
def test_grid_engine_parse_job_id(output, handle):
    assert GridEngineBackend._parse_job_id(output) == handle


def test_grid_engine_parse_job_id_failure():
    with pytest.raises(RuntimeError, match="could not parse job id"):
        GridEngineBackend._parse_job_id("submission accepted")


def test_grid_engine_qstat_states_and_grace(monkeypatch):
    backend = GridEngineBackend(
        GridEngineConfig(job_submission_wait=10), clock=lambda: 100
    )
    output = """job-ID prior name user state submit/start at queue slots ja-task-ID
    -------------------------------------------------------------------------------
    1 0.1 queued user qw 09/07/2026 10:00:00 1
    2 0.1 held user hqw 09/07/2026 10:00:00 1
    3 0.1 running user r 09/07/2026 10:00:00 queue@host 1
    4 0.1 suspended user s 09/07/2026 10:00:00 queue@host 1
    5 0.1 transferring user t 09/07/2026 10:00:00 queue@host 1
    6 0.1 deleting user dr 09/07/2026 10:00:00 queue@host 1
    7 0.1 error user Eqw 09/07/2026 10:00:00 1
    """
    states = GridEngineBackend._parse_qstat(output)
    assert states == {
        "1": JobState.PENDING,
        "2": JobState.PENDING,
        "3": JobState.RUNNING,
        "4": JobState.RUNNING,
        "5": JobState.RUNNING,
        "6": JobState.RUNNING,
        "7": JobState.FAILED,
    }
    monkeypatch.setattr(backend, "_visible_job_states", lambda: {})
    backend._submitted_at["fresh"] = 95
    assert backend.poll(["fresh", "resumed"]) == {
        "fresh": JobState.RUNNING,
        "resumed": JobState.FINISHED,
    }


def test_grid_engine_seen_job_finishes_after_departure(monkeypatch):
    backend = GridEngineBackend(GridEngineConfig(), clock=lambda: 0)
    monkeypatch.setattr(backend, "_visible_job_states", lambda: {"1": JobState.RUNNING})
    assert backend.poll(["1"])["1"] is JobState.RUNNING
    monkeypatch.setattr(backend, "_visible_job_states", lambda: {})
    assert backend.poll(["1"])["1"] is JobState.FINISHED


def test_grid_engine_cancel_forwards_opaque_handle(monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("gluebind.backend.grid_engine.subprocess.run", fake_run)
    GridEngineBackend(GridEngineConfig()).cancel("12345.server")
    assert calls == [(["qdel", "12345.server"],)]


def test_a_qdel_that_fails_is_reported(monkeypatch):
    """A stop that silently did nothing is the worst outcome, so cancel raises."""
    monkeypatch.setattr(
        "gluebind.backend.grid_engine.subprocess.run",
        lambda *a, **k: types.SimpleNamespace(
            returncode=1, stdout="", stderr="denied: job 12345.server\n"
        ),
    )
    with pytest.raises(RuntimeError, match="denied: job 12345.server"):
        GridEngineBackend(GridEngineConfig()).cancel("12345.server")


def test_grid_engine_submission_bookkeeping_is_thread_safe(tmp_path, monkeypatch):
    counter = iter(range(1000))

    class Completed:
        @property
        def stdout(self):
            return f"{next(counter)}\n"

    monkeypatch.setattr(
        "gluebind.backend.grid_engine.subprocess.run",
        lambda *args, **kwargs: Completed(),
    )
    backend = GridEngineBackend(GridEngineConfig())
    handles = []

    def submit(i):
        handles.append(
            backend.submit(JobSpec(["echo", str(i)], str(tmp_path), name=f"j{i}"))
        )

    threads = [threading.Thread(target=submit, args=(i,)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(handles) == len(set(handles)) == len(backend._submitted_at) == 20


_EQW_QSTAT = """job-ID prior name user state submit/start at queue slots ja-task-ID
-------------------------------------------------------------------------------
7 0.1 win_1 user Eqw 09/07/2026 10:00:00 1
"""

_QSTAT_J = """job_number:                 7
error reason    1:          09/07/2026 10:00:01 [1001:4242]: can't open output
                            file "/scratch/gone/win_1.out": No such file
"""


def _errored_backend(monkeypatch, calls, *, qstat_j=_QSTAT_J):
    """A backend whose qstat shows one Eqw job, recording every command run."""

    class Completed:
        returncode = 0
        stdout = qstat_j
        stderr = ""

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        return Completed()

    monkeypatch.setattr("gluebind.backend.grid_engine.subprocess.run", fake_run)
    backend = GridEngineBackend(GridEngineConfig(), clock=lambda: 0)
    monkeypatch.setattr(
        backend,
        "_visible_job_states",
        lambda: GridEngineBackend._parse_qstat(_EQW_QSTAT),
    )
    return backend


def test_an_errored_job_is_deleted_from_the_queue(monkeypatch):
    # Grid Engine leaves a launch-failed job in Eqw indefinitely. Reporting it
    # terminal without deleting it lets a later run resubmit the window while the
    # old job can still be released by hand into the same directory.
    calls = []
    backend = _errored_backend(monkeypatch, calls)
    assert backend.poll(["7"]) == {"7": JobState.FAILED}
    assert ["qdel", "7"] in calls


def test_an_errored_job_is_only_deleted_once(monkeypatch):
    # qstat lags qdel, so the next poll may still show the job.
    calls = []
    backend = _errored_backend(monkeypatch, calls)
    backend.poll(["7"])
    backend.poll(["7"])
    assert calls.count(["qdel", "7"]) == 1


def test_the_launch_failure_reason_is_logged_before_the_job_goes(monkeypatch, caplog):
    # qdel takes the reason with the job, and the job's own *.out cannot hold it
    # because the job never started - so it has to be read first.
    calls = []
    backend = _errored_backend(monkeypatch, calls)
    with caplog.at_level("ERROR", logger="gluebind.backend.grid_engine"):
        backend.poll(["7"])
    assert "can't open output" in caplog.text
    reason_index = calls.index(["qstat", "-j", "7"])
    assert reason_index < calls.index(["qdel", "7"])


def test_a_job_that_errored_with_no_readable_reason_is_still_deleted(monkeypatch):
    calls = []
    backend = _errored_backend(monkeypatch, calls, qstat_j="job_number: 7\n")
    assert backend.poll(["7"]) == {"7": JobState.FAILED}
    assert ["qdel", "7"] in calls


def test_a_poll_does_not_raise_when_qdel_cannot_be_run(monkeypatch):
    # A backend poll must not raise over a job that has already failed.
    def boom(cmd, *args, **kwargs):
        raise OSError("qdel: command not found")

    monkeypatch.setattr("gluebind.backend.grid_engine.subprocess.run", boom)
    backend = GridEngineBackend(GridEngineConfig(), clock=lambda: 0)
    monkeypatch.setattr(
        backend,
        "_visible_job_states",
        lambda: GridEngineBackend._parse_qstat(_EQW_QSTAT),
    )
    assert backend.poll(["7"]) == {"7": JobState.FAILED}


def test_a_healthy_job_is_never_deleted(monkeypatch):
    calls = []
    backend = _errored_backend(monkeypatch, calls)
    monkeypatch.setattr(backend, "_visible_job_states", lambda: {"7": JobState.RUNNING})
    backend.poll(["7"])
    assert not any(call[0] == "qdel" for call in calls)
