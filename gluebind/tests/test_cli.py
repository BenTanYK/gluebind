"""Tests for the command line.

It is a thin wrapper, so these check the wiring and the boundary behaviour -
which scheduler a backend YAML selects, that analysis needs none, and that the
process exit code says what happened - rather than re-testing the calculation.
"""

import pathlib
import re
import shlex

import pytest
import yaml

from gluebind.cli import build_backend, build_parser, load_scheduler_config, main
from gluebind.config import GridEngineConfig, SlurmConfig


def _backend_yaml(tmp_path, **fields):
    path = tmp_path / "backend.yaml"
    path.write_text(yaml.safe_dump(fields))
    return path


# ---- the scheduler discriminator -------------------------------------------


DATA_DIR = pathlib.Path(__file__).parents[1] / "data"
GETTING_STARTED = pathlib.Path(__file__).parents[2] / "docs" / "getting_started.md"


# Named rather than globbed: data/ can also hold gitignored, site-local files.
@pytest.mark.parametrize(
    "name, expected",
    [
        ("grid_engine_config.yaml", GridEngineConfig),
        ("test_slurm_config.yaml", SlurmConfig),
    ],
)
def test_shipped_scheduler_yamls_load_through_the_cli(name, expected):
    # They lacked the type the CLI requires, so copying one failed at once.
    assert isinstance(load_scheduler_config(DATA_DIR / name), expected)


def test_the_getting_started_scheduler_example_loads_through_the_cli(tmp_path):
    # The fence may carry attributes (e.g. ```yaml title="slurm_config.yaml"),
    # so match to the end of the info string rather than straight to a newline.
    blocks = re.findall(r"```yaml[^\n]*\n(.*?)```", GETTING_STARTED.read_text(), re.S)
    schedulers = [b for b in blocks if "queue:" in b or "partition:" in b]
    assert schedulers, "no scheduler YAML example found in getting_started.md"
    for index, block in enumerate(schedulers):
        path = tmp_path / f"example_{index}.yaml"
        path.write_text(block)
        load_scheduler_config(path)


def test_a_backend_yaml_selects_its_own_scheduler(tmp_path):
    """The YAML names the scheduler, so there is no flag to contradict it."""
    slurm = load_scheduler_config(
        _backend_yaml(tmp_path, type="slurm", partition="gpu")
    )
    assert isinstance(slurm, SlurmConfig)
    assert slurm.partition == "gpu"

    grid = load_scheduler_config(
        _backend_yaml(tmp_path, type="grid_engine", queue="gpu.q")
    )
    assert isinstance(grid, GridEngineConfig)
    assert grid.queue == "gpu.q"


def test_a_backend_yaml_without_a_type_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="top-level 'type'"):
        load_scheduler_config(_backend_yaml(tmp_path, partition="main"))


def test_an_unknown_scheduler_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="pbs"):
        load_scheduler_config(_backend_yaml(tmp_path, type="pbs"))


def test_a_missing_backend_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no scheduler config"):
        load_scheduler_config(tmp_path / "absent.yaml")


def test_the_type_survives_a_dump_and_load(tmp_path):
    """A config written by gluebind is loadable by the CLI without editing."""
    path = SlurmConfig(partition="gpu").dump(tmp_path / "slurm_config.yaml")
    loaded = load_scheduler_config(path)
    assert isinstance(loaded, SlurmConfig)
    assert loaded.partition == "gpu"


def test_the_backend_matches_the_config(tmp_path):
    from gluebind.backend import GridEngineBackend, SlurmBackend

    assert isinstance(build_backend(SlurmConfig()), SlurmBackend)
    assert isinstance(build_backend(GridEngineConfig()), GridEngineBackend)


# ---- the parser ------------------------------------------------------------


def test_analyse_requires_no_backend():
    """Analysis runs on the driver, so a laptop with no cluster config can do
    it without being asked for one."""
    args = build_parser().parse_args(["analyse", "--config", "c.yaml"])
    assert not hasattr(args, "backend")


@pytest.mark.parametrize("command", ["prep", "run"])
def test_submitting_commands_require_a_backend(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args([command, "--config", "c.yaml"])
    assert exit_info.value.code == 2
    assert "--backend" in capsys.readouterr().err


def test_add_windows_needs_no_backend():
    """It records centres and submits nothing, so there is nothing to submit
    them with - and the user is at a terminal having just read an analysis."""
    args = build_parser().parse_args(
        [
            "add-windows",
            "--config",
            "c.yaml",
            "--cv",
            "separation",
            "--stage",
            "separation",
            "--centres",
            "1.2",
            "1.25",
        ]
    )
    assert not hasattr(args, "backend")
    assert args.centres == [1.2, 1.25]


def test_add_windows_rejects_an_unknown_cv(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "add-windows",
                "--config",
                "c.yaml",
                "--cv",
                "dihedral",
                "--stage",
                "x",
                "--centres",
                "1.0",
            ]
        )


def test_add_windows_centres_must_be_numbers(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "add-windows",
                "--config",
                "c.yaml",
                "--cv",
                "rmsd",
                "--stage",
                "receptor_bound",
                "--centres",
                "wide",
            ]
        )


def _help_examples() -> list[list[str]]:
    """Every ``gluebind`` command line in the help, continuation lines joined."""
    from gluebind.cli import DESCRIPTION

    joined = DESCRIPTION.replace("\\\n", " ")
    return [
        shlex.split(line)
        for line in joined.splitlines()
        if line.strip().startswith(("gluebind ", "nohup gluebind "))
    ]


def test_every_help_example_parses():
    examples = _help_examples()
    assert examples
    for words in examples:
        words = [w for w in words if w not in ("nohup", "&")]
        assert words[0] == "gluebind"
        build_parser().parse_args(words[1:])


def test_the_help_never_starts_two_drivers():
    # Backgrounding prep and run together started two drivers, and whichever
    # lost the race for the lock exited 1; run prepares the system itself.
    backgrounded = [words for words in _help_examples() if words[0] == "nohup"]
    assert [words[2] for words in backgrounded] == ["run"]


def test_the_separation_example_centres_have_snapshot_frames():
    # The example's centres were midpoints of the 0.05 nm windows, off the SMD
    # snapshot grid, so add-windows refused them.
    from gluebind.config.sampling import SamplingConfig
    from gluebind.runners import enumerate_centres

    (words,) = [w for w in _help_examples() if w[1] == "add-windows"]
    assert words[words.index("--cv") + 1] == "separation"
    centres = [float(w) for w in words[words.index("--centres") + 1 :]]

    schedule = SamplingConfig().for_cv("separation", "separation")
    windows = enumerate_centres(schedule.model_copy(update={"window_min": 1.0}))
    for centre in centres:
        steps = centre / schedule.smd_snapshot_spacing
        assert steps == pytest.approx(round(steps)), centre
        assert centre <= schedule.smd_capture_max
        assert not any(centre == pytest.approx(w) for w in windows), centre


def test_the_help_points_from_a_poor_overlap_to_adding_windows():
    """The analysis reporting poor overlap has to lead somewhere, or a
    CLI-only user is stuck."""
    description = build_parser().description
    assert "add-windows" in description
    assert "overlap" in description


def test_kill_requires_a_backend():
    """It cancels queued jobs through the scheduler, so unlike analyse it has
    something to submit to."""
    args = build_parser().parse_args(
        ["kill", "--config", "c.yaml", "--backend", "b.yaml"]
    )
    assert args.backend == "b.yaml"


def test_killing_the_driver_process_is_not_enough():
    """A user who kills the process leaves its jobs queued and burning
    allocation, so the help has to point at the command that cancels them."""
    description = build_parser().description
    assert "gluebind kill" in description


def test_prep_can_stop_before_selecting_anchors():
    """The manual-anchor workflow: without this a CLI-only user cannot act on
    a Boresch distribution warning."""
    parser = build_parser()
    manual = parser.parse_args(
        ["prep", "--config", "c.yaml", "--backend", "b.yaml", "--no-restraints"]
    )
    assert manual.no_restraints is True
    default = parser.parse_args(["prep", "--config", "c.yaml", "--backend", "b.yaml"])
    assert default.no_restraints is False


def test_prep_passes_the_flag_through(monkeypatch, tmp_path):
    seen = {}

    class FakeCalc:
        base_dir = tmp_path

        def prepare(self, *, resolve_restraints):
            seen["resolve_restraints"] = resolve_restraints

    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    assert (
        cli.cmd_prep(
            build_parser().parse_args(
                ["prep", "--config", "c.yaml", "--backend", "b.yaml", "--no-restraints"]
            )
        )
        == 0
    )
    assert seen == {"resolve_restraints": False}


@pytest.mark.parametrize(
    "control, expected",
    [
        ("stopped", "stopped"),
        (None, "finished"),
    ],
)
def test_run_reports_a_stop_as_a_stop(monkeypatch, capsys, tmp_path, control, expected):
    """A stop returns from run() normally, so only the state says it is unfinished."""
    import types

    import gluebind.cli as cli

    status = {"_control": control} if control else {}

    class FakeCalc:
        base_dir = tmp_path

        def run(self):
            return types.SimpleNamespace(stage_status=status)

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    code = cli.cmd_run(
        build_parser().parse_args(["run", "--config", "c.yaml", "--backend", "b.yaml"])
    )

    assert code == 0
    assert capsys.readouterr().out.startswith(expected)


@pytest.mark.parametrize(
    "flags, handles, expected",
    [
        ([], ["101", "102", "103"], "cancellation requested for 3 job(s) in"),
        (["--force"], ["101"], "cancellation requested for 1 job(s) in"),
        ([], [], "no submitted jobs recorded in"),
    ],
    ids=["jobs", "forced", "nothing recorded"],
)
def test_kill_reports_what_it_cancelled_and_where(
    monkeypatch, tmp_path, capsys, flags, handles, expected
):
    # The directory is named so a kill aimed at the wrong one shows at once;
    # it used to print only "0 job(s)" and leave the real run going.
    seen = {}

    class FakeCalc:
        base_dir = tmp_path

        def kill(self, *, force):
            seen["force"] = force
            return handles

    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    argv = ["kill", "--config", "c.yaml", "--backend", "b.yaml", *flags]
    assert cli.cmd_kill(build_parser().parse_args(argv)) == 0
    out = capsys.readouterr().out
    assert f"{expected} {tmp_path}" in out
    assert seen["force"] is ("--force" in flags)
    # a user who killed by mistake needs to know the marker is liftable
    assert "resumes" in out


@pytest.mark.parametrize("rmsd_included", [True, False])
def test_analyse_labels_a_ranking_estimate_as_such(
    monkeypatch, tmp_path, capsys, rmsd_included
):
    # Without the RMSD stages the result omits two legs and is off the absolute
    # scale; it used to be printed as dG_bind all the same.
    class FakeCalc:
        base_dir = tmp_path

        def analyse(self):
            return {
                "dg_bind": -14.3,
                "dg_bind_sem": 0.9,
                "rmsd_included": rmsd_included,
            }

    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    argv = ["analyse", "--config", "c.yaml"]
    assert cli.cmd_analyse(build_parser().parse_args(argv)) == 0
    out = capsys.readouterr().out
    if rmsd_included:
        assert out.startswith("dG_bind = -14.30 +/- 0.90 kcal/mol")
    else:
        assert "ranking estimate = -14.30 +/- 0.90 kcal/mol" in out
        assert "restrained free energy estimate" in out
        assert "dG_bind =" not in out


def test_mmgbsa_flags_cover_every_setting():
    """A field added to MmgbsaSettings and not exposed here would be silently
    unreachable from the CLI."""
    from gluebind.analysis.mmgbsa import MmgbsaSettings
    from gluebind.cli import MMGBSA_FLAGS

    assert set(MMGBSA_FLAGS) == set(MmgbsaSettings.model_fields)


def test_bare_mmgbsa_passes_no_settings():
    """Every flag defaults to None, so the model owns the defaults and the two
    cannot drift apart."""
    from gluebind.cli import MMGBSA_FLAGS

    args = build_parser().parse_args(
        ["mmgbsa", "--config", "c.yaml", "--backend", "b.yaml"]
    )
    assert all(getattr(args, field) is None for field in MMGBSA_FLAGS)


def test_mmgbsa_flags_build_the_settings(monkeypatch, tmp_path):
    from gluebind.analysis.mmgbsa import MmgbsaSettings

    seen = {}

    class FakeCalc:
        base_dir = tmp_path

        def mmgbsa(self, settings=None):
            seen["settings"] = settings
            return {"dg_mmgbsa": -12.0, "dg_mmgbsa_sem": 0.4}

    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    args = build_parser().parse_args(
        [
            "mmgbsa",
            "--config",
            "c.yaml",
            "--backend",
            "b.yaml",
            "--igb",
            "8",
            "--discard-ns",
            "5",
        ]
    )
    assert cli.cmd_mmgbsa(args) == 0

    settings = seen["settings"]
    assert settings.igb == 8
    assert settings.discard_ns == 5.0
    # untouched fields keep the model's own defaults
    assert settings.n_frames == MmgbsaSettings().n_frames


def test_bare_mmgbsa_hands_the_method_nothing(monkeypatch, tmp_path):
    seen = {}

    class FakeCalc:
        base_dir = tmp_path

        def mmgbsa(self, settings=None):
            seen["settings"] = settings
            return {}

    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: FakeCalc())
    cli.cmd_mmgbsa(
        build_parser().parse_args(
            ["mmgbsa", "--config", "c.yaml", "--backend", "b.yaml"]
        )
    )
    assert seen["settings"] is None


def test_mmgbsa_rejects_an_unsupported_gb_model():
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["mmgbsa", "--config", "c.yaml", "--backend", "b.yaml", "--igb", "3"]
        )


def test_mmgbsa_exposes_only_one_salt_concentration():
    """The method accepts saltcon_M and ion_concentration_M and raises when
    they disagree; the CLI offers one, so that conflict cannot arise."""
    parser = build_parser()
    args = parser.parse_args(
        ["mmgbsa", "--config", "c.yaml", "--backend", "b.yaml", "--saltcon", "0.15"]
    )
    assert args.saltcon_M == 0.15
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "mmgbsa",
                "--config",
                "c.yaml",
                "--backend",
                "b.yaml",
                "--ion-concentration",
                "0.15",
            ]
        )


def test_convergence_needs_no_backend():
    """It re-runs WHAM on the driver, submitting nothing."""
    args = build_parser().parse_args(["convergence", "--config", "c.yaml"])
    assert not hasattr(args, "backend")


def test_convergence_defaults_match_the_method():
    from gluebind.analysis.convergence import SAMPLING_POINTS

    args = build_parser().parse_args(["convergence", "--config", "c.yaml"])
    assert args.points == SAMPLING_POINTS
    assert args.sampling_times is None
    assert args.r_star is None


def _fake_convergence(monkeypatch, tmp_path, verdicts):
    class FakeCalc:
        base_dir = tmp_path

        def convergence(self, **kwargs):
            self.kwargs = kwargs
            return {"verdicts": verdicts}

    calc = FakeCalc()
    import gluebind.cli as cli

    monkeypatch.setattr(cli, "_calculation", lambda args, **kw: calc)
    return calc


def test_a_failing_repeat_is_reported_but_is_not_an_error(
    monkeypatch, tmp_path, capsys
):
    """The criterion is strict and failures are common, so exiting non-zero
    would be the usual outcome and would teach people to ignore it. The
    analysis succeeded; the verdict is its result, not its status."""
    _fake_convergence(
        monkeypatch,
        tmp_path,
        [
            {
                "cv_type": "separation",
                "replicate": 2,
                "converged": False,
                "gap_kcal_mol": 3.1,
                "check_time_ns": 24.0,
            },
            {
                "cv_type": "rmsd",
                "replicate": 1,
                "converged": True,
                "gap_kcal_mol": 0.2,
                "check_time_ns": 16.0,
            },
        ],
    )
    import gluebind.cli as cli

    code = cli.cmd_convergence(
        build_parser().parse_args(["convergence", "--config", "c.yaml"])
    )
    assert code == 0
    out = capsys.readouterr().out
    # report_convergence already warns, naming the repeats and their gaps, so
    # the command says nothing further - the alternative is doubled output in
    # what is the common case.
    assert "repeat 2" not in out
    assert "converged" not in out
    assert "written to" in out


def test_convergence_exits_zero_when_every_repeat_converged(
    monkeypatch, tmp_path, capsys
):
    _fake_convergence(
        monkeypatch,
        tmp_path,
        [
            {
                "cv_type": "rmsd",
                "replicate": 1,
                "converged": True,
                "gap_kcal_mol": 0.2,
                "check_time_ns": 16.0,
            }
        ],
    )
    import gluebind.cli as cli

    code = cli.cmd_convergence(
        build_parser().parse_args(["convergence", "--config", "c.yaml"])
    )
    assert code == 0
    assert "1 repeat(s) converged" in capsys.readouterr().out


def test_convergence_passes_its_flags_through(monkeypatch, tmp_path):
    calc = _fake_convergence(monkeypatch, tmp_path, [])
    import gluebind.cli as cli

    cli.cmd_convergence(
        build_parser().parse_args(
            [
                "convergence",
                "--config",
                "c.yaml",
                "--sampling-times",
                "10",
                "20",
                "--r-star",
                "2.4",
                "--wham-binary",
                "/opt/wham",
            ]
        )
    )
    assert calc.kwargs["sampling_times_ns"] == [10.0, 20.0]
    assert calc.kwargs["r_star_nm"] == 2.4
    assert calc.kwargs["wham_binary"] == "/opt/wham"


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_the_help_says_run_blocks_and_how_to_detach():
    """A user who does not expect a days-long foreground process will kill it."""
    help_text = build_parser().format_help() + build_parser().description
    assert "nohup" in help_text
    assert "resume" in help_text.lower()


# ---- exit codes ------------------------------------------------------------


def _patch_handler(monkeypatch, command, handler):
    """Replace one command's implementation, leaving the parser untouched."""
    from gluebind.cli import COMMANDS

    monkeypatch.setitem(COMMANDS, command, handler)


def test_success_exits_zero(monkeypatch):
    _patch_handler(monkeypatch, "analyse", lambda args: 0)
    assert main(["analyse", "--config", "c.yaml"]) == 0


def test_a_failure_exits_nonzero_with_a_message(monkeypatch, capsys):
    def boom(args):
        raise RuntimeError("no prepared system")

    _patch_handler(monkeypatch, "analyse", boom)
    assert main(["analyse", "--config", "c.yaml"]) == 1
    assert "no prepared system" in capsys.readouterr().err


def test_a_stop_request_is_not_a_failure(monkeypatch, capsys):
    """Stopping is an instruction the user gave, and the run is resumable."""
    from gluebind.stop import StopRequested

    def stopped(args):
        raise StopRequested("stop requested")

    _patch_handler(monkeypatch, "run", stopped)
    assert main(["run", "--config", "c.yaml", "--backend", "b.yaml"]) == 0
    assert "stopped" in capsys.readouterr().err


def test_an_interrupt_reports_that_work_is_resumable(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    _patch_handler(monkeypatch, "run", interrupted)
    assert main(["run", "--config", "c.yaml", "--backend", "b.yaml"]) == 130
    assert "resume" in capsys.readouterr().err
