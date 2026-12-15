"""A thin command line over the three things a run needs: prep, run, analyse.

The package is driven from Python; this adds nothing the API does not already
do, and deliberately keeps no state of its own. Each subcommand is a few lines
around ``Calculation.from_config(...)``, so anything expressible here is
expressible in a script, and the core stays submission-agnostic.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from gluebind.analysis.convergence import SAMPLING_POINTS

DESCRIPTION = """\
Run a gluebind binding free-energy calculation.

A calculation directory holds the inputs named by the config (conventionally
inputs/), a protocol config YAML, and - for prep and run - a scheduler YAML
naming its own type.

  gluebind prep    --config config.yaml --backend backend.yaml
  gluebind run     --config config.yaml --backend backend.yaml
  gluebind analyse --config config.yaml

If the analysis reports poor overlap or a separation PMF that has not
plateaued, extend the stage and rerun - completed windows are skipped:

  gluebind add-windows --config config.yaml --cv separation \\
                       --stage separation --centres 2.15 2.25
  gluebind run --config config.yaml --backend backend.yaml

Separation centres must lie on the SMD snapshot grid (0.05 nm by default),
which has a frame to start each window from: midpoints of the 0.1 nm windows
beyond coarse_from, as here, but not of the 0.05 nm windows before it.

run prepares the system first if needed, then drives the calculation to
completion, which takes hours to days. Use nohup to avoid killing the
calculation after you close the terminal:

  nohup gluebind run --config config.yaml --backend backend.yaml &

Interrupting the driver does not lose work. Completed windows are skipped, so
running the same command again resumes where it stopped. Killing the driver
process leaves its jobs queued, so to stop a calculation properly:

  gluebind kill --config config.yaml --backend backend.yaml
"""


def load_scheduler_config(path: str | pathlib.Path):
    """Load a scheduler config, dispatching on the ``type`` it declares."""
    import yaml

    from gluebind.config import GridEngineConfig, SlurmConfig

    known = {"slurm": SlurmConfig, "grid_engine": GridEngineConfig}
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no scheduler config at {path}")
    data = yaml.safe_load(path.read_text()) or {}
    declared = data.get("type")
    if declared not in known:
        raise ValueError(
            f"{path} must declare which scheduler it configures with a top-level "
            f"'type' of {' or '.join(sorted(known))}"
            + (f", not {declared!r}" if declared is not None else "")
        )
    return known[declared](**data)


def build_backend(scheduler_config):
    """The backend that submits to the scheduler this config describes."""
    from gluebind.backend import GridEngineBackend, SlurmBackend

    backends = {"slurm": SlurmBackend, "grid_engine": GridEngineBackend}
    return backends[scheduler_config.type](scheduler_config)


def _calculation(args, *, needs_backend: bool):
    """A wired calculation from the config and, where needed, the backend.

    Analysis takes no backend: it is CPU and I/O work on the driver, so there
    is nothing to submit. A local stand-in satisfies the constructor without
    requiring a cluster config on a machine that has none.
    """
    from gluebind.backend import LocalBackend
    from gluebind.runners import Calculation

    scheduler_config = None
    if needs_backend:
        scheduler_config = load_scheduler_config(args.backend)
        backend = build_backend(scheduler_config)
    else:
        backend = LocalBackend()
    return Calculation.from_config(
        args.config,
        backend,
        base_dir=args.base_dir,
        scheduler_config=scheduler_config,
    )


def cmd_prep(args) -> int:
    calc = _calculation(args, needs_backend=True)
    calc.prepare(resolve_restraints=not args.no_restraints)
    print(f"prepared {calc.base_dir}")
    if args.no_restraints:
        print(
            "stopped after equilibration; no anchors were selected or persisted. "
            "Inspect prep/run_NN/rmsf_*.dat, set restraints.boresch.anchors in "
            "the config, then run."
        )
    return 0


def cmd_kill(args) -> int:
    calc = _calculation(args, needs_backend=True)
    cancelled = calc.kill(force=args.force)
    # Name the directory, so a kill aimed at the wrong one is visible at once.
    if cancelled:
        print(f"cancellation requested for {len(cancelled)} job(s) in {calc.base_dir}")
    else:
        print(f"no submitted jobs recorded in {calc.base_dir}")
    # The marker outlives this process, so say how to lift it - otherwise a
    # user who killed by mistake has no obvious way back.
    print("further submission is blocked; `gluebind run` clears that and resumes")
    return 0


def cmd_run(args) -> int:
    calc = _calculation(args, needs_backend=True)
    state = calc.run()
    # A stop caught inside run() returns normally rather than raising, so the
    # state is the only thing that says the work is unfinished.
    if state.stage_status.get("_control") == "stopped":
        print(f"stopped {calc.base_dir}; rerun to resume")
        return 0
    print(f"finished {calc.base_dir}")
    return 0


def cmd_add_windows(args) -> int:
    calc = _calculation(args, needs_backend=False)
    added = calc.add_windows(args.cv, args.stage, args.centres)
    target = f"{args.cv}/{args.stage}"
    if not added:
        print(f"nothing to add: every centre is already present in {target}")
        return 0
    new = sorted({window.centre for window in added})
    replicates = len({window.replicate for window in added})
    skipped = [centre for centre in args.centres if centre not in new]
    print(
        f"added to {target}: {', '.join(f'{c:g}' for c in new)} "
        f"(in {replicates} replicate(s))"
    )
    if skipped:
        print(f"already present, skipped: {', '.join(f'{c:g}' for c in skipped)}")
    print("run `gluebind run` to sample the new ones; completed windows are skipped")
    print(
        f"recorded in {calc.base_dir / '.gluebind-state.json'}; the config is "
        "unchanged. To make this grid the protocol for future runs, set "
        f"sampling.{args.cv}.centres in the config yourself."
    )
    return 0


#: ``MmgbsaSettings`` fields exposed as flags. Every flag defaults to None so
#: an unset one is indistinguishable from absent, and the model supplies the
#: default - duplicating defaults here would let the two drift apart.
MMGBSA_FLAGS = (
    "discard_ns",
    "n_frames",
    "igb",
    "radii",
    "saltcon_M",
    "n_blocks",
    "keep_trajectory",
)


def cmd_mmgbsa(args) -> int:
    from gluebind.analysis.mmgbsa import MmgbsaSettings

    calc = _calculation(args, needs_backend=True)
    given = {
        field: getattr(args, field)
        for field in MMGBSA_FLAGS
        if getattr(args, field) is not None
    }
    result = calc.mmgbsa(MmgbsaSettings(**given) if given else None)
    dg = result.get("dg_mmgbsa")
    if dg is not None:
        sem = result.get("dg_mmgbsa_sem")
        spread = "" if sem is None else f" +/- {sem:.2f}"
        print(f"MM/GBSA dG = {dg:.2f}{spread} kcal/mol")
    print(f"written to {calc.base_dir / 'mmgbsa'}")
    return 0


def cmd_convergence(args) -> int:
    calc = _calculation(args, needs_backend=False)
    report = calc.convergence(
        points=args.points,
        sampling_times_ns=args.sampling_times,
        wham_binary=args.wham_binary,
        r_star_nm=args.r_star,
    )
    failed = [v for v in report["verdicts"] if not v["converged"]]
    if not failed:
        # Only the clean case is announced here. Failures already raise a
        # warning naming the repeats and their gaps, and repeating them would
        # double the usual output: the criterion is strict and failures are
        # common.
        print(f"all {len(report['verdicts'])} repeat(s) converged")
    print(f"written to {calc.base_dir / 'analysis' / 'convergence'}")
    # Zero even when repeats fail. The criterion is strict and failures are
    # common, so a non-zero exit would be the usual outcome - which teaches
    # people to ignore it. The analysis succeeded; the verdict is its result,
    # not its status.
    return 0


def cmd_analyse(args) -> int:
    calc = _calculation(args, needs_backend=False)
    result = calc.analyse()
    sem = result.get("dg_bind_sem")
    spread = "" if sem is None else f" +/- {sem:.2f}"
    value = f"{result['dg_bind']:.2f}{spread} kcal/mol"
    if result["rmsd_included"]:
        print(f"dG_bind = {value}")
    else:
        # Without the RMSD legs the number is on another scale; printed as
        # dG_bind it would be read as a standard-state binding free energy.
        print(f"ranking estimate = {value} (restrained free energy estimate)")
        print(
            "RMSD stages were not run (sampling.run_rmsd_us: false), so this is\n"
            "dG_sep + dG_boresch + dG_corr without the RMSD legs: compare it only "
            "with\nother ranking estimates. Set run_rmsd_us: true and rerun to add "
            "them."
        )
    print(f"analysis written to {calc.base_dir / 'analysis'}")
    return 0


#: Dispatch table, looked up at call time so the parser holds a name rather
#: than a bound function - which keeps the commands patchable in tests.
COMMANDS = {
    "prep": cmd_prep,
    "run": cmd_run,
    "kill": cmd_kill,
    "analyse": cmd_analyse,
    "mmgbsa": cmd_mmgbsa,
    "convergence": cmd_convergence,
    "add-windows": cmd_add_windows,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gluebind",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text, *, needs_backend: bool):
        sub = subcommands.add_parser(name, help=help_text, description=help_text)
        sub.add_argument(
            "--config", required=True, help="protocol config YAML for the calculation"
        )
        sub.add_argument(
            "--base-dir",
            default=None,
            help="run directory (default: outputs/ beside the config)",
        )
        if needs_backend:
            sub.add_argument(
                "--backend",
                required=True,
                help="scheduler YAML, declaring type: slurm or type: grid_engine",
            )
        return sub

    prep = add(
        "prep",
        "Prepare the system: parameterise, solvate and equilibrate, without "
        "submitting any umbrella sampling.",
        needs_backend=True,
    )
    prep.add_argument(
        "--no-restraints",
        action="store_true",
        help=(
            "stop after equilibration and write only the CA RMSF reports, "
            "selecting no Boresch anchors. The manual-anchor workflow: inspect "
            "the reports, set restraints.boresch.anchors in the config, then run."
        ),
    )
    add(
        "run",
        "Prepare if needed, then run every sampling stage to completion. Blocks "
        "until the calculation finishes; detach with nohup. Resumes if rerun.",
        needs_backend=True,
    )
    kill = add(
        "kill",
        "Cancel this calculation's queued and running jobs and block further "
        "submission. Work already finished is kept; run again to resume.",
        needs_backend=True,
    )
    kill.add_argument(
        "--force",
        action="store_true",
        help=(
            "cancel even if the run was submitted with a different config, e.g. "
            "one edited since; without it such a run is left alone, in case "
            "--base-dir points at another calculation"
        ),
    )
    add(
        "analyse",
        "Compute the binding free energy and write the analysis. Runs on this "
        "machine and needs no scheduler.",
        needs_backend=False,
    )
    converge = add(
        "convergence",
        "Recompute each leg over growing slices of its windows, forwards and "
        "backwards, to check it has stopped moving. Heavy - one WHAM run per "
        "stage, replicate, sampling time and direction - and needs no "
        "scheduler. Repeats failing the criterion are reported, not treated as "
        "an error: the criterion is strict and failures are common.",
        needs_backend=False,
    )
    converge.add_argument(
        "--points",
        type=int,
        default=SAMPLING_POINTS,
        help=(
            "sampling times per curve, from half the configured window time to "
            "all of it. The default puts the 80%% check point exactly on the "
            "grid; a count where it does not will warn"
        ),
    )
    converge.add_argument(
        "--sampling-times",
        dest="sampling_times",
        nargs="+",
        type=float,
        default=None,
        metavar="NS",
        help="evaluate at these window sampling times instead of a derived grid",
    )
    converge.add_argument(
        "--wham-binary",
        dest="wham_binary",
        default="wham",
        help="the WHAM executable to run (default: wham on PATH)",
    )
    converge.add_argument(
        "--r-star",
        dest="r_star",
        type=float,
        default=None,
        help=(
            "separation r* in nm; defaults per replicate to just inside its "
            "outermost window centre"
        ),
    )

    gbsa = add(
        "mmgbsa",
        "Score the production trajectory with MM/GBSA. An optional end-point "
        "estimate, separate from the umbrella-sampling free energy; with no "
        "flags it uses the defaults.",
        needs_backend=True,
    )
    gbsa.add_argument(
        "--discard-ns",
        dest="discard_ns",
        type=float,
        default=None,
        help="initial production time left out as equilibration (ns)",
    )
    gbsa.add_argument(
        "--n-frames",
        dest="n_frames",
        type=int,
        default=None,
        help="frames scored, evenly spaced over the production after the discard",
    )
    gbsa.add_argument(
        "--igb",
        type=int,
        choices=[1, 2, 5, 7, 8],
        default=None,
        help="generalized Born model",
    )
    gbsa.add_argument("--radii", default=None, help="PB/GB radius set, e.g. mbondi2")
    gbsa.add_argument(
        "--saltcon",
        dest="saltcon_M",
        type=float,
        default=None,
        help=(
            "GB salt concentration (M); defaults to the system's "
            "prep.ion_concentration_M, so the implicit solvent matches the "
            "explicit one"
        ),
    )
    gbsa.add_argument(
        "--n-blocks",
        dest="n_blocks",
        type=int,
        default=None,
        help="contiguous blocks for the block-averaged standard error",
    )
    gbsa.add_argument(
        "--keep-trajectory",
        dest="keep_trajectory",
        action="store_true",
        default=None,
        help="keep the stripped traj.nc after a successful run",
    )

    extend = add(
        "add-windows",
        "Add umbrella-sampling windows to a stage whose overlap the analysis "
        "found wanting, then rerun to sample them. Records them but submits "
        "nothing, so it needs no scheduler.",
        needs_backend=False,
    )
    extend.add_argument(
        "--cv",
        required=True,
        choices=["rmsd", "boresch", "separation"],
        help="collective-variable family the stage belongs to",
    )
    extend.add_argument(
        "--stage",
        required=True,
        help="stage name, e.g. separation, receptor_bound, thetaA",
    )
    extend.add_argument(
        "--centres",
        required=True,
        nargs="+",
        type=float,
        metavar="CENTRE",
        help=(
            "window centres in the config's units (Å for RMSD, nm for "
            "separation, rad for Boresch). Separation centres must lie on the "
            "SMD snapshot grid (sampling.separation.smd_snapshot_spacing, 0.05 "
            "nm by default), which already has a frame to start from."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from gluebind.stop import StopRequested

    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except StopRequested as stop:
        # A stop is a deliberate instruction, not a failure: the run is
        # resumable and the user asked for it.
        print(f"stopped: {stop}", file=sys.stderr)
        return 0
    except KeyboardInterrupt:
        print("interrupted; rerun to resume", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - the CLI boundary reports, not raises
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
