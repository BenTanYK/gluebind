"""Slurm end-to-end validation of the full geometric-route pipeline on 1FAP.

The pytest driver runs on the login node. ``Calculation`` dispatches raw system
construction, equilibration, steered MD, and every umbrella window through
``SlurmBackend``. It therefore validates the real installed stack, including
shared filesystem paths, scheduler submission, CUDA/OpenMM, and resume.

The short sampling schedule is a machinery check, not a converged free-energy
calculation: WHAM may legitimately produce ``NaN`` when its windows lack overlap.
"""

import os
import pathlib
import uuid

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slurm]

# analyse() defaults r* to just inside the outermost separation window, which this
# schedule cannot support: at 0.01 ns a window writes ~20 CV samples, so the
# outermost one never reaches that far and WHAM leaves those bins unsampled.
# Integrating to a separation the windows actually visited keeps the machinery
# check deterministic without paying for converged sampling.
R_STAR_NM = 2.8


def _e2e_config(fap_inputs):
    from gluebind.config.calculation import CalculationConfig

    cfg = CalculationConfig.model_validate(
        {
            "inputs": {
                "receptor": fap_inputs["receptor"],
                "target": fap_inputs["target"],
                "glue": fap_inputs["glue"],
            },
            "prep": {
                "minimisation_steps": 1000,
                "nvt_heat_ns": 0.1,
                "npt_ns": 0.1,
                "equilibration_ns": 0.1,
            },
        }
    )
    s = cfg.sampling
    s.ensemble_size = 1
    # One frame per ps: the default (100 ps) leaves this 0.1 ns production run
    # a single frame, on which RMSF finds no anchor candidates at all.
    s.production_trajectory_interval_steps = 250
    for sub in (s.rmsd, s.boresch, s.separation):
        sub.sampling_time_ns = 0.01
        sub.equil_discard_ns = 0.0
        # A window this short records ~20 CV samples, where equilibration
        # detection means nothing: RED either truncates arbitrarily or fails,
        # and its fallback then clamps to discarding 90% of them. Keeping all
        # of it leaves WHAM the most data this schedule can give.
        sub.apply_red = False
    return cfg


def _calc(cfg, base_dir, slurm):
    from gluebind.backend import SlurmBackend
    from gluebind.runners import Calculation

    return Calculation.from_config(
        cfg,
        SlurmBackend(slurm),
        base_dir=base_dir,
        scheduler_config=slurm,
        platform="CUDA",
        poll_interval=slurm.queue_check_interval,
    )


def _record_submissions(calc) -> list[str]:
    """Record the work directory of every job ``calc`` submits from now on."""
    submitted = []
    submit = calc.backend.submit

    def recording_submit(spec):
        submitted.append(spec.work_dir)
        return submit(spec)

    calc.backend.submit = recording_submit
    return submitted


def _run_dir() -> pathlib.Path:
    """Return a shared-filesystem directory, preserving Slurm logs for diagnosis."""
    explicit = os.environ.get("GLUEBIND_TEST_RUN_DIR")
    if explicit:
        return pathlib.Path(explicit).resolve()
    root = pathlib.Path(
        os.environ.get("GLUEBIND_TEST_RUN_ROOT", ".pytest-slurm")
    ).resolve()
    return root / f"1fap-e2e-{uuid.uuid4().hex}"


def test_full_pipeline_and_resume(bss, wham_binary, fap_inputs, slurm_config):
    cfg = _e2e_config(fap_inputs)
    run_dir = _run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)

    # run() self-prepares and self-defaults the WHAM provider for Boresch
    # feedback. All computational work is submitted through Slurm.
    calc = _calc(cfg, run_dir, slurm_config)
    calc.run()
    result = calc.analyse(r_star_nm=R_STAR_NM)
    assert result["rmsd_included"] is True
    assert "dg_bind" in result

    # Resume must re-use all completed work, so it must submit nothing. Counted
    # at the backend, which every job goes through: comparing job scripts on
    # disk could not see a resubmission, which rewrites its script in place.
    resumed = _calc(cfg, run_dir, slurm_config)
    submitted = _record_submissions(resumed)
    resumed.run()
    assert submitted == [], f"resume resubmitted: {submitted}"
    result2 = resumed.analyse(r_star_nm=R_STAR_NM)
    assert result2["rmsd_included"] is True
    assert result2["dg_bind"] == pytest.approx(result["dg_bind"])

    # A window that lost its result must be rerun, and nothing else: resume
    # decides completion window by window, from what is on disk.
    victim = sorted(run_dir.glob("rmsd/*/run_*/*/result.json"))[0]
    victim.unlink()
    repaired = _calc(cfg, run_dir, slurm_config)
    submitted = _record_submissions(repaired)
    repaired.run()
    assert [pathlib.Path(d).resolve() for d in submitted] == [
        victim.parent.resolve()
    ], f"resume after losing {victim} submitted: {submitted}"
    assert victim.exists()
    # The rerun window samples afresh, so only the pipeline is checked here.
    result3 = repaired.analyse(r_star_nm=R_STAR_NM)
    assert result3["rmsd_included"] is True
    assert "dg_bind" in result3
