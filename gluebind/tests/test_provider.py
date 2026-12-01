"""Tests for the WHAM PMF provider - unit conversion and a full local run driven
by a fake ``wham`` binary (so no real WHAM install is needed)."""

import warnings

import numpy as np
import pytest

from gluebind.analysis.provider import WhamPmfProvider, wham_units
from gluebind.config import CalculationConfig
from gluebind.runners.stage import Stage

INPUTS = {
    "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
    "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
}


def test_wham_units_boresch_unchanged():
    assert wham_units("boresch", 1.05, 100.0) == (1.05, 100.0)


def test_wham_units_rmsd_converts_angstrom_to_nm():
    centre, k = wham_units("rmsd", 2.0, 5.0)
    assert centre == pytest.approx(0.2)  # Å -> nm
    assert k == pytest.approx(500.0)  # Å^-2 -> nm^-2


def test_wham_units_separation_centre_nm_k_converted():
    centre, k = wham_units("separation", 1.5, 10.0)
    assert centre == pytest.approx(1.5)  # already nm
    assert k == pytest.approx(1000.0)


def test_wham_units_unknown_raises():
    with pytest.raises(ValueError):
        wham_units("bogus", 1.0, 1.0)


def test_the_provider_takes_no_backend():
    """Analysis runs on the driver. It is CPU and I/O work, not MD, so there is
    no execution location to choose and no backend to hand it."""
    import inspect

    parameters = inspect.signature(WhamPmfProvider.__init__).parameters
    assert "location" not in parameters
    assert "backend" not in parameters


def _fake_wham(tmp_path):
    """An executable stand-in for Grossfield wham: writes a fixed pmf.txt."""
    path = tmp_path / "wham"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "open(sys.argv[8], 'w').write('0.0 1.0\\n0.5 0.25\\n1.0 0.0\\n')\n"
    )
    path.chmod(0o755)
    return path


def test_provider_local_run_with_fake_binary(tmp_path):
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    cfg.sampling.ensemble_size = 2

    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [0.0, 0.2], 2: [0.0, 0.2]},
        # not used; timeseries are written directly
        spec_builders={1: lambda **kwargs: None, 2: lambda **kwargs: None},
    )
    # write each replicate's per-window CV timeseries
    for window in stage.all_windows():
        window.base_dir.mkdir(parents=True)
        np.savetxt(
            window.base_dir / "cv_timeseries.dat",
            np.array([[0, 0.1], [1, 0.12], [2, 0.11]]),
        )

    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    cv, pmf, replicate_pmfs = provider(stage)

    assert len(cv) == 3 and len(pmf) == 3
    assert len(replicate_pmfs) == 2  # one PMF per replicate, for the SEM estimate
    assert np.allclose(cv, [0.0, 0.5, 1.0])
    # two replicate metafiles + PMFs were produced
    assert (stage.base_dir / "metafile_run01.txt").exists()
    assert (stage.base_dir / "metafile_run02.txt").exists()


def test_provider_records_the_series_it_resolved(tmp_path):
    """The QC steps read the provider's record instead of re-deriving paths.

    Recording what WHAM actually consumed is what stops a second path-resolution
    implementation drifting away from this one.
    """
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    cfg.sampling.ensemble_size = 2
    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [0.0, 0.2], 2: [0.0, 0.2]},
        spec_builders={1: lambda **kwargs: None, 2: lambda **kwargs: None},
    )
    for window in stage.all_windows():
        window.base_dir.mkdir(parents=True)
        np.savetxt(
            window.base_dir / "cv_timeseries.dat",
            np.column_stack([np.arange(40), np.linspace(0.0, 0.2, 40)]),
        )

    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    provider(stage)

    assert set(provider.series) == {("receptor_bound", 1), ("receptor_bound", 2)}
    recorded = provider.series[("receptor_bound", 1)]
    assert [s.centre for s in recorded] == [0.0, 0.2]
    assert all(s.cv_type == "rmsd" and s.dof is None for s in recorded)
    # config units, not the nm/rad WHAM was handed
    assert recorded[0].force_constant == cfg.sampling.rmsd.force_constant
    # RMSD applies RED, so the two paths differ and both are kept
    assert all(s.red_applied for s in recorded)
    assert recorded[0].raw_path.name == "cv_timeseries.dat"
    assert recorded[0].used_path.parent.name == "RED"

    # the metafile points at the file WHAM read, which is the truncated one
    metafile = (stage.base_dir / "metafile_run01.txt").read_text().split("\n")[0]
    assert metafile.split()[0] == str(recorded[0].used_path)


def test_provider_series_coincide_when_red_is_disabled(tmp_path):
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    assert not cfg.sampling.boresch.apply_red
    stage = Stage(
        tmp_path / "boresch" / "thetaA",
        cv_type="boresch",
        name="thetaA",
        dof="thetaA",
        centres={1: [1.0]},
        spec_builders={1: lambda **kwargs: None},
    )
    window = stage.windows_for(1)[0]
    window.base_dir.mkdir(parents=True)
    np.savetxt(
        window.base_dir / "cv_timeseries.dat",
        np.column_stack([np.arange(10), np.linspace(1.0, 1.1, 10)]),
    )

    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    provider(stage)

    (recorded,) = provider.series[("thetaA", 1)]
    assert recorded.dof == "thetaA"
    assert not recorded.red_applied
    assert recorded.raw_path == recorded.used_path


def test_resolve_timeseries_red_truncates_rmsd(tmp_path):
    # RMSD timeseries are RED-truncated into a RED/ subdir before WHAM.
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [0.0]},
        spec_builders={1: lambda **kwargs: None},
    )
    window = stage.windows_for(1)[0]
    run_dir = window.base_dir
    run_dir.mkdir(parents=True)
    np.savetxt(
        run_dir / "cv_timeseries.dat",
        np.column_stack([np.arange(100), np.linspace(0, 1, 100)]),
    )

    assert cfg.sampling.rmsd.apply_red  # the RMSD default
    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    raw, used, method = provider._resolve_timeseries(stage, window)

    assert method in {"detected", "fallback"}
    assert used.as_posix().endswith("RED/cv_timeseries.dat")
    assert (run_dir / "RED" / "cv_timeseries.dat").exists()
    assert np.loadtxt(used).shape[0] <= 100  # truncated (RED or the fixed fallback)
    # the untruncated file is kept, so the QC steps can recover the discard by
    # differencing it against the truncated copy
    assert raw == run_dir / "cv_timeseries.dat"
    assert np.loadtxt(raw).shape[0] == 100


def test_resolve_timeseries_uses_raw_when_the_schedule_disables_red(tmp_path):
    # Boresch keeps the raw timeseries (its 1 ns equilibration is already
    # dropped), which is now its schedule's apply_red default rather than a rule
    # baked into the provider.
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    assert not cfg.sampling.boresch.apply_red
    stage = Stage(
        tmp_path / "boresch" / "thetaA",
        cv_type="boresch",
        name="thetaA",
        dof="thetaA",
        centres={1: [1.0]},
        spec_builders={1: lambda **kwargs: None},
    )
    window = stage.windows_for(1)[0]
    run_dir = window.base_dir
    run_dir.mkdir(parents=True)
    ts = run_dir / "cv_timeseries.dat"
    np.savetxt(ts, np.column_stack([np.arange(10), np.linspace(1.0, 1.1, 10)]))

    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    raw, used, method = provider._resolve_timeseries(stage, window)

    assert used == ts
    assert raw == used  # no truncation, so the two coincide
    assert method == "none"
    assert not (run_dir / "RED").exists()

    # and turning it on for Boresch is now possible, which it was not before
    cfg.sampling.boresch.apply_red = True
    _raw, used, method = provider._resolve_timeseries(stage, window)
    assert used.as_posix().endswith("RED/cv_timeseries.dat")
    assert method != "none"


def _rmsd_stage_with_timeseries(tmp_path, n_samples=100):
    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [0.0]},
        spec_builders={1: lambda **kwargs: None},
    )
    window = stage.windows_for(1)[0]
    window.base_dir.mkdir(parents=True)
    np.savetxt(
        window.base_dir / "cv_timeseries.dat",
        np.column_stack([np.arange(n_samples), np.linspace(0, 1, n_samples)]),
    )
    return stage, window


def test_a_missing_red_package_is_not_reported_as_no_equilibration(
    tmp_path, monkeypatch
):
    """An absent dependency and a window RED cannot resolve both truncate, but
    one is an environment problem and the other a sampling one."""
    import gluebind.analysis.pmf as pmf_mod

    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    stage, window = _rmsd_stage_with_timeseries(tmp_path)

    def missing(*args, **kwargs):
        raise ImportError("No module named 'red'")

    monkeypatch.setattr(pmf_mod, "detect_equilibration", missing)
    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    with pytest.warns(UserWarning, match="not installed"):
        _raw, _used, method = provider._resolve_timeseries(stage, window)

    assert method == "unavailable"


def test_a_fallback_warns_where_it_happens_not_only_in_the_report(
    tmp_path, monkeypatch
):
    """free_energy() alone must say so - that is the path CalcSet takes for
    every system, and report_red_times() only runs from analyse()."""
    import gluebind.analysis.pmf as pmf_mod

    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    stage, window = _rmsd_stage_with_timeseries(tmp_path)
    monkeypatch.setattr(
        pmf_mod,
        "detect_equilibration",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no equilibration")),
    )
    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))

    with pytest.warns(UserWarning, match="found no equilibration"):
        provider._resolve_timeseries(stage, window)


def test_a_stage_warns_once_however_many_windows_fall_back(tmp_path, monkeypatch):
    """A stage of 200 windows should not emit 200 identical warnings."""
    import gluebind.analysis.pmf as pmf_mod

    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    stage, window = _rmsd_stage_with_timeseries(tmp_path)
    monkeypatch.setattr(
        pmf_mod,
        "detect_equilibration",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no equilibration")),
    )
    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(5):
            provider._resolve_timeseries(stage, window)

    assert len(caught) == 1


def test_resolve_timeseries_records_a_fallback_as_such(tmp_path, monkeypatch):
    """A fallback truncation looks exactly like a detection of the same length,
    so the method has to be recorded rather than inferred from the discard."""
    import gluebind.analysis.pmf as pmf_mod

    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [0.0]},
        spec_builders={1: lambda **kwargs: None},
    )
    window = stage.windows_for(1)[0]
    window.base_dir.mkdir(parents=True)
    np.savetxt(
        window.base_dir / "cv_timeseries.dat",
        np.column_stack([np.arange(100), np.linspace(0, 1, 100)]),
    )

    def no_equilibration(*args, **kwargs):
        raise RuntimeError("RED found no equilibration")

    monkeypatch.setattr(pmf_mod, "detect_equilibration", no_equilibration)
    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    _raw, used, method = provider._resolve_timeseries(stage, window)

    assert method == "fallback"
    assert used.parent.name == "RED"  # still truncated, just not by detection


def test_provider_metafile_has_converted_units(tmp_path):
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    cfg.sampling.ensemble_size = 1
    stage = Stage(
        tmp_path / "rmsd" / "receptor_bound",
        cv_type="rmsd",
        name="receptor_bound",
        dof=None,
        centres={1: [2.0]},  # Å
        spec_builders={1: lambda **kwargs: None},
    )
    run_dir = stage.windows_for(1)[0].base_dir
    run_dir.mkdir(parents=True)
    np.savetxt(run_dir / "cv_timeseries.dat", np.array([[0, 0.2]]))

    provider = WhamPmfProvider(cfg, wham_binary=str(_fake_wham(tmp_path)))
    provider(stage)

    line = (stage.base_dir / "metafile_run01.txt").read_text().split()
    # centre 2.0 Å -> 0.2 nm, k 5.0 Å^-2 -> 500 nm^-2
    assert float(line[1]) == pytest.approx(0.2)
    assert float(line[2]) == pytest.approx(500.0)
