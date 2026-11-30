"""Tests for the analysis context: output locations, the window record, and the
best-effort wrapper that keeps a failing QC step from losing the free energy."""

import pathlib
import warnings

import pytest

from gluebind.analysis.context import (
    ANALYSIS_DIRNAME,
    AnalysisContext,
    WindowSeries,
    best_effort,
    clear_plots,
)


def _series(stage="receptor_bound", replicate=1, centre=0.0, red=True):
    raw = pathlib.Path(f"/run/{stage}/run_{replicate:02d}/{centre}A/cv_timeseries.dat")
    return WindowSeries(
        stage_name=stage,
        cv_type="rmsd",
        dof=None,
        replicate=replicate,
        label=f"{centre}A",
        centre=centre,
        force_constant=5.0,
        raw_path=raw,
        used_path=raw.parent / "RED" / raw.name if red else raw,
    )


def test_red_applied_distinguishes_a_truncated_copy_from_the_raw_file():
    assert _series(red=True).red_applied
    assert not _series(red=False).red_applied


def test_analysis_dir_is_created_under_the_run_root(tmp_path):
    ctx = AnalysisContext(tmp_path, config=None)
    assert ctx.analysis_dir == tmp_path / ANALYSIS_DIRNAME
    assert ctx.analysis_dir.is_dir()


def test_subdir_is_created_under_the_analysis_dir(tmp_path):
    ctx = AnalysisContext(tmp_path, config=None)
    assert ctx.subdir("pmfs") == tmp_path / ANALYSIS_DIRNAME / "pmfs"
    assert ctx.subdir("pmfs").is_dir()


def test_series_lookup_by_stage_and_replicate():
    entries = {
        ("receptor_bound", 1): [_series(centre=0.0), _series(centre=0.2)],
        ("receptor_bound", 2): [_series(replicate=2, centre=0.0)],
    }
    ctx = AnalysisContext("/run", config=None, series=entries)

    assert [s.centre for s in ctx.series_for("receptor_bound", 1)] == [0.0, 0.2]
    assert len(ctx.series_for("receptor_bound", 2)) == 1
    assert ctx.series_for("receptor_bound", 3) == []  # absent, not an error
    assert len(list(ctx.all_series())) == 3
    assert ctx.stage_names() == ["receptor_bound"]


def test_series_for_returns_a_copy_so_a_step_cannot_corrupt_the_record():
    entries = {("receptor_bound", 1): [_series()]}
    ctx = AnalysisContext("/run", config=None, series=entries)
    ctx.series_for("receptor_bound", 1).clear()
    assert len(ctx.series_for("receptor_bound", 1)) == 1


def test_two_contexts_do_not_share_a_default_series_record():
    first = AnalysisContext("/a", config=None)
    first.series[("s", 1)] = [_series()]
    assert AnalysisContext("/b", config=None).series == {}


# ---- clear_plots -----------------------------------------------------------


def _populated_run(tmp_path):
    """A run directory with analysis output and unrelated prep artefacts."""
    analysis = tmp_path / ANALYSIS_DIRNAME
    (analysis / "pmfs").mkdir(parents=True)
    (analysis / "cv_histograms").mkdir(parents=True)
    (analysis / "analysis.json").write_text("{}")
    (analysis / "red_times.csv").write_text("stage,ns\n")
    (analysis / "gpu_hours.png").write_bytes(b"x")
    (analysis / "pmfs" / "separation_run01.png").write_bytes(b"x")
    (analysis / "cv_histograms" / "rmsd.png").write_bytes(b"x")
    (analysis / "cv_histograms" / "overlap_quality.csv").write_text("pair,ovl\n")
    # preparation artefacts, which no re-analysis would put back
    prep = tmp_path / "prep" / "run_01"
    prep.mkdir(parents=True)
    (prep / "rmsf_receptor.png").write_bytes(b"x")
    (tmp_path / "stray.png").write_bytes(b"x")
    return analysis


def test_clear_plots_removes_figures_and_reports_them(tmp_path):
    analysis = _populated_run(tmp_path)

    removed = clear_plots(analysis)

    assert sorted(p.name for p in removed) == [
        "gpu_hours.png",
        "rmsd.png",
        "separation_run01.png",
    ]
    assert not any(analysis.rglob("*.png"))


def test_clear_plots_keeps_the_data_files(tmp_path):
    analysis = _populated_run(tmp_path)

    clear_plots(analysis)

    assert (analysis / "analysis.json").is_file()
    assert (analysis / "red_times.csv").is_file()
    assert (analysis / "cv_histograms" / "overlap_quality.csv").is_file()


def test_clear_plots_does_not_reach_outside_the_analysis_dir(tmp_path):
    """The prep RMSF and Boresch figures are not analysis output."""
    analysis = _populated_run(tmp_path)

    clear_plots(analysis)

    assert (tmp_path / "prep" / "run_01" / "rmsf_receptor.png").is_file()
    assert (tmp_path / "stray.png").is_file()


def test_clear_plots_prunes_emptied_directories_but_keeps_the_root(tmp_path):
    analysis = _populated_run(tmp_path)

    clear_plots(analysis)

    assert not (analysis / "pmfs").exists()  # held only figures
    assert (analysis / "cv_histograms").is_dir()  # still holds a CSV
    assert analysis.is_dir()


def test_clear_plots_prunes_a_directory_of_empty_directories(tmp_path):
    analysis = tmp_path / ANALYSIS_DIRNAME
    (analysis / "smd" / "run_01").mkdir(parents=True)
    (analysis / "smd" / "run_01" / "pull.png").write_bytes(b"x")

    clear_plots(analysis)

    # run_01 empties, then smd, which held nothing but run_01
    assert not (analysis / "smd").exists()


def test_clear_plots_is_a_no_op_when_nothing_was_analysed(tmp_path):
    assert clear_plots(tmp_path / ANALYSIS_DIRNAME) == []


def test_clear_plots_ignores_a_png_suffix_on_a_directory(tmp_path):
    analysis = tmp_path / ANALYSIS_DIRNAME
    (analysis / "odd.png").mkdir(parents=True)

    assert clear_plots(analysis) == []
    assert (analysis / "odd.png").is_dir()


def test_best_effort_warns_and_continues_when_a_step_fails():
    reached = []
    with pytest.warns(UserWarning, match="plot_pmfs"):
        with best_effort("plot_pmfs"):
            raise RuntimeError("no display")
        reached.append("after")
    assert reached == ["after"]  # the caller keeps going


def test_best_effort_is_silent_when_the_step_succeeds():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with best_effort("plot_pmfs"):
            pass


def test_best_effort_does_not_swallow_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        with best_effort("plot_pmfs"):
            raise KeyboardInterrupt
