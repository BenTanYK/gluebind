"""Tests for the RED equilibration-time report.

The central claim is that RED's discard is recoverable without the sampling
path persisting it: a truncated timeseries keeps the original sample indices,
so its first index is the number of samples dropped.
"""

import csv
import dataclasses
import warnings

import numpy as np
import pytest

from gluebind.analysis.context import AnalysisContext, WindowSeries
from gluebind.analysis.pmf import RED_MAX_SAMPLES
from gluebind.analysis.red_times import (
    RED_TIMES_FILENAME,
    count_samples,
    first_sample_index,
    ns_per_sample,
    red_discard_rows,
    report_red_times,
    write_red_times,
)
from gluebind.config import CalculationConfig

INPUTS = {
    "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
    "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
}


def _config(**sampling):
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    for key, value in sampling.items():
        setattr(cfg.sampling, key, value)
    return cfg


def _timeseries(path, n_samples, *, start=0):
    """A window timeseries in the worker's format: [sample_index, cv_value]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    index = np.arange(start, start + n_samples, dtype=float)
    np.savetxt(path, np.column_stack([index, np.linspace(1.0, 1.2, n_samples)]))
    return path


def _series(tmp_path, *, cv_type="rmsd", stage="receptor_bound", recorded=100, cut=30):
    """One window whose RED copy drops the first ``cut`` samples."""
    base = tmp_path / stage / "run_01" / "0A"
    raw = _timeseries(base / "cv_timeseries.dat", recorded)
    if cut is None:
        used, method = raw, "none"
    else:
        used = _timeseries(
            base / "RED" / "cv_timeseries.dat", recorded - cut, start=cut
        )
        method = "detected"
    return WindowSeries(
        stage_name=stage,
        cv_type=cv_type,
        dof=None,
        replicate=1,
        label="0A",
        centre=0.0,
        force_constant=5.0,
        raw_path=raw,
        used_path=used,
        red_method=method,
    )


def _context(tmp_path, series, config=None):
    return AnalysisContext(
        tmp_path,
        config or _config(),
        series={(s.stage_name, s.replicate): [s] for s in series},
    )


def test_ns_per_sample_from_the_recording_interval():
    # 125 steps x 4 fs = 500 fs = 0.0005 ns
    assert ns_per_sample(_config()) == pytest.approx(0.0005)
    assert ns_per_sample(
        _config(sample_interval_steps=250, timestep_fs=2.0)
    ) == pytest.approx(0.0005)


def test_first_sample_index_reads_only_the_first_row(tmp_path):
    path = _timeseries(tmp_path / "cv.dat", 50, start=17188)
    assert first_sample_index(path) == 17188


def test_first_sample_index_is_none_for_an_empty_file(tmp_path):
    (tmp_path / "empty.dat").write_text("")
    assert first_sample_index(tmp_path / "empty.dat") is None


def test_count_samples_ignores_blank_and_comment_lines(tmp_path):
    path = tmp_path / "cv.dat"
    path.write_text("# header\n0 1.0\n\n1 1.1\n2 1.2\n")
    assert count_samples(path) == 3


def test_red_discard_is_recovered_by_differencing(tmp_path):
    """The truncated copy keeps the original indices, so its first index is the
    number of samples RED removed."""
    series = _series(tmp_path, recorded=100, cut=30)
    (row,) = red_discard_rows(_context(tmp_path, [series]))

    assert row["red_applied"] is True
    assert row["samples_recorded"] == 100
    assert row["samples_discarded"] == 30
    assert row["samples_used"] == 70
    assert row["red_discard_ns"] == pytest.approx(30 * 0.0005)


def test_fixed_and_red_discards_are_reported_separately(tmp_path):
    """They stack: the fixed amount goes before recording begins, so it cannot
    be read off the file, and RED then truncates what was recorded."""
    cfg = _config()
    cfg.sampling.rmsd.equil_discard_ns = 1.0
    series = _series(tmp_path, recorded=100, cut=30)

    (row,) = red_discard_rows(_context(tmp_path, [series], cfg))

    assert row["fixed_discard_ns"] == pytest.approx(1.0)
    assert row["red_discard_ns"] == pytest.approx(0.015)
    assert row["total_discard_ns"] == pytest.approx(1.015)


def test_a_window_without_red_reports_no_red_discard(tmp_path):
    series = _series(tmp_path, cv_type="boresch", stage="thetaA", cut=None)
    (row,) = red_discard_rows(_context(tmp_path, [series]))

    assert row["red_applied"] is False
    assert row["samples_discarded"] == 0
    assert row["red_discard_ns"] == 0.0
    assert row["samples_used"] == row["samples_recorded"]


def test_red_method_distinguishes_a_fallback_from_a_detection(tmp_path):
    """Both truncate; only one is a measured equilibration time."""
    detected = _series(tmp_path, stage="receptor_bound", cut=30)
    fallback = dataclasses.replace(
        _series(tmp_path, stage="target_bulk", cut=30), red_method="fallback"
    )

    rows = {
        r["stage"]: r
        for r in red_discard_rows(_context(tmp_path, [detected, fallback]))
    }

    # identical discards, different meaning
    assert rows["receptor_bound"]["red_discard_ns"] == pytest.approx(
        rows["target_bulk"]["red_discard_ns"]
    )
    assert rows["receptor_bound"]["red_method"] == "detected"
    assert rows["target_bulk"]["red_method"] == "fallback"


def test_a_detection_against_reds_discard_cap_is_flagged(tmp_path):
    """Reaching the cap is a symptom to investigate, not a number to trust: the
    window arrived unequilibrated, or RED is misbehaving on this CV."""
    at_limit = _series(
        tmp_path, stage="slow", recorded=RED_MAX_SAMPLES + 5000, cut=RED_MAX_SAMPLES
    )
    (row,) = red_discard_rows(_context(tmp_path, [at_limit]))

    assert row["red_saturated"] is True


def test_an_ordinary_detection_is_not_flagged_as_saturated(tmp_path):
    (row,) = red_discard_rows(_context(tmp_path, [_series(tmp_path, cut=30)]))
    assert row["red_saturated"] is False


def test_a_fallback_is_never_flagged_as_saturated(tmp_path):
    """Saturation describes how far RED looked; a fallback never looked."""
    series = dataclasses.replace(
        _series(tmp_path, recorded=RED_MAX_SAMPLES + 5000, cut=RED_MAX_SAMPLES),
        red_method="fallback",
    )
    (row,) = red_discard_rows(_context(tmp_path, [series]))
    assert row["red_saturated"] is False


def test_report_warns_about_fallbacks(tmp_path):
    series = dataclasses.replace(_series(tmp_path), red_method="fallback")
    with pytest.warns(UserWarning, match="found no equilibration"):
        report_red_times(_context(tmp_path, [series]))


def test_report_warns_separately_when_red_was_unavailable(tmp_path):
    """Pointing at the environment, not at the sampling."""
    series = dataclasses.replace(_series(tmp_path), red_method="unavailable")
    with pytest.warns(UserWarning, match="not installed"):
        report_red_times(_context(tmp_path, [series]))


def test_report_warns_about_saturated_detections(tmp_path):
    series = _series(tmp_path, recorded=RED_MAX_SAMPLES + 5000, cut=RED_MAX_SAMPLES)
    with pytest.warns(UserWarning, match="hit RED's discard cap"):
        report_red_times(_context(tmp_path, [series]))


def test_report_is_quiet_when_every_window_was_detected_cleanly(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_red_times(_context(tmp_path, [_series(tmp_path, cut=30)]))


def test_write_red_times_round_trips(tmp_path):
    rows = red_discard_rows(_context(tmp_path, [_series(tmp_path)]))
    path = write_red_times(rows, tmp_path / RED_TIMES_FILENAME)

    with open(path) as handle:
        loaded = list(csv.DictReader(handle))
    assert len(loaded) == 1
    assert loaded[0]["stage"] == "receptor_bound"
    assert int(loaded[0]["samples_discarded"]) == 30


def test_report_writes_a_csv_and_a_histogram(tmp_path):
    series = [
        _series(tmp_path, stage="receptor_bound", cut=30),
        _series(tmp_path, stage="separation", cv_type="separation", cut=10),
    ]
    report = report_red_times(_context(tmp_path, series))

    assert report["csv"].is_file()
    assert report["plot"] is not None and report["plot"].is_file()
    assert len(report["rows"]) == 2


def test_report_writes_no_histogram_when_red_ran_nowhere(tmp_path):
    """A CSV is still useful - it carries the fixed discards - but a histogram
    of an empty distribution would be a blank figure."""
    series = _series(tmp_path, cv_type="boresch", stage="thetaA", cut=None)
    report = report_red_times(_context(tmp_path, [series]))

    assert report["csv"].is_file()
    assert report["plot"] is None
