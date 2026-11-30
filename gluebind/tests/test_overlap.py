"""Tests for the CV overlap and coverage checks.

The thresholds here were calibrated against 150 healthy benchmark stages and
two genuine failures, so the tests that matter are the ones pinning that
separation: a healthy stage must stay silent, and a stage with a hole must
warn.
"""

import csv
import warnings

import numpy as np
import pytest

from gluebind.analysis.context import AnalysisContext, WindowSeries
from gluebind.analysis.overlap import (
    GAP_WARN_SD,
    OVERLAP_FILENAME,
    coverage_gap,
    overlap_coefficient,
    report_cv_overlap,
    stage_overlap,
)
from gluebind.config import CalculationConfig

INPUTS = {
    "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
    "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
}


def _windows(centres, *, sd=0.01, n=400, seed=0):
    """Gaussian windows at ``centres``, as a real harmonic restraint gives."""
    rng = np.random.default_rng(seed)
    return [rng.normal(c, sd, n) for c in centres]


def _series(tmp_path, centres, *, cv_type="separation", stage="separation"):
    out = []
    for index, centre in enumerate(centres):
        base = tmp_path / stage / f"{centre}" / str(index)
        base.mkdir(parents=True, exist_ok=True)
        out.append(
            WindowSeries(
                stage_name=stage,
                cv_type=cv_type,
                dof=None,
                replicate=1,
                label=f"{centre:g}nm",
                centre=centre,
                force_constant=10.0,
                raw_path=base / "cv_timeseries.dat",
                used_path=base / "cv_timeseries.dat",
                red_method="none",
            )
        )
    return out


def _write(series_list, samples):
    for series, values in zip(series_list, samples, strict=True):
        np.savetxt(
            series.used_path,
            np.column_stack([np.arange(len(values)), values]),
        )


# ---- the overlap coefficient ----------------------------------------------


def test_identical_windows_overlap_completely():
    values = _windows([1.0])[0]
    assert overlap_coefficient(values, values) == pytest.approx(1.0, abs=1e-9)


def test_disjoint_windows_do_not_overlap():
    a, b = _windows([1.0, 5.0], sd=0.01)
    assert overlap_coefficient(a, b) == pytest.approx(0.0, abs=1e-6)


def test_overlap_is_symmetric():
    a, b = _windows([1.0, 1.02])
    assert overlap_coefficient(a, b) == pytest.approx(overlap_coefficient(b, a))


def test_overlap_is_insensitive_to_bin_count():
    """20, 50 and 100 bins agreed to within 0.005 across every benchmark pair.

    That holds at the sample counts real windows carry - tens of thousands - and
    degrades for sparse ones: the same pair at 400 samples spreads by 0.03,
    since bin occupancy itself becomes noisy.
    """
    a, b = _windows([1.0, 1.015], n=5000)
    values = [overlap_coefficient(a, b, bins=n) for n in (20, 50, 100)]
    assert max(values) - min(values) < 0.02


# ---- the coverage gap ------------------------------------------------------


def test_a_well_covered_stage_has_no_gap():
    # spacing of 2 sd, as a sane window grid gives
    samples = _windows(np.arange(1.0, 1.5, 0.02), sd=0.01)
    assert coverage_gap(samples) == pytest.approx(0.0)


def test_a_missing_stretch_opens_a_gap_far_beyond_the_threshold():
    centres = list(np.arange(1.0, 1.2, 0.02)) + list(np.arange(1.6, 1.8, 0.02))
    assert coverage_gap(_windows(centres, sd=0.01)) > GAP_WARN_SD


def test_a_single_empty_bin_does_not_count_as_a_gap():
    """Noise is one bin wide; the real failures spanned 132 and 285. Width is
    the discriminator, which is why depth alone was rejected."""
    samples = _windows(np.arange(1.0, 1.4, 0.02), sd=0.01, n=2000)
    assert coverage_gap(samples) <= GAP_WARN_SD


def test_one_stray_frame_cannot_manufacture_a_gap():
    """The range is taken over 0.1-99.9 percentiles, so a single detached
    sample does not stretch the axis and empty the bins between."""
    samples = _windows(np.arange(1.0, 1.4, 0.02), sd=0.01, n=500)
    clean = coverage_gap(samples)
    samples[0] = np.append(samples[0], 50.0)  # one blown-up frame
    assert coverage_gap(samples) == pytest.approx(clean)


def test_coverage_gap_is_zero_for_a_degenerate_stage():
    assert coverage_gap([]) == 0.0
    assert coverage_gap([np.ones(10)]) == 0.0  # one window
    assert coverage_gap([np.ones(10), np.ones(10)]) == 0.0  # no spread


# ---- ordering --------------------------------------------------------------


def test_pairs_are_ordered_by_sampled_mean_not_configured_centre(tmp_path):
    """RMSD restraints are soft, so sampled means can reverse against their
    centres; ordering by centre then reports a healthy pair as disjoint."""
    centres = [0.0, 0.2, 0.4]
    # the middle window relaxes below the first, reversing the order
    samples = [
        np.random.default_rng(1).normal(m, 0.01, 400) for m in (0.10, 0.08, 0.12)
    ]
    series = _series(tmp_path, centres, cv_type="rmsd", stage="receptor_bound")
    rows, _summary = stage_overlap(series, samples)

    assert [row["window"] for row in rows] == ["0.2nm", "0nm", "0.4nm"]

    # ordering by mean beats ordering by centre, which is the whole point:
    # by centre the 0.10 and 0.08 windows are reported as non-adjacent and the
    # pair that is compared instead sits 2 sd apart rather than 1.
    by_mean = min(row["ovl_to_next"] for row in rows[:-1])
    by_centre = min(
        overlap_coefficient(samples[i], samples[i + 1]) for i in range(len(samples) - 1)
    )
    assert by_mean > by_centre


def test_the_last_window_has_no_neighbour_to_overlap(tmp_path):
    series = _series(tmp_path, [1.0, 1.02])
    rows, _ = stage_overlap(series, _windows([1.0, 1.02]))
    assert np.isnan(rows[-1]["ovl_to_next"])


def test_rmsd_centres_are_reported_in_the_sample_units(tmp_path):
    """A config centre is Å for RMSD while its timeseries is nm, so the CSV
    would otherwise compare numbers an order of magnitude apart."""
    series = _series(tmp_path, [2.0], cv_type="rmsd", stage="receptor_bound")
    rows, _ = stage_overlap(series, [np.full(10, 0.2)])
    assert rows[0]["centre"] == pytest.approx(0.2)  # 2.0 Å -> 0.2 nm


# ---- the summary and the warning -------------------------------------------


def test_summary_names_the_widest_window(tmp_path):
    """Both real benchmark failures were one window losing structural
    integrity; the gap is the symptom, this names the cause."""
    centres = [1.0, 1.02, 1.04]
    samples = _windows(centres, sd=0.01)
    samples[1] = np.random.default_rng(2).normal(1.02, 0.4, 400)  # blown up
    series = _series(tmp_path, centres)

    _rows, summary = stage_overlap(series, samples)

    assert summary["widest_window"] == "1.02nm"
    assert summary["widest_sd_ratio"] > 5


def test_summary_reports_configured_against_sampled_range(tmp_path):
    """In BD1_bulk the centres ran to 0.30 but nothing sampled above 0.22."""
    centres = [1.0, 1.1, 1.2]
    samples = _windows([1.0, 1.05, 1.08], sd=0.01)
    series = _series(tmp_path, centres)

    _rows, summary = stage_overlap(series, samples)

    assert summary["configured_max"] == pytest.approx(1.2)
    assert summary["sampled_max"] == pytest.approx(1.08, abs=0.01)


def test_a_healthy_stage_is_silent(tmp_path):
    centres = list(np.arange(1.0, 1.4, 0.02))
    series = _series(tmp_path, centres)
    samples = _windows(centres, sd=0.01)
    _write(series, samples)
    ctx = AnalysisContext(
        tmp_path,
        CalculationConfig.model_validate({"inputs": INPUTS}),
        series={("separation", 1): series},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = report_cv_overlap(ctx)

    assert report["summaries"][0]["gap_warned"] is False


def test_a_stage_with_a_hole_warns_and_names_the_window(tmp_path):
    centres = list(np.arange(1.0, 1.2, 0.02)) + list(np.arange(1.6, 1.8, 0.02))
    series = _series(tmp_path, centres)
    _write(series, _windows(centres, sd=0.01))
    ctx = AnalysisContext(
        tmp_path,
        CalculationConfig.model_validate({"inputs": INPUTS}),
        series={("separation", 1): series},
    )

    with pytest.warns(UserWarning, match="leaves a gap"):
        report = report_cv_overlap(ctx)

    assert report["summaries"][0]["gap_warned"] is True


def test_report_writes_a_csv_and_one_figure_per_stage_and_replicate(tmp_path):
    centres = [1.0, 1.02, 1.04]
    cfg = CalculationConfig.model_validate({"inputs": INPUTS})
    series_by_key = {}
    for replicate in (1, 2):
        series = [
            WindowSeries(
                stage_name="separation",
                cv_type="separation",
                dof=None,
                replicate=replicate,
                label=f"{c:g}nm",
                centre=c,
                force_constant=10.0,
                raw_path=tmp_path / f"r{replicate}_{c}.dat",
                used_path=tmp_path / f"r{replicate}_{c}.dat",
            )
            for c in centres
        ]
        _write(series, _windows(centres, sd=0.01, seed=replicate))
        series_by_key[("separation", replicate)] = series

    report = report_cv_overlap(AnalysisContext(tmp_path, cfg, series=series_by_key))

    assert len(report["plots"]) == 2  # per replicate, never pooled
    assert {p.name for p in report["plots"]} == {
        "separation_run01.png",
        "separation_run02.png",
    }
    with open(report["csv"]) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {int(r["replicate"]) for r in rows} == {1, 2}


def test_overlap_csv_has_the_declared_columns(tmp_path):
    series = _series(tmp_path, [1.0, 1.02])
    _write(series, _windows([1.0, 1.02]))
    ctx = AnalysisContext(
        tmp_path,
        CalculationConfig.model_validate({"inputs": INPUTS}),
        series={("separation", 1): series},
    )
    report = report_cv_overlap(ctx)

    assert report["csv"].name == OVERLAP_FILENAME
    with open(report["csv"]) as handle:
        assert set(csv.DictReader(handle).fieldnames) == {
            "stage",
            "cv_type",
            "replicate",
            "window",
            "centre",
            "n_samples",
            "mean",
            "sd",
            "sd_ratio",
            "ovl_to_next",
        }
