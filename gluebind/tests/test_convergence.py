"""Tests for the optional convergence analysis.

Follows the published protocol (doi:10.1021/acs.jctc.6c01541): the x-axis is
total window sampling time, and a window at total ``t`` contributes
``t - equilibration_time`` of its RED-truncated timeseries.

WHAM is replaced by a stand-in binary throughout: the question is whether the
right slices reach it and the right totals come back, not whether Grossfield
WHAM works.
"""

import csv
import warnings

import numpy as np
import pytest

from gluebind.analysis.context import AnalysisContext, WindowSeries
from gluebind.analysis.convergence import (
    FAMILY_FIELDNAMES,
    FIELDNAMES,
    convergence_rows,
    convergence_verdicts,
    equilibration_ns,
    report_convergence,
    sampling_time_grid,
    summarise_families,
    warn_about_convergence,
    window_slice,
)
from gluebind.config import CalculationConfig

INPUTS = {
    "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
    "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
}

# 125 steps x 4 fs = 0.0005 ns per sample -> 2000 samples per ns
PER_SAMPLE = 0.0005


def _config():
    return CalculationConfig.model_validate({"inputs": INPUTS})


def _fake_wham(tmp_path):
    path = tmp_path / "wham"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, pathlib\n"
        "pathlib.Path(sys.argv[8]).write_text("
        "'0.0 2.0\\n0.1 1.0\\n0.2 0.0\\n0.3 1.0\\n0.4 2.0\\n')\n"
    )
    path.chmod(0o755)
    return path


def _write(path, n_samples, start=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    index = np.arange(start, start + n_samples, dtype=float)
    np.savetxt(path, np.column_stack([index, np.linspace(0.1, 0.2, n_samples)]))
    return path


def _series(
    tmp_path,
    centre,
    *,
    total_ns=10.0,
    equil_ns=0.0,
    stage="receptor_bound",
    cv_type="rmsd",
    replicate=1,
):
    """A window holding ``total_ns`` of recording, ``equil_ns`` of it cut by RED."""
    base = tmp_path / stage / f"run{replicate}" / f"{centre}"
    raw = _write(base / "cv_timeseries.dat", int(total_ns / PER_SAMPLE))
    if equil_ns > 0:
        cut = int(equil_ns / PER_SAMPLE)
        used = _write(
            base / "RED" / "cv_timeseries.dat",
            int(total_ns / PER_SAMPLE) - cut,
            start=cut,
        )
        method = "detected"
    else:
        used, method = raw, "none"
    return WindowSeries(
        stage_name=stage,
        cv_type=cv_type,
        dof=None,
        replicate=replicate,
        label=f"{centre:g}",
        centre=centre,
        force_constant=5.0,
        raw_path=raw,
        used_path=used,
        red_method=method,
    )


# ---- the sampling-time grid ------------------------------------------------


def test_the_grid_ends_at_the_configured_window_time():
    grid = sampling_time_grid(20.0, points=6)

    assert grid[-1] == pytest.approx(20.0)
    assert grid[0] == pytest.approx(10.0)  # half the configured total
    assert len(grid) == 6


def test_a_stage_with_no_sampling_time_has_no_grid():
    assert sampling_time_grid(0.0) == []


# ---- equilibration recovery ------------------------------------------------


def test_equilibration_is_recovered_from_the_truncated_file(tmp_path):
    series = _series(tmp_path, 0.0, total_ns=10.0, equil_ns=3.0)
    assert equilibration_ns(series, PER_SAMPLE) == pytest.approx(3.0)


def test_a_window_without_red_has_no_equilibration(tmp_path):
    series = _series(tmp_path, 0.0, total_ns=10.0, equil_ns=0.0)
    assert equilibration_ns(series, PER_SAMPLE) == 0.0


# ---- the window slice ------------------------------------------------------


def test_a_window_contributes_its_total_minus_its_equilibration(tmp_path):
    """The published convention: the x-axis is the total window time, so a
    window that lost 3 ns to RED gives 12 - 3 = 9 ns at the 12 ns point."""
    series = _series(tmp_path, 0.0, total_ns=20.0, equil_ns=3.0)

    chunk = window_slice(series, 12.0, PER_SAMPLE, "forward")

    assert len(chunk) == pytest.approx(9.0 / PER_SAMPLE, rel=1e-6)


def test_forward_and_reverse_take_opposite_ends(tmp_path):
    series = _series(tmp_path, 0.0, total_ns=20.0, equil_ns=0.0)

    forward = window_slice(series, 5.0, PER_SAMPLE, "forward")
    reverse = window_slice(series, 5.0, PER_SAMPLE, "reverse")

    assert len(forward) == len(reverse)
    assert forward[0][0] < reverse[0][0]
    assert forward[-1][0] < reverse[-1][0]


def test_windows_without_red_use_the_whole_requested_time(tmp_path):
    """Boresch windows have no RED truncation, so t ns means t ns."""
    series = _series(tmp_path, 0.0, total_ns=10.0, equil_ns=0.0, cv_type="boresch")
    assert len(window_slice(series, 4.0, PER_SAMPLE, "forward")) == int(
        4.0 / PER_SAMPLE
    )


def test_a_window_whose_equilibration_exceeds_the_total_contributes_nothing(tmp_path):
    """RED removed more than the requested total, so there is no data at this
    point - not a shorter slice."""
    series = _series(tmp_path, 0.0, total_ns=20.0, equil_ns=8.0)
    assert window_slice(series, 5.0, PER_SAMPLE, "forward") is None


def test_a_window_without_enough_recording_contributes_nothing(tmp_path):
    series = _series(tmp_path, 0.0, total_ns=5.0, equil_ns=0.0)
    assert window_slice(series, 30.0, PER_SAMPLE, "forward") is None


def test_an_unknown_direction_is_rejected(tmp_path):
    series = _series(tmp_path, 0.0)
    with pytest.raises(ValueError, match="direction"):
        window_slice(series, 5.0, PER_SAMPLE, "sideways")


# ---- the rows --------------------------------------------------------------


def _context(tmp_path, series_by_key, config=None, restraint_minima=None):
    return AnalysisContext(
        tmp_path,
        config or _config(),
        series=series_by_key,
        restraint_minima=restraint_minima,
    )


def test_convergence_integrates_boresch_about_the_applied_minimum():
    # Each time slice has its own PMF minimum; releasing against it would make
    # every point of the curve describe a different restraint.
    from gluebind.analysis.convergence import stage_contribution
    from gluebind.analysis.free_energy import boresch_contribution

    config = _config()
    cv = np.linspace(0.5, 2.0, 31)
    fe = 20.0 * (cv - 1.2) ** 2  # minimum at 1.2; applied at 1.0
    k = config.sampling.boresch.force_constant
    temperature = config.sampling.temperature_K
    common = {"is_bulk": False, "config": config, "r_star_nm": None}

    value = stage_contribution(cv, fe, "boresch", theta_0=1.0, **common)
    assert value == pytest.approx(
        boresch_contribution(cv, fe, 1.0, k, temperature=temperature)
    )
    assert value != pytest.approx(
        boresch_contribution(cv, fe, 1.2, k, temperature=temperature)
    )
    with pytest.raises(ValueError, match="applied at"):
        stage_contribution(cv, fe, "boresch", **common)


def test_rows_cover_every_sampling_time_and_direction(tmp_path):
    series = [_series(tmp_path, c, total_ns=10.0) for c in (0.0, 0.2)]
    rows = convergence_rows(
        _context(tmp_path, {("receptor_bound", 1): series}),
        sampling_times_ns=(5.0, 10.0),
        wham_binary=str(_fake_wham(tmp_path)),
        work_root=tmp_path / "conv",
    )

    assert len(rows) == 4
    assert {r["direction"] for r in rows} == {"forward", "reverse"}
    assert {r["sampling_time_ns"] for r in rows} == {5.0, 10.0}
    assert all(np.isfinite(r["contribution"]) for r in rows)


def test_a_longer_sampling_time_reads_more_samples(tmp_path):
    series = [_series(tmp_path, c, total_ns=10.0) for c in (0.0, 0.2)]
    rows = convergence_rows(
        _context(tmp_path, {("receptor_bound", 1): series}),
        sampling_times_ns=(2.0, 8.0),
        wham_binary=str(_fake_wham(tmp_path)),
        work_root=tmp_path / "conv",
    )
    kept = {(r["sampling_time_ns"], r["direction"]): r["n_samples"] for r in rows}

    assert kept[(8.0, "forward")] == 4 * kept[(2.0, "forward")]


def test_a_point_that_cannot_be_computed_is_nan_not_an_abort(tmp_path):
    """Every window has lost more to RED than the requested total."""
    series = [_series(tmp_path, c, total_ns=20.0, equil_ns=8.0) for c in (0.0, 0.2)]
    with pytest.warns(UserWarning, match="reported as nan"):
        rows = convergence_rows(
            _context(tmp_path, {("receptor_bound", 1): series}),
            sampling_times_ns=(5.0, 20.0),
            wham_binary=str(_fake_wham(tmp_path)),
            work_root=tmp_path / "conv",
        )

    at_five = [r for r in rows if r["sampling_time_ns"] == 5.0]
    at_twenty = [r for r in rows if r["sampling_time_ns"] == 20.0]
    assert all(np.isnan(r["contribution"]) for r in at_five)
    assert all(np.isfinite(r["contribution"]) for r in at_twenty)


# ---- the family totals -----------------------------------------------------


def test_a_family_sums_its_stages():
    """The RMSD bound and bulk legs largely cancel, and it is the sum that
    enters ΔG° - so the family total is what the figure shows."""
    rows = [
        {
            "cv_type": "rmsd",
            "replicate": 1,
            "direction": "forward",
            "sampling_time_ns": 10.0,
            "contribution": -3.2,
            "stage": "receptor_bound",
        },
        {
            "cv_type": "rmsd",
            "replicate": 1,
            "direction": "forward",
            "sampling_time_ns": 10.0,
            "contribution": 4.4,
            "stage": "receptor_bulk",
        },
    ]

    (entry,) = summarise_families(rows)

    assert entry["dg_kcal_mol"] == pytest.approx(1.2)
    assert entry["cv_type"] == "rmsd"


def test_one_missing_stage_makes_the_family_total_unknown():
    """A leg missing a stage is not a smaller leg."""
    rows = [
        {
            "cv_type": "rmsd",
            "replicate": 1,
            "direction": "forward",
            "sampling_time_ns": 10.0,
            "contribution": -3.2,
            "stage": "receptor_bound",
        },
        {
            "cv_type": "rmsd",
            "replicate": 1,
            "direction": "forward",
            "sampling_time_ns": 10.0,
            "contribution": float("nan"),
            "stage": "receptor_bulk",
        },
    ]

    (entry,) = summarise_families(rows)

    assert np.isnan(entry["dg_kcal_mol"])


def test_families_are_kept_apart_by_replicate_direction_and_time():
    rows = [
        {
            "cv_type": "rmsd",
            "replicate": r,
            "direction": d,
            "sampling_time_ns": t,
            "contribution": 1.0,
            "stage": "s",
        }
        for r in (1, 2)
        for d in ("forward", "reverse")
        for t in (5.0, 10.0)
    ]
    assert len(summarise_families(rows)) == 8


# ---- the report ------------------------------------------------------------


def test_report_writes_both_tables_and_one_figure_per_family(tmp_path):
    binary = str(_fake_wham(tmp_path))
    series = {
        ("receptor_bound", 1): [
            _series(tmp_path, c, total_ns=10.0) for c in (0.0, 0.2)
        ],
        ("thetaA", 1): [
            _series(tmp_path, c, total_ns=10.0, stage="thetaA", cv_type="boresch")
            for c in (1.0, 1.2)
        ],
    }
    report = report_convergence(
        _context(tmp_path, series, restraint_minima={1: {"thetaA": 1.1}}),
        sampling_times_ns=(5.0, 8.0, 10.0),  # includes 80%, so the criterion is real
        wham_binary=binary,
        output_dir=tmp_path / "convergence",
    )

    assert {p.name for p in report["plots"]} == {
        "rmsd_convergence.png",
        "boresch_convergence.png",
    }
    with open(report["csv"]) as handle:
        assert set(csv.DictReader(handle).fieldnames) == set(FIELDNAMES)
    with open(report["family_csv"]) as handle:
        rows = list(csv.DictReader(handle))
    assert set(rows[0]) == set(FAMILY_FIELDNAMES)
    assert {r["cv_type"] for r in rows} == {"rmsd", "boresch"}


def _family(
    cv_type="separation",
    replicate=1,
    times=(15.0, 18.0, 21.0, 24.0, 27.0, 30.0),
    forward=None,
    reverse=None,
):
    """One repeat's family curve, forward and reverse."""
    rows = []
    for index, t in enumerate(times):
        rows.append(
            {
                "cv_type": cv_type,
                "replicate": replicate,
                "direction": "forward",
                "sampling_time_ns": t,
                "dg_kcal_mol": forward[index],
            }
        )
        rows.append(
            {
                "cv_type": cv_type,
                "replicate": replicate,
                "direction": "reverse",
                "sampling_time_ns": t,
                "dg_kcal_mol": reverse[index],
            }
        )
    return rows


def test_a_repeat_whose_directions_agree_at_eighty_percent_passes():
    rows = _family(
        forward=[-20.0, -19.8, -19.6, -19.4, -19.3, -19.2],
        reverse=[-18.6, -18.8, -19.0, -19.1, -19.2, -19.2],
    )
    (verdict,) = convergence_verdicts(rows)

    assert verdict["check_time_ns"] == pytest.approx(24.0)  # 80% of 30
    assert verdict["gap_kcal_mol"] == pytest.approx(0.3)
    assert verdict["converged"] is True


def test_a_repeat_whose_directions_disagree_at_eighty_percent_fails():
    rows = _family(
        forward=[-22.0, -21.5, -21.0, -20.5, -20.0, -19.2],
        reverse=[-16.0, -16.5, -17.0, -17.5, -18.3, -19.2],
    )
    (verdict,) = convergence_verdicts(rows)

    assert verdict["gap_kcal_mol"] == pytest.approx(3.0)
    assert verdict["converged"] is False


def test_the_criterion_is_not_judged_at_the_full_sampling_time():
    """There both directions read the whole timeseries and agree exactly, so
    every repeat would pass however badly it sampled."""
    rows = _family(
        forward=[-25.0, -24.0, -23.0, -22.0, -21.0, -19.2],
        reverse=[-13.0, -14.0, -15.0, -16.0, -17.0, -19.2],
    )
    (verdict,) = convergence_verdicts(rows)

    assert verdict["check_time_ns"] < 30.0
    assert verdict["converged"] is False  # would be True if judged at 30 ns


def _curve(times):
    return [
        {
            "cv_type": "x",
            "replicate": 1,
            "direction": d,
            "sampling_time_ns": t,
            "dg_kcal_mol": 0.0,
        }
        for t in times
        for d in ("forward", "reverse")
    ]


def test_the_default_grid_lands_exactly_on_the_check_fraction():
    """Six points from half to full gives a spacing of a tenth, so 80% is a
    point rather than an interpolation."""
    for total in (5.0, 20.0, 30.0):
        grid = sampling_time_grid(total)
        assert pytest.approx(total * 0.8) in grid
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (verdict,) = convergence_verdicts(_curve(grid))
        assert verdict["check_time_ns"] == pytest.approx(total * 0.8)


def test_a_grid_that_misses_the_check_fraction_warns():
    """Five points puts the nearest time at 75%, which is a different test
    from the published one - and would otherwise pass unremarked."""
    grid = sampling_time_grid(30.0, points=5)
    assert pytest.approx(24.0) not in grid

    with pytest.warns(UserWarning, match="judged at 75%"):
        (verdict,) = convergence_verdicts(_curve(grid))

    assert verdict["check_time_ns"] == pytest.approx(22.5)


def test_eleven_points_also_lands_on_the_check_fraction():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        convergence_verdicts(_curve(sampling_time_grid(30.0, points=11)))


def test_the_tolerance_is_one_kcal_per_mol():
    just_inside = _family(forward=[0.0] * 6, reverse=[0.0, 0.0, 0.0, 0.99, 0.0, 0.0])
    just_outside = _family(forward=[0.0] * 6, reverse=[0.0, 0.0, 0.0, 1.01, 0.0, 0.0])

    assert convergence_verdicts(just_inside)[0]["converged"] is True
    assert convergence_verdicts(just_outside)[0]["converged"] is False


def test_a_nan_point_counts_as_unconverged():
    """An estimate that could not be computed is not an estimate that agrees."""
    rows = _family(forward=[0.0, 0.0, 0.0, float("nan"), 0.0, 0.0], reverse=[0.0] * 6)
    assert convergence_verdicts(rows)[0]["converged"] is False


def test_failing_repeats_are_warned_about():
    rows = _family(
        forward=[-22.0, -21.5, -21.0, -20.5, -20.0, -19.2],
        reverse=[-16.0, -16.5, -17.0, -17.5, -18.3, -19.2],
    )
    with pytest.warns(UserWarning, match="failed the convergence criterion"):
        warn_about_convergence(convergence_verdicts(rows))


def test_only_failing_repeats_are_starred():
    """The star flags a repeat not to trust, not every repeat's final value."""
    from matplotlib.figure import Figure

    from gluebind.analysis.convergence import draw_family_convergence

    good = _family(
        replicate=1,
        forward=[-20.0, -19.8, -19.6, -19.4, -19.3, -19.2],
        reverse=[-18.6, -18.8, -19.0, -19.1, -19.2, -19.2],
    )
    bad = _family(
        replicate=2,
        forward=[-22.0, -21.5, -21.0, -20.5, -20.0, -19.2],
        reverse=[-16.0, -16.5, -17.0, -17.5, -18.3, -19.2],
    )
    ax = Figure().subplots()
    draw_family_convergence(ax, good + bad, "separation")

    starred = [
        line.get_label()
        for line in ax.get_lines()
        if line.get_marker() == "*" and line.get_linestyle() == "None"
    ]
    assert starred == ["repeat 2 unconverged"]


def test_repeats_are_overlaid_on_one_axes_per_family(tmp_path):
    """The spread between independent repeats is the dominant uncertainty, and
    separate panels with separate y-scales would hide it."""
    from matplotlib.figure import Figure

    from gluebind.analysis.convergence import draw_family_convergence

    family_rows = [
        {
            "cv_type": "rmsd",
            "replicate": r,
            "direction": d,
            "sampling_time_ns": t,
            "dg_kcal_mol": 1.0 * r,
        }
        for r in (1, 2, 3)
        for d in ("forward", "reverse")
        for t in (5.0, 8.0, 10.0)
    ]
    ax = Figure().subplots()
    draw_family_convergence(ax, family_rows, "rmsd")

    labels = [line.get_label() for line in ax.get_lines()]
    assert "repeat 1 forward" in labels
    assert "repeat 3 reverse" in labels
    assert ax.get_xlabel() == "Window sampling time (ns)"
