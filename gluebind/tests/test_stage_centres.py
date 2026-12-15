"""Tests for the pure Boresch window-centre binning (compute_stage_centres itself
reads a trajectory and is integration-verified)."""

import json
import math

import numpy as np
import pytest

from gluebind import CalculationConfig
from gluebind.boresch_geometry import DOFS
from gluebind.stage_centres import (
    BORESCH_MAX_RANGE_DEG,
    BORESCH_PEAK_MIN_SEPARATION_DEG,
    boresch_centres_from_series,
    boresch_dof_diagnostics,
    compute_stage_centres,
    periodic_image,
    plot_boresch_distributions,
    write_boresch_distributions,
)


def _config(boresch_centres=None):
    return CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            },
            "sampling": {
                "boresch": {
                    "force_constant": 100.0,
                    "sampling_time_ns": 5.0,
                    "centres": boresch_centres,
                }
            },
        }
    )


def test_boresch_centres_spans_range_on_regular_grid():
    series = np.array([0.83, 0.95, 1.12, 1.0])
    centres = boresch_centres_from_series(series, 0.1)
    assert centres[0] == pytest.approx(0.8)  # floor(0.83/0.1)*0.1
    assert centres[-1] >= 1.12  # brackets the max
    assert np.allclose(np.diff(centres), 0.1)  # regular spacing


def test_boresch_centres_single_value_still_brackets():
    centres = boresch_centres_from_series(np.array([1.05, 1.05]), 0.1)
    assert len(centres) >= 1
    assert centres[0] == pytest.approx(1.0)


def test_boresch_centres_respects_spacing():
    centres = boresch_centres_from_series(np.array([0.0, 0.5]), 0.25)
    assert np.allclose(np.diff(centres), 0.25)
    assert centres[-1] >= 0.5


def test_an_angle_grid_stays_within_zero_to_pi():
    # An angle cannot exceed pi, so a window centred past it can never be
    # reached: the bias is a plain harmonic (no periodic wrap, unlike the
    # dihedrals), so the window would spend its whole sampling time pressed
    # against the boundary and stretch the WHAM histogram past pi.
    series = np.linspace(2.688, math.pi, 50)
    centres = boresch_centres_from_series(series, 0.1)

    assert centres[-1] <= math.pi
    assert centres[-1] == pytest.approx(3.1)
    assert centres[0] == pytest.approx(2.6)


@pytest.mark.parametrize(
    "series",
    [
        pytest.param(np.linspace(4.0, 4.2, 50), id="above pi"),
        pytest.param(np.linspace(-0.6, -0.4, 50), id="below zero"),
    ],
)
def test_an_angle_series_outside_zero_to_pi_is_refused(series):
    # An angle cannot be here, so the series is not the one this DoF should
    # have. Clamping it to a single window at the boundary would let the stage
    # run to completion on nonsense. (A *wide* out-of-range series is caught
    # earlier by the branch-cut guard; these are narrow enough to pass it.)
    with pytest.raises(ValueError, match=r"\[0, pi\]"):
        boresch_centres_from_series(series, 0.1)


def test_a_dihedral_grid_may_leave_zero_to_pi():
    # Dihedrals are periodic and their restraint wraps, so unwrapping around
    # the circular mean is free to put the grid outside [0, pi] - here below
    # -pi. The angle clamp must not touch them.
    series = np.linspace(3.0, 3.4, 50)
    centres = boresch_centres_from_series(series, 0.1, periodic=True)

    assert min(centres) < -math.pi
    assert all(c < 0 for c in centres)


def test_a_grid_does_not_step_past_a_range_that_lands_on_it():
    # floor(0.6/0.1) is 5 in binary floating point, which used to put a whole
    # extra window below the observed minimum.
    centres = boresch_centres_from_series(np.array([0.6, 0.9]), 0.1)

    assert centres[0] == pytest.approx(0.6)
    assert centres[-1] == pytest.approx(0.9)


def test_boresch_centres_periodically_unwrap_dihedral_branch_cut():
    # A dihedral clustered near both -pi and +pi is compact on the circle.
    series = np.array([-3.10, -3.08, -3.05, 3.05, 3.10, 3.12])
    centres = boresch_centres_from_series(series, 0.1, periodic=True)
    assert max(centres) - min(centres) < 0.4


def test_boresch_centres_linear_mode_rejects_branch_cut_straddle():
    series = np.array([-3.10, -3.05, 3.05, 3.10])
    with pytest.raises(ValueError, match="straddle"):
        boresch_centres_from_series(series, 0.1)


def test_boresch_centres_broad_contiguous_is_fine():
    # Broad but contiguous (no wrap): the largest gap is the wrap gap, so no raise.
    # The non-periodic path is only ever given thetaA/thetaB, and OpenMM's
    # angle() returns those in [0, pi], so the spread is taken from there.
    centres = boresch_centres_from_series(np.linspace(0.4, 2.8, 20), 0.5)
    assert centres[0] <= 0.4 and centres[-1] >= 2.8


def test_write_boresch_distributions_preserves_raw_and_analysis_values(tmp_path):
    series = {
        "thetaA": np.array([0.1, 0.2]),
        "thetaB": np.array([1.0, 1.1]),
        "phiA": np.array([-3.1, 3.1]),
        "phiB": np.array([-0.4, -0.3]),
        "phiC": np.array([0.5, 0.6]),
    }
    report = write_boresch_distributions(
        series, tmp_path / "boresch_distributions", metadata={"config_hash": "abc"}
    )

    assert set(report) == {"thetaA", "thetaB", "phiA", "phiB", "phiC"}
    theta = np.loadtxt(report["thetaA"], comments="#")
    phi = np.loadtxt(report["phiA"], comments="#")
    assert theta.shape == (2, 3)
    assert np.allclose(theta[:, 1], theta[:, 2])
    assert np.ptp(phi[:, 2]) < 0.2  # periodic image is compact across the branch cut
    assert np.ptp(phi[:, 1]) > 6.0  # raw principal values retain the branch cut
    metadata = json.loads(
        (tmp_path / "boresch_distributions" / "metadata.json").read_text()
    )
    assert metadata["config_hash"] == "abc"
    assert metadata["frame_count"] == 2
    assert set(metadata["diagnostics"]) == set(series)
    assert metadata["diagnostics"]["phiA"]["n_peaks"] == 1  # one mode across ±π
    plot = tmp_path / "boresch_distributions" / "distributions.png"
    assert metadata["plot"] == str(plot)
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_distribution_plot_marks_flagged_dofs(tmp_path):
    analysis = {
        "thetaA": np.concatenate([_normal(110, 4, seed=1), _normal(150, 4, seed=2)]),
        "thetaB": _normal(120, 5, seed=3),
        "phiA": _normal(0, 25, seed=4),  # wide
        "phiB": _normal(-60, 6, seed=5),
        "phiC": np.full(10_000, 1.0),  # constant: no density estimate
    }
    diagnostics = {d: boresch_dof_diagnostics(v, dof=d) for d, v in analysis.items()}
    path = plot_boresch_distributions(analysis, diagnostics, tmp_path / "dist.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_failed_distribution_plot_does_not_fail_the_report(
    tmp_path, monkeypatch, capsys
):
    import gluebind.stage_centres as sc

    def broken(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(sc, "plot_boresch_distributions", broken)
    series = {d: _normal(100, 5, n=200, seed=i) for i, d in enumerate(DOFS)}
    report = write_boresch_distributions(series, tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert set(report) == set(series) and "plot" not in metadata
    assert "distribution plot not written" in capsys.readouterr().out


# ---- Boresch distribution diagnostics ------------------------------------------


def _normal(centre_deg, sd_deg, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    return np.radians(rng.normal(centre_deg, sd_deg, n))


def test_a_single_basin_gives_one_peak_and_no_warning():
    result = boresch_dof_diagnostics(_normal(120, 5), dof="thetaA")
    assert result["n_peaks"] == 1
    assert math.degrees(result["peak_positions_rad"][0]) == pytest.approx(120, abs=2)
    assert result["range_deg"] < 100
    assert result["warnings"] == []


def test_two_separate_basins_are_flagged():
    values = np.concatenate([_normal(110, 4, seed=1), _normal(150, 4, seed=2)])
    result = boresch_dof_diagnostics(values, dof="thetaA")
    assert result["n_peaks"] == 2
    peaks = sorted(math.degrees(p) for p in result["peak_positions_rad"])
    assert peaks == pytest.approx([110, 150], abs=3)
    (warning,) = result["warnings"]
    assert "thetaA has 2 peaks" in warning


def test_a_shoulder_within_one_basin_is_not_a_second_peak():
    # two modes closer than the minimum separation count as one
    close = BORESCH_PEAK_MIN_SEPARATION_DEG / 2
    values = np.concatenate([_normal(120, 3, seed=3), _normal(120 + close, 3, seed=4)])
    result = boresch_dof_diagnostics(values, dof="thetaB")
    assert result["n_peaks"] == 1
    assert result["warnings"] == []


def test_a_wide_distribution_is_flagged():
    result = boresch_dof_diagnostics(_normal(0, 25, seed=5), dof="phiB")
    assert result["range_deg"] > BORESCH_MAX_RANGE_DEG
    (warning,) = result["warnings"]
    assert "phiB sampled" in warning and "deg" in warning


def test_a_dihedral_mode_across_the_branch_cut_is_one_peak_reported_within_pi():
    raw = np.arctan2(np.sin(_normal(180, 6, seed=6)), np.cos(_normal(180, 6, seed=6)))
    result = boresch_dof_diagnostics(periodic_image(raw), dof="phiC")
    assert result["n_peaks"] == 1
    assert result["range_deg"] < 100
    assert abs(result["peak_positions_rad"][0]) <= math.pi
    assert abs(abs(math.degrees(result["peak_positions_rad"][0])) - 180) < 3


def test_a_constant_series_is_one_peak_with_no_range():
    result = boresch_dof_diagnostics(np.full(10, 1.2), dof="thetaA")
    assert (result["n_peaks"], result["range_deg"], result["warnings"]) == (1, 0.0, [])


def test_compute_stage_centres_uses_explicit_boresch_centres_without_trajectory():
    config = _config(
        {
            "thetaA": [0.91, 1.03],
            "thetaB": [0.81, 0.93],
            "phiA": [-0.2, -0.1],
            "phiB": [0.4, 0.5],
            "phiC": [0.7, 0.8],
        }
    )
    config.sampling.separation.window_min = 0.9  # no trajectory to resolve "auto"
    prepared = type("Prepared", (), {"complex_trajectory": None})()
    centres = compute_stage_centres(prepared, None, config)
    assert centres["thetaA"] == [0.91, 1.03]
    assert set(centres) == {"thetaA", "thetaB", "phiA", "phiB", "phiC", "separation"}


def test_compute_stage_centres_requires_trajectory_for_missing_boresch_centres():
    prepared = type("Prepared", (), {"complex_trajectory": None})()
    with pytest.raises(ValueError, match="need an equilibration trajectory"):
        compute_stage_centres(prepared, None, _config())


# ---- window_min: auto ------------------------------------------------------


@pytest.mark.parametrize(
    "equilibrium, expected",
    [
        (1.17, 0.85),  # 0.87 rounds down, keeping at least 0.3 nm below
        (1.15, 0.85),  # exactly on the grid
        (0.93, 0.60),  # a compact interface
        (1.42, 1.10),  # a loose interface
    ],
)
def test_auto_window_min_is_offset_below_equilibrium_on_the_grid(equilibrium, expected):
    from gluebind.stage_centres import auto_window_min

    assert auto_window_min(equilibrium, 0.3, 0.05) == pytest.approx(expected)


def test_auto_window_min_rejects_a_non_positive_result():
    from gluebind.stage_centres import auto_window_min

    with pytest.raises(ValueError, match="set window_min explicitly"):
        auto_window_min(0.25, 0.3, 0.05)


def test_compute_stage_centres_resolves_auto_window_min(monkeypatch):
    # The default separation window_min ("auto") follows the system: a fixed
    # 0.9 nm under-covered the PMF's inner wall for compact interfaces.
    import gluebind.stage_centres as sc

    boresch = {
        "thetaA": [0.91],
        "thetaB": [0.81],
        "phiA": [-0.2],
        "phiB": [0.4],
        "phiC": [0.7],
    }
    trajectory_separation = np.array([1.15, 1.17, 1.19])  # nm; mean 1.17
    monkeypatch.setattr(
        sc,
        "_load_boresch_series",
        lambda p, c, hmr: {"separation": trajectory_separation},
    )
    prepared = type("Prepared", (), {"complex_trajectory": "eq.dcd"})()
    report: dict = {}
    centres = compute_stage_centres(prepared, None, _config(boresch), report=report)
    assert centres["separation"][0] == pytest.approx(0.85)
    assert centres["separation"][1] == pytest.approx(0.90)
    assert report == {
        "separation_equilibrium_nm": pytest.approx(1.17),
        "separation_window_min_nm": pytest.approx(0.85),
    }


def test_auto_window_min_unset_offset_falls_back_to_the_default(monkeypatch):
    import gluebind.stage_centres as sc

    config = _config(
        {"thetaA": [1], "thetaB": [1], "phiA": [0], "phiB": [0], "phiC": [0]}
    )
    config.sampling.separation.window_min_auto_offset = None
    monkeypatch.setattr(
        sc, "_load_boresch_series", lambda p, c, hmr: {"separation": np.array([1.17])}
    )
    prepared = type("Prepared", (), {"complex_trajectory": "eq.dcd"})()
    centres = compute_stage_centres(prepared, None, config)
    assert centres["separation"][0] == pytest.approx(0.85)  # 1.17 - 0.3, on grid


def test_auto_window_min_without_a_trajectory_asks_for_an_explicit_value():
    config = _config(
        {"thetaA": [1], "thetaB": [1], "phiA": [0], "phiB": [0], "phiC": [0]}
    )
    prepared = type("Prepared", (), {"complex_trajectory": None})()
    with pytest.raises(ValueError, match="set separation.window_min explicitly"):
        compute_stage_centres(prepared, None, config)
