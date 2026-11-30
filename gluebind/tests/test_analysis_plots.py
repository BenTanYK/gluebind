"""Tests for the analysis figures.

These assert that a readable figure was produced and that its content follows
from the data, not that it looks a particular way: pixel comparisons would
break on every matplotlib release without telling us anything useful.
"""

import numpy as np
import pytest

from gluebind.analysis.context import AnalysisContext, StagePmf
from gluebind.analysis.plots import (
    PMF_DIRNAME,
    cv_axis_label,
    draw_pmf,
    plot_pmf,
    plot_pmfs,
    pmf_sem,
)


def _stage_pmf(name="separation", cv_type="separation", dof=None, replicates=(1, 2)):
    cv = np.linspace(0.6, 2.0, 15)
    per_replicate = [cv**2 + 0.1 * index for index, _ in enumerate(replicates)]
    mean = np.mean(per_replicate, axis=0) if per_replicate else cv**2
    return StagePmf(
        stage_name=name,
        cv_type=cv_type,
        dof=dof,
        cv=cv,
        mean=mean,
        replicates=list(replicates),
        per_replicate=per_replicate,
    )


def test_cv_axis_label_names_the_wham_units():
    # The PMFs are computed in nm and rad, not the config's Å
    assert cv_axis_label("rmsd") == "RMSD (nm)"
    assert cv_axis_label("separation") == "separation (nm)"
    assert "rad" in cv_axis_label("boresch")


def test_cv_axis_label_rejects_an_unknown_cv():
    with pytest.raises(ValueError, match="bogus"):
        cv_axis_label("bogus")


def test_plot_pmf_writes_a_png(tmp_path):
    path = plot_pmf(_stage_pmf(), tmp_path / "separation.png")

    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_pmf_creates_its_parent_directory(tmp_path):
    path = plot_pmf(_stage_pmf(), tmp_path / "nested" / "deeper" / "separation.png")
    assert path.is_file()


def _axes():
    from matplotlib.figure import Figure

    return Figure().subplots()


def test_draw_pmf_draws_one_line_per_replicate_plus_the_mean():
    ax = _axes()
    draw_pmf(ax, _stage_pmf(replicates=(1, 2, 3)))

    assert [line.get_label() for line in ax.get_lines()] == [
        "run_01",
        "run_02",
        "run_03",
        "mean",
    ]


def test_draw_pmf_plots_the_recorded_values():
    stage_pmf = _stage_pmf(replicates=(1, 2))
    ax = _axes()
    draw_pmf(ax, stage_pmf)

    first = ax.get_lines()[0]
    assert np.allclose(first.get_xdata(), stage_pmf.cv)
    assert np.allclose(first.get_ydata(), stage_pmf.per_replicate[0])
    assert np.allclose(ax.get_lines()[-1].get_ydata(), stage_pmf.mean)


def test_draw_pmf_does_not_label_a_lone_curve_as_a_mean():
    """With one replicate the mean is that replicate, so labelling it "mean"
    would suggest an average over repeats that was never taken."""
    ax = _axes()
    draw_pmf(ax, _stage_pmf(replicates=(1,)))

    labels = [line.get_label() for line in ax.get_lines()]
    assert "mean" not in labels
    assert ax.get_legend() is None


def test_draw_pmf_keeps_sensible_limits_with_unsampled_bins():
    """WHAM reports inf for bins no window reached, below window_min. Those must
    not drag the y-axis to infinity and flatten the curve into a line."""
    cv = np.linspace(0.8, 2.0, 6)
    fe = np.array([np.inf, np.inf, 17.8, 0.0, 19.2, 21.8])
    stage_pmf = StagePmf("separation", "separation", None, cv, fe, [1], [fe])

    ax = _axes()
    draw_pmf(ax, stage_pmf)

    low, high = ax.get_ylim()
    assert np.isfinite([low, high]).all()
    assert low < 0.0 and 21.8 < high < 30.0


def test_draw_pmf_labels_the_axes_with_units():
    ax = _axes()
    draw_pmf(ax, _stage_pmf(cv_type="rmsd"))

    assert ax.get_xlabel() == "RMSD (nm)"
    assert ax.get_ylabel() == "PMF (kcal/mol)"


def test_pmf_sem_is_the_spread_over_replicates():
    per_replicate = [np.array([0.0, 2.0]), np.array([2.0, 6.0])]

    sem = pmf_sem(per_replicate)

    # sd(ddof=1) / sqrt(n): sd of (0, 2) is sqrt(2), over sqrt(2) is 1
    assert np.allclose(sem, [1.0, 2.0])


def test_pmf_sem_is_none_for_a_single_replicate():
    """One repeat has no spread; a zero band would imply a precision never
    measured, matching dg_bind_sem being None rather than 0."""
    assert pmf_sem([np.array([1.0, 2.0])]) is None


def test_pmf_sem_is_non_finite_where_a_replicate_never_sampled():
    sem = pmf_sem([np.array([np.inf, 1.0]), np.array([np.inf, 3.0])])

    assert not np.isfinite(sem[0])  # matplotlib omits the band here
    assert np.isfinite(sem[1])


def test_draw_pmf_shades_the_sem_band():
    ax = _axes()
    draw_pmf(ax, _stage_pmf(replicates=(1, 2, 3)))

    (band,) = ax.collections  # the fill_between
    assert band.get_alpha() == pytest.approx(0.2)
    assert band.get_label() == "± SEM"


def test_draw_pmf_omits_the_band_for_a_single_replicate():
    ax = _axes()
    draw_pmf(ax, _stage_pmf(replicates=(1,)))

    assert len(ax.collections) == 0


def test_draw_pmf_band_spans_mean_plus_and_minus_one_sem():
    stage_pmf = _stage_pmf(replicates=(1, 2, 3))
    ax = _axes()
    draw_pmf(ax, stage_pmf)

    sem = pmf_sem(stage_pmf.per_replicate)
    vertices = ax.collections[0].get_paths()[0].vertices
    lower = np.asarray(stage_pmf.mean) - sem
    upper = np.asarray(stage_pmf.mean) + sem
    assert vertices[:, 1].min() == pytest.approx(lower.min())
    assert vertices[:, 1].max() == pytest.approx(upper.max())


def test_draw_pmf_titles_a_boresch_stage_with_its_dof():
    ax = _axes()
    draw_pmf(ax, _stage_pmf("thetaA", cv_type="boresch", dof="thetaA"))
    # the dof repeats the stage name here, so it is not shown twice
    assert ax.get_title() == "thetaA"

    ax = _axes()
    draw_pmf(ax, _stage_pmf("boresch_01", cv_type="boresch", dof="phiB"))
    assert ax.get_title() == "boresch_01 (phiB)"


def test_plot_pmfs_writes_one_file_per_stage(tmp_path):
    ctx = AnalysisContext(
        tmp_path,
        config=None,
        pmfs={
            "separation": _stage_pmf("separation"),
            "receptor_bound": _stage_pmf("receptor_bound", cv_type="rmsd"),
            "thetaA": _stage_pmf("thetaA", cv_type="boresch", dof="thetaA"),
        },
    )

    written = plot_pmfs(ctx)

    assert sorted(p.name for p in written) == [
        "receptor_bound.png",
        "separation.png",
        "thetaA.png",
    ]
    assert all(p.parent == tmp_path / "analysis" / PMF_DIRNAME for p in written)


def test_plot_pmfs_honours_an_explicit_output_dir(tmp_path):
    ctx = AnalysisContext(tmp_path, config=None, pmfs={"separation": _stage_pmf()})
    (written,) = plot_pmfs(ctx, tmp_path / "elsewhere")
    assert written == tmp_path / "elsewhere" / "separation.png"


def test_plot_pmfs_on_an_unanalysed_run_writes_nothing(tmp_path):
    assert plot_pmfs(AnalysisContext(tmp_path, config=None)) == []
