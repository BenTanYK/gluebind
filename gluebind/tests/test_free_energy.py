"""Tests for the geometric-route free-energy contributions.

These check invariants and sign conventions (not validated absolute numbers -
scientific validation against the paper is a later development phase).
"""

import math
import re

import numpy as np
import pytest

from gluebind.analysis import free_energy as fe

# Window biases in WHAM units: the defaults, converted where they are in Å.
K_RMSD = 3000.0  # kcal/mol/nm^2
K_BORESCH = 100.0  # kcal/mol/rad^2
K_SEP = 1000.0  # kcal/mol/nm^2


def test_flat_pmf_rmsd_sign_convention():
    x = np.linspace(0.0, 0.3, 61)  # nm
    pmf = np.zeros_like(x)
    bound = fe.rmsd_contribution(x, pmf, force_constant=3000.0, unbound=False)
    bulk = fe.rmsd_contribution(x, pmf, force_constant=3000.0, unbound=True)
    # applying a restraint has a positive free-energy cost; bound enters negative,
    # bulk positive, and they are exact negatives of each other.
    assert bulk > 0
    assert bound == pytest.approx(-bulk)


def test_rmsd_zero_force_constant_is_zero():
    x = np.linspace(0.0, 0.3, 61)
    pmf = np.zeros_like(x)
    assert fe.rmsd_contribution(
        x, pmf, force_constant=0.0, unbound=True
    ) == pytest.approx(0.0)


def test_boresch_contribution_is_negative_cost():
    x = np.linspace(0.5, 1.5, 101)  # rad
    pmf = np.zeros_like(x)
    dg = fe.boresch_contribution(x, pmf, theta_0=1.0, force_constant=100.0)
    assert dg < 0  # returns the negative cost of applying the restraint


def test_separation_contribution_finite():
    x = np.linspace(0.9, 3.0, 211)  # nm
    pmf = np.zeros_like(x)
    dg = fe.separation_contribution(x, pmf, r_star=2.5, force_constant=K_SEP)
    assert math.isfinite(dg)


def test_separation_requires_two_points():
    with pytest.raises(ValueError):
        fe.separation_contribution([1.0], [0.0], r_star=1.0, force_constant=K_SEP)


def _pmf_with_unsampled_margins():
    """WHAM-like output: sampled 0.9-3.0 nm, empty (inf) margin bins either side."""
    x = np.round(np.arange(0.80, 3.1001, 0.01), 4)
    pmf = np.where((x >= 0.9) & (x <= 3.0), 10.0 * (x - 1.2) ** 2, np.inf)
    return x, pmf


@pytest.mark.parametrize("r_star", [3.5, 3.05, 0.85])
def test_separation_contribution_rejects_r_star_outside_the_sampled_pmf(r_star):
    # Regression: r* beyond the grid silently took W(r*) from pmf[0] and
    # integrated everything (a plausible-looking but wrong ΔG); r* in an unsampled
    # margin bin gave W(r*) = inf and a NaN result.
    x, pmf = _pmf_with_unsampled_margins()
    with pytest.raises(ValueError, match="outside the sampled separation PMF"):
        fe.separation_contribution(x, pmf, r_star=r_star, force_constant=K_SEP)


@pytest.mark.parametrize(
    "bad",
    [np.inf, np.nan, -np.inf],
    ids=["unsampled bin (inf)", "failed WHAM run (nan)", "-inf"],
)
def test_separation_contribution_rejects_a_non_finite_w_r_star(bad):
    x, pmf = _pmf_with_unsampled_margins()
    pmf[np.argmax(x >= 2.5)] = bad  # a bad bin inside the sampled range
    with pytest.raises(ValueError, match=r"W\(r\*\) is not finite"):
        fe.separation_contribution(x, pmf, r_star=2.5, force_constant=K_SEP)


def test_separation_contribution_unchanged_for_a_valid_r_star():
    # W(r*) is the first grid point at or beyond r*, and the integral includes it.
    x, pmf = _pmf_with_unsampled_margins()
    r_star = 2.99
    i = int(np.argmax(x >= r_star))
    beta = 1.0 / (fe.BOLTZMANN * fe.TEMPERATURE)
    width = float(x[1] - x[0])
    expected_integral = width * sum(
        math.exp(-beta * (p - pmf[i])) for p in pmf[: i + 1] if np.isfinite(p)
    )
    expected = -math.log(3.0 * expected_integral / fe.RADIUS_SPHERE_NM) / beta
    assert fe.separation_contribution(
        x, pmf, r_star, force_constant=K_SEP
    ) == pytest.approx(expected)


def test_separation_convergence_check_rejects_r_star_outside_the_sampled_pmf():
    x, pmf = _pmf_with_unsampled_margins()
    with pytest.raises(ValueError, match="outside the sampled separation PMF"):
        fe.contribution_converged(
            x, pmf, cv_type="separation", force_constant=0.0, r_star=3.5
        )
    # without r*, it uses the last sampled point rather than an empty margin bin
    fe.contribution_converged(x, pmf, cv_type="separation", force_constant=0.0)


def test_standard_state_correction_finite():
    dg = fe.standard_state_correction(
        r_star=3.0, theta_a_min=1.2, theta_b_min=1.4, force_constant=100.0
    )
    assert math.isfinite(dg)


def test_integrands_flat_pmf_numerator_unity():
    x = np.linspace(0.0, 0.3, 31)
    pmf = np.zeros_like(x)
    xs, num, den = fe.integrands(x, pmf, force_constant=3000.0)
    assert np.allclose(num, 1.0)
    assert np.all(den <= num + 1e-12)  # denominator has the extra restraint term
    assert xs.shape == num.shape == den.shape


def test_integrands_drops_nonfinite():
    x = np.array([0.0, 0.1, 0.2])
    pmf = np.array([0.0, np.inf, 0.0])
    xs, num, den = fe.integrands(x, pmf, force_constant=1.0)
    assert xs.size == 2


def _contribution(cv_type, x, pmf):
    if cv_type == "rmsd":
        return fe.rmsd_contribution(x, pmf, K_RMSD, unbound=True)
    if cv_type == "boresch":
        return fe.boresch_contribution(x, pmf, theta_0=1.0, force_constant=K_BORESCH)
    return fe.separation_contribution(x, pmf, r_star=2.5, force_constant=K_SEP)


def _sampled_pmf(cv_type):
    if cv_type == "rmsd":
        x = np.linspace(0.0, 0.3, 61)
        return x, 20.0 * x
    if cv_type == "boresch":
        x = np.linspace(0.5, 1.5, 101)
        return x, 5.0 * (x - 1.0) ** 2
    x = np.linspace(0.9, 3.0, 211)
    return x, -5.0 * np.exp(-((x - 1.2) ** 2) / 0.1)


CV_TYPES = ["rmsd", "boresch", "separation"]
FORCE_CONSTANTS = {"rmsd": K_RMSD, "boresch": K_BORESCH, "separation": K_SEP}


def _hole(cv_type, x, window_widths):
    """Bin indices of a hole ``window_widths`` wide, a quarter of the way in."""
    width = math.sqrt(fe.BOLTZMANN * fe.TEMPERATURE / FORCE_CONSTANTS[cv_type])
    bins = max(1, math.ceil(window_widths * width / (x[1] - x[0])))
    start = len(x) // 4
    return np.arange(start, start + bins)


@pytest.mark.parametrize("cv_type", CV_TYPES)
@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
@pytest.mark.parametrize("window_widths", [1.0, 5.0])
def test_contributions_reject_a_gap_between_windows(cv_type, bad, window_widths):
    # Windows that don't overlap leave an unsampled stretch inside the PMF. WHAM
    # then sets the offset between the segments either side arbitrarily, and
    # giving the gap zero weight returned a plausible but wrong free energy.
    x, pmf = _sampled_pmf(cv_type)
    hole = _hole(cv_type, x, window_widths)
    pmf[hole] = bad
    with pytest.raises(ValueError, match="unsampled stretch") as excinfo:
        _contribution(cv_type, x, pmf)
    # The reported edges bound the missing bins and differ by the reported span.
    span, lo, hi = map(
        float,
        re.search(
            r"stretch of (\S+) \(.*\) from (\S+) to (\S+) ", str(excinfo.value)
        ).groups(),
    )
    bin_width = x[1] - x[0]
    assert hi - lo == pytest.approx(span, abs=2e-4)
    assert span == pytest.approx(len(hole) * bin_width, abs=1e-4)
    assert lo == pytest.approx(x[hole[0]] - bin_width / 2, abs=1e-4)


@pytest.mark.parametrize("cv_type", CV_TYPES)
@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
@pytest.mark.parametrize("window_widths", [0.0, 0.5], ids=["one bin", "half a width"])
def test_contributions_give_a_narrow_hole_zero_weight(cv_type, bad, window_widths):
    # A hole narrower than a window has samples from one window on both sides,
    # so WHAM places them consistently: the hole simply carries no weight.
    x, pmf = _sampled_pmf(cv_type)
    hole = _hole(cv_type, x, window_widths)
    holed = pmf.copy()
    holed[hole] = bad
    assert _contribution(cv_type, x, holed) == pytest.approx(
        _contribution(cv_type, np.delete(x, hole), np.delete(pmf, hole))
    )


@pytest.mark.parametrize("cv_type", CV_TYPES)
@pytest.mark.parametrize("grid", ["descending", "a repeated bin"])
def test_contributions_require_an_ascending_grid(cv_type, grid):
    # The integrals assume WHAM's ascending bins; a descending grid made the
    # separation bin width negative and reported a hole's edges backwards.
    x, pmf = _sampled_pmf(cv_type)
    if grid == "descending":
        x, pmf = x[::-1], pmf[::-1]
    else:
        x = x.copy()
        x[10] = x[9]
    with pytest.raises(ValueError, match="strictly ascending"):
        _contribution(cv_type, x, pmf)


@pytest.mark.parametrize("cv_type", CV_TYPES)
@pytest.mark.parametrize("force_constant", [0.0, -1.0])
def test_a_hole_cannot_be_judged_without_a_window_bias(cv_type, force_constant):
    # The window width sqrt(kT/k) needs k > 0; say so rather than failing with a
    # bare ZeroDivisionError or math domain error.
    x, pmf = _sampled_pmf(cv_type)
    pmf[_hole(cv_type, x, 0.0)] = np.inf
    with pytest.raises(ValueError, match="without a window bias"):
        if cv_type == "rmsd":
            fe.rmsd_contribution(x, pmf, force_constant, unbound=True)
        elif cv_type == "boresch":
            fe.boresch_contribution(x, pmf, theta_0=1.0, force_constant=force_constant)
        else:
            fe.separation_contribution(
                x, pmf, r_star=2.5, force_constant=force_constant
            )


# thetaA run_01 of a healthy 1FAP ensemble (WHAM, 50 bins): a stray sample in
# each tail lies beyond an empty bin, inside the sampled range.
THETA_A_1FAP = np.array(
    [np.inf, 5.559060, np.inf, np.inf, 4.659303, 4.360501, 3.371808, 2.625539,
     2.040366, 1.533646, 1.035079, 0.727898, 0.415558, 0.247319, 0.106095,
     0.078875, 0.055942, 0.050240, 0.001073, 0.052865, 0.000000, 0.067705,
     0.159567, 0.333968, 0.604651, 0.881804, 1.266063, 1.638726, 2.018792,
     2.440405, 2.809016, 3.055437, 3.492432, 3.994601, 4.996363, np.inf,
     5.857801, np.inf, np.inf]
)  # fmt: skip


def test_stray_tail_samples_in_a_real_pmf_are_accepted():
    x = np.round(1.791 + 0.014 * np.arange(THETA_A_1FAP.size), 3)
    dg = fe.boresch_contribution(
        x, THETA_A_1FAP, theta_0=2.071, force_constant=K_BORESCH
    )
    assert math.isfinite(dg)


@pytest.mark.parametrize("cv_type", CV_TYPES)
def test_contributions_ignore_unsampled_margins(cv_type):
    # WHAM's empty bins outside the window range carry zero weight: the result
    # equals that of the trimmed PMF.
    x, pmf = _sampled_pmf(cv_type)
    padded = pmf.copy()
    padded[:3] = np.inf
    padded[-3:] = np.nan
    trimmed = slice(3, -3)
    assert _contribution(cv_type, x, padded) == pytest.approx(
        _contribution(cv_type, x[trimmed], pmf[trimmed])
    )


def test_separation_ignores_a_gap_beyond_r_star():
    # Bins beyond r* are never integrated, so a hole out there does no harm.
    x, pmf = _sampled_pmf("separation")
    beyond = pmf.copy()
    beyond[(x > 2.7) & (x < 2.9)] = np.inf  # several window widths
    assert fe.separation_contribution(
        x, beyond, r_star=2.5, force_constant=K_SEP
    ) == pytest.approx(
        fe.separation_contribution(x, pmf, r_star=2.5, force_constant=K_SEP)
    )


def test_separation_plateau_reached():
    x = np.linspace(0.9, 3.0, 43)
    flat_tail = -5.0 * np.maximum(0.0, 2.6 - x)  # rises to 0 by 2.6 nm, then flat
    reached, grad = fe.separation_plateau_reached(x, flat_tail)
    assert reached and abs(grad) < 0.1

    sloped = -2.0 * x  # never flattens
    reached2, grad2 = fe.separation_plateau_reached(x, sloped)
    assert not reached2 and abs(grad2) > 0.5

    accepted = -0.4 * x
    reached3, grad3 = fe.separation_plateau_reached(x, accepted)
    assert reached3 and abs(grad3) == pytest.approx(0.4)

    rejected = -0.6 * x
    reached4, grad4 = fe.separation_plateau_reached(x, rejected)
    assert not reached4 and abs(grad4) == pytest.approx(0.6)


def test_contribution_converged_bracketed_well():
    # integrand exp(-bW) peaks mid-range and decays to <1% at both ends -> converged
    x = np.linspace(-1.0, 1.0, 101)
    pmf = 100.0 * x**2
    assert fe.contribution_converged(x, pmf, cv_type="rmsd", force_constant=0.0)


def test_contribution_unconverged_edge_peak():
    # integrand rises monotonically -> peaks at the high edge -> not bracketed
    x = np.linspace(0.0, 1.0, 101)
    pmf = -50.0 * x
    assert not fe.contribution_converged(x, pmf, cv_type="rmsd", force_constant=0.0)


def test_contribution_converged_separation():
    x = np.linspace(0.9, 3.0, 43)
    pmf = 20.0 * (x - 1.8) ** 2 - 20.0  # well with rising edges within the range
    assert fe.contribution_converged(
        x, pmf, cv_type="separation", force_constant=0.0, r_star=3.0
    )


def test_an_unsampled_margin_does_not_pass_the_convergence_check():
    # The WHAM histogram runs past the outermost window centres by design, so
    # almost every real PMF has unsampled bins at its ends. Weighting those as
    # zero made them look like a decayed integrand, and the check passed
    # without ever testing the data - exactly where the windows fall short.
    x = np.linspace(0.0, 1.0, 101)
    pmf = -50.0 * x  # integrand rises to the high edge: not bracketed
    assert not fe.contribution_converged(x, pmf, cv_type="rmsd", force_constant=0.0)

    with_margin = np.concatenate([pmf, [np.inf, np.inf]])
    x_with_margin = np.linspace(0.0, 1.02, 103)

    assert not fe.contribution_converged(
        x_with_margin, with_margin, cv_type="rmsd", force_constant=0.0
    )


def test_a_separation_margin_does_not_pass_the_convergence_check():
    x = np.linspace(0.9, 3.0, 43)
    pmf = -10.0 * x  # falls all the way to r*, so the integrand never decays
    unsampled = pmf.copy()
    unsampled[-2:] = np.inf

    assert not fe.contribution_converged(
        x, unsampled, cv_type="separation", force_constant=0.0
    )


def test_a_pmf_with_too_few_sampled_bins_is_not_converged():
    x = np.linspace(0.0, 1.0, 5)
    pmf = np.array([np.inf, np.inf, 1.0, np.inf, np.inf])

    assert not fe.contribution_converged(x, pmf, cv_type="rmsd", force_constant=0.0)


def test_binding_free_energy_is_sum():
    assert fe.binding_free_energy(-8.7, -0.5, -19.4, 7.9) == pytest.approx(
        -8.7 - 0.5 - 19.4 + 7.9
    )


def test_combine_errors_quadrature():
    assert fe.combine_errors(3.0, 4.0) == pytest.approx(5.0)


def test_temperature_changes_result():
    x = np.linspace(0.0, 0.3, 61)
    pmf = np.zeros_like(x)
    a = fe.rmsd_contribution(x, pmf, 3000.0, unbound=True, temperature=298.15)
    b = fe.rmsd_contribution(x, pmf, 3000.0, unbound=True, temperature=310.0)
    assert a != b
