"""Geometric-route free-energy contributions from umbrella-sampling PMFs.

Within the geometric-route + umbrella-sampling method, each stage
yields a PMF (via WHAM) which is turned into a free-energy contribution by the
integrals below. The standard-state binding free energy is their sum:

    dG_bind = dG_RMSD + dG_Boresch + dG_sep + dG_corr

with the sign convention baked into the functions so that a plain sum is correct:

* ``rmsd_contribution`` returns ``+`` for a bulk (released) stage and ``-`` for a
  bound (applied) stage, so summing the RMSD stages gives
  ``dG_c^bulk - dG_c^bound``;
* ``boresch_contribution`` returns the negative cost of a bound-state
  orientational restraint (``-dG_o^bound``);
* ``separation_contribution`` integrates the separation PMF;
* ``standard_state_correction`` is the analytical release term.

Unit convention (matching the template): spatial CVs (RMSD, separation) and
their force constants are in **nm** / kcal·mol⁻¹·nm⁻²; angular CVs (Boresch) in
**rad** / kcal·mol⁻¹·rad⁻². The force constant passed here must equal the one
written to the WHAM metafile - the calculation config is the single source of
truth for it, which structurally prevents the sim/analysis mismatch present in
the original template scripts.
"""

from __future__ import annotations

import math

import numpy as np

BOLTZMANN = 0.0019872041  # kcal/mol/K
TEMPERATURE = 300.0  # K - uniform production temperature (matches config.sampling)
STANDARD_VOLUME_NM3 = 1660.0 * 0.001  # 1660 Angstrom^3 expressed in nm^3
RADIUS_SPHERE_NM = (3.0 * STANDARD_VOLUME_NM3 / (4.0 * math.pi)) ** (1.0 / 3.0)


def _beta(temperature: float) -> float:
    return 1.0 / (BOLTZMANN * temperature)


def _finite_pmf(pmf: np.ndarray) -> np.ndarray:
    """Replace non-finite PMF bins with ``+inf`` so they contribute
    ``exp(-beta*inf) = 0`` to the integrals, without disturbing the CV grid.

    WHAM emits ``inf`` for unsampled bins (which already self-zero) and can emit
    ``nan`` on failures (which would otherwise poison the sum); this maps both,
    and ``-inf``, to a zero-weight bin. Zero weight is only right for the
    unsampled margins and narrow holes: the contributions reject wider
    unsampled stretches inside the integrated range (``_reject_interior_gaps``).
    """
    return np.where(np.isfinite(pmf), pmf, np.inf)


INTERIOR_GAP_MAX_SD = 1.0
"""Widest unsampled stretch inside a PMF, in window widths, that is tolerated.

A window width is ``sqrt(kT/k)``, the spread of a window under its harmonic
bias alone. WHAM connects bins through the windows that sample them, so a
narrow hole with samples from one window on both sides is placed consistently:
in a healthy 1FAP ensemble (30 PMFs) the widest such hole was 0.36 widths,
always a stray tail sample beyond an empty bin. Windows that genuinely fail to
overlap leave far wider stretches - about 20 widths with the separation windows
over 1.65-2.15 nm removed. The same threshold as ``overlap.GAP_WARN_SD``, which
measures the raw samples rather than the PMF.
"""


def _cv_grid(x) -> np.ndarray:
    """``x`` as a float array, required to be strictly ascending.

    WHAM writes its bins in ascending order, and the integrals rely on it: the
    separation integral runs from the start of the array to r* and takes the
    bin width as ``x[1] - x[0]``. A descending, repeated or shuffled grid would
    otherwise give a domain error or a wrong number rather than say why.
    """
    x = np.asarray(x, dtype=float)
    if np.any(np.diff(x) <= 0):
        raise ValueError(
            "the CV grid must be strictly ascending, as WHAM writes it; got "
            f"{x[0]:.4f} ... {x[-1]:.4f} with {int(np.sum(np.diff(x) <= 0))} "
            "non-increasing step(s)"
        )
    return x


def _reject_interior_gaps(
    x: np.ndarray,
    pmf: np.ndarray,
    force_constant: float,
    *,
    temperature: float,
    stop: int | None = None,
) -> None:
    """Raise if an unsampled stretch inside the integrated range is too wide.

    ``x`` is the ascending grid :func:`_cv_grid` returns. The range runs from
    the first finite bin to ``stop`` (inclusive), or to the last finite bin when
    ``stop`` is None. Empty margins outside it are WHAM's
    unsampled ends and contribute zero, as do holes narrower than
    ``INTERIOR_GAP_MAX_SD`` window widths. A wider stretch means neighbouring
    windows do not overlap: WHAM cannot connect the segments either side, fixes
    their relative offset arbitrarily, and the integral would count the gap as
    zero weight - a plausible but wrong free energy.
    """
    finite = np.flatnonzero(np.isfinite(pmf))
    if finite.size == 0 or x.size < 2:
        return
    end = int(finite[-1]) if stop is None else stop
    holes = np.flatnonzero(~np.isfinite(pmf[finite[0] : end + 1])) + finite[0]
    if holes.size == 0:
        return
    if force_constant <= 0:
        raise ValueError(
            "cannot judge a hole in the PMF without a window bias "
            f"(force_constant = {force_constant}); it must be > 0"
        )
    bin_width = float(x[1] - x[0])
    window_width = math.sqrt(BOLTZMANN * temperature / force_constant)
    runs = np.split(holes, np.flatnonzero(np.diff(holes) > 1) + 1)
    widest = max(runs, key=len)
    span = len(widest) * bin_width
    if span >= INTERIOR_GAP_MAX_SD * window_width:
        # WHAM's x are bin centres: report the hole's edges, so they differ by span.
        lo = float(x[widest[0]]) - 0.5 * bin_width
        hi = float(x[widest[-1]]) + 0.5 * bin_width
        raise ValueError(
            f"PMF has an unsampled stretch of {span:.4f} "
            f"({span / window_width:.1f} window widths) from {lo:.4f} to {hi:.4f} "
            "inside its sampled range: neighbouring windows don't overlap there, "
            "so WHAM can't connect the segments either side. Add windows to close "
            "the gap"
        )


def rmsd_contribution(
    x,
    pmf,
    force_constant: float,
    *,
    unbound: bool = False,
    temperature: float = TEMPERATURE,
) -> float:
    """Free-energy contribution of an RMSD restraint (centre 0).

    Returns ``+`` when ``unbound`` (a released/bulk restraint) and ``-`` for a
    bound (applied) restraint, so summing over stages yields
    ``dG_c^bulk - dG_c^bound``.
    """
    beta = _beta(temperature)
    x = _cv_grid(x)
    pmf = _finite_pmf(np.asarray(pmf, dtype=float))
    _reject_interior_gaps(x, pmf, force_constant, temperature=temperature)
    numerator = float(np.sum(np.exp(-beta * pmf)))
    denominator = float(np.sum(np.exp(-beta * (pmf + 0.5 * force_constant * x**2))))
    contribution = math.log(numerator / denominator) / beta
    return contribution if unbound else -contribution


def boresch_contribution(
    x, pmf, theta_0: float, force_constant: float, *, temperature: float = TEMPERATURE
) -> float:
    """Negative free-energy cost of applying a Boresch restraint about ``theta_0``."""
    beta = _beta(temperature)
    x = _cv_grid(x)
    pmf = _finite_pmf(np.asarray(pmf, dtype=float))
    _reject_interior_gaps(x, pmf, force_constant, temperature=temperature)
    numerator = float(np.sum(np.exp(-beta * pmf)))
    denominator = float(
        np.sum(np.exp(-beta * (pmf + 0.5 * force_constant * (x - theta_0) ** 2)))
    )
    return -math.log(numerator / denominator) / beta


def _r_star_point(x: np.ndarray, pmf: np.ndarray, r_star: float) -> tuple[int, float]:
    """Index and value of W(r*): the PMF at the first grid point at or beyond r*.

    Raises if ``r_star`` lies outside the sampled (finite) part of the PMF, or if
    that grid point is unsampled, rather than reading W(r*) from an arbitrary bin
    and returning a plausible-looking but wrong free energy.
    """
    sampled = np.isfinite(pmf)
    if not sampled.any():
        raise ValueError("separation PMF has no sampled (finite) points")
    lo, hi = float(x[sampled].min()), float(x[sampled].max())
    if not lo <= r_star <= hi:
        raise ValueError(
            f"r* = {r_star:.4f} nm lies outside the sampled separation PMF "
            f"({lo:.4f}-{hi:.4f} nm); choose r* within the separation windows"
        )
    index = int(np.argmax(x >= r_star))
    if not sampled[index]:
        raise ValueError(
            f"W(r*) is not finite at {x[index]:.4f} nm (the first PMF point at or "
            f"beyond r* = {r_star:.4f} nm): an unsampled bin or a failed WHAM run"
        )
    return index, float(pmf[index])


def separation_contribution(
    x, pmf, r_star: float, *, force_constant: float, temperature: float = TEMPERATURE
) -> float:
    """Integrate the separation PMF out to ``r_star`` (all lengths in nm).

    ``force_constant`` is the windows' bias (kcal·mol⁻¹·nm⁻²). It does not enter
    the integral; it sets the window width that unsampled stretches are judged
    against. Raises if ``r_star`` lies outside the sampled part of the PMF, if
    W(r*) falls on an unsampled bin, or if the windows leave a gap between the
    first sampled point and r*.
    """
    beta = _beta(temperature)
    x = _cv_grid(x)
    pmf = _finite_pmf(np.asarray(pmf, dtype=float))
    if x.size < 2:
        raise ValueError("separation PMF needs at least two points")

    r_star_index, w_r_star = _r_star_point(x, pmf, r_star)
    # Only up to r*: bins beyond it are never integrated.
    _reject_interior_gaps(
        x, pmf, force_constant, temperature=temperature, stop=r_star_index
    )
    width = float(x[1] - x[0])
    integral = width * float(
        np.sum(np.exp(-beta * (pmf[: r_star_index + 1] - w_r_star)))
    )
    return -1.0 / beta * math.log(3.0 * integral / RADIUS_SPHERE_NM)


def standard_state_correction(
    r_star: float,
    theta_a_min: float,
    theta_b_min: float,
    force_constant: float,
    *,
    temperature: float = TEMPERATURE,
) -> float:
    """Analytical standard-state correction for releasing the separated proteins.

    Assumes a common Boresch force constant across the angular DoFs (the template
    convention); ``r_star`` in nm, angles in rad.
    """
    beta = _beta(temperature)
    corr = (
        (r_star**2)
        * math.sin(theta_a_min)
        * math.sin(theta_b_min)
        * (2 * math.pi / beta) ** 2.5
        / (
            8
            * (math.pi**2)
            * (4 * math.pi * RADIUS_SPHERE_NM**2)
            * (force_constant**2.5)
        )
    )
    return -1.0 / beta * math.log(corr)


def integrands(x, pmf, force_constant: float, *, temperature: float = TEMPERATURE):
    """Numerator/denominator integrands used to check convergence of a contribution.

    Returns ``(x, exp(-b W), exp(-b (W + 0.5 k x^2)))`` with non-finite PMF points
    removed. Both should decay to a small fraction of their max at the CV extremes.
    """
    beta = _beta(temperature)
    x = np.asarray(x, dtype=float)
    pmf = np.asarray(pmf, dtype=float)
    mask = np.isfinite(pmf)
    x, pmf = x[mask], pmf[mask]
    numerator = np.exp(-beta * pmf)
    denominator = np.exp(-beta * (pmf + 0.5 * force_constant * x**2))
    return x, numerator, denominator


def separation_plateau_reached(
    cv, pmf, *, window_nm: float = 0.4, tol: float = 0.5
) -> tuple[bool, float]:
    """Whether the separation PMF has flattened at large separation.

    Returns ``(reached, gradient)`` where ``gradient`` (kcal/mol/nm) is the
    least-squares slope of the PMF over the final ``window_nm`` of finite data;
    ``reached`` is ``|gradient| <= tol``. A non-flat tail means the unbound state
    was not reached - run windows to larger separation.
    """
    cv = np.asarray(cv, dtype=float)
    pmf = np.asarray(pmf, dtype=float)
    mask = np.isfinite(pmf)
    cv, pmf = cv[mask], pmf[mask]
    if cv.size < 2:
        return False, float("nan")
    tail = cv >= (cv[-1] - window_nm)
    if int(tail.sum()) >= 2:
        gradient = float(np.polyfit(cv[tail], pmf[tail], 1)[0])
    else:  # window too narrow for the grid - use the last two points
        gradient = float((pmf[-1] - pmf[-2]) / (cv[-1] - cv[-2]))
    return abs(gradient) <= tol, gradient


def _ends_decayed(values: np.ndarray, tol: float) -> bool:
    """Whether a normalised integrand has decayed to ``<= tol`` of its peak at both
    ends (finite entries only)."""
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return False
    peak = float(finite.max())
    if peak <= 0.0:
        return False
    return bool(finite[0] <= tol * peak and finite[-1] <= tol * peak)


def contribution_converged(
    cv,
    pmf,
    *,
    cv_type: str,
    force_constant: float,
    theta_0: float = 0.0,
    r_star: float | None = None,
    temperature: float = TEMPERATURE,
    tol: float = 0.01,
) -> bool:
    """Whether a stage's contribution integrand is bracketed by its windows.

    Applies Tan et al.'s convergence criterion [1]: the integrand(s) must decay to
    ``< tol`` (1%) of their maximum at both CV extremes, so ``> 98 %`` of the
    contribution is captured. For RMSD/Boresch this checks the numerator
    ``exp(-b W)`` and denominator ``exp(-b (W + ½k(η-η₀)²))``; for separation, the
    ``exp(-b (W(r)-W(r*)))`` integrand up to ``r_star``. Poor decay means windows
    should be added at the offending extreme.

    [1] B. Tan, A. Ciulli and J. Michel, J. Chem. Theory Comput.,
    (2026), 22(21), 11662-11675.
    """
    beta = _beta(temperature)
    cv = np.asarray(cv, dtype=float)
    pmf = np.asarray(pmf, dtype=float)

    # Judge the first and last *sampled* bins. Zero-weighting an unsampled bin
    # is right for the integrals, but here it would decide the verdict: the
    # weight is exp(-beta*inf) = 0.0, which is finite and so survives into
    # _ends_decayed, where it cannot be told apart from an integrand that
    # genuinely decayed. The histogram runs past the outermost window centres by
    # design, so nearly every PMF has such a margin and would pass untested.
    sampled = np.isfinite(pmf)
    cv, pmf = cv[sampled], pmf[sampled]
    if cv.size < 2:
        return False

    if cv_type == "separation":
        if r_star is None:
            r_star = float(cv.max())  # last sampled point
        _, w_star = _r_star_point(cv, pmf, r_star)
        selection = cv <= r_star
        checks = [np.exp(-beta * (pmf[selection] - w_star))]
    else:
        numerator = np.exp(-beta * pmf)
        denominator = np.exp(-beta * (pmf + 0.5 * force_constant * (cv - theta_0) ** 2))
        checks = [numerator, denominator]

    return all(_ends_decayed(arr, tol) for arr in checks)


def binding_free_energy(
    dg_rmsd: float, dg_boresch: float, dg_sep: float, dg_corr: float
) -> float:
    """Assemble the standard-state binding free energy from its contributions."""
    return dg_rmsd + dg_boresch + dg_sep + dg_corr


def combine_errors(*errors: float) -> float:
    """Combine independent standard errors in quadrature."""
    return math.sqrt(sum(e**2 for e in errors))
