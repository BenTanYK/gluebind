"""PMF post-processing: replicate averaging and RED equilibration detection.

Ports the template's ``obtain_av_PMF`` (mean + standard error across replicate
PMFs) and its RED-based truncation of CV timeseries. ``red`` is imported lazily,
so this module is importable without it; it is only needed when detecting
equilibration.
"""

from __future__ import annotations

import math

import numpy as np


def average_pmfs(
    pmfs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average replicate PMFs sharing a common CV grid.

    ``pmfs`` is a list of ``(cv, free_energy)`` pairs. Returns
    ``(cv, mean, standard_error_of_mean)``.
    """
    if not pmfs:
        raise ValueError("no PMFs to average")
    cv = np.asarray(pmfs[0][0], dtype=float)
    stack = np.vstack([np.asarray(w, dtype=float) for _, w in pmfs])
    if stack.shape[1] != cv.size:
        raise ValueError("replicate PMFs have inconsistent lengths")
    n = stack.shape[0]
    mean = stack.mean(axis=0)
    # ddof=1 (sample standard deviation) matches the reference us_analysis.py; for
    # a single replicate the SEM is undefined, so report 0.
    sem = stack.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros_like(mean)
    return cv, mean, sem


def pmf_minimum(cv, pmf) -> float:
    """Return the CV value at the PMF minimum.

    Used to set a Boresch DoF's equilibrium value from its umbrella-sampling PMF
    (the value fed forward to the next sequential Boresch stage). Raises
    ``ValueError`` when no bin is finite, rather than reporting the first CV
    value as a minimum.
    """
    cv = np.asarray(cv, dtype=float)
    pmf = np.asarray(pmf, dtype=float)
    if not np.isfinite(pmf).any():
        raise ValueError(
            "PMF has no finite bins, so it has no minimum: no window of this "
            "stage produced usable samples"
        )
    # Map non-finite bins to +inf so a nan can't hijack argmin (inf never wins).
    pmf = np.where(np.isfinite(pmf), pmf, np.inf)
    return float(cv[int(np.argmin(pmf))])


RED_MAX_SAMPLES = 20000
"""Samples of a window RED examines, which caps how much it can discard.

The cap is deliberate. Discarding more than this would throw away most of a
window's data, and a window that genuinely needs longer than this to
equilibrate is better fixed than truncated: consistently reaching the cap
points at poorly equilibrated starting configurations, or at RED itself
misbehaving, rather than at a limit worth raising.

``red_times.csv`` flags windows whose cut lands against it so that pattern is
visible.
"""
RED_SUBSAMPLE = 2


def detect_equilibration(
    timeseries,
    *,
    subsample: int = RED_SUBSAMPLE,
    max_samples: int = RED_MAX_SAMPLES,
    method: str = "min_sse",
) -> int:
    """Return the index at which ``timeseries`` becomes equilibrated, via RED.

    Wraps ``red.detect_equilibration_window`` (fjclark/red), subsampling to keep
    the input manageable as the template does. Raises ``ImportError`` if ``red``
    is not installed, and propagates RED's own failure (no equilibration found)
    to the caller, which should apply a fallback truncation.
    """
    import red  # lazy: red is an optional dependency

    data = np.asarray(timeseries, dtype=float)
    idx_start, _g, _ess = red.detect_equilibration_window(
        data[:max_samples:subsample], method=method
    )
    return int(idx_start) * subsample
