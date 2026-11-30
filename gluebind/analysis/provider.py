"""The real WHAM PMF provider - ``(cv, pmf)`` for a stage.

Given a stage (its windows, each with per-replicate CV timeseries on disk), this
writes a WHAM metadata file per replicate, runs the Grossfield ``wham`` binary
(locally on the driver, or as a submitted SLURM job - resolved question 1), loads
the per-replicate PMFs, and averages them. The returned callable is exactly the
``pmf_provider`` the runner uses for the Boresch equilibrium-value feedback and
that :meth:`Calculation.free_energy` uses for the final contributions.

Unit handling is centralised in :func:`wham_units`: CV timeseries are recorded in
nm (RMSD/separation) or rad (Boresch), so window centres (Å for RMSD, nm for
separation, rad for Boresch) and force constants (kcal/mol/Å² or /rad²) are
converted to match - the config remains the single source of truth for ``k``.
"""

from __future__ import annotations

import pathlib
import shutil
import warnings

from gluebind.analysis.context import WindowSeries
from gluebind.analysis.pmf import average_pmfs
from gluebind.analysis.wham import (
    build_wham_command,
    load_pmf,
    run_wham,
    write_metafile,
)
from gluebind.backend.base import Backend, JobSpec
from gluebind.backend.scheduler import Scheduler
from gluebind.config.calculation import CalculationConfig
from gluebind.simulation.window import CV_TIMESERIES_FILENAME


def wham_units(
    cv_type: str, centre: float, force_constant: float
) -> tuple[float, float]:
    """Convert a window centre + force constant to WHAM units (nm / rad).

    * Boresch - rad and kcal/mol/rad² (no conversion).
    * RMSD - centre Å→nm (x0.1), k Å⁻²→nm⁻² (x100).
    * Separation - centre already nm, k Å⁻²→nm⁻² (x100).
    """
    if cv_type == "boresch":
        return centre, force_constant
    if cv_type == "rmsd":
        return centre * 0.1, force_constant * 100.0
    if cv_type == "separation":
        return centre, force_constant * 100.0
    raise ValueError(f"unknown cv_type {cv_type!r}")


class WhamPmfProvider:
    """Callable ``stage -> (cv, pmf)`` via WHAM over the stage's windows."""

    # Per-stage WHAM histogram bins (matching the reference us_analysis.py):
    # Boresch PMFs use far less data (fewer, tighter windows) so need fewer bins;
    # separation spans the widest range and uses the most.
    _DEFAULT_NUM_BINS = {"boresch": 50, "rmsd": 100, "separation": 200}

    def __init__(
        self,
        config: CalculationConfig,
        *,
        wham_binary: str | pathlib.Path = "wham",
        location: str = "local",
        backend: Backend | None = None,
        num_bins: int | dict | None = None,
        tol: float = 1e-6,
        numpad: int = 0,
        hist_margin: float = 0.1,
        red_fallback_ns: float = 3.5,
    ) -> None:
        if location not in ("local", "slurm"):
            raise ValueError("location must be 'local' or 'slurm'")
        if location == "slurm" and backend is None:
            raise ValueError("a backend is required for location='slurm'")
        resolved = shutil.which(str(wham_binary))
        if resolved is None:
            raise FileNotFoundError(
                f"WHAM binary {str(wham_binary)!r} was not found on PATH. Install it "
                "with `make wham` from the gluebind repo (this compiles Grossfield "
                "WHAM into the active conda environment), or compile it yourself and "
                "put the `wham` binary on your PATH. See the README for the fallback "
                "options if the download URL has changed."
            )
        self.config = config
        self.wham_binary = resolved
        self.location = location
        self.backend = backend
        self.num_bins = num_bins
        self.tol = tol
        self.numpad = numpad
        self.hist_margin = hist_margin
        self.red_fallback_ns = red_fallback_ns
        self._fallbacks: set[tuple[str, str]] = set()
        """``(stage, method)`` pairs already warned about, so a stage of 200
        windows warns once rather than 200 times."""
        self.series: dict[tuple[str, int], list[WindowSeries]] = {}
        """``(stage name, replicate) -> windows``, recorded as WHAM consumed them.

        The downstream QC steps read this instead of walking the run directory or
        re-parsing the metafiles, so they see exactly the files that produced the
        PMF. Populated on every call; a stage analysed twice keeps the latest.
        """

    def __call__(self, stage):
        schedule = self.config.sampling.for_cv(stage.cv_type, stage.name)
        k = schedule.force_constant

        # One histogram range for all replicates, so their PMFs share a grid and
        # can be averaged; replicates may have different window centres.
        centres = [
            wham_units(stage.cv_type, window.centre, k)[0]
            for window in stage.all_windows()
        ]
        params = [
            min(centres) - self.hist_margin,
            max(centres) + self.hist_margin,
            self._num_bins(stage.cv_type),
            self.tol,
            self.config.sampling.temperature_K,
            self.numpad,
        ]

        replicate_pmfs = []
        for replicate in stage.replicates:
            entries = []
            recorded: list[WindowSeries] = []
            for window in stage.windows_for(replicate):
                raw, used, method = self._resolve_timeseries(stage, window)
                centre, k_wham = wham_units(stage.cv_type, window.centre, k)
                entries.append((str(used), centre, k_wham))
                recorded.append(
                    WindowSeries(
                        stage_name=stage.name,
                        cv_type=stage.cv_type,
                        dof=stage.dof,
                        replicate=replicate,
                        label=window.label,
                        centre=window.centre,
                        force_constant=k,
                        raw_path=raw,
                        used_path=used,
                        red_method=method,
                    )
                )
            self.series[(stage.name, replicate)] = recorded
            metafile = write_metafile(
                entries, stage.base_dir / f"metafile_run{replicate:02d}.txt"
            )
            pmf_out = stage.base_dir / f"pmf_run{replicate:02d}.txt"
            self._run_wham(metafile, pmf_out, params)
            replicate_pmfs.append(load_pmf(pmf_out))

        cv, mean, _sem = average_pmfs(replicate_pmfs)
        # Return the per-replicate free energies too, so free_energy() can propagate
        # the spread across independent repeats into a ΔG uncertainty.
        return cv, mean, [fe for _, fe in replicate_pmfs]

    def _num_bins(self, cv_type: str) -> int:
        """WHAM histogram bins for a stage's CV type - per-stage by default, or a
        uniform int / explicit per-type dict if the caller supplied one."""
        if self.num_bins is None:
            return self._DEFAULT_NUM_BINS[cv_type]
        if isinstance(self.num_bins, dict):
            return self.num_bins.get(cv_type, self._DEFAULT_NUM_BINS[cv_type])
        return self.num_bins

    def _warn_once(self, stage, method: str) -> None:
        """Warn the first time a stage falls back, at the point it happens.

        ``report_red_times`` reports this too, but only ``analyse()`` runs it.
        A bare ``free_energy()`` - which is what :class:`CalcSet` calls for
        every system - would otherwise truncate windows on a guess and say
        nothing.
        """
        key = (stage.name, method)
        if key in self._fallbacks:
            return
        self._fallbacks.add(key)
        if method == "unavailable":
            warnings.warn(
                "the 'red' package is not installed, so no equilibration "
                f"detection ran for stage {stage.name!r}: every window instead "
                f"discards its first {self.red_fallback_ns} ns. Install red, or "
                "set apply_red=false for this CV to use equil_discard_ns "
                "deliberately.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"RED found no equilibration in at least one window of stage "
                f"{stage.name!r}, which instead discards its first "
                f"{self.red_fallback_ns} ns - a fixed guess, not a measured "
                "equilibration time. See analysis/red_times.csv (red_method).",
                stacklevel=2,
            )

    def _fallback_index(self, stage, n_samples: int) -> int:
        """Samples to discard when RED produced no answer for this window.

        The first ``red_fallback_ns`` of the window's sampling time, clamped to
        0.9 of it, matching the reference us_analysis.py.
        """
        schedule = self.config.sampling.for_cv(stage.cv_type, stage.name)
        frac = min(self.red_fallback_ns / schedule.sampling_time_ns, 0.9)
        return int(frac * n_samples)

    def _resolve_timeseries(
        self, stage, window
    ) -> tuple[pathlib.Path, pathlib.Path, str]:
        """``(raw, used, method)`` for this window's CV timeseries.

        ``used`` is what WHAM reads; ``raw`` is the untruncated file, kept so
        that the QC steps can recover how much RED discarded by differencing the
        two without the sampling path having to record it. ``method`` is how the
        cut was chosen - ``"none"``, ``"detected"`` or ``"fallback"`` - which the
        discard alone cannot distinguish: a fallback truncation looks exactly
        like a detection of the same length.

        A timeseries is RED-truncated (equilibration removed) into a ``RED/``
        subdirectory when its schedule sets ``apply_red`` - the default for RMSD
        and separation. Boresch defaults to off and uses the raw file, its fixed
        ``equil_discard_ns`` having been discarded during sampling instead. If
        RED finds no equilibration (or is unavailable), a fixed fraction - the
        first ``red_fallback_ns`` of the window's sampling time - is discarded
        instead, matching the reference us_analysis.py. RED runs on the driver
        (cheap, CPU-only text analysis; no MD).
        """
        import numpy as np

        raw = window.base_dir / CV_TIMESERIES_FILENAME
        if not self.config.sampling.for_cv(stage.cv_type, stage.name).apply_red:
            return raw, raw, "none"

        data = np.loadtxt(raw)
        if data.ndim != 2 or data.shape[0] < 2:
            return raw, raw, "none"  # too short to truncate

        try:
            from gluebind.analysis.pmf import detect_equilibration

            idx = detect_equilibration(data[:, 1])
            method = "detected"
        except ImportError:
            # Distinct from RED failing on this window: the package is absent,
            # so every window will fall back. Reporting that as "no
            # equilibration found" would send the reader to their sampling
            # instead of their environment.
            idx = self._fallback_index(stage, data.shape[0])
            method = "unavailable"
        except Exception:  # noqa: BLE001 - RED found no equilibration here
            idx = self._fallback_index(stage, data.shape[0])
            method = "fallback"
        if method != "detected":
            self._warn_once(stage, method)
        idx = max(0, min(idx, data.shape[0] - 1))

        out = raw.parent / "RED" / raw.name
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out, data[idx:])
        return raw, out, method

    def _run_wham(self, metafile, pmf_out, params) -> None:
        if self.location == "local":
            run_wham(self.wham_binary, params, metafile, pmf_out, log=f"{pmf_out}.log")
            return
        # SLURM: submit the wham invocation as a single job and wait for it.
        cmd = build_wham_command(self.wham_binary, params, metafile, pmf_out)
        spec = JobSpec(
            command=cmd, work_dir=str(pathlib.Path(pmf_out).parent), name="wham"
        )
        if self.backend is None:
            raise RuntimeError("a backend is required for Slurm WHAM execution")
        Scheduler(self.backend, poll_interval=5.0).run([spec])
