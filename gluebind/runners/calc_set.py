"""CalcSet - run a whole set of calculations from one place.

The top of the runner hierarchy: ``CalcSet → Calculation → Group → Stage →
Window``. A :class:`CalcSet` is deliberately *nothing more than a directory of
standard calculation basedirs*: its ``base_dir`` contains one subdirectory per
system, each holding a ``config.yaml`` (with its AMBER inputs, paths relative to
the subdirectory). Running scaffolds the usual per-calculation layout
(``.gluebind-state.json``, ``prep/``, ``boresch/`` …) *inside each subdirectory*,
exactly as a single calculation would - CalcSet adds no new per-calculation
structure. The only set-level artifact is a ``results.csv`` at ``base_dir``.

Because each system carries its own full config, systems can differ freely -
ternary complexes with a glue, binary PPIs with none, different targets/mutants -
without any shared-base machinery.

Optional experimental ΔG° values and errors live in a ``benchmark.yaml`` at
``base_dir``: ``experimental_dg: {name: value}`` and
``experimental_dg_error: {name: standard_error}``. Errors are carried into
result rows and ``results.csv`` but are not currently used to weight the
correlation statistics. Aggregation stays dependency-light (numpy + stdlib
``csv``); plotting is intentionally left out of the core.
"""

from __future__ import annotations

import csv
import pathlib

import yaml

from gluebind.backend.base import Backend
from gluebind.backend.scheduler import SlotPool
from gluebind.config.scheduler import SchedulerConfig
from gluebind.logutil import add_console_handler, add_file_handler, get_logger
from gluebind.runners.base import SimulationRunner
from gluebind.runners.calculation import Calculation
from gluebind.stop import StopController

logger = get_logger("calc_set")


class CalcSet(SimulationRunner):
    """A directory of per-system calculation basedirs, run and analysed together.

    ``scheduler_config``, when supplied, is forwarded to each child calculation
    for backend-neutral queue throttling and polling.
    """

    CONFIG_FILENAME = "config.yaml"
    MANIFEST_FILENAME = "benchmark.yaml"
    RESULTS_FILENAME = "results.csv"

    def __init__(
        self,
        base_dir: str | pathlib.Path,
        backend: Backend,
        *,
        scheduler_config: SchedulerConfig | None = None,
        platform: str = "CUDA",
        poll_interval: float = 30.0,
        log_to_console: bool = True,
    ) -> None:
        super().__init__(base_dir)
        self.backend = backend
        self.log_to_console = log_to_console
        self._stop_marker = StopController.marker_path(self.base_dir)
        self._stop = StopController((self._stop_marker,))
        self.experimental = self._load_experimental(
            self.base_dir / self.MANIFEST_FILENAME
        )
        self.experimental_errors = self._load_experimental_errors(
            self.base_dir / self.MANIFEST_FILENAME
        )
        self.calcs: dict[str, Calculation] = {}
        for system_dir in self._system_dirs(self.base_dir):
            self.calcs[system_dir.name] = Calculation.from_config(
                system_dir / self.CONFIG_FILENAME,
                backend,
                base_dir=system_dir,
                scheduler_config=scheduler_config,
                platform=platform,
                poll_interval=poll_interval,
                stop_paths=(self._stop_marker,),
                log_to_console=log_to_console,
            )
        self.sub_runners = list(self.calcs.values())

    @classmethod
    def _system_dirs(cls, base_dir: pathlib.Path) -> list[pathlib.Path]:
        """Subdirectories of ``base_dir`` that contain a ``config.yaml`` (sorted)."""
        if not base_dir.is_dir():
            return []
        return sorted(
            p
            for p in base_dir.iterdir()
            if p.is_dir() and (p / cls.CONFIG_FILENAME).exists()
        )

    @staticmethod
    def _load_experimental(manifest_path: pathlib.Path) -> dict[str, float]:
        """Optional ``{name: experimental_dg}`` from a ``benchmark.yaml``."""
        if not manifest_path.exists():
            return {}
        data = yaml.safe_load(manifest_path.read_text()) or {}
        return {
            str(k): float(v) for k, v in (data.get("experimental_dg") or {}).items()
        }

    @staticmethod
    def _load_experimental_errors(manifest_path: pathlib.Path) -> dict[str, float]:
        """Optional ``{name: experimental_dg_error}`` mapping."""
        if not manifest_path.exists():
            return {}
        data = yaml.safe_load(manifest_path.read_text()) or {}
        return {
            str(k): float(v)
            for k, v in (data.get("experimental_dg_error") or {}).items()
        }

    def prepare(self) -> None:
        """Prepare every system (each through the shared backend)."""
        for calc in self.calcs.values():
            calc.prepare()

    def kill(self) -> dict[str, list[str]]:
        """Stop the set and cancel all recorded jobs in every calculation.

        The set marker is written before individual handles are read, so active
        drivers cannot submit later systems or stages. Returns the handles
        requested for cancellation, keyed by system name. No run files are
        deleted; call :meth:`clear_stop_request` before resuming.
        """
        self._stop.request_stop()
        return {name: calc.kill() for name, calc in self.calcs.items()}

    def clear_stop_request(self) -> None:
        """Explicitly allow this stopped calculation set to be resumed."""
        self._stop.clear_own_stop(self._stop_marker)
        for calc in self.calcs.values():
            calc.clear_stop_request()

    def run(
        self,
        *,
        max_parallel_systems: int = 1,
        max_concurrent_jobs: int | None = None,
    ) -> None:
        """Run every system, sequentially or several at once.

        ``max_parallel_systems=1`` (default) runs each system's full pipeline (prep
        → RMSD → sequential Boresch → SMD → separation) to completion before the
        next begins. ``>1`` runs that many systems concurrently, each on its own
        thread - so one system's serial phases (the Boresch chain, prep/SMD waits)
        overlap with another's active windows, and the cluster stays fuller. The
        backend does the real work distribution across nodes; the threads just keep
        the queue fed.

        ``max_concurrent_jobs`` caps the *total* in-flight jobs across all
        concurrent systems (via a shared :class:`SlotPool`) so parallel submission
        stays within the cluster's per-user limit; leave it ``None`` to let each
        system use its own scheduler limit. Ignored when running sequentially.

        Each calc is independently resumable, so re-running skips completed work.
        One system's failure does not abort the benchmark: errors are collected and
        re-raised in a summary once every system has been attempted.
        """
        add_file_handler(self.base_dir)
        if self.log_to_console:
            add_console_handler()
        if max_parallel_systems < 1:
            raise ValueError("max_parallel_systems must be >= 1")
        if self._stop.requested():
            logger.info(
                "calculation set %s remains stopped; call clear_stop_request() "
                "before resuming",
                self.base_dir.name,
            )
            return

        if max_parallel_systems == 1:
            failures = self._run_sequential()
        else:
            failures = self._run_parallel(max_parallel_systems, max_concurrent_jobs)

        if self._stop.requested():
            logger.info(
                "calculation set %s stopped by persistent stop request",
                self.base_dir.name,
            )
            return
        if failures:
            summary = "; ".join(f"{name}: {exc}" for name, exc in failures.items())
            raise RuntimeError(
                f"{len(failures)}/{len(self.calcs)} system(s) failed to run: {summary}"
            )
        logger.info("all %d system(s) complete", len(self.calcs))

    def _run_one(
        self, name: str, calc: Calculation, job_slots=None
    ) -> Exception | None:
        """Run one system, returning its exception (surfaced, not raised) or None."""
        try:
            calc.run(job_slots=job_slots)
            return None
        except Exception as exc:  # noqa: BLE001 - surface per system, keep going
            logger.error("system %s failed: %s", name, exc)
            return exc

    def _run_sequential(self) -> dict[str, Exception]:
        failures: dict[str, Exception] = {}
        total = len(self.calcs)
        for i, (name, calc) in enumerate(self.calcs.items(), start=1):
            if self._stop.requested():
                break
            logger.info("system %d/%d: running %s", i, total, name)
            exc = self._run_one(name, calc)
            if exc is not None:
                failures[name] = exc
        return failures

    def _run_parallel(
        self, max_parallel_systems: int, max_concurrent_jobs: int | None
    ) -> dict[str, Exception]:
        from concurrent.futures import ThreadPoolExecutor

        slots = SlotPool(max_concurrent_jobs) if max_concurrent_jobs else None
        workers = min(max_parallel_systems, len(self.calcs))
        logger.info(
            "running %d system(s), up to %d at once%s",
            len(self.calcs),
            workers,
            f" (<= {max_concurrent_jobs} jobs in flight)" if slots else "",
        )
        failures: dict[str, Exception] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._run_one, name, calc, slots): name
                for name, calc in self.calcs.items()
            }
            for future in futures:
                name = futures[future]
                exc = future.result()  # _run_one never raises; it returns the error
                if exc is not None:
                    failures[name] = exc
        return failures

    def analyse(self, *, save_csv: bool = True) -> dict:
        """Aggregate every system's ΔG° into a table (+ ``results.csv``) and stats.

        Returns ``{"results": [...per-system rows...], "stats": {...}}``. Each row
        carries the system name, its ΔG° and components, and (where present) its
        experimental value. ``stats`` partitions the systems with an experimental
        value by ``rmsd_included``: a ``"full"`` block (Pearson r/R², MAE, Kendall τ)
        for full-ΔG° systems and a ``"ranking_only"`` block (Kendall τ only) for
        separation-PMF-only systems - never pooled, since the latter is a ranking
        metric off the experimental scale. Each block needs >= 2 systems; ``stats``
        is ``{}`` if neither qualifies.
        """
        rows: list[dict] = []
        for name, calc in self.calcs.items():
            # free_energy() rather than analyse(): a benchmark would otherwise
            # regenerate every system's QC plots on each re-analysis, and
            # re-analysis is routine (a different r*, or apply_red toggled).
            # Keep only scalar fields in the CSV row (drop e.g. the stage_sems dict).
            result = {
                k: v for k, v in calc.free_energy().items() if not isinstance(v, dict)
            }
            row = {"system": name, **result}
            if name in self.experimental:
                row["experimental_dg"] = self.experimental[name]
            if name in self.experimental_errors:
                row["experimental_dg_error"] = self.experimental_errors[name]
            rows.append(row)

        stats = correlation_stats(rows)
        if save_csv:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            write_results_csv(self.base_dir / self.RESULTS_FILENAME, rows)
        return {"results": rows, "stats": stats}


# ---- aggregation helpers (pure; unit-tested) -------------------------------


def pearson_r(x, y) -> float:
    """Pearson correlation coefficient (nan for fewer than two points)."""
    import numpy as np

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def mae(x, y) -> float:
    """Mean absolute error between paired values."""
    import numpy as np

    return float(np.mean(np.abs(np.asarray(x, float) - np.asarray(y, float))))


def kendall_tau(x, y) -> float:
    """Kendall's τ rank correlation (nan for fewer than two points)."""
    import numpy as np

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    if n < 2:
        return float("nan")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
            if s > 0:
                concordant += 1
            elif s < 0:
                discordant += 1
    total = n * (n - 1) / 2
    return float((concordant - discordant) / total) if total else float("nan")


def correlation_stats(rows: list[dict]) -> dict:
    """Correlation of calculated vs experimental ΔG, partitioned by ``rmsd_included``.

    Rows with ``rmsd_included`` true carry a full ΔG° (absolute scale, so MAE/R² are
    meaningful); rows with it false carry a separation-PMF-only estimate - a *ranking*
    metric with the ΔG_c legs omitted, so it is not on the experimental scale and only
    a rank correlation (Kendall τ) is meaningful. The two are **never pooled**. Returns
    a ``"full"`` block and/or a ``"ranking_only"`` block (each needs >= 2 systems with
    an experimental value), or ``{}`` if neither qualifies.
    """
    paired = [
        (r["dg_bind"], r["experimental_dg"], bool(r.get("rmsd_included", True)))
        for r in rows
        if r.get("experimental_dg") is not None
    ]
    full = [(c, e) for c, e, included in paired if included]
    ranking = [(c, e) for c, e, included in paired if not included]

    stats: dict = {}
    if len(full) >= 2:
        calc = [c for c, _ in full]
        exp = [e for _, e in full]
        r = pearson_r(calc, exp)
        stats["full"] = {
            "n": len(full),
            "pearson_r": r,
            "r2": r * r,
            "mae": mae(calc, exp),
            "kendall_tau": kendall_tau(calc, exp),
        }
    if len(ranking) >= 2:
        calc = [c for c, _ in ranking]
        exp = [e for _, e in ranking]
        stats["ranking_only"] = {
            "n": len(ranking),
            "kendall_tau": kendall_tau(calc, exp),
            "note": (
                "separation-PMF-only ranking metric (ΔG_c legs omitted) - not on the "
                "experimental scale, so rank correlation only, no MAE/R²"
            ),
        }
    return stats


def write_results_csv(path: str | pathlib.Path, rows: list[dict]) -> pathlib.Path:
    """Write the per-system results table to CSV (columns = union of row keys)."""
    path = pathlib.Path(path)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
