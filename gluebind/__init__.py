"""gluebind - geometric-route umbrella-sampling ternary-complex binding free energies.

Package layout is as follows: :mod:`gluebind.config` (typed
configuration), :mod:`gluebind.state` (on-disk run state), :mod:`gluebind.backend`
(job submission), :mod:`gluebind.restraints` (OpenMM force builders),
:mod:`gluebind.selection` (anchor/equilibration analysis),
:mod:`gluebind.simulation` (window/steered-MD runners), :mod:`gluebind.runners`
(the nested orchestration hierarchy) and :mod:`gluebind.analysis` (WHAM +
free-energy assembly).

Only lightweight, dependency-safe objects are re-exported here: the drivers, the
typed configs, and the job backends those configs are paired with. The rest of the
execution seam (``Scheduler``, ``SlotPool``, ``JobSpec``) stays in
:mod:`gluebind.backend`, since it is internal machinery rather than user-facing
API. Heavy optional dependencies (OpenMM, BioSimSpace, MDAnalysis) are imported
lazily inside their own subpackages so that ``import gluebind`` stays cheap and
works in a bare environment.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gluebind")
except PackageNotFoundError:  # not installed (e.g. imported from a bare source tree)
    __version__ = "0.0.0+unknown"

from gluebind.backend.base import Backend
from gluebind.backend.grid_engine import GridEngineBackend
from gluebind.backend.local import LocalBackend
from gluebind.backend.slurm import SlurmBackend
from gluebind.config.calculation import CalculationConfig
from gluebind.config.grid_engine import GridEngineConfig
from gluebind.config.scheduler import SchedulerConfig
from gluebind.config.slurm import SlurmConfig
from gluebind.runners.calc_set import CalcSet
from gluebind.runners.calculation import Calculation
from gluebind.spec_builder import RestraintContext, SpecBuilder
from gluebind.state import RunState

__all__ = [
    "CalculationConfig",
    "SchedulerConfig",
    "GridEngineConfig",
    "SlurmConfig",
    "Backend",
    "LocalBackend",
    "GridEngineBackend",
    "SlurmBackend",
    "RunState",
    "SpecBuilder",
    "RestraintContext",
    "Calculation",
    "CalcSet",
    "__version__",
]
