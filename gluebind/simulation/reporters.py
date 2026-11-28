"""Trajectory reporters that write part of the system.

Solvent dominates a solvated box — for a typical complex the solute is under a
tenth of the atoms — so a trajectory kept for inspection is mostly water. These
reporters write only the leading ``solute_atoms``, which
:mod:`gluebind.system.topology` explains are exactly the atoms solvation did not
add, and which the ``*_solute.prm7`` beside the run's topology reads.

Subsetting happens *as the frames are written*: stripping afterwards would still
pay the full disk and I/O cost first, which is the cost being avoided.
"""

from __future__ import annotations

import pathlib


def solute_topology(topology, solute_atoms: int):
    """An OpenMM topology holding only the leading ``solute_atoms``."""
    import openmm
    from openmm import app, unit

    if not 0 < solute_atoms <= topology.getNumAtoms():
        raise ValueError(
            f"cannot keep the first {solute_atoms} atoms: the system has "
            f"{topology.getNumAtoms()}"
        )
    # Modeller needs positions; they are discarded with it, only the topology
    # is kept.
    nanometer = unit.nanometer  # ty: ignore[unresolved-attribute]
    placeholder = [openmm.Vec3(0, 0, 0)] * topology.getNumAtoms() * nanometer
    modeller = app.Modeller(topology, placeholder)
    modeller.delete([a for a in topology.atoms() if a.index >= solute_atoms])
    subset = modeller.topology
    # Carried over explicitly: a DCD's header records whether there is a unit
    # cell, so a subset topology without one yields a trajectory MDAnalysis
    # reads as aperiodic — and the separation CV is periodic.
    subset.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    return subset


class SoluteDCDReporter:
    """Write a DCD holding only the leading ``solute_atoms`` of the system.

    The same contract as ``openmm.app.DCDReporter``, which it stands in for.
    ``enforce_periodic_box`` defaults to False to match the rest of gluebind:
    continuous coordinates, so the complex is never split across periodic
    images.
    """

    def __init__(
        self,
        file: str | pathlib.Path,
        report_interval: int,
        topology,
        solute_atoms: int,
        dt,
        *,
        enforce_periodic_box: bool = False,
    ) -> None:
        from openmm import app

        self._interval = report_interval
        self._periodic = enforce_periodic_box
        self._solute_atoms = solute_atoms
        self._out = open(file, "wb")
        self._dcd = app.DCDFile(
            self._out,
            solute_topology(topology, solute_atoms),
            dt,
            interval=report_interval,
        )

    def describeNextReport(self, simulation) -> dict:  # noqa: N802 - OpenMM's API
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": self._periodic, "include": ["positions"]}

    def report(self, simulation, state) -> None:
        self._dcd.writeModel(
            state.getPositions(asNumpy=True)[: self._solute_atoms],
            periodicBoxVectors=state.getPeriodicBoxVectors(),
        )

    def __del__(self) -> None:
        out = getattr(self, "_out", None)
        if out is not None:
            out.close()
