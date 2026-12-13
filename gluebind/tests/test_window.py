"""Tests for the WindowSpec model and the run_window entry-point contract."""

import json

import numpy as np
import pytest

from gluebind.simulation import WindowSpec, run_window, window_launch_command
from gluebind.simulation.window import (
    WINDOW_SPEC_FILENAME,
    remap_periodic_values,
)


def _spec() -> WindowSpec:
    return WindowSpec(
        cv_type="rmsd",
        stage_name="receptor_bound",
        cv_centre=0.4,
        replicate=1,
        topology="system.prm7",
        coordinates="system.rst7",
        reference_coordinates="complex.rst7",
        force_constant=5.0,
        sampling_time_ns=20.0,
    )


def test_windowspec_roundtrip(tmp_path):
    spec = _spec()
    path = spec.dump(tmp_path / WINDOW_SPEC_FILENAME)
    assert WindowSpec.load(path) == spec


def test_launch_command_shape():
    cmd = window_launch_command("python3.11")
    assert cmd[0] == "python3.11"
    assert cmd[1] == "-c"
    assert "run_window('.')" in cmd[2]


def _tiny_topology(n_atoms: int, box_nm: float | None = None):
    """A topology of ``n_atoms`` single-atom residues in one chain."""
    import openmm
    from openmm import app, unit

    topology = app.Topology()
    chain = topology.addChain()
    for i in range(n_atoms):
        residue = topology.addResidue("X", chain)
        topology.addAtom(f"C{i}", app.Element.getBySymbol("C"), residue)
    if box_nm is not None:
        nanometer = unit.nanometer  # ty: ignore[unresolved-attribute]
        topology.setPeriodicBoxVectors(
            [
                openmm.Vec3(box_nm, 0, 0),
                openmm.Vec3(0, box_nm, 0),
                openmm.Vec3(0, 0, box_nm),
            ]
            * nanometer
        )
    return topology


def test_solute_topology_keeps_the_leading_atoms():
    pytest.importorskip("openmm")
    from gluebind.simulation.reporters import solute_topology

    subset = solute_topology(_tiny_topology(5), 3)

    assert subset.getNumAtoms() == 3
    assert [a.name for a in subset.atoms()] == ["C0", "C1", "C2"]


def test_solute_topology_rejects_a_count_that_does_not_fit():
    pytest.importorskip("openmm")
    from gluebind.simulation.reporters import solute_topology

    with pytest.raises(ValueError, match="cannot keep the first"):
        solute_topology(_tiny_topology(5), 6)


def test_solute_reporter_writes_only_the_solute_frames(tmp_path):
    # The whole point is that the solvent never reaches the disk, so this
    # asserts the written file's atom count, not just that it was subsetted.
    pytest.importorskip("openmm")
    mda = pytest.importorskip("MDAnalysis")
    import openmm
    from openmm import unit

    from gluebind.simulation.reporters import SoluteDCDReporter

    nanometer = unit.nanometer  # ty: ignore[unresolved-attribute]
    n_atoms, n_solute, n_frames = 5, 3, 4
    path = tmp_path / "trajectory.dcd"
    reporter = SoluteDCDReporter(
        path,
        1,
        _tiny_topology(n_atoms, box_nm=3.0),
        n_solute,
        2.0 * unit.femtosecond,  # ty: ignore[unresolved-attribute]
    )
    box = [openmm.Vec3(3, 0, 0), openmm.Vec3(0, 3, 0), openmm.Vec3(0, 0, 3)]

    class _State:
        def getPositions(self, asNumpy=False):  # noqa: N802, N803 - OpenMM's API
            grid = np.arange(n_atoms * 3, dtype=float).reshape(n_atoms, 3)
            return grid * nanometer

        def getPeriodicBoxVectors(self):  # noqa: N802 - OpenMM's API
            return box * nanometer

    for _ in range(n_frames):
        reporter.report(simulation=None, state=_State())
    del reporter  # close the file

    universe = mda.Universe(str(path), topology_format=None, format="DCD")
    assert universe.atoms.n_atoms == n_solute
    assert len(universe.trajectory) == n_frames
    # the box has to survive: the separation CV is periodic (3 nm -> 30 A)
    assert universe.trajectory.ts.dimensions[:3] == pytest.approx([30.0] * 3)


def test_run_window_missing_spec_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_window(tmp_path)


def test_run_window_bad_topology_raises(tmp_path):
    # A valid spec pointing at a nonexistent topology should fail while building
    # the system (i.e. run_window is implemented, not a NotImplementedError stub).
    _spec().dump(tmp_path / WINDOW_SPEC_FILENAME)
    with pytest.raises(Exception) as excinfo:
        run_window(tmp_path)
    assert not isinstance(excinfo.value, NotImplementedError)


def test_a_result_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    # A result file is the record that a window finished, so a half-written one
    # would be read ever after as a complete window.
    import os

    from gluebind.fileio import atomic_write_text

    target = tmp_path / "result.json"
    atomic_write_text(target, '{"n_samples": 1}')
    assert json.loads(target.read_text()) == {"n_samples": 1}

    def die(_fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", die)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, '{"n_samples": 999}')

    # the previous contents survive, and no partial file is left behind
    assert json.loads(target.read_text()) == {"n_samples": 1}
    assert list(tmp_path.iterdir()) == [target]


def test_a_window_that_sampled_nothing_writes_no_result():
    # Such a window used to write a result like any other and so be treated as
    # complete, leaving a hole in the middle of the PMF with nothing pointing
    # back to it.
    from gluebind.simulation.window import require_samples

    with pytest.raises(RuntimeError, match="recorded no CV samples"):
        require_samples(_spec(), 0)

    require_samples(_spec(), 1)  # one sample is enough to be a real window


def test_windowspec_extra_field_forbidden():
    data = {**_spec().model_dump(), "bogus": 1}
    with pytest.raises(ValueError):
        WindowSpec.model_validate(data)


def test_remap_periodic_values_uses_window_centre_image():
    values = np.array([-3.10, -3.05, 3.05, 3.10])
    remapped = remap_periodic_values(values, 3.1)
    assert np.ptp(remapped) < 0.2
    assert np.allclose(remapped, [3.18318531, 3.23318531, 3.05, 3.1])
