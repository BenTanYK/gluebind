"""Tests for the steered-MD behaviour trace.

Universes are built in memory with ``Universe.empty`` rather than from fixture
files, so the real MDAnalysis code paths run without vendoring a topology.
"""

import csv
import json

import numpy as np
import pytest

from gluebind.analysis.smd import (
    FIELDNAMES,
    frame_metrics,
    load_frames,
    missing_targets,
    resolve_groups,
    separation_nm,
    smd_trace,
    write_smd_trace,
)

# Four atoms per group, deliberately non-collinear: a Kabsch superposition is
# degenerate on fewer than three independent points and returns nan.
_CLUSTER = np.array(
    [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
)

RECEPTOR = [0, 1, 2, 3]
TARGET = [4, 5, 6, 7]
GLUE = [8, 9, 10, 11]


def _universe(positions, *, box=200.0, resnames=("PRO", "PRO", "MOL")):
    """A tiny universe: two protein residues and a glue residue."""
    import MDAnalysis as mda

    positions = np.asarray(positions, dtype=np.float32)
    n_atoms = len(positions)
    per_residue = n_atoms // 3
    u = mda.Universe.empty(
        n_atoms,
        n_residues=3,
        atom_resindex=np.repeat([0, 1, 2], per_residue),
        trajectory=True,
    )
    u.add_TopologyAttr("resname", list(resnames))
    u.add_TopologyAttr("name", ["CA"] * n_atoms)
    u.add_TopologyAttr("mass", [12.0] * n_atoms)
    u.atoms.positions = positions
    u.dimensions = [box, box, box, 90.0, 90.0, 90.0]
    return u


def _two_group_universe(separation_angstrom, box=200.0, **kwargs):
    """Two protein clusters separated along x, plus a glue cluster."""
    positions = np.vstack(
        [
            _CLUSTER,
            _CLUSTER + np.array([separation_angstrom, 0.0, 0.0]),
            _CLUSTER + np.array([50.0, 50.0, 50.0]),
        ]
    )
    return _universe(positions, box=box, **kwargs)


# ---- missing frames --------------------------------------------------------


def test_a_uniform_grid_has_no_missing_targets():
    assert missing_targets([0.9, 0.95, 1.0, 1.05, 1.1]) == []


def test_a_skipped_target_is_reported():
    """A frame is written only when the pull crosses its target, so a hole in
    the grid means the pull never got there."""
    gaps = missing_targets([0.9, 0.95, 1.0, 1.3, 1.35])
    assert gaps == [(1.0, 1.3)]


def test_several_gaps_are_all_reported():
    gaps = missing_targets([1.0, 1.05, 1.4, 1.45, 1.9])
    assert len(gaps) == 2


def test_missing_targets_needs_a_grid_to_compare_against():
    assert missing_targets([]) == []
    assert missing_targets([1.0, 1.5]) == []  # no modal spacing from one step


# ---- the separation CV -----------------------------------------------------


def test_separation_is_the_mass_weighted_centroid_distance():
    u = _two_group_universe(30.0)
    assert separation_nm(u, RECEPTOR, TARGET) == pytest.approx(3.0)  # 30 Å -> 3 nm


def test_separation_uses_the_minimum_image():
    """Once pulled apart the two groups can land in different periodic images;
    without minimum-image the distance would read as the long way round."""
    box = 100.0
    u = _two_group_universe(90.0, box=box)
    assert separation_nm(u, RECEPTOR, TARGET) == pytest.approx(1.0)  # not 9.0


# ---- atom groups -----------------------------------------------------------


def test_glue_is_split_out_of_its_assigned_protein():
    """The glue rides in the assigned protein's RMSD group, so the two would
    otherwise be plotted as one curve."""
    u = _two_group_universe(30.0)

    groups = resolve_groups(_context(), u)

    assert groups["glue_atoms"] == GLUE  # resname MOL
    assert groups["protein_atoms"]["receptor"] == RECEPTOR  # glue removed
    assert groups["protein_atoms"]["target"] == TARGET


# ---- per-frame metrics -----------------------------------------------------


def _context():
    return {
        "rec_group": RECEPTOR,
        "lig_group": TARGET,
        "rmsd_atoms_bound": {"receptor": RECEPTOR + GLUE, "target": TARGET},
        "glue_assign_to": "receptor",
    }


def test_a_frame_has_no_rmsd_against_itself():
    u = _two_group_universe(30.0)
    groups = resolve_groups(_context(), u)

    metrics = frame_metrics(u, _two_group_universe(30.0), groups)

    assert metrics["receptor_rmsd_nm"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["target_rmsd_nm"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["glue_rmsd_nm"] == pytest.approx(0.0, abs=1e-6)


def test_rigid_translation_does_not_register_as_protein_rmsd():
    """Pulling moves the proteins apart; the RMSD panels should report
    deformation, not that motion."""
    reference = _two_group_universe(30.0)
    moved = _two_group_universe(30.0)
    moved.atoms.positions = moved.atoms.positions + np.array([11.0, 0.0, 0.0])
    groups = resolve_groups(_context(), reference)

    metrics = frame_metrics(moved, reference, groups)

    assert metrics["receptor_rmsd_nm"] == pytest.approx(0.0, abs=1e-5)


def test_glue_displaced_from_its_pocket_shows_up():
    reference = _two_group_universe(30.0)
    moved = _two_group_universe(30.0)
    positions = moved.atoms.positions.copy()
    positions[GLUE] += np.array(
        [5.0, 0.0, 0.0]
    )  # the glue slides, the protein does not
    moved.atoms.positions = positions
    groups = resolve_groups(_context(), reference)

    metrics = frame_metrics(moved, reference, groups)

    assert metrics["receptor_rmsd_nm"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["glue_rmsd_nm"] == pytest.approx(0.5, abs=1e-3)  # 5 Å


def test_a_system_without_glue_reports_no_glue_rmsd():
    u = _two_group_universe(30.0, resnames=("PRO", "PRO", "PRO"))
    context = dict(
        _context(), rmsd_atoms_bound={"receptor": RECEPTOR, "target": TARGET}
    )
    groups = resolve_groups(context, u)

    metrics = frame_metrics(u, u, groups)

    assert np.isnan(metrics["glue_rmsd_nm"])


# ---- the trace -------------------------------------------------------------


def test_load_frames_orders_by_target(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"1.5": "b.rst7", "0.9": "a.rst7", "2.0": "c.rst7"}))

    frames = load_frames(path)

    assert list(frames) == [0.9, 1.5, 2.0]


def test_trace_reports_deviation_from_the_target(monkeypatch, tmp_path):
    """The dict key is where the pull aimed; the frame says where it got to."""
    import gluebind.analysis.smd as smd_mod

    universes = {0.9: _two_group_universe(11.6), 1.5: _two_group_universe(15.0)}
    monkeypatch.setattr(
        smd_mod, "open_frame", lambda _top, path: universes[float(path.name)]
    )

    rows = smd_trace(
        "ignored.prm7",
        {0.9: tmp_path / "0.9", 1.5: tmp_path / "1.5"},
        _context(),
    )

    assert rows[0]["separation_nm"] == pytest.approx(1.16)
    assert rows[0]["deviation_nm"] == pytest.approx(0.26)  # aimed 0.9, reached 1.16
    assert rows[1]["deviation_nm"] == pytest.approx(0.0, abs=1e-6)


def test_achieved_separation_is_drawn_as_discrete_frames():
    """Each point is one captured frame. A connecting line would imply
    interpolation between them, and would hide a frame the pull never reached
    inside a longer straight segment."""
    from matplotlib.figure import Figure

    from gluebind.analysis.smd import draw_smd_trace

    rows = [
        {
            "target_nm": t,
            "separation_nm": t + 0.01,
            "receptor_rmsd_nm": 0.05,
            "target_rmsd_nm": 0.06,
            "glue_rmsd_nm": 0.07,
        }
        for t in (0.5, 0.55, 0.6)
    ]
    axes = Figure().subplots(2, 1)
    draw_smd_trace(axes, rows)

    achieved = next(
        line for line in axes[0].get_lines() if line.get_label() == "achieved"
    )
    assert achieved.get_linestyle() == "None"
    assert achieved.get_marker() == "o"
    # the aimed reference stays a line, being continuous by construction
    aimed = next(line for line in axes[0].get_lines() if line.get_label() == "aimed")
    assert aimed.get_linestyle() != "None"


def test_write_smd_trace_has_the_declared_columns(tmp_path):
    rows = [
        {
            "replicate": 1,
            "target_nm": 0.9,
            "separation_nm": 1.16,
            "deviation_nm": 0.26,
            "receptor_rmsd_nm": 0.08,
            "target_rmsd_nm": 0.07,
            "glue_rmsd_nm": 0.1,
        }
    ]
    path = write_smd_trace(rows, tmp_path / "smd_trace.csv")

    with open(path) as handle:
        loaded = list(csv.DictReader(handle))
    assert set(loaded[0]) == set(FIELDNAMES)
    assert float(loaded[0]["deviation_nm"]) == pytest.approx(0.26)
