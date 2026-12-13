"""Tests for the Phase 4 selection logic (pure parts; MDAnalysis/RED wrappers
are integration-verified)."""

import math
import sys
import types

import numpy as np
import pytest

from gluebind.selection import (
    interface_residues,
    is_structured,
    is_valid_anchor_set,
    local_minima,
    select_anchors,
    total_dof_variance,
    validate_manual_anchors,
)
from gluebind.selection.equilibration import detect_interface_equilibration
from gluebind.selection.geometry import angle, circular_variance, dihedral, is_collinear

# ---- geometry --------------------------------------------------------------


def test_angle_right_angle():
    assert angle((1, 0, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(math.pi / 2)


def test_dihedral_range_and_value():
    # points forming a +90 degree dihedral
    val = dihedral((1, 0, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1))
    assert -math.pi <= val <= math.pi
    assert abs(val) == pytest.approx(math.pi / 2, abs=1e-6)


def test_is_collinear():
    assert is_collinear((0, 0, 0), (1, 0, 0), (2, 0, 0))  # straight line -> 180 deg
    assert not is_collinear((1, 0, 0), (0, 0, 0), (0, 1, 0))  # right angle


def test_circular_variance():
    assert circular_variance([1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert circular_variance([0.0, math.pi]) > 0.5


# ---- rmsf candidate detection ----------------------------------------------


def test_local_minima():
    # minima at indices 2 (0.1) and 5 (0.2)
    assert local_minima([1.0, 0.5, 0.1, 0.4, 0.6, 0.2, 0.7]) == [2, 5]


def test_is_structured():
    assert is_structured("H") and is_structured("E")
    assert not is_structured("-") and not is_structured("T")


def _helix_universe(n_residues=8, caps=True):
    """A small poly-alanine on a helical path, optionally ACE/NME-capped.

    The coordinates only have to be non-degenerate - these tests check which
    residues DSSP is asked about, not which codes come back.
    """
    import MDAnalysis as mda

    spec = []
    if caps:
        spec.append(("ACE", ["CH3", "C", "O"]))
    spec += [("ALA", ["N", "CA", "C", "O", "CB"]) for _ in range(n_residues)]
    if caps:
        spec.append(("NME", ["N", "CH3"]))

    names, resnames, resids, counts, positions = [], [], [], [], []
    for index, (resname, atoms) in enumerate(spec):
        resnames.append(resname)
        resids.append(index + 1)
        counts.append(len(atoms))
        for offset, atom in enumerate(atoms):
            turn = np.deg2rad(100.0) * (index + offset / len(atoms))
            names.append(atom)
            positions.append(
                [2.3 * np.cos(turn), 2.3 * np.sin(turn), 1.5 * (index + offset / 5)]
            )

    universe = mda.Universe.empty(
        n_atoms=len(names),
        n_residues=len(resnames),
        atom_resindex=np.repeat(np.arange(len(resnames)), counts),
        trajectory=True,
    )
    universe.add_TopologyAttr("name", names)
    universe.add_TopologyAttr("resname", resnames)
    universe.add_TopologyAttr("resid", resids)
    universe.atoms.positions = np.array(positions, dtype=np.float32)
    return universe


def test_a_capped_chain_is_assigned_without_its_caps():
    """ACE/NME count as protein but have no CA, which used to break DSSP."""
    from gluebind.selection.dssp import secondary_structure

    universe = _helix_universe(n_residues=8, caps=True)
    codes = secondary_structure(universe)

    # Caps are resids 1 and 10; the real residues are 2-9.
    assert sorted(codes) == list(range(2, 10))


def test_caps_do_not_change_the_assignment_of_the_residues_they_flank():
    from gluebind.selection.dssp import secondary_structure

    capped = secondary_structure(_helix_universe(n_residues=8, caps=True))
    bare = secondary_structure(_helix_universe(n_residues=8, caps=False))

    # The bare chain is numbered from 1, the capped one from 2.
    assert [capped[resid] for resid in sorted(capped)] == [
        bare[resid] for resid in sorted(bare)
    ]


def test_codes_that_do_not_match_the_residues_are_refused(monkeypatch):
    """A silent mismatch would label every later residue wrongly."""
    from gluebind.selection.dssp import secondary_structure

    class TooFewCodes:
        def __init__(self, atoms):
            self.results = types.SimpleNamespace(dssp=[["H", "H"]])

        def run(self):
            return self

    analysis = types.ModuleType("MDAnalysis.analysis")
    dssp = types.ModuleType("MDAnalysis.analysis.dssp")
    dssp.DSSP = TooFewCodes
    monkeypatch.setitem(sys.modules, "MDAnalysis.analysis", analysis)
    monkeypatch.setitem(sys.modules, "MDAnalysis.analysis.dssp", dssp)

    with pytest.raises(ValueError, match="2 codes for 8 residues"):
        secondary_structure(_helix_universe(n_residues=8, caps=True))


def test_secondary_structure_and_structured_residues_use_first_dssp_frame(monkeypatch):
    """Keep the MDAnalysis adapter covered without opening a trajectory."""
    from gluebind.selection.dssp import secondary_structure, structured_residues

    class FakeDSSP:
        def __init__(self, atoms):
            self.atoms = atoms
            self.results = types.SimpleNamespace(
                dssp=[list("HTEHTEHT"), list("EEEEEEEE")]
            )

        def run(self):
            return self

    analysis = types.ModuleType("MDAnalysis.analysis")
    dssp = types.ModuleType("MDAnalysis.analysis.dssp")
    dssp.DSSP = FakeDSSP
    monkeypatch.setitem(sys.modules, "MDAnalysis.analysis", analysis)
    monkeypatch.setitem(sys.modules, "MDAnalysis.analysis.dssp", dssp)

    universe = _helix_universe(n_residues=8, caps=False)
    assert secondary_structure(universe) == dict(
        zip(range(1, 9), "HTEHTEHT", strict=True)
    )
    assert structured_residues(universe) == [1, 3, 4, 6, 7]


def test_compute_rmsf_runs_alignment_and_returns_resids(monkeypatch):
    from gluebind.selection.rmsf import compute_rmsf

    calls = []

    class Runner:
        def __init__(self, result=None):
            self.results = result

        def run(self):
            calls.append(self)
            return self

    class Average(Runner):
        def __init__(self, *args, **kwargs):
            super().__init__(types.SimpleNamespace(universe="average"))

    class Align(Runner):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class RMSF(Runner):
        def __init__(self, atoms):
            super().__init__(types.SimpleNamespace(rmsf=[0.1, 0.2]))

    analysis = types.ModuleType("MDAnalysis.analysis")
    analysis.align = types.SimpleNamespace(AverageStructure=Average, AlignTraj=Align)
    analysis.rms = types.SimpleNamespace(RMSF=RMSF)
    monkeypatch.setitem(sys.modules, "MDAnalysis.analysis", analysis)
    atoms = types.SimpleNamespace(resids=np.array([4, 5]))
    universe = types.SimpleNamespace(select_atoms=lambda selection: atoms)
    resids, values = compute_rmsf(universe)
    assert resids.tolist() == [4, 5]
    assert values.tolist() == [0.1, 0.2]
    assert len(calls) == 3


# ---- interface detection ---------------------------------------------------


def test_interface_residues_within_cutoff():
    rec = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])  # res 0 near, res 1 far
    lig = np.array([[5.0, 0.0, 0.0], [50.0, 0.0, 0.0]])  # res 0 near rec[0]
    rec_idx, lig_idx = interface_residues(rec, lig, cutoff=12.0)
    assert rec_idx == [0]
    assert lig_idx == [0]


def test_interface_residues_none_within_cutoff():
    rec = np.array([[0.0, 0.0, 0.0]])
    lig = np.array([[100.0, 0.0, 0.0]])
    assert interface_residues(rec, lig, cutoff=12.0) == ([], [])


# ---- anchor set validity ---------------------------------------------------


def _mean_coords(spread=1.0):
    # a non-degenerate arrangement of the six points
    return {
        "a": np.array([0.0, 0.0, 0.0]),
        "A": np.array([spread, 0.0, 0.0]),
        "b": np.array([0.0, spread, 0.0]),
        "c": np.array([0.0, 0.0, spread]),
        "B": np.array([spread, spread, 0.0]),
        "C": np.array([spread, 0.0, spread]),
    }


def test_valid_anchor_set_true():
    assert is_valid_anchor_set(_mean_coords())


def test_valid_anchor_set_collinear_false():
    # all points on the x-axis -> every triple collinear
    coords = {label: np.array([float(i), 0.0, 0.0]) for i, label in enumerate("abcABC")}
    # remap to the expected keys
    coords = {
        k: np.array([float(i), 0.0, 0.0])
        for i, k in enumerate(["c", "b", "a", "A", "B", "C"])
    }
    assert not is_valid_anchor_set(coords)


def test_validate_manual_anchors_warns_on_collinear():
    # Manual anchors are the user's deliberate choice, so a near-collinear triple
    # warns (does not raise) - they may proceed.
    coords = {
        k: np.array([float(i), 0.0, 0.0])
        for i, k in enumerate(["c", "b", "a", "A", "B", "C"])
    }
    with pytest.warns(UserWarning, match="collinear"):
        validate_manual_anchors(coords)


def test_validate_manual_anchors_silent_when_non_collinear():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        validate_manual_anchors(_mean_coords())


# ---- dof variance + selection ----------------------------------------------


def _const_series(point, n_frames=5):
    return np.tile(np.asarray(point, float), (n_frames, 1))


def test_stablest_candidates_picks_lowest_rmsf_minima():
    from gluebind.selection.rmsf import stablest_candidates

    # RMSF valley shape: local minima at indices 2 (0.05) and 6 (0.02); index 6 is
    # the most stable, so it comes first, and non-minima (e.g. the peak) are excluded.
    resids = [10, 11, 12, 13, 14, 15, 16, 17]
    rmsf = [0.9, 0.4, 0.05, 0.4, 0.9, 0.4, 0.02, 0.4]
    cands = stablest_candidates(resids, rmsf, top_n=2)
    assert cands == [16, 12]  # resid 16 (rmsf 0.02) then resid 12 (0.05)


def test_total_dof_variance_zero_for_static_geometry():
    points = {label: _const_series(coord) for label, coord in _mean_coords().items()}
    assert total_dof_variance(points) == pytest.approx(0.0, abs=1e-9)


def test_select_anchors_picks_lowest_variance_set():
    # receptor candidates 10 (static) and 11 (jittering); ligand 20, 21 static.
    rng = np.random.default_rng(0)
    static = {
        10: _const_series([0.0, 1.0, 0.0]),
        20: _const_series([1.0, 1.0, 0.0]),
        21: _const_series([1.0, 0.0, 1.0]),
        12: _const_series([0.0, 0.0, 1.0]),
    }
    jitter = _const_series([0.0, 1.0, 0.0]) + rng.normal(scale=0.5, size=(5, 3))
    coords = {**static, 11: jitter}

    result = select_anchors(
        receptor_candidates=[10, 11, 12],
        ligand_candidates=[20, 21],
        a_coords=_const_series([0.0, 0.0, 0.0]),
        A_coords=_const_series([1.0, 0.0, 0.0]),
        coords_of=lambda i: coords[i],
        collinearity_tol_deg=1.0,
    )
    assert set(result) == {"b", "c", "B", "C"}
    assert result["b"] != result["c"]
    assert 11 not in (result["b"], result["c"])  # the jittering atom is avoided


def test_select_anchors_raises_when_all_collinear():
    line = {i: _const_series([float(i), 0.0, 0.0]) for i in (10, 11, 20, 21)}
    with pytest.raises(ValueError, match="no non-collinear"):
        select_anchors(
            receptor_candidates=[10, 11],
            ligand_candidates=[20, 21],
            a_coords=_const_series([5.0, 0.0, 0.0]),
            A_coords=_const_series([6.0, 0.0, 0.0]),
            coords_of=lambda i: line[i],
        )


def test_detect_interface_equilibration_returns_red_start(monkeypatch):
    fake_red = types.SimpleNamespace(
        detect_equilibration_window=lambda data, method: (3, 1.0, 10.0)
    )
    monkeypatch.setitem(sys.modules, "red", fake_red)
    assert detect_interface_equilibration([0.1, 0.2, 0.3], method="min_sse") == 3


def test_detect_interface_equilibration_warns_and_returns_none(monkeypatch):
    def no_equilibration(data, method):
        raise RuntimeError("not equilibrated")

    monkeypatch.setitem(
        sys.modules,
        "red",
        types.SimpleNamespace(detect_equilibration_window=no_equilibration),
    )
    with pytest.warns(UserWarning, match="not detected"):
        assert detect_interface_equilibration([0.1, 0.2]) is None
    assert detect_interface_equilibration([0.1, 0.2], warn=False) is None
