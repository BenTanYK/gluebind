"""Keeping a complex in one periodic image."""

from __future__ import annotations

import numpy as np
import pytest

from gluebind.system.imaging import image_positions

# The truncated octahedron gluebind's default box_type produces, as the lattice
# vectors of a real VAV1/CRBN system (90.91 A edge, 109.47/70.53 deg).
TRUNCATED_OCTAHEDRON = np.array(
    [
        [90.9142523, 0.0, 0.0],
        [30.3047508, 85.7146651, 0.0],
        [30.3047508, -42.8573326, 74.2309454],
    ]
)
ORTHORHOMBIC = np.diag([40.0, 50.0, 60.0])


def _two_molecules():
    """A 4-atom anchor and a 2-atom partner beside it, in one image."""
    positions = np.array(
        [
            [10.0, 10.0, 10.0],
            [12.0, 10.0, 10.0],
            [10.0, 12.0, 10.0],
            [10.0, 10.0, 12.0],
            [15.0, 10.0, 10.0],
            [16.0, 10.0, 10.0],
        ]
    )
    return positions, [[0, 1, 2, 3], [4, 5]]


@pytest.mark.parametrize("box", [ORTHORHOMBIC, TRUNCATED_OCTAHEDRON])
@pytest.mark.parametrize("vector", [0, 1, 2])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_molecule_pushed_into_the_next_cell_comes_back(box, vector, sign):
    positions, molecules = _two_molecules()
    split = positions.copy()
    split[molecules[1]] += sign * box[vector]

    restored = image_positions(split, molecules, box)

    assert np.allclose(restored, positions)


def test_a_system_already_in_one_image_is_returned_unchanged():
    """The common case: 16 of 20 real systems must not be touched at all."""
    positions, molecules = _two_molecules()

    restored = image_positions(positions, molecules, TRUNCATED_OCTAHEDRON)

    assert np.array_equal(restored, positions)


def test_the_input_array_is_not_modified():
    positions, molecules = _two_molecules()
    split = positions.copy()
    split[molecules[1]] += TRUNCATED_OCTAHEDRON[0]
    untouched = split.copy()

    image_positions(split, molecules, TRUNCATED_OCTAHEDRON)

    assert np.array_equal(split, untouched)


def test_the_anchor_is_the_largest_molecule_not_the_first():
    """Assembly order puts the glue first, and it is much the smallest, so an
    anchor chosen by position would move the whole protein to meet it."""
    positions = np.array([[0.0, 0.0, 0.0]] + [[50.0 + i, 0.0, 0.0] for i in range(5)])
    molecules = [[0], [1, 2, 3, 4, 5]]

    restored = image_positions(positions, molecules, ORTHORHOMBIC)

    # The big molecule stays put; the single atom moves to its nearest image.
    assert np.array_equal(restored[molecules[1]], positions[molecules[1]])
    assert restored[0][0] == pytest.approx(40.0)


def test_an_explicit_anchor_is_honoured():
    positions = np.array([[0.0, 0.0, 0.0]] + [[50.0 + i, 0.0, 0.0] for i in range(5)])
    molecules = [[0], [1, 2, 3, 4, 5]]

    restored = image_positions(positions, molecules, ORTHORHOMBIC, anchor=0)

    assert np.array_equal(restored[0], positions[0])
    assert np.allclose(restored[molecules[1]], positions[molecules[1]] - [40.0, 0, 0])


def test_a_lone_molecule_needs_no_imaging():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    restored = image_positions(positions, [[0, 1]], ORTHORHOMBIC)

    assert np.array_equal(restored, positions)


def test_three_molecules_are_all_brought_to_the_anchor():
    """Glue, receptor and target - the real layout, each split a different way."""
    positions = np.array(
        [[20.0, 25.0, 30.0]]  # glue
        + [[22.0 + i, 25.0, 30.0] for i in range(6)]  # receptor (anchor)
        + [[18.0, 25.0, 30.0], [17.0, 25.0, 30.0]]  # target
    )
    molecules = [[0], [1, 2, 3, 4, 5, 6], [7, 8]]
    split = positions.copy()
    split[molecules[0]] += ORTHORHOMBIC[1]
    split[molecules[2]] -= ORTHORHOMBIC[2]

    restored = image_positions(split, molecules, ORTHORHOMBIC)

    assert np.allclose(restored, positions)


def test_a_non_square_box_is_refused():
    positions, molecules = _two_molecules()

    with pytest.raises(ValueError, match="3x3"):
        image_positions(positions, molecules, np.array([40.0, 50.0, 60.0]))
