"""Keep a complex in one periodic image.

Writers image each molecule into the primary box independently - BioSimSpace
does this on every ``saveMolecules``, and OpenMM's ``enforcePeriodicBox`` does
it per molecule by definition. A complex whose partners straddle a box face is
therefore stored as two pieces a lattice vector apart. The structure is still
physically correct under PBC, but its Cartesian coordinates no longer are, so
anything measuring a raw distance across the interface (interface detection,
Boresch anchors, centroids) sees two separated proteins.

:func:`join_molecules` prevents this during sampling by making the solute one
OpenMM molecule, but that is a preservation property: a complex that enters
whole stays whole, and one that enters split stays split. Something has to make
it whole in the first place, which is what this module does.

The numpy core is kept pure so it is unit-tested without AMBER files; the file
wrapper is the only part that needs ParmEd and OpenMM.
"""

from __future__ import annotations

import numpy as np

# Lattice translations searched for the nearest image. +-1 along each axis is
# exhaustive, not a heuristic: AMBER and OpenMM both require a reduced cell that
# satisfies the minimum-image convention, so no nearer image lies further out.
_SEARCH_RANGE = (-1, 0, 1)


def image_positions(positions, molecules, box_vectors, *, anchor: int | None = None):
    """Translate whole molecules so they share one periodic image.

    ``molecules`` lists the atom indices of each molecule that must stay
    together - normally :func:`gluebind.restraints.system_builder.solute_molecules`,
    so waters and solvent ions are left where the writer put them. Each molecule
    is moved, as a unit, to the lattice image whose centroid is nearest the
    anchor's.

    ``anchor`` indexes ``molecules``; it defaults to the one with the most atoms
    rather than the first, because assembly order puts the glue first and it is
    much the smallest of the three.

    Returns a new array; the input is not modified. A system that is already in
    one image round-trips unchanged, so calling this on correct coordinates
    costs nothing but the arithmetic.
    """
    positions = np.array(positions, dtype=float)
    molecules = [list(molecule) for molecule in molecules]
    if len(molecules) < 2:
        return positions

    box = np.asarray(box_vectors, dtype=float)
    if box.shape != (3, 3):
        raise ValueError(f"box_vectors must be a 3x3 array, got shape {box.shape}")

    centroids = np.array([positions[molecule].mean(axis=0) for molecule in molecules])
    if anchor is None:
        anchor = int(np.argmax([len(molecule) for molecule in molecules]))
    reference = centroids[anchor]

    offsets = (
        np.array(
            [
                [i, j, k]
                for i in _SEARCH_RANGE
                for j in _SEARCH_RANGE
                for k in _SEARCH_RANGE
            ]
        )
        @ box
    )

    for index, molecule in enumerate(molecules):
        if index == anchor:
            continue
        candidates = centroids[index] + offsets
        best = offsets[int(np.argmin(np.linalg.norm(candidates - reference, axis=1)))]
        if best.any():
            positions[molecule] += best
    return positions


def make_solute_whole(prm7, rst7) -> bool:
    """Rewrite ``rst7`` with its solute in one periodic image.

    Returns True when the file was rewritten, so callers can say so in their
    log, and False when it was already whole, had no box, or holds a single
    solute molecule. The file is left untouched in those cases.
    """
    import parmed
    from openmm import app, unit
    from parmed.geometry import box_lengths_and_angles_to_vectors

    from gluebind.restraints.system_builder import save_rst7, solute_molecules

    structure = parmed.load_file(str(prm7), xyz=str(rst7))
    if structure.box is None:
        return False

    molecules = solute_molecules(app.AmberPrmtopFile(str(prm7)).topology)
    if len(molecules) < 2:
        return False

    box = np.asarray(
        box_lengths_and_angles_to_vectors(*structure.box).value_in_unit(unit.angstrom),
        dtype=float,
    )
    before = np.asarray(structure.coordinates, dtype=float)
    after = image_positions(before, molecules, box)
    if np.array_equal(before, after):
        return False

    save_rst7(prm7, after * unit.angstrom, box * unit.angstrom, rst7)
    return True
