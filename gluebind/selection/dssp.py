"""Secondary-structure assignment for anchor filtering (MDAnalysis DSSP).

Boresch anchors should sit in structured regions (α-helix / β-sheet), not
flexible loops. ``secondary_structure`` wraps MDAnalysis DSSP (integration-
verified); ``is_structured`` (pure) classifies a DSSP code.
"""

from __future__ import annotations

# DSSP one-letter codes considered "structured": helices (H/G/I) and sheets (E/B).
# pi and 3-10 helices are allowed.
STRUCTURED_CODES = frozenset({"H", "G", "I", "E", "B"})

# Backbone atoms DSSP needs on every residue it is given. The carbonyl oxygen is
# named O in the chain and O1/OT1 at a C-terminus, and DSSP accepts any of them.
_BACKBONE_NAMES = ("N", "CA", "C", ("O", "O1", "OT1"))


def is_structured(code: str) -> bool:
    """True if a DSSP code denotes an α-helix or β-sheet residue."""
    return code in STRUCTURED_CODES


def _complete_backbone(universe):
    """Protein atoms of the residues DSSP can assign.

    DSSP reads backbone hydrogen bonds, so it needs N, CA, C and O on every
    residue handed to it, and raises if the four counts differ. ACE and NME caps
    count as protein to MDAnalysis but have no CA, so a capped chain breaks it.

    Starts from the same ``protein`` selection DSSP applies internally, so that
    what we keep here is exactly what it will assign - nothing is added back or
    dropped behind our backs.
    """
    import numpy as np

    protein = universe.select_atoms("protein")
    complete = [
        all(
            (name in names) if isinstance(name, str) else bool(names & set(name))
            for name in _BACKBONE_NAMES
        )
        for names in (set(residue.atoms.names) for residue in protein.residues)
    ]
    return protein.residues[np.array(complete, dtype=bool)].atoms & protein


def secondary_structure(universe) -> dict[int, str]:
    """Map residue id → DSSP code (first frame), for protein residues.

    Residues without a complete backbone - terminal caps above all - are left
    out, so they are never offered as anchors.
    """
    from MDAnalysis.analysis.dssp import DSSP

    atoms = _complete_backbone(universe)
    if not len(atoms):
        return {}
    result = DSSP(atoms).run()
    codes = result.results.dssp[0]  # (n_residues,) one-letter codes, first frame
    resids = atoms.residues.resids
    if len(resids) != len(codes):
        raise ValueError(
            f"DSSP returned {len(codes)} codes for {len(resids)} residues; "
            "cannot tell which code belongs to which residue"
        )
    return {int(resid): str(code) for resid, code in zip(resids, codes, strict=True)}


def structured_residues(universe) -> list[int]:
    """Residue ids in α-helix / β-sheet."""
    return [
        resid
        for resid, code in secondary_structure(universe).items()
        if is_structured(code)
    ]
