"""The stripped view of a solvated topology.

Solvation only appends, so the atoms of the assembled system are a contiguous
*prefix* of the solvated topology - recorded as ``solute_atoms`` when the system
is built (:class:`gluebind.system.prep.SolvatedSystem`). A stripped trajectory
keeps exactly that prefix, which is why no atom index ever has to be renumbered
between the full and stripped forms.

A stripped trajectory is unreadable without a topology holding the same atoms,
so whatever writes one of these topologies writes it beside the topology it
mirrors, at the moment that topology is created. The two are a pair; creating
them in different jobs is how a DCD ends up with nothing that can open it.
"""

from __future__ import annotations

import pathlib

SOLUTE_TOPOLOGY_SUFFIX = "_solute"


def solute_topology_path(topology: str | pathlib.Path) -> pathlib.Path:
    """Where the stripped counterpart of ``topology`` lives.

    ``.../output.prm7`` → ``.../output_solute.prm7``.
    """
    path = pathlib.Path(topology)
    return path.with_name(f"{path.stem}{SOLUTE_TOPOLOGY_SUFFIX}{path.suffix}")


def write_solute_topology(
    topology: str | pathlib.Path, solute_atoms: int
) -> pathlib.Path:
    """Write the leading ``solute_atoms`` of ``topology`` as a topology of its own.

    Raises if the count does not fit the topology, rather than writing a subset
    that silently disagrees with the trajectories it is meant to open.
    """
    import parmed

    parm = parmed.load_file(str(topology))
    if not 0 < solute_atoms <= len(parm.atoms):
        raise ValueError(
            f"cannot keep the first {solute_atoms} atoms of {topology}: it has "
            f"{len(parm.atoms)}"
        )
    parm.strip(f"!@1-{solute_atoms}")  # Amber masks are 1-based; keep the prefix
    output = solute_topology_path(topology)
    # ParmEd infers the format from the extension and does not know ".prm7",
    # which gluebind uses throughout, so name it.
    parm.save(str(output), overwrite=True, format="amber")
    return output
