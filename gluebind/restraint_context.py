"""Durable serialisation for resolved restraint geometry.

The resolved restraint context is expensive to obtain because automatic Boresch
anchor selection reads the equilibration trajectory through MDAnalysis.  It is
therefore written once by the restraint-resolution worker and subsequently
loaded by the lightweight orchestration process.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib

import pydantic

from gluebind.spec_builder import AlwaysOn, BulkTarget, RestraintContext
from gluebind.system.prep import PreparedReplicate

RESTRAINT_CONTEXT_FILENAME = "restraint_context.json"
SCHEMA_VERSION = 1


class ResolvedRestraintContext(pydantic.BaseModel):
    """Portable result of trajectory-dependent restraint resolution."""

    model_config = pydantic.ConfigDict(extra="forbid")

    schema_version: int = SCHEMA_VERSION
    config_hash: str
    prepared_hash: str
    context: dict
    stage_centres: dict[str, list[float]]
    separation_equilibrium_nm: float | None = None
    """Average distance (nm) between the two interface centres over the
    equilibration run. Only set when ``separation.window_min`` is ``"auto"``;
    recorded for reference and not used after window placement."""
    separation_window_min_nm: float | None = None
    """Smallest separation window centre (nm) chosen when ``separation.window_min``
    is ``"auto"``: the average interface distance minus the offset, rounded down
    to the window spacing. Kept as a record; not read back."""

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ResolvedRestraintContext":
        path = pathlib.Path(path)
        raw = json.loads(path.read_text())
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Resolved restraint context at {path} has "
                f"schema_version={raw.get('schema_version')!r}, but GlueBind "
                f"requires v{SCHEMA_VERSION}. Start a fresh run."
            )
        return cls.model_validate(raw)


def prepared_hash(prepared: PreparedReplicate) -> str:
    """Stable identity for one replicate's prepared structures.

    Hashes a single replicate rather than the whole manifest, so adding a
    replicate later cannot invalidate an existing replicate's context.
    """
    payload = json.dumps(prepared.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def context_to_data(context: RestraintContext) -> dict:
    """Convert the frozen dataclass context into JSON-compatible data."""
    return dataclasses.asdict(context)


def context_from_data(data: dict) -> RestraintContext:
    """Rebuild a :class:`RestraintContext` from :func:`context_to_data` output."""
    bulk = {
        name: BulkTarget(
            topology=value["topology"],
            coordinates=value["coordinates"],
            atoms=list(value["atoms"]),
            to_complex=list(value["to_complex"]),
            held=[(str(n), list(a)) for n, a in value.get("held", [])],
            always_on=[AlwaysOn(**item) for item in value.get("always_on", [])],
            solute_atoms=value["solute_atoms"],
        )
        for name, value in data["rmsd_bulk"].items()
    }
    return RestraintContext(
        complex_topology=data["complex_topology"],
        complex_coordinates=data["complex_coordinates"],
        rec_group=list(data["rec_group"]),
        lig_group=list(data["lig_group"]),
        anchors={key: int(value) for key, value in data["anchors"].items()},
        rmsd_order=list(data["rmsd_order"]),
        rmsd_atoms_bound={
            key: list(value) for key, value in data["rmsd_atoms_bound"].items()
        },
        rmsd_bulk=bulk,
        always_on=[AlwaysOn(**item) for item in data.get("always_on", [])],
        # Required, not defaulted: an empty hold would let run_smd pull with no
        # RMSD restraints at all, which looks like a normal run and ruins every
        # frame. A context resolved before this field existed must be re-resolved
        # or patched, and should say so rather than silently pull naked.
        smd_hold={key: list(value) for key, value in data["smd_hold"].items()},
        complex_solute_atoms=data["complex_solute_atoms"],
    )
