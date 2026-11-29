"""Restraint-definition models: the system-specific structural input.

These models describe *which* atoms are restrained for a particular complex -
the RMSD collective-variable regions, any always-on structural restraint (e.g.
the DDB1-binding helix bundle of DCAF16 that must be held in both the restrained
and released states so its contribution cancels), and the Boresch anchor
override. They carry no protocol/sampling numbers; force constants and window
schedules live in :class:`gluebind.config.sampling.SamplingConfig`.

Selections are written as MDAnalysis-style strings (e.g. ``"resid 45-98
169-216"``) rather than raw index lists: less error-prone to author and read,
and resolved + echoed back by name before any simulation runs.

If ``RestraintsConfig.rmsd_cvs`` is left empty, gluebind falls back to an
all-CA RMSD per protein, folding the glue heavy atoms into whichever protein it
is assigned to (see :class:`gluebind.config.calculation.GlueInput`). That
default reproduces a simple single-domain complex exactly; it is *not*
appropriate for multi-domain targets (e.g. tandem bromodomains), where explicit
per-domain CVs are required.
"""

from __future__ import annotations

from typing import Literal

import pydantic

State = Literal["bound", "bulk"]
Protein = Literal["target", "receptor"]
Atoms = Literal["CA", "backbone"]

_CONFIG = pydantic.ConfigDict(extra="forbid", validate_assignment=True)


class RmsdCVSpec(pydantic.BaseModel):
    """One RMSD collective variable applied to a region of one protein.

    Each spec becomes one or more umbrella-sampling *stages* - one per entry in
    ``states`` - named ``"{name}_{state}"`` (e.g. ``"BD1_bound"``).
    """

    model_config = _CONFIG

    name: str
    """Short identifier; also the stage directory name. Must be unique."""
    protein: Protein
    """Which input protein this CV lives on (``target`` or ``receptor``). The
    selection is resolved against *that* input topology and mapped into the
    assembled complex, so it is immune to any re-indexing BioSimSpace applies
    during assembly (see :mod:`gluebind.system.atom_map`)."""
    selection: str
    """Residue-only MDAnalysis selection (e.g. ``"resid 174-280"``), resolved
    against the ``protein``'s **input** ``.prm7`` (the numbering the user authored
    against) and mapped to the complex. The atom filter (CA vs backbone) is *not*
    part of the selection - it comes from ``RestraintsConfig.rmsd_atoms``."""
    states: list[State] = ["bound", "bulk"]
    """Which thermodynamic states this CV is sampled in - must be **both** ``bound``
    and ``bulk`` (enforced by :class:`RestraintsConfig`). The confinement free energy
    cancels only when a region is restrained in the bound state and released in the
    bulk state, so a region sampled in just one leg breaks the cycle; the field stays
    explicit for provenance in the echoed config."""
    include_glue: bool = False
    """Whether to add the glue heavy atoms to this CV's atom group."""

    @pydantic.field_validator("states")
    @classmethod
    def _non_empty_unique_states(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("states must not be empty")
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate states: {v}")
        return v


class AlwaysOnRestraint(pydantic.BaseModel):
    """A harmonic RMSD restraint present in *every* stage's system.

    Used to substitute for a missing structural partner (e.g. the DDB1 scaffold
    for DCAF16). Because it is applied identically in the restrained and
    released states, its free-energy contribution approximately cancels and it
    does not enter the final estimate.
    """

    model_config = _CONFIG

    protein: Protein
    """Which input protein the restrained atoms live on; the selection is
    resolved against that input topology and mapped into the complex/bulk."""
    selection: str
    force_constant: float
    """Harmonic force constant in kcal/mol/Å²."""

    @pydantic.field_validator("force_constant")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("force_constant must be > 0")
        return v


class BoreschSpec(pydantic.BaseModel):
    """Boresch orientational-restraint anchor selection.

    The two *bonded* anchors (a, A) are always the target/receptor interface
    centres of mass and are not configured here. This spec only concerns the
    four *non-bonded* anchors (b, c in the receptor; B, C in the ligand), which
    default to automatic selection from RMSF minima.
    """

    model_config = _CONFIG

    anchors: dict[str, int] | Literal["auto", "auto_shared"] = "auto"
    """Where the four non-bonded anchors come from.

    ``"auto"`` selects them from RMSF minima, per equilibration replicate - so
    under ``ensemble_from: equilibration`` the replicates may pick different
    anchors, and the spread of their binding free energies then includes the
    anchor choice.

    ``"auto_shared"`` selects them once, from replicate 1, and reuses them for
    every replicate. Each replicate still resolves its own interface groups,
    window centres and Boresch equilibrium values from its own trajectory; only
    the four anchor atoms are held fixed, so the replicates differ in sampling
    rather than in protocol. Outside ensemble equilibration there is a single
    resolution and this behaves exactly like ``"auto"``.

    An explicit mapping names ``b``, ``c``, ``B``, ``C`` as 1-based residue IDs
    from the corresponding input topology, and applies to every replicate as
    ``"auto_shared"`` does. ``b`` and ``c`` refer to receptor residues; ``B`` and
    ``C`` to target residues. Each residue must contain exactly one CA atom. The
    resolved complex atom indices are stored internally in the run state.
    """

    @pydantic.field_validator("anchors")
    @classmethod
    def _valid_anchor_keys(cls, v: object) -> object:
        if v in ("auto", "auto_shared"):
            return v
        expected = {"b", "c", "B", "C"}
        if not isinstance(v, dict) or set(v) != expected:
            raise ValueError(
                f"explicit anchors must have exactly keys {sorted(expected)}"
            )
        return v


class RestraintsConfig(pydantic.BaseModel):
    """The full restraint definition for a calculation."""

    model_config = _CONFIG

    rmsd_cvs: list[RmsdCVSpec] = pydantic.Field(default_factory=list)
    """RMSD CV regions. Empty ⇒ all-protein default (see module docstring)."""
    rmsd_order: list[str] = pydantic.Field(default_factory=list)
    """Sequential bound-state application order, by CV name. Empty => the order
    of ``rmsd_cvs``."""
    rmsd_atoms: Atoms = "CA"
    """Which atoms the US RMSD restraints act on - ``CA`` (CA only) or ``backbone``
    (C, N, CA). Applied to every RMSD CV and to the all-protein default; CV
    selections are therefore residue-only (the atom filter comes from here)."""
    always_on: list[AlwaysOnRestraint] = pydantic.Field(default_factory=list)
    always_on_atoms: Atoms = "CA"
    """Which atoms the constant (always-on) restraints act on - ``CA`` or
    ``backbone``; set independently of ``rmsd_atoms``."""
    boresch: BoreschSpec = pydantic.Field(default_factory=BoreschSpec)

    @pydantic.model_validator(mode="after")
    def _check_consistency(self) -> "RestraintsConfig":
        names = [cv.name for cv in self.rmsd_cvs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate rmsd_cv names: {names}")
        unknown = set(self.rmsd_order) - set(names)
        if unknown:
            raise ValueError(
                f"rmsd_order references unknown CV names: {sorted(unknown)}"
            )
        # rmsd_order, if given, must be a full permutation - a partial subset would
        # silently drop CVs from the bound-state application (a runtime failure).
        if self.rmsd_order and sorted(self.rmsd_order) != sorted(names):
            raise ValueError(
                "rmsd_order must list every rmsd_cv exactly once (a permutation); "
                f"got {self.rmsd_order} for CVs {names}"
            )
        # always_on lives in the custom-CV bulk scheme (its bulk handling is only
        # wired for explicit rmsd_cvs); the all-CA default already restrains the
        # whole protein, so combining them is unsupported (would omit always_on
        # from the default bulk stages, breaking cancellation).
        if self.always_on and not self.rmsd_cvs:
            raise ValueError(
                "always_on restraints require explicit rmsd_cvs - they are not "
                "supported with the all-CA default (which already restrains the "
                "whole protein)."
            )
        # Each RMSD CV must be sampled in BOTH states: the confinement free energy
        # cancels only when a region is restrained in the bound state and released in
        # the bulk state. An asymmetric `states` (e.g. bulk-only) would leave the
        # region held in a leg where it has no US stage - via the sequential hold -
        # so its confinement cost never cancels: a broken thermodynamic cycle.
        for cv in self.rmsd_cvs:
            if set(cv.states) != {"bound", "bulk"}:
                raise ValueError(
                    f"rmsd_cv {cv.name!r} has states={cv.states}; each RMSD CV must be "
                    "sampled in both 'bound' and 'bulk' - the confinement free energy "
                    "cancels only when a region is restrained in bound and released in "
                    "bulk, so asymmetric states break the thermodynamic cycle."
                )
        return self

    @property
    def uses_default_all_ca(self) -> bool:
        """True when no explicit RMSD CVs are given (all-CA fallback applies)."""
        return not self.rmsd_cvs
