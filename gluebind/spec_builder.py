"""The concrete spec builder - where prep + selection + config meet.

:class:`SpecBuilder` turns a window identity (``cv_type``, ``stage_name``, ``dof``,
``cv_centre``, ``replicate``, ``boresch_eq_values``) into a fully-resolved
:class:`~gluebind.simulation.window.WindowSpec` for the runner. It is the callable
the runner's ``spec_builder`` seam expects.

The heavy, structure-dependent resolution (interface detection, anchor selection,
RMSD-region atom indices) is done once by :func:`build_restraint_context`
(MDAnalysis; integration-verified) and captured in a :class:`RestraintContext`.
Given that context, :meth:`SpecBuilder.__call__` is pure assembly - it selects the
right topology/coordinates and builds the restraint dict for each CV type, exactly
matching what :func:`gluebind.simulation.window.run_window` reads back.

Restraint conventions:

* **Boresch** window: all RMSD regions held fixed (rigid), the already-determined
  Boresch DoFs fixed at their equilibrium values, the sampled DoF biased.
* **RMSD bound** window: regions *before* this one in ``rmsd_order`` held fixed,
  this region sampled (the paper's order-independent sequential application).
* **RMSD bulk** window: the region sampled in its isolated (bulk) topology.
* **Separation** window: all RMSD regions and all five Boresch DoFs fixed, the
  interface-CoM distance biased; coordinates come from the steered-MD frame for
  this window centre.

Every RMSD restraint (sampled, held or always-on, in every window type) is
measured against one reference structure: the equilibrated bound complex
(``complex_coordinates``). A window's starting coordinates only set where it
starts. Each RMSD entry therefore carries ``reference_atoms``, its atoms' indices
in ``complex_coordinates`` - identical to ``atoms`` in complex-topology windows and
mapped through :attr:`BulkTarget.to_complex` in bulk windows - so the restrained
end state is the same conformation in every leg of the cycle.

For full protocol see:

B. Tan, A. Ciulli and J. Michel, J. Chem. Theory Comput., (2026), 22(21), 11662-11675.

"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping

from gluebind.boresch_geometry import DOFS as BORESCH_DOFS
from gluebind.config.calculation import CalculationConfig
from gluebind.simulation.steered_md import smd_frame_path
from gluebind.simulation.window import WindowSpec
from gluebind.system.atom_map import map_indices, verify_block


@dataclasses.dataclass(frozen=True)
class AlwaysOn:
    """A harmonic RMSD-to-reference restraint present in every stage whose topology
    contains its atoms (e.g. the DDB1-binding helix of DCAF16). Held about zero, so
    it cancels between the restrained and released states and does not enter ΔG."""

    name: str
    atoms: list[int]
    force_constant: float


@dataclasses.dataclass(frozen=True)
class BulkTarget:
    """The isolated-species topology/coordinates + atom indices for a bulk RMSD stage.

    ``atoms`` is the sampled region (bulk-topology numbering). ``held`` are the
    earlier same-protein regions held fixed in this bulk state (sequential
    application, mirroring the bound state). ``always_on`` are the always-on
    restraints whose atoms live in this bulk topology (so they still cancel)."""

    topology: str
    coordinates: str
    atoms: list[int]
    to_complex: list[int]
    """Complex-topology index of each bulk solute atom: bulk atom ``i`` is atom
    ``to_complex[i]`` of the complex. Used to take every bulk RMSD restraint's
    reference positions from the bound complex (verified by name and mass)."""
    held: list[tuple[str, list[int]]] = dataclasses.field(default_factory=list)
    always_on: list[AlwaysOn] = dataclasses.field(default_factory=list)
    solute_atoms: int | None = None
    """Leading atoms of *this* bulk topology that solvation did not add. Bulk
    windows run in their own topology, so they strip against this and not the
    complex's count."""

    def reference_atoms(self, atoms: list[int]) -> list[int]:
        """Map bulk-topology ``atoms`` to their complex-topology indices."""
        outside = [a for a in atoms if not 0 <= a < len(self.to_complex)]
        if outside:
            raise ValueError(
                f"bulk atoms {outside[:5]} of {self.topology} are not solute atoms "
                "with a counterpart in the bound complex"
            )
        return [self.to_complex[a] for a in atoms]


@dataclasses.dataclass(frozen=True)
class RestraintContext:
    """Resolved (structure-dependent) restraint data, produced once by the resolver."""

    complex_topology: str
    complex_coordinates: str
    rec_group: list[int]
    """Receptor interface CA atoms (+ glue heavy atoms if assigned to receptor)."""
    lig_group: list[int]
    """Ligand interface CA atoms (+ glue heavy atoms if assigned to target)."""
    anchors: dict[str, int]
    """The four non-bonded Boresch anchors: keys ``b``, ``c``, ``B``, ``C``."""
    rmsd_order: list[str]
    """RMSD region names in bound-state application order."""
    rmsd_atoms_bound: dict[str, list[int]]
    """Region name → atom indices in the complex topology (bound state)."""
    rmsd_bulk: dict[str, BulkTarget]
    """Region name → its isolated bulk topology/coords/atoms."""
    always_on: list[AlwaysOn] = dataclasses.field(default_factory=list)
    """Always-on restraints resolved against the *complex* topology (present in
    every complex stage - RMSD-bound, Boresch, separation)."""
    smd_hold: dict[str, list[int]] = dataclasses.field(default_factory=dict)
    """``receptor``/``target`` → whole-protein restraint atoms for the SMD pull
    (``rmsd_atoms`` mode, plus the glue heavy atoms on its assigned side).

    Deliberately independent of ``rmsd_atoms_bound`` and ``always_on``: the pull
    holds both proteins rigid whatever CV decomposition the config uses, because
    that decomposition exists to make the thermodynamic cycle cancel and SMD is
    not a leg of the cycle - it only has to emit frames that still look like the
    bound state. Under the all-CA default these are the same two regions
    ``rmsd_atoms_bound`` already holds, so that path is unchanged."""
    complex_solute_atoms: int | None = None
    """Leading atoms of the complex topology that solvation did not add, for
    windows that strip their trajectory (see :mod:`gluebind.system.topology`)."""


class SpecBuilder:
    """Callable that builds a :class:`WindowSpec` for any window in the calculation."""

    def __init__(
        self,
        context: RestraintContext,
        config: CalculationConfig,
        *,
        smd_frames_dir: str | pathlib.Path | None = None,
    ) -> None:
        self.ctx = context
        self.config = config
        self.smd_frames_dir = pathlib.Path(smd_frames_dir) if smd_frames_dir else None

    def __call__(
        self,
        *,
        cv_type: str,
        stage_name: str,
        dof: str | None,
        cv_centre: float,
        replicate: int,
        boresch_eq_values: dict,
    ) -> WindowSpec:
        if cv_type == "boresch":
            return self._boresch(
                stage_name, dof, cv_centre, replicate, boresch_eq_values
            )
        if cv_type == "rmsd":
            return self._rmsd(stage_name, cv_centre, replicate)
        if cv_type == "separation":
            return self._separation(cv_centre, replicate, boresch_eq_values)
        raise ValueError(f"unknown cv_type {cv_type!r}")

    # -- shared bits ---------------------------------------------------------

    def _trajectory_solute_atoms(self, bulk: "BulkTarget | None") -> int | None:
        """Leading atoms this window's trajectory keeps, or None to keep all.

        A window runs in the full solvated topology either way - the solvent is
        the simulation. Only what is *written* is subsetted, and it must be
        subsetted against the topology this window runs in: a bulk window's own
        count, the complex's otherwise. Taking the complex's count for a bulk
        window writes a trajectory that no topology matches, and nothing
        downstream would notice until someone tried to open it.
        """
        if self.config.sampling.strip_solvent == "none":
            return None
        count = self.ctx.complex_solute_atoms if bulk is None else bulk.solute_atoms
        if count is None:
            where = "the complex" if bulk is None else f"bulk target {bulk.topology}"
            raise ValueError(
                f"cannot strip this window's trajectory: {where} has no recorded "
                "solute atom count"
            )
        return count

    def _common(
        self,
        cv_type: str,
        stage_name: str,
        replicate: int,
        *,
        bulk: "BulkTarget | None" = None,
    ) -> dict:
        """``bulk`` is the target a bulk window runs in; None means the complex."""
        s = self.config.sampling
        schedule = s.for_cv(cv_type, stage_name)
        return {
            "stage_name": stage_name,
            "replicate": replicate,
            "sampling_time_ns": schedule.sampling_time_ns,
            "equil_discard_ns": schedule.equil_discard_ns,
            "window_heating_ns": s.window_heating_ns,
            "timestep_fs": s.timestep_fs,
            "hmr_factor": s.hmr_factor,
            "pme_cutoff_nm": s.pme_cutoff_nm,
            "temperature_K": s.temperature_K,
            "sample_interval_steps": s.sample_interval_steps,
            "state_data_interval_steps": s.state_data_interval_steps,
            "trajectory_interval_steps": s.trajectory_interval_steps,
            # The first N replicates keep their trajectories; the rest discard
            # them, which is the whole saving.
            "save_trajectory": replicate <= s.trajectory_replicates,
            "trajectory_solute_atoms": self._trajectory_solute_atoms(bulk),
        }

    @staticmethod
    def _rmsd_entry(name, atoms, k, centre, reference_atoms=None) -> dict:
        """One RMSD restraint entry. ``reference_atoms`` are the atoms' indices in
        the complex reference (defaults to ``atoms``: a complex-topology window)."""
        return {
            "name": name,
            "atoms": atoms,
            "reference_atoms": atoms if reference_atoms is None else reference_atoms,
            "force_constant": k,
            "centre": centre,
            "sampled": centre is not None,
        }

    def _always_on_entries(
        self, always_ons: list[AlwaysOn], bulk: BulkTarget | None = None
    ) -> list[dict]:
        """Fixed-about-zero RMSD entries for always-on restraints (centre=None)."""
        return [
            self._rmsd_entry(
                ao.name,
                ao.atoms,
                ao.force_constant,
                None,
                bulk.reference_atoms(ao.atoms) if bulk else None,
            )
            for ao in always_ons
        ]

    def _fixed_rmsd_list(self) -> list[dict]:
        k = self.config.sampling.rmsd.force_constant
        entries = [
            self._rmsd_entry(region, self.ctx.rmsd_atoms_bound[region], k, None)
            for region in self.ctx.rmsd_order
        ]
        return entries + self._always_on_entries(self.ctx.always_on)

    def _boresch_block(self, boresch_eq_values: dict, dof: str | None = None) -> dict:
        """The Boresch restraint block. A Boresch window fixes exactly the DoFs
        sampled before its own, at their stored minima, so windows added to a
        resolved DoF see the same restraints as its original windows. Separation
        windows (``dof=None``) fix all five."""
        fixed = dict(boresch_eq_values)
        if dof is not None:
            preceding = BORESCH_DOFS[: BORESCH_DOFS.index(dof)]
            missing = [d for d in preceding if d not in fixed]
            if missing:
                raise ValueError(
                    f"a {dof} window needs the stored minima of {', '.join(missing)}, "
                    "which are sampled before it"
                )
            fixed = {d: fixed[d] for d in preceding}
        return {
            "rec_group": self.ctx.rec_group,
            "lig_group": self.ctx.lig_group,
            "anchors": self.ctx.anchors,
            "force_constant": self.config.sampling.boresch.force_constant,
            "fixed": fixed,
        }

    # -- per-CV assembly -----------------------------------------------------

    def _boresch(
        self, stage_name, dof, cv_centre, replicate, boresch_eq_values
    ) -> WindowSpec:
        return WindowSpec(
            cv_type="boresch",
            dof=dof,
            cv_centre=cv_centre,
            force_constant=self.config.sampling.boresch.force_constant,
            topology=self.ctx.complex_topology,
            coordinates=self.ctx.complex_coordinates,
            reference_coordinates=self.ctx.complex_coordinates,
            restraints={
                "rmsd": self._fixed_rmsd_list(),
                "boresch": self._boresch_block(boresch_eq_values, dof),
            },
            **self._common("boresch", stage_name, replicate),
        )

    def _rmsd(self, stage_name, cv_centre, replicate) -> WindowSpec:
        region, state = stage_name.rsplit("_", 1)
        k = self.config.sampling.rmsd.force_constant

        bulk = None  # a bound window runs in the complex topology
        if state == "bound":
            topology = self.ctx.complex_topology
            coordinates = self.ctx.complex_coordinates
            rmsd: list[dict] = []
            for other in self.ctx.rmsd_order:
                sampled = other == region
                rmsd.append(
                    self._rmsd_entry(
                        other,
                        self.ctx.rmsd_atoms_bound[other],
                        k,
                        cv_centre if sampled else None,
                    )
                )
                if sampled:
                    break  # regions after this one are not yet applied
            rmsd += self._always_on_entries(self.ctx.always_on)
        else:  # bulk
            bulk = self.ctx.rmsd_bulk[region]
            topology = bulk.topology
            coordinates = bulk.coordinates
            rmsd = [
                self._rmsd_entry(name, atoms, k, None, bulk.reference_atoms(atoms))
                for name, atoms in bulk.held  # earlier same-protein regions held fixed
            ]
            rmsd.append(
                self._rmsd_entry(
                    region, bulk.atoms, k, cv_centre, bulk.reference_atoms(bulk.atoms)
                )
            )
            rmsd += self._always_on_entries(bulk.always_on, bulk)

        return WindowSpec(
            cv_type="rmsd",
            dof=None,
            cv_centre=cv_centre,
            force_constant=k,
            topology=topology,
            coordinates=coordinates,
            reference_coordinates=self.ctx.complex_coordinates,
            restraints={"rmsd": rmsd},
            **self._common("rmsd", stage_name, replicate, bulk=bulk),
        )

    def _separation(self, cv_centre, replicate, boresch_eq_values) -> WindowSpec:
        if self.smd_frames_dir is not None:
            coordinates = str(smd_frame_path(self.smd_frames_dir, cv_centre))
        else:
            coordinates = self.ctx.complex_coordinates
        return WindowSpec(
            cv_type="separation",
            dof=None,
            cv_centre=cv_centre,
            force_constant=self.config.sampling.separation.force_constant,
            topology=self.ctx.complex_topology,
            coordinates=coordinates,
            reference_coordinates=self.ctx.complex_coordinates,
            restraints={
                "rmsd": self._fixed_rmsd_list(),
                "boresch": self._boresch_block(boresch_eq_values),
                "separation": {
                    "rec_group": self.ctx.rec_group,
                    "lig_group": self.ctx.lig_group,
                },
            },
            **self._common("separation", "separation", replicate),
        )


_ATOM_FILTER = {"CA": "name CA", "backbone": "name C N CA"}
"""MDAnalysis atom-name filter for each restraint-atom mode (backbone = C, N, CA,
matching the reference ``restraint_type`` scheme)."""


def _with_atoms(selection: str, mode: str) -> str:
    """Append the CA/backbone atom-name filter to a residue-only selection."""
    return f"({selection}) and {_ATOM_FILTER[mode]}"


def _atom_keys(universe) -> list[tuple[str, str]]:
    """Per-atom ``(name, mass)`` identity keys in topology order, for verifying an
    input molecule appears verbatim in a BSS-assembled topology (mass is preserved
    across assembly; residue numbers - which BSS may change - are excluded)."""
    return [
        (str(n), f"{float(m):.3f}")
        for n, m in zip(universe.atoms.names, universe.atoms.masses, strict=True)
    ]


class _ComplexMap:
    """Verified map from input-topology atom indices to assembled-complex indices.

    Assembly order is glue (residue ``MOL``, if present), then receptor, then
    target, so the glue occupies the first atoms and each protein is a contiguous
    block. Each block's offset is verified atom-for-atom against the complex (via
    :func:`gluebind.system.atom_map.verify_block`), so a selection resolved on an
    input topology maps to exactly the intended complex atoms - immune to any
    residue renumbering BSS applies, and a hard error if it reorders atoms.
    """

    def __init__(self, complex_u, target_u, receptor_u, *, has_glue: bool) -> None:
        self._inputs = {"target": target_u, "receptor": receptor_u}
        complex_keys = _atom_keys(complex_u)
        n_glue = complex_u.select_atoms("resname MOL").n_atoms if has_glue else 0
        self._offset = {
            "receptor": n_glue,
            "target": n_glue + receptor_u.atoms.n_atoms,
        }
        for protein in ("receptor", "target"):
            verify_block(
                protein,
                _atom_keys(self._inputs[protein]),
                complex_keys,
                self._offset[protein],
            )

    def input_universe(self, protein: str):
        return self._inputs[protein]

    def offset(self, protein: str) -> int:
        return self._offset[protein]

    def select(self, protein: str, selection: str) -> list[int]:
        """Indices of ``selection`` in ``protein``'s input topology.

        Raises if it matches nothing. An empty atom list is never meaningful
        here, and OpenMM's ``RMSDForce`` would read one as every particle in
        the system.
        """
        idx = [int(i) for i in self._inputs[protein].select_atoms(selection).indices]
        if not idx:
            raise ValueError(
                f"selection {selection!r} matches no atoms in the {protein} input "
                "topology. Check the residue numbers against that topology; the "
                "CA/backbone atom filter is appended to residue-only selections."
            )
        return idx

    def resolve(self, protein: str, selection: str) -> list[int]:
        """Resolve ``selection`` on the input topology of ``protein`` and return the
        corresponding complex atom indices via the verified block offset."""
        return map_indices(self.select(protein, selection), self._offset[protein])


def resolve_always_on(config: CalculationConfig, cmap: "_ComplexMap") -> list[AlwaysOn]:
    """Resolve the always-on restraints to atom indices via ``cmap`` (the
    ``always_on_atoms`` mode is appended to each residue-only selection). Shared by
    the US resolver and the production run so both hold the same atoms."""
    mode = config.restraints.always_on_atoms
    return [
        AlwaysOn(
            name=f"always_on_{i}",
            atoms=cmap.resolve(r.protein, _with_atoms(r.selection, mode)),
            force_constant=r.force_constant,
        )
        for i, r in enumerate(config.restraints.always_on)
    ]


def build_restraint_context(
    prepared,
    config: CalculationConfig,
    *,
    interface_cutoff_angstrom: float = 12.0,
    anchors_override: Mapping[str, int] | None = None,
) -> RestraintContext:
    """Resolve a :class:`RestraintContext` from one :class:`PreparedReplicate`.

    Restraint selections are resolved against the **input** topologies
    (``target``/``receptor`` ``.prm7``, the numbering the user authored against)
    and mapped into the assembled complex via a verified atom map
    (:class:`_ComplexMap`), so BioSimSpace's assembly re-indexing (``TER`` splits,
    residue renumbering) cannot silently move a restraint onto the wrong atoms.

    Also detects the interface (CA-CA pairs within ``interface_cutoff_angstrom``)
    and selects the Boresch anchors. ``anchors_override`` reuses anchors persisted
    by a prior wiring pass after validating them against this topology. Reuses the
    unit-tested pure primitives; the
    MDAnalysis extraction is integration-verified against real structures, but the
    verified-map core (:mod:`gluebind.system.atom_map`, :class:`_ComplexMap`) and
    the pure assembly it feeds (:class:`SpecBuilder`) are unit-tested.
    """
    import numpy as np

    from gluebind.restraints.system_builder import particle_masses
    from gluebind.selection.interface import interface_residues
    from gluebind.system.mdanalysis import load_amber_universe

    universe = load_amber_universe(prepared.complex_prm7, prepared.complex_rst7)
    target_u = load_amber_universe(config.inputs.target.prm7)
    receptor_u = load_amber_universe(config.inputs.receptor.prm7)
    cmap = _ComplexMap(
        universe, target_u, receptor_u, has_glue=config.inputs.glue is not None
    )

    # Interface CA groups: resolve "name CA" on each input topology, map to complex.
    target_ca = universe.atoms[cmap.resolve("target", "name CA")]
    receptor_ca = universe.atoms[cmap.resolve("receptor", "name CA")]

    rec_i, lig_i = interface_residues(
        receptor_ca.positions, target_ca.positions, cutoff=interface_cutoff_angstrom
    )
    # Checked on the interface lists, not the groups below: assigning the glue to
    # a protein keeps that group non-empty and would hide an empty interface.
    # Without this the empty side's centroid is NaN, every candidate anchor set
    # then looks collinear, and the failure is reported as a collinearity error.
    if not rec_i or not lig_i:
        raise ValueError(
            f"no interface residues within {interface_cutoff_angstrom:.1f} A "
            f"(CA-CA) in {prepared.complex_rst7}: the receptor and target may be "
            "in different periodic images, or the complex may have dissociated "
            "during equilibration; inspect the structure in a viewer"
        )
    rec_group = [int(i) for i in receptor_ca[rec_i].indices]
    lig_group = [int(i) for i in target_ca[lig_i].indices]

    # Glue is resolvable directly by residue name (MOL is enforced unique).
    glue_indices = [
        int(i) for i in universe.select_atoms("resname MOL and not name H*").indices
    ]
    assign = config.inputs.glue.assign_to if config.inputs.glue else None
    if assign == "receptor":
        rec_group += glue_indices
    elif assign == "target":
        lig_group += glue_indices

    # The interface groups are solute, and a stripped trajectory keeps exactly the
    # leading solute atoms, so one mass array off the full topology indexes both
    # the complex universe and the trajectory frames.
    masses = particle_masses(
        prepared.complex_prm7, hmr_factor=config.sampling.hmr_factor
    )

    anchors = _resolve_anchors(
        config,
        prepared,
        universe,
        receptor_ca,
        target_ca,
        rec_group,
        lig_group,
        np,
        masses,
        cmap=cmap,
        anchors_override=anchors_override,
    )

    rmsd_order, rmsd_atoms_bound, rmsd_bulk = _resolve_rmsd_regions(
        config, prepared, cmap, glue_indices, assign, universe
    )

    always_on = resolve_always_on(config, cmap)
    smd_hold = _whole_protein_hold(
        cmap, config.restraints.rmsd_atoms, glue_indices, assign
    )

    return RestraintContext(
        complex_topology=prepared.complex_prm7,
        complex_coordinates=prepared.complex_rst7,
        rec_group=rec_group,
        lig_group=lig_group,
        anchors=anchors,
        rmsd_order=rmsd_order,
        rmsd_atoms_bound=rmsd_atoms_bound,
        rmsd_bulk=rmsd_bulk,
        always_on=always_on,
        smd_hold=smd_hold,
        complex_solute_atoms=prepared.complex_solute_atoms,
    )


def _require_anchor_candidates(
    receptor_candidates, target_candidates, n_frames: int
) -> None:
    """Raise when either protein offers fewer than two anchor candidates.

    Automatic selection picks two anchors per protein from these, so with fewer
    there is nothing to choose between; left to itself it reports that no
    non-collinear set exists, which points at the wrong cause. Too few frames
    is the usual one: RMSF over a single frame is zero everywhere, with no
    minima to offer.
    """
    if len(receptor_candidates) >= 2 and len(target_candidates) >= 2:
        return
    raise ValueError(
        f"automatic anchor selection found {len(receptor_candidates)} receptor "
        f"and {len(target_candidates)} target candidate(s) (it needs at least 2 "
        f"of each) in a {n_frames}-frame equilibration trajectory. Lower "
        "sampling.production_trajectory_interval_steps or raise "
        "prep.equilibration_ns for more frames, or set restraints.boresch.anchors "
        "by hand."
    )


def _resolve_anchors(
    config,
    prepared,
    universe,
    receptor_ca,
    target_ca,
    rec_group,
    lig_group,
    np,
    masses,
    *,
    cmap: _ComplexMap,
    anchors_override: Mapping[str, int] | None = None,
):
    """Manual anchors (validated) or automatic selection over the trajectory."""
    from gluebind.selection.anchors import select_anchors, validate_manual_anchors
    from gluebind.selection.dssp import structured_residues
    from gluebind.selection.rmsf import compute_rmsf, stablest_candidates

    if anchors_override is not None:
        return _validate_persisted_anchors(
            anchors_override, universe, receptor_ca, target_ca
        )

    spec = config.restraints.boresch.anchors
    # Only an explicit mapping is resolved here; "auto" and "auto_shared" both
    # select from RMSF minima, and sharing is arranged by the driver passing
    # replicate 1's choice back as anchors_override.
    if isinstance(spec, dict):
        anchors = _resolve_manual_anchors(spec, cmap)
        mean = {
            # Mass-weighted, matching the forces - see _collect_series.
            "a": np.average(
                universe.atoms[rec_group].positions, axis=0, weights=masses[rec_group]
            ),
            "A": np.average(
                universe.atoms[lig_group].positions, axis=0, weights=masses[lig_group]
            ),
            **{key: universe.atoms[anchors[key]].position for key in anchors},
        }
        validate_manual_anchors(mean)
        return anchors

    if prepared.complex_trajectory is None:
        raise ValueError(
            "automatic anchor selection needs an equilibration trajectory; "
            "provide anchors manually via BoreschSpec.anchors"
        )

    from gluebind.system.mdanalysis import load_amber_universe

    traj = load_amber_universe(
        prepared.trajectory_topology, prepared.complex_trajectory
    )
    structured = set(structured_residues(traj))

    def _candidates(ca_atoms):
        resids, rmsf = compute_rmsf(
            traj, selection=f"index {' '.join(map(str, ca_atoms.indices))}"
        )
        pool = stablest_candidates(resids, rmsf)
        # keep only structured residues, map back to a representative CA atom index
        keep = [r for r in pool if r in structured]
        by_resid = {int(a.resid): int(a.index) for a in ca_atoms}
        return [by_resid[r] for r in keep if r in by_resid]

    rec_candidates = _candidates(receptor_ca)
    lig_candidates = _candidates(target_ca)
    _require_anchor_candidates(rec_candidates, lig_candidates, len(traj.trajectory))

    series = _collect_series(
        traj, rec_group, lig_group, rec_candidates + lig_candidates, np, masses
    )
    return select_anchors(
        receptor_candidates=rec_candidates,
        ligand_candidates=lig_candidates,
        a_coords=series["a"],
        A_coords=series["A"],
        coords_of=lambda i: series[i],
    )


def _resolve_manual_anchors(
    spec: Mapping[str, int], cmap: _ComplexMap
) -> dict[str, int]:
    """Resolve configured 1-based residue IDs to complex CA atom indices."""
    roles = {"b": "receptor", "c": "receptor", "B": "target", "C": "target"}
    result: dict[str, int] = {}
    for key in ("b", "c", "B", "C"):
        resid = spec[key]
        if isinstance(resid, bool) or not isinstance(resid, int) or resid < 1:
            raise ValueError(
                f"manual anchor {key!r} must be a positive 1-based residue ID"
            )
        indices = cmap.resolve(roles[key], f"resid {resid} and name CA")
        if len(indices) != 1:
            raise ValueError(
                f"manual anchor {key!r} residue {resid} must resolve to exactly "
                f"one CA atom in the {roles[key]} input topology; found {len(indices)}"
            )
        result[key] = int(indices[0])
    return result


def _validate_persisted_anchors(
    anchors: Mapping[str, int], universe, receptor_ca, target_ca
) -> dict[str, int]:
    """Validate state-file anchors against the prepared complex topology."""
    expected = {"b", "c", "B", "C"}
    if set(anchors) != expected:
        raise ValueError(f"persisted anchors must have exactly keys {sorted(expected)}")

    result = {}
    for key in ("b", "c", "B", "C"):
        index = anchors[key]
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"persisted anchor {key!r} must be an integer")
        if not 0 <= index < universe.atoms.n_atoms:
            raise ValueError(
                f"persisted anchor {key!r}={index} is outside the complex "
                f"atom-index range [0, {universe.atoms.n_atoms})"
            )
        result[key] = index

    receptor_ca_indices = {int(atom.index) for atom in receptor_ca}
    target_ca_indices = {int(atom.index) for atom in target_ca}
    for key in ("b", "c"):
        if result[key] not in receptor_ca_indices:
            raise ValueError(f"persisted anchor {key!r} must be a receptor CA atom")
    for key in ("B", "C"):
        if result[key] not in target_ca_indices:
            raise ValueError(f"persisted anchor {key!r} must be a target CA atom")
    return result


def _collect_series(traj, rec_group, lig_group, atom_indices, np, masses):
    """Per-frame coordinate series for the interface centroids and candidate atoms.

    ``masses`` are the MD particle masses for the whole topology
    (:func:`~gluebind.restraints.system_builder.particle_masses`). The ``a``/``A``
    centroids are mass-weighted because the restraint forces measure them that
    way: an unweighted mean is a different point, by up to ~1 A once glue heavy
    atoms are in a group against CA's 12 Da, which would place every window grid
    against a CV that is not the one being biased.
    """
    rec_w = np.asarray(masses)[rec_group]
    lig_w = np.asarray(masses)[lig_group]
    a_series, A_series = [], []
    atom_series = {i: [] for i in atom_indices}
    for _ in traj.trajectory:
        a_series.append(
            np.average(traj.atoms[rec_group].positions, axis=0, weights=rec_w)
        )
        A_series.append(
            np.average(traj.atoms[lig_group].positions, axis=0, weights=lig_w)
        )
        for i in atom_indices:
            atom_series[i].append(traj.atoms[i].position.copy())
    result = {i: np.asarray(v) for i, v in atom_series.items()}
    result["a"] = np.asarray(a_series)
    result["A"] = np.asarray(A_series)
    return result


def _whole_protein_hold(cmap, atoms_mode, glue_indices, assign) -> dict[str, list[int]]:
    """Whole-receptor and whole-target restraint atoms, glue on its assigned side.

    The all-CA default's two RMSD regions, and the regions the SMD pull holds -
    one function so the two cannot drift apart.
    """
    whole = _ATOM_FILTER[atoms_mode]
    atoms = {
        "receptor": list(cmap.resolve("receptor", whole)),
        "target": list(cmap.resolve("target", whole)),
    }
    if assign == "receptor":
        atoms["receptor"] += glue_indices
    elif assign == "target":
        atoms["target"] += glue_indices
    return atoms


def _resolve_rmsd_regions(config, prepared, cmap, glue_indices, assign, complex_u):
    """RMSD region atom indices for bound (complex) and bulk (isolated) topologies.

    Custom CV selections are resolved against their protein's *input* topology and
    mapped into the complex via ``cmap`` (never against the complex directly).
    Each bulk target also records its verified bulk→complex atom map, so bulk RMSD
    restraints take their reference positions from the bound complex.
    """
    restraints = config.restraints
    from gluebind.system.mdanalysis import load_amber_universe

    atoms_mode = restraints.rmsd_atoms  # CA vs backbone for the US RMSD restraints
    order: list[str] = []
    bound: dict[str, list[int]] = {}

    receptor_bulk = load_amber_universe(
        prepared.receptor_bulk_prm7, prepared.receptor_bulk_rst7
    )
    target_bulk = load_amber_universe(
        prepared.target_bulk_prm7, prepared.target_bulk_rst7
    )
    to_complex = {
        "receptor": _bulk_to_complex(
            "receptor", receptor_bulk, complex_u, cmap, assign == "receptor"
        ),
        "target": _bulk_to_complex(
            "target", target_bulk, complex_u, cmap, assign == "target"
        ),
    }

    if restraints.uses_default_all_ca:
        # Whole-protein default: every residue's CA (or backbone) via the mode.
        whole = _ATOM_FILTER[atoms_mode]
        order = ["receptor", "target"]
        bound = _whole_protein_hold(cmap, atoms_mode, glue_indices, assign)
        bulk = {
            "receptor": _bulk_target(
                prepared.receptor_bulk_prm7,
                prepared.receptor_bulk_rst7,
                receptor_bulk,
                assign == "receptor",
                to_complex["receptor"],
                prepared.receptor_bulk_solute_atoms,
                atom_selection=whole,
            ),
            "target": _bulk_target(
                prepared.target_bulk_prm7,
                prepared.target_bulk_rst7,
                target_bulk,
                assign == "target",
                to_complex["target"],
                prepared.target_bulk_solute_atoms,
                atom_selection=whole,
            ),
        }
        return order, bound, bulk

    # Custom RMSD CVs: resolve the residue-only selection (+ atom mode) on the input
    # topology (cv.protein) and map to the complex.
    for cv in restraints.rmsd_cvs:
        order.append(cv.name)
        atoms = cmap.resolve(cv.protein, _with_atoms(cv.selection, atoms_mode))
        if cv.include_glue:
            atoms += glue_indices
        bound[cv.name] = atoms
    if restraints.rmsd_order:
        order = list(restraints.rmsd_order)

    # Bulk = each region re-resolved against its protein's input topology and mapped
    # into that protein's isolated bulk topology (protein sits at offset 0 there),
    # with earlier same-protein regions held and any always-on restraint present.
    bulk = _resolve_custom_bulk(
        config, prepared, cmap, receptor_bulk, target_bulk, order, assign, to_complex
    )
    return order, bound, bulk


def _bulk_to_complex(protein, bulk_u, complex_u, cmap, has_glue) -> list[int]:
    """Verified complex-topology index of every solute atom of a bulk topology.

    A bulk system is its protein extracted from the complex (the first block, in
    input atom order) followed, when the glue is assigned to it, by the glue. In
    the complex the glue comes first and the protein sits at ``cmap.offset``.
    Every mapped pair is checked by atom name and mass; any mismatch raises.
    """
    n_protein = cmap.input_universe(protein).atoms.n_atoms
    offset = cmap.offset(protein)
    mapping = list(range(offset, offset + n_protein))
    if has_glue:
        complex_glue = [int(i) for i in complex_u.select_atoms("resname MOL").indices]
        bulk_glue = [int(i) for i in bulk_u.select_atoms("resname MOL").indices]
        expected = list(range(n_protein, n_protein + len(complex_glue)))
        if bulk_glue != expected:
            raise ValueError(
                f"{protein} bulk topology: glue atoms are not the block directly "
                f"after the protein (expected bulk indices {expected[:1]}..., found "
                f"{bulk_glue[:1]}...)"
            )
        mapping += complex_glue
    bulk_keys = _atom_keys(bulk_u)
    complex_keys = _atom_keys(complex_u)
    if len(bulk_keys) < len(mapping):
        raise ValueError(f"{protein} bulk topology has fewer atoms than its solute")
    for i, c in enumerate(mapping):
        if bulk_keys[i] != complex_keys[c]:
            raise ValueError(
                f"{protein} bulk atom {i} {bulk_keys[i]} does not match complex atom "
                f"{c} {complex_keys[c]}: the bulk system is not the complex's "
                f"{protein} in the same atom order"
            )
    return mapping


def _validate_include_glue(name: str, cv, assign: str | None, protein: str) -> None:
    """Raise if a CV's ``include_glue`` is inconsistent with the glue assignment.

    ``include_glue`` adds the glue to a CV's RMSD group in both the bound and bulk
    states. The glue lives in only one bulk topology (``inputs.glue.assign_to``),
    so a bulk-sampled CV on the *other* protein would restrain the glue in the
    bound state but not the bulk state - a broken thermodynamic cycle."""
    if not cv.include_glue:
        return
    if assign is None:
        raise ValueError(
            f"RMSD CV {name!r} sets include_glue=True but no glue is defined "
            "(inputs.glue)."
        )
    if assign != protein and "bulk" in cv.states:
        raise ValueError(
            f"RMSD CV {name!r} is on the {protein} and sets include_glue=True, but "
            f"the glue is assigned to the {assign} (inputs.glue.assign_to). Its bound "
            f"state would restrain the glue while the {protein} bulk topology has none "
            "- an inconsistent CV. Assign the glue to this CV's protein, or drop "
            "include_glue."
        )


def _resolve_custom_bulk(
    config, prepared, cmap, receptor_bulk, target_bulk, order, assign, to_complex
) -> dict[str, BulkTarget]:
    """Per-region bulk targets: isolated topology, atoms mapped from the protein's
    *input* topology into its bulk topology (the isolated protein sits at offset 0,
    verified), held same-protein partners (sequential), and the always-on
    restraints present there."""
    restraints = config.restraints
    rmsd_mode = restraints.rmsd_atoms
    always_on_mode = restraints.always_on_atoms
    cvs = {cv.name: cv for cv in restraints.rmsd_cvs}
    bulk_universe = {"target": target_bulk, "receptor": receptor_bulk}
    bulk_files = {
        "target": (prepared.target_bulk_prm7, prepared.target_bulk_rst7),
        "receptor": (prepared.receptor_bulk_prm7, prepared.receptor_bulk_rst7),
    }
    bulk_solute_atoms = {
        "target": prepared.target_bulk_solute_atoms,
        "receptor": prepared.receptor_bulk_solute_atoms,
    }
    verified: set[str] = set()

    def _map_into_bulk(protein: str, selection: str) -> list[int]:
        # The isolated protein is the first block of its bulk topology (offset 0);
        # verify that once, then map input-topology indices straight across.
        if protein not in verified:
            verify_block(
                protein,
                _atom_keys(cmap.input_universe(protein)),
                _atom_keys(bulk_universe[protein]),
                0,
            )
            verified.add(protein)
        return map_indices(cmap.select(protein, selection), 0)

    # Resolve every region's protein + bulk atoms once (held partners reuse these).
    region_protein: dict[str, str] = {}
    region_atoms: dict[str, list[int]] = {}
    for name in order:
        cv = cvs[name]
        _validate_include_glue(name, cv, assign, cv.protein)
        atoms = _map_into_bulk(cv.protein, _with_atoms(cv.selection, rmsd_mode))
        if cv.include_glue and assign == cv.protein:
            atoms += [
                int(i)
                for i in bulk_universe[cv.protein]
                .select_atoms("resname MOL and not name H*")
                .indices
            ]
        region_protein[name] = cv.protein
        region_atoms[name] = atoms

    # Always-on restraints, grouped by the bulk topology their atoms live in.
    always_on_by_protein: dict[str, list[AlwaysOn]] = {"target": [], "receptor": []}
    for i, r in enumerate(restraints.always_on):
        atoms = _map_into_bulk(r.protein, _with_atoms(r.selection, always_on_mode))
        always_on_by_protein[r.protein].append(
            AlwaysOn(f"always_on_{i}", atoms, r.force_constant)
        )

    bulk: dict[str, BulkTarget] = {}
    for idx, name in enumerate(order):
        if "bulk" not in cvs[name].states:
            continue
        protein = region_protein[name]
        held = [
            (other, region_atoms[other])
            for other in order[:idx]
            if region_protein[other] == protein
        ]
        prm7, rst7 = bulk_files[protein]
        bulk[name] = BulkTarget(
            topology=prm7,
            coordinates=rst7,
            atoms=region_atoms[name],
            to_complex=to_complex[protein],
            held=held,
            always_on=always_on_by_protein[protein],
            solute_atoms=bulk_solute_atoms[protein],
        )
    return bulk


def _bulk_target(
    prm7,
    rst7,
    bulk_universe,
    include_glue,
    to_complex: list[int],
    solute_atoms: int,
    atom_selection: str = "name CA",
) -> BulkTarget:
    selection = atom_selection
    if include_glue:
        selection = f"({selection}) or (resname MOL and not name H*)"
    atoms = [int(i) for i in bulk_universe.select_atoms(selection).indices]
    return BulkTarget(
        topology=prm7,
        coordinates=rst7,
        atoms=atoms,
        to_complex=to_complex,
        solute_atoms=solute_atoms,
    )
