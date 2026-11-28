"""Integration tier: BioSimSpace prep + restraint-context resolution on 1FAP.

Needs BioSimSpace + a GPU (real parameterise/solvate/equilibrate + bulk extraction).
Runs ``prepare()`` with tiny runtimes on the 1FAP fixture (all-Cα default; dry and
wet), then resolves ``build_restraint_context`` — the real exercise of the BSS /
MDAnalysis layer the unit suite can only mock, including the input->complex atom map
on the real ``TER`` split and (for the wet case) crystal waters via ``inputs.waters``.
A third case runs ``ensemble_from: equilibration`` with two replicates, which is
the only place the per-replicate fan-out meets real trajectories.

The prep runtimes are deliberately minimal placeholders; when first run against the
real env, expect to lengthen the equilibration if auto anchor selection needs more
trajectory frames.
"""

import os
import pathlib
import uuid

import pytest

from gluebind.runners import Calculation

pytestmark = [pytest.mark.integration, pytest.mark.slurm, pytest.mark.gpu]


def _run_dir(case: str) -> pathlib.Path:
    """Return a shared-filesystem directory, preserving Slurm logs for diagnosis."""
    root = pathlib.Path(
        os.environ.get("GLUEBIND_TEST_RUN_ROOT", ".pytest-slurm")
    ).resolve()
    return root / f"1fap-prep-{case}-{uuid.uuid4().hex}"


def _tiny_config(fap_inputs, *, with_waters):
    from gluebind.config.calculation import CalculationConfig

    inputs = {
        "receptor": fap_inputs["receptor"],
        "target": fap_inputs["target"],
        "glue": fap_inputs["glue"],
    }
    if with_waters:
        inputs["waters"] = fap_inputs["waters"]
    cfg = CalculationConfig.model_validate(
        {
            "inputs": inputs,
            "prep": {
                "minimisation_steps": 1000,
                "nvt_heat_ns": 0.1,
                "npt_ns": 0.1,
                "equilibration_ns": 0.1,
            },
        }
    )
    cfg.sampling.ensemble_size = 1
    return cfg


@pytest.mark.parametrize("with_waters", [False, True], ids=["dry", "wet"])
def test_prepare_produces_manifest_and_context(
    bss, fap_inputs, slurm_config, with_waters
):
    from gluebind.backend import SlurmBackend
    from gluebind.spec_builder import build_restraint_context
    from gluebind.system.prep import prepare

    cfg = _tiny_config(fap_inputs, with_waters=with_waters)
    run_dir = _run_dir("wet" if with_waters else "dry")
    prepared = prepare(
        cfg,
        run_dir,
        SlurmBackend(slurm_config),
        platform="CUDA",
        poll_interval=slurm_config.queue_check_interval,
    ).for_replicate(1)

    # prep produced the assembled complex + both isolated bulk species
    for path in (
        prepared.complex_prm7,
        prepared.complex_rst7,
        prepared.receptor_bulk_prm7,
        prepared.target_bulk_prm7,
    ):
        assert pathlib.Path(path).exists()

    # context resolves against the real topologies via the verified atom map
    ctx = build_restraint_context(prepared, cfg)
    assert ctx.rec_group and ctx.lig_group  # interface Cα groups detected
    assert set(ctx.anchors) == {"b", "c", "B", "C"}  # four Boresch anchors selected
    assert set(ctx.rmsd_order) == {"receptor", "target"}  # all-Cα default regions
    assert set(ctx.rmsd_bulk) == {"receptor", "target"}  # bulk targets for both

    # The complex keeps the crystal waters, if any, and nothing solvation added.
    _assert_solute_is_the_leading_block(
        prepared.complex_prm7,
        prepared.complex_solute_atoms,
        expected_kept_waters=CRYSTAL_WATERS if with_waters else 0,
    )
    # Bulk extraction takes whole protein (and glue) molecules only, so neither
    # bulk keeps a water.
    for topology, count in (
        (prepared.target_bulk_prm7, prepared.target_bulk_solute_atoms),
        (prepared.receptor_bulk_prm7, prepared.receptor_bulk_solute_atoms),
    ):
        _assert_solute_is_the_leading_block(topology, count, expected_kept_waters=0)


SOLVENT_RESNAMES = {"WAT", "HOH", "NA", "CL", "Na+", "Cl-"}
CRYSTAL_WATERS = 23  # the vendored 1FAP waters input


def _assert_solute_is_the_leading_block(
    topology: str, solute_atoms: int, *, expected_kept_waters: int
) -> None:
    """Everything solvation added comes after everything it did not.

    Stripping keeps the leading ``solute_atoms``, which is the solute only if
    assembly really does put every solute atom first. That holds by construction
    — glue, receptor, target, then crystal waters, with solvation appending —
    but it is an assumption about BioSimSpace's output, so it is checked against
    the real thing rather than trusted.

    Counting waters rather than naming them is the point. Crystal waters are
    assembled *before* solvation yet are still ``WAT``, so "no water in the kept
    block" is false whenever ``inputs.waters`` is given, and a resname rule
    would delete the waters a user deliberately supplied. The boundary is right
    when exactly the crystal waters fall inside it and every added one falls
    outside.
    """
    from gluebind.system.mdanalysis import load_amber_universe

    universe = load_amber_universe(topology)
    kept = universe.atoms[:solute_atoms]
    stripped = universe.atoms[solute_atoms:]

    # nothing but solvent after the boundary: no protein or glue is cut off
    leftover = set(stripped.residues.resnames) - SOLVENT_RESNAMES
    assert not leftover, f"{topology}: {leftover} after the first {solute_atoms} atoms"

    # and before it, only the crystal waters — not a single added one
    kept_waters = sum(1 for name in kept.residues.resnames if name in SOLVENT_RESNAMES)
    assert kept_waters == expected_kept_waters, (
        f"{topology}: {kept_waters} solvent residues inside the first "
        f"{solute_atoms} atoms, expected {expected_kept_waters}"
    )

    # the boundary falls between residues, never through one
    assert (
        kept.residues.n_residues + stripped.residues.n_residues
        == universe.residues.n_residues
    )


def test_restraints_resolve_identically_from_a_stripped_trajectory(
    bss, fap_inputs, slurm_config
):
    # Stripping is only safe because the kept atoms are a prefix, so every
    # resolved index means the same thing in both forms. This resolves the same
    # trajectory twice — full, then stripped with the helpers the workers use —
    # and demands the same answer. Comparing two separately prepared runs would
    # compare two different trajectories, whose anchors may legitimately differ.
    import MDAnalysis as mda

    from gluebind.backend import SlurmBackend
    from gluebind.spec_builder import build_restraint_context
    from gluebind.system.prep import prepare
    from gluebind.system.topology import write_solute_topology

    cfg = _tiny_config(fap_inputs, with_waters=True)
    prepared = prepare(
        cfg,
        _run_dir("stripped"),
        SlurmBackend(slurm_config),
        platform="CUDA",
        poll_interval=slurm_config.queue_check_interval,
    ).for_replicate(1)
    assert prepared.complex_trajectory is not None

    full = build_restraint_context(prepared, cfg)

    # strip the trajectory this prep produced, the way the reporter would
    solute = prepared.complex_solute_atoms
    universe = mda.Universe(
        prepared.complex_prm7, prepared.complex_trajectory, topology_format="PARM7"
    )
    stripped_trajectory = pathlib.Path(prepared.complex_trajectory).with_name(
        "output_solute.dcd"
    )
    with mda.Writer(str(stripped_trajectory), n_atoms=solute) as writer:
        for _ in universe.trajectory:
            writer.write(universe.atoms[:solute])
    stripped_topology = write_solute_topology(prepared.complex_prm7, solute)

    stripped = build_restraint_context(
        prepared.model_copy(
            update={
                "complex_trajectory": str(stripped_trajectory),
                "complex_trajectory_topology": str(stripped_topology),
            }
        ),
        cfg,
    )

    # the indices that go on to restrain the windows must be unchanged
    assert stripped.anchors == full.anchors
    assert stripped.rec_group == full.rec_group
    assert stripped.lig_group == full.lig_group
    assert stripped.rmsd_atoms_bound == full.rmsd_atoms_bound


def test_ensemble_equilibration_prepares_each_replicate_independently(
    bss, fap_inputs, slurm_config
):
    # The fan-out against the real BSS/MDAnalysis layer: two production runs from
    # the shared NPT state, each with its own bulk pair, and two contexts resolved
    # from two different trajectories.
    from gluebind.backend import SlurmBackend
    from gluebind.spec_builder import build_restraint_context

    cfg = _tiny_config(fap_inputs, with_waters=False)
    cfg.sampling.ensemble_size = 2
    cfg.sampling.ensemble_from = "equilibration"
    run_dir = _run_dir("ensemble")
    calc = Calculation.from_config(
        cfg,
        SlurmBackend(slurm_config),
        base_dir=run_dir,
        scheduler_config=slurm_config,
    )
    prepared = calc.prepare()

    assert set(prepared.replicates) == {1, 2}
    contexts = {}
    for replicate in (1, 2):
        one = prepared.for_replicate(replicate)
        # each replicate equilibrated into its own directory, bulk pair included
        for path in (
            one.complex_rst7,
            one.complex_trajectory,
            one.receptor_bulk_rst7,
            one.target_bulk_rst7,
        ):
            assert pathlib.Path(path).exists()
            assert f"run_{replicate:02d}" in str(path)
        # and resolved its own restraint context, persisted beside it
        assert calc._restraint_context_path(replicate).exists()
        contexts[replicate] = build_restraint_context(one, cfg)
        assert set(contexts[replicate].anchors) == {"b", "c", "B", "C"}

    # the RMSD regions come from input-topology selections, so they must agree
    # even though the structures differ — if they don't, the atom map is wrong
    assert contexts[1].rmsd_atoms_bound == contexts[2].rmsd_atoms_bound
    assert contexts[1].rmsd_order == contexts[2].rmsd_order
