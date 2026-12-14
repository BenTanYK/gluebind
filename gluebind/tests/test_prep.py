"""Tests for the Phase 3 prep layer's pure helpers and the prepared manifest.

The BioSimSpace/MD driver itself is verified in integration (Phase 7); here we
cover the force-field validation, box sizing, multi-molecule layout bookkeeping,
and the PreparedSystem manifest - none of which need BSS.
"""

import json
import pathlib
import shutil
import sys
import types

import pytest

from gluebind.backend.base import Backend, JobState
from gluebind.config.prep import PrepConfig
from gluebind.simulation.bulk_build import (
    BULK_BUILD_SPEC_FILENAME,
    BulkBuildResult,
    BulkBuildSpec,
    bulk_build_launch_command,
)
from gluebind.simulation.prep_stage import (
    PREP_STAGE_RESULT_FILENAME,
    PREP_STAGE_SPEC_FILENAME,
    PrepStageSpec,
    prep_stage_launch_command,
)
from gluebind.system import compute_layout
from gluebind.system import prep as prep_module
from gluebind.system.prep import (
    PreparedReplicate,
    PreparedSystem,
    box_length,
    equilibration_stage_plan,
    normalise_ff_name,
    run_equilibration_stages,
    validate_forcefield,
)


def test_box_length():
    assert box_length([0, 0, 0], [1, 2, 3], 1.5) == 6.0  # max dim 3 + 2*1.5


def test_bulk_padding_default_is_larger_than_complex_padding():
    config = PrepConfig()
    assert config.box_padding_angstrom == 15.0
    assert config.bulk_box_padding_angstrom == 20.0


def test_normalise_ff_name():
    assert (
        normalise_ff_name("openff_unconstrained-2.2.1") == "openff_unconstrained_2_2_1"
    )
    assert normalise_ff_name("gaff2") == "gaff2"


def test_validate_forcefield_ok():
    assert validate_forcefield("gaff2", ["gaff2", "ff14SB"]) == "gaff2"


def test_validate_forcefield_normalises_dash_dot():
    assert (
        validate_forcefield(
            "openff_unconstrained_2.2.1", ["openff_unconstrained-2.2.1"]
        )
        == "openff_unconstrained_2_2_1"
    )


def test_validate_forcefield_unknown_raises():
    # the real env has only the -rc1 variant, not plain 2.2.1
    with pytest.raises(ValueError):
        validate_forcefield(
            "openff_unconstrained_2.2.1", ["gaff2", "openff_unconstrained-2.2.1-rc1"]
        )


def test_parameterise_glue_charge_is_optional(monkeypatch):
    from gluebind.system.prep import parameterise_glue

    calls = []

    class _Parameterised:
        def getMolecule(self):
            return "parameterised"

    def fake_gaff2(molecule, **kwargs):
        calls.append(kwargs)
        return _Parameterised()

    monkeypatch.setattr("gluebind.system.prep.available_forcefields", lambda: ["gaff2"])
    monkeypatch.setattr("gluebind.system.prep.load_glue", lambda path: "molecule")
    monkeypatch.setitem(
        sys.modules,
        "BioSimSpace",
        types.SimpleNamespace(Parameters=types.SimpleNamespace(gaff2=fake_gaff2)),
    )

    parameterise_glue("glue.mol2", "gaff2")
    parameterise_glue("glue.mol2", "gaff2", ligand_charge=-1)

    assert calls == [{}, {"net_charge": -1}]


def test_validate_glue_resname_accepts_mol():
    from gluebind.system.inputs import validate_glue_resname

    validate_glue_resname(["MOL"])  # single MOL residue: fine


def test_validate_glue_resname_rejects_other():
    from gluebind.system.inputs import validate_glue_resname

    with pytest.raises(ValueError, match="must be named 'MOL'"):
        validate_glue_resname(["LIG"])
    with pytest.raises(ValueError, match="must be named 'MOL'"):
        validate_glue_resname([])  # no residues


def test_load_glue_rejects_unknown_extension():
    from gluebind.system.inputs import load_glue

    with pytest.raises(ValueError, match=".sdf or .mol2"):
        load_glue("glue.pdb")


def test_validate_waters_resnames_accepts_water_names():
    from gluebind.system.inputs import validate_waters_resnames

    validate_waters_resnames(["WAT"])
    validate_waters_resnames(["HOH", "WAT"])  # mixed common conventions: fine
    validate_waters_resnames(["hoh"])  # case-insensitive


def test_validate_waters_resnames_rejects_non_water_and_empty():
    from gluebind.system.inputs import validate_waters_resnames

    with pytest.raises(ValueError, match="only crystal-water"):
        validate_waters_resnames(["WAT", "ALA"])  # a protein residue slipped in
    with pytest.raises(ValueError, match="only crystal-water"):
        validate_waters_resnames(["NA"])  # an ion belongs in its own input
    with pytest.raises(ValueError, match="no residues"):
        validate_waters_resnames([])


def test_compute_layout_single_chain():
    # assembly order: glue (MOL) first, then receptor, then target
    layout = compute_layout(1, 1, has_glue=True)
    assert layout.glue == 0
    assert layout.receptor == [1]
    assert layout.target == [2]
    assert layout.n_molecules == 3


def test_compute_layout_multichain_target():
    # a chain-split target (e.g. BRD4 tandem bromodomains -> 2 molecules)
    layout = compute_layout(2, 1, has_glue=True)
    assert layout.glue == 0
    assert layout.receptor == [1]
    assert layout.target == [2, 3]


def test_compute_layout_no_glue():
    layout = compute_layout(1, 1, has_glue=False)
    assert layout.glue is None
    assert layout.n_molecules == 2


def test_compute_layout_requires_molecules():
    with pytest.raises(ValueError):
        compute_layout(0, 1, has_glue=True)


def test_prepared_system_roundtrip(tmp_path):
    prepared = PreparedSystem(
        replicates={
            n: PreparedReplicate(
                complex_prm7=f"run_{n}/complex_equil.prm7",
                complex_rst7=f"run_{n}/complex_equil.rst7",
                complex_trajectory=f"run_{n}/complex_equil.dcd",
                target_bulk_prm7=f"run_{n}/target_bulk.prm7",
                target_bulk_rst7=f"run_{n}/target_bulk.rst7",
                receptor_bulk_prm7=f"run_{n}/receptor_bulk.prm7",
                receptor_bulk_rst7=f"run_{n}/receptor_bulk.rst7",
                complex_solute_atoms=100,
                target_bulk_solute_atoms=40,
                receptor_bulk_solute_atoms=60,
                glue_assign_to="receptor",
                target_molecules=[0],
                receptor_molecules=[1],
                glue_molecule=2,
            )
            for n in (1, 2)
        }
    )
    prepared.dump(tmp_path)
    loaded = PreparedSystem.load(tmp_path)
    assert loaded == prepared
    # JSON object keys are strings; they must come back as the int replicate index
    assert sorted(loaded.replicates) == [1, 2]
    assert loaded.for_replicate(2).complex_rst7 == "run_2/complex_equil.rst7"


@pytest.mark.parametrize("schema_version", [None, 0, 2])
def test_prepared_system_requires_explicit_current_schema(tmp_path, schema_version):
    prepared = PreparedSystem(
        replicates={
            1: PreparedReplicate(
                complex_prm7="complex.prm7",
                complex_rst7="complex.rst7",
                target_bulk_prm7="target_bulk.prm7",
                target_bulk_rst7="target_bulk.rst7",
                receptor_bulk_prm7="receptor_bulk.prm7",
                receptor_bulk_rst7="receptor_bulk.rst7",
                complex_solute_atoms=100,
                target_bulk_solute_atoms=40,
                receptor_bulk_solute_atoms=60,
                target_molecules=[0],
                receptor_molecules=[1],
            )
        }
    )
    path = prepared.dump(tmp_path)
    data = json.loads(path.read_text())
    if schema_version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = schema_version
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="requires v1"):
        PreparedSystem.load(tmp_path)


def test_bulk_build_spec_roundtrip_and_command(tmp_path):
    spec = BulkBuildSpec(
        complex_prm7="complex.prm7",
        complex_rst7="complex.rst7",
        molecule_indices=[1, 2],
        prep=PrepConfig(),
        output_dir="target_bulk",
    )
    path = spec.dump(tmp_path / BULK_BUILD_SPEC_FILENAME)
    assert BulkBuildSpec.load(path) == spec
    command = bulk_build_launch_command()
    assert command[:2] == ["python", "-c"]
    assert "run_bulk_build" in command[2]


def test_run_bulk_build_extracts_and_solvates_component(tmp_path, monkeypatch):
    """Exercise the BSS worker contract with a tiny in-memory BSS double."""
    from gluebind.simulation import bulk_build

    class Molecules:
        """Mirrors BSS: a sum of molecules exposes no nAtoms() of its own."""

        def __init__(self, indices):
            self.indices = indices

        def __add__(self, other):
            return Molecules(self.indices + other.indices)

        def getAxisAlignedBoundingBox(self):
            return ([0, 0, 0], [2, 3, 1])

        def toSystem(self):
            return self

    class Molecule(Molecules):
        def nAtoms(self):
            return 10 * len(self.indices)

    class System:
        def __getitem__(self, index):
            return Molecule([index])

    saved = []
    solvent = []
    fake_bss = types.SimpleNamespace(
        IO=types.SimpleNamespace(
            readMolecules=lambda files: System(),
            saveMolecules=lambda prefix, system, formats: saved.append(
                (prefix, system, formats)
            ),
        ),
        Units=types.SimpleNamespace(Length=types.SimpleNamespace(angstrom=1)),
        Box=types.SimpleNamespace(
            # Both halves, as the real one returns them: a stub that gave only
            # the lengths is what let the dropped angles through unnoticed.
            generateBoxParameters=lambda box_type, edge: (
                [edge],
                [109.47, 70.53, 70.53],
            )
        ),
        Solvent=types.SimpleNamespace(
            solvate=lambda model, **kwargs: (
                solvent.append((model, kwargs)) or "solvated"
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "BioSimSpace", fake_bss)
    spec = BulkBuildSpec(
        complex_prm7="complex.prm7",
        complex_rst7="complex.rst7",
        molecule_indices=[1, 2],
        prep=PrepConfig(bulk_box_padding_angstrom=2),
        output_dir=str(tmp_path / "bulk"),
    )
    spec.dump(tmp_path / BULK_BUILD_SPEC_FILENAME)
    bulk_build.run_bulk_build(tmp_path)
    assert solvent[0][1]["molecule"].indices == [1, 2]
    assert solvent[0][1]["box"] == [7]
    # The box_type's angles reach the solvation, so a truncatedOctahedron is
    # not silently built as a cube.
    assert solvent[0][1]["angles"] == [109.47, 70.53, 70.53]
    assert saved[0][0] == str(tmp_path / "bulk" / "solvated")
    result = BulkBuildResult.load(tmp_path / "result.json")
    assert result.solvated_prm7.endswith("bulk/solvated.prm7")
    # recorded before solvation, so it counts the extracted component alone
    assert result.solute_atoms == 20


def test_run_bulk_build_rejects_empty_component_list(tmp_path, monkeypatch):
    from gluebind.simulation import bulk_build

    monkeypatch.setitem(sys.modules, "BioSimSpace", types.SimpleNamespace())
    BulkBuildSpec(
        complex_prm7="complex.prm7",
        complex_rst7="complex.rst7",
        molecule_indices=[],
        prep=PrepConfig(),
        output_dir=str(tmp_path / "bulk"),
    ).dump(tmp_path / BULK_BUILD_SPEC_FILENAME)
    with pytest.raises(ValueError, match="at least one molecule"):
        bulk_build.run_bulk_build(tmp_path)


def test_run_prep_stage_writes_final_frame_and_trajectory(tmp_path, monkeypatch):
    """The worker can be tested as orchestration without an OpenMM run."""
    from gluebind.simulation import prep_stage

    class Process:
        def __init__(self, system, protocol, platform):
            self.system = system
            self.protocol = protocol
            self.platform = platform

        def start(self):
            pass

        def wait(self):
            pass

        def isError(self):
            return False

        def getSystem(self):
            return "final-system"

        def getTrajectory(self):
            return types.SimpleNamespace(
                getTrajectory=lambda format: types.SimpleNamespace(
                    save=lambda path: pathlib.Path(path).touch()
                )
            )

    saved = []
    fake_bss = types.SimpleNamespace(
        IO=types.SimpleNamespace(
            readMolecules=lambda files: "input-system",
            saveMolecules=lambda prefix, system, formats: saved.append(
                (prefix, system, formats)
            ),
        ),
        Process=types.SimpleNamespace(OpenMM=Process),
    )
    monkeypatch.setitem(sys.modules, "BioSimSpace", fake_bss)
    monkeypatch.setattr(prep_stage, "build_protocol", lambda **kwargs: "protocol")
    # BioSimSpace is mocked, so no real structure is written to re-image; record
    # that the stage asks for it on the files it just saved.
    imaged = []
    monkeypatch.setattr(
        "gluebind.system.imaging.make_solute_whole",
        lambda prm7, rst7: bool(imaged.append((prm7, rst7))),
    )
    PrepStageSpec(
        stage="nvt",
        kind="equilibration",
        input_prm7="input.prm7",
        input_rst7="input.rst7",
    ).dump(tmp_path / PREP_STAGE_SPEC_FILENAME)

    prep_stage.run_prep_stage(tmp_path)

    assert saved == [(str(tmp_path / "output"), "final-system", ["prm7", "rst7"])]
    assert imaged == [(f"{tmp_path / 'output'}.prm7", f"{tmp_path / 'output'}.rst7")]
    result = json.loads((tmp_path / PREP_STAGE_RESULT_FILENAME).read_text())
    assert result["trajectory"] == str(tmp_path / "output.dcd")


def test_run_prep_stage_includes_worker_logs_in_error(tmp_path, monkeypatch):
    from gluebind.simulation import prep_stage

    class FailedProcess:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def wait(self):
            pass

        def isError(self):
            return True

        def getStdout(self):
            return ["standard output"]

        def getStderr(self):
            return ["detailed error"]

    fake_bss = types.SimpleNamespace(
        IO=types.SimpleNamespace(readMolecules=lambda files: "input-system"),
        Process=types.SimpleNamespace(OpenMM=FailedProcess),
    )
    monkeypatch.setitem(sys.modules, "BioSimSpace", fake_bss)
    monkeypatch.setattr(prep_stage, "build_protocol", lambda **kwargs: "protocol")
    PrepStageSpec(
        stage="bad-stage",
        kind="minimisation",
        input_prm7="input.prm7",
        input_rst7="input.rst7",
    ).dump(tmp_path / PREP_STAGE_SPEC_FILENAME)

    with pytest.raises(RuntimeError, match="detailed error"):
        prep_stage.run_prep_stage(tmp_path)


def test_bulk_build_resume_reuses_manifest_without_backend_submission(
    tmp_path, monkeypatch
):
    import gluebind.system.prep as prep

    out_dir = tmp_path / "target_bulk"
    build_dir = out_dir / "build"
    prm7 = out_dir / "solvated.prm7"
    rst7 = out_dir / "solvated.rst7"
    prm7.parent.mkdir(parents=True)
    prm7.touch()
    rst7.touch()
    BulkBuildResult(
        solvated_prm7=str(prm7), solvated_rst7=str(rst7), solute_atoms=1663
    ).dump(build_dir / "result.json")
    calls = []

    def fake_equil(prm, rst, plan, work, backend, **kwargs):
        calls.append((prm, rst, kwargs["handle_label_prefix"]))
        return "final.prm7", "final.rst7", None

    monkeypatch.setattr(prep, "run_equilibration_stages", fake_equil)

    class NoSubmitBackend(Backend):
        def submit(self, spec):
            raise AssertionError("bulk build should have been reused")

        def poll(self, handles):
            return {}

        def cancel(self, handle):
            pass

    result = prep._build_and_equilibrate_bulk(
        component="target",
        complex_prm7="complex.prm7",
        complex_rst7="complex.rst7",
        indices=[1],
        prep_config=PrepConfig(),
        out_dir=out_dir,
        backend=NoSubmitBackend(),
        platform="CUDA",
        poll_interval=1.0,
    )

    # the pre-solvation atom count comes back with the equilibrated topology,
    # so the manifest can record what a stripped trajectory would keep
    assert result == ("final.prm7", "final.rst7", 1663)
    assert calls == [(str(prm7), str(rst7), "target_bulk_")]


# ---- the production trajectory --------------------------------------------


def test_solute_topology_path_sits_beside_its_source():
    from gluebind.system.topology import solute_topology_path

    assert solute_topology_path("/run/04_production/output.prm7") == pathlib.Path(
        "/run/04_production/output_solute.prm7"
    )


def test_write_solute_topology_keeps_the_leading_atoms_in_order(tmp_path, data_dir):
    # The stripped topology must hold the same atoms, in the same order, as the
    # prefix a stripped trajectory writes - otherwise the pair loads happily and
    # shows nonsense.
    parmed = pytest.importorskip("parmed")
    from gluebind.system.topology import write_solute_topology

    source = tmp_path / "output.prm7"
    shutil.copyfile(data_dir / "1fap" / "receptor.prm7", source)
    full = parmed.load_file(str(source))

    output = write_solute_topology(source, 100)

    assert output == tmp_path / "output_solute.prm7"
    stripped = parmed.load_file(str(output))
    assert len(stripped.atoms) == 100
    assert [a.name for a in stripped.atoms] == [a.name for a in full.atoms[:100]]
    assert [a.residue.name for a in stripped.atoms] == [
        a.residue.name for a in full.atoms[:100]
    ]


def test_write_solute_topology_keeps_the_periodic_box(tmp_path, data_dir):
    # The separation CV and the equilibrium-separation estimate are periodic, so
    # a stripped topology that lost its box would quietly give wrong distances.
    parmed = pytest.importorskip("parmed")
    from gluebind.system.topology import write_solute_topology

    box = [40.0, 41.0, 42.0, 109.471219, 109.471219, 109.471219]  # truncated oct.
    source = tmp_path / "output.prm7"
    boxed = parmed.load_file(str(data_dir / "1fap" / "receptor.prm7"))
    boxed.box = box
    boxed.save(str(source), overwrite=True, format="amber")

    output = write_solute_topology(source, 100)

    assert parmed.load_file(str(output)).box == pytest.approx(box, abs=1e-4)


def test_write_solute_topology_rejects_a_count_that_does_not_fit(tmp_path, data_dir):
    parmed = pytest.importorskip("parmed")
    from gluebind.system.topology import write_solute_topology

    source = tmp_path / "output.prm7"
    shutil.copyfile(data_dir / "1fap" / "receptor.prm7", source)
    n_atoms = len(parmed.load_file(str(source)).atoms)
    with pytest.raises(ValueError, match="cannot keep the first"):
        write_solute_topology(source, n_atoms + 1)


def test_prepare_asks_for_stripped_topologies_only_when_stripping(
    tmp_path, monkeypatch
):
    # The stripped topology is what makes a stripped trajectory readable, so it
    # is requested from whichever job writes the topology it mirrors: the
    # production stage for the complex, the last bulk equilibration stage for
    # each bulk. Under "windows" the production trajectory stays whole, but its
    # stripped topology is still needed - by the window trajectories.
    for strip, expected in (("none", None), ("windows", 3390), ("all", 3390)):
        config = _prep_config(strip_solvent=strip)
        _prepared, calls, _work_dir = _prepare_with_mocked_jobs(
            tmp_path / strip, monkeypatch, config
        )
        assert calls["production_solute_atoms"] == [expected]
        assert calls["bulk_strip"] == [strip != "none", strip != "none"]


def test_only_strip_all_strips_the_production_trajectory(tmp_path, monkeypatch):
    # "windows" keeps the production trajectory whole - restraint resolution and
    # MM/GBSA read it - while still asking for the stripped topology, which the
    # window trajectories need. Only "all" strips this one too, and then the
    # manifest points every reader at the matching topology.
    for strip, stripped in (("none", False), ("windows", False), ("all", True)):
        config = _prep_config(strip_solvent=strip)
        prepared, calls, _work_dir = _prepare_with_mocked_jobs(
            tmp_path / strip, monkeypatch, config
        )
        assert calls["production_strip_trajectory"] == [stripped]

        one = prepared.for_replicate(1)
        if stripped:
            assert one.trajectory_topology.endswith("output_solute.prm7")
        else:
            assert one.trajectory_topology == one.complex_prm7


def test_prepare_records_the_pre_solvation_atom_counts(tmp_path, monkeypatch):
    # Solvation only appends, so these counts define the leading atoms of each
    # topology that a stripped trajectory keeps. Recorded where they are known
    # rather than re-derived later from residue names, which would guess wrong
    # about crystal waters and about how the ions happen to be named.
    config = _prep_config()
    prepared, _calls, _work_dir = _prepare_with_mocked_jobs(
        tmp_path, monkeypatch, config
    )

    one = prepared.for_replicate(1)
    assert one.complex_solute_atoms == 3390  # from the system build
    assert one.target_bulk_solute_atoms == 40  # from each bulk build
    assert one.receptor_bulk_solute_atoms == 60


def test_production_frame_count_divides_the_run_by_the_write_interval():
    from gluebind.system.prep import production_frame_count

    # 5 ns at 4 fs is 1,250,000 steps; one frame per 25,000 steps is 100 ps
    assert production_frame_count(5.0, 4.0, 25000) == 50
    assert production_frame_count(5.0, 4.0, 2500) == 500
    assert production_frame_count(0.1, 4.0, 25000) == 1  # the integration fixture


class _RunsProductionBackend(Backend):
    """Stands in for the production worker: writes the outputs it would leave."""

    def __init__(self):
        self.submitted = []

    def submit(self, spec):
        self.submitted.append(spec)
        out = pathlib.Path(spec.work_dir) / "output"
        out.with_suffix(".prm7").touch()
        out.with_suffix(".rst7").touch()
        # The real worker always writes a trajectory, and the caller now
        # requires one rather than trusting the scheduler's verdict.
        out.with_suffix(".dcd").touch()
        return "job-1"

    def poll(self, handles):
        return dict.fromkeys(handles, JobState.FINISHED)

    def cancel(self, handle):
        pass


def _run_production(tmp_path, config, monkeypatch, runtime_ns=5.0, backend=None):
    import gluebind.system.prep as prep

    # resolving always-on restraints would read the real topologies (MDAnalysis)
    monkeypatch.setattr(prep, "_resolve_always_on_for_production", lambda *a: [])
    backend = backend if backend is not None else _RunsProductionBackend()
    out_dir = tmp_path / "production"
    prep._run_production_stage(
        config,
        "in.prm7",
        "in.rst7",
        {"runtime_ns": runtime_ns, "temperature_end_K": 300.0},
        out_dir,
        backend,
        platform="CUDA",
        poll_interval=0.0,
    )
    return json.loads((out_dir / "production.json").read_text())


def test_production_failure_is_decided_from_artifacts_not_the_scheduler(
    tmp_path, monkeypatch
):
    # A job can exit cleanly without writing its outputs. This trajectory is
    # what every anchor and window grid is derived from, so trusting the
    # scheduler here would carry the gap into the whole calculation.
    class _ExitsCleanlyWritingNothing(_RunsProductionBackend):
        def submit(self, spec):
            self.submitted.append(spec)
            return "job-1"

    config = _prep_config()
    with pytest.raises(RuntimeError, match="did not write"):
        _run_production(
            tmp_path, config, monkeypatch, backend=_ExitsCleanlyWritingNothing()
        )


def test_production_trajectory_interval_is_configurable(tmp_path, monkeypatch):
    # The production trajectory is always written; this controls how finely.
    config = _prep_config(production_trajectory_interval_steps=12500)
    spec = _run_production(tmp_path, config, monkeypatch)
    assert spec["trajectory_interval_steps"] == 12500


def test_production_trajectory_warns_when_too_few_frames(tmp_path, monkeypatch):
    # Restraint resolution reads this trajectory for the anchors, the RMSF
    # reports and the Boresch distributions, so a coarse interval is a science
    # problem, not just a smaller file.
    config = _prep_config(production_trajectory_interval_steps=25000)
    with pytest.warns(UserWarning, match="only 20 frame"):
        _run_production(tmp_path / "sparse", config, monkeypatch, runtime_ns=2.0)


def test_production_trajectory_is_quiet_with_enough_frames(
    tmp_path, monkeypatch, recwarn
):
    config = _prep_config(production_trajectory_interval_steps=25000)
    # 10 ns at one frame per 100 ps is exactly the 100-frame threshold
    _run_production(tmp_path / "dense", config, monkeypatch, runtime_ns=10.0)
    assert not [w for w in recwarn if "production equilibration" in str(w.message)]


# ---- prepare(): what is shared and what fans out ---------------------------


class _NoSubmitBackend(Backend):
    """Every job prepare() would submit is mocked out, so submitting is a bug."""

    def submit(self, spec):
        raise AssertionError(f"unexpected job submission: {spec.name}")

    def poll(self, handles):
        return {}

    def cancel(self, handle):
        pass


def _prepare_with_mocked_jobs(tmp_path, monkeypatch, config):
    """Run ``prepare()`` with every MD job replaced, recording where each ran.

    The system build is pre-written so it is reused rather than submitted; the
    shared equilibration stages, the production stage and the bulk builds are
    stubbed. What is left under test is the loop itself: which of them run once
    and which run per replicate, and the directories and handle labels they get.
    """
    import gluebind.system.prep as prep
    from gluebind.simulation.system_build import SYSTEM_BUILD_RESULT_FILENAME
    from gluebind.system.prep import SolvatedSystem

    work_dir = tmp_path / "prep"
    SolvatedSystem(
        solvated_prm7="solvated.prm7",
        solvated_rst7="solvated.rst7",
        solute_atoms=3390,
        glue_assign_to="receptor",
        target_molecules=[0],
        receptor_molecules=[1],
        glue_molecule=2,
    ).dump(work_dir / "build" / SYSTEM_BUILD_RESULT_FILENAME)

    calls: dict[str, list] = {
        "shared": [],
        "production": [],
        "production_solute_atoms": [],
        "production_strip_trajectory": [],
        "shared_temperatures": [],
        "bulk": [],
        "bulk_strip": [],
        "bulk_temperature": [],
        "production_temperature": [],
    }

    def fake_equil(prm, rst, plan, work, backend, **kwargs):
        calls["shared"].append((pathlib.Path(work), [s["stage"] for s in plan]))
        calls["shared_temperatures"].append(
            [s.get("temperature_start_K") for s in plan if "temperature_start_K" in s]
        )
        return "npt.prm7", "npt.rst7", None

    def fake_production(config, prm, rst, stage, out_dir, backend, **kwargs):
        out_dir = pathlib.Path(out_dir)
        calls["production"].append((out_dir, kwargs["handle_label"]))
        calls["production_temperature"].append(stage["temperature_end_K"])
        calls["production_solute_atoms"].append(kwargs.get("solute_atoms"))
        calls["production_strip_trajectory"].append(
            kwargs.get("strip_trajectory", False)
        )
        return (
            str(out_dir / "output.prm7"),
            str(out_dir / "output.rst7"),
            str(out_dir / "output.dcd"),
        )

    def fake_bulk(*, component, out_dir, label_prefix, **kwargs):
        out_dir = pathlib.Path(out_dir)
        calls["bulk"].append((component, out_dir, label_prefix))
        calls["bulk_strip"].append(kwargs.get("strip_solvent", False))
        calls["bulk_temperature"].append(kwargs.get("temperature_K"))
        return (
            str(out_dir / "solvated.prm7"),
            str(out_dir / "solvated.rst7"),
            40 if component == "target" else 60,
        )

    monkeypatch.setattr(prep, "run_equilibration_stages", fake_equil)
    monkeypatch.setattr(prep, "_run_production_stage", fake_production)
    monkeypatch.setattr(prep, "_build_and_equilibrate_bulk", fake_bulk)

    prepared = prep.prepare(
        config, work_dir, _NoSubmitBackend(), platform="CUDA", poll_interval=0.0
    )
    return prepared, calls, work_dir


def _prep_config(**sampling):
    from gluebind.config.calculation import CalculationConfig

    cfg = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
                "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
                "glue": {"sdf": "g.sdf", "assign_to": "receptor"},
            }
        }
    )
    for field, value in sampling.items():
        setattr(cfg.sampling, field, value)
    return cfg


def test_prepare_fans_out_production_and_bulk_per_replicate(tmp_path, monkeypatch):
    # ensemble_from="equilibration": minimisation, heating and NPT stay shared -
    # the replicates diverge at production, each with its own bulk pair.
    config = _prep_config(ensemble_size=2, ensemble_from="equilibration")
    prepared, calls, work_dir = _prepare_with_mocked_jobs(tmp_path, monkeypatch, config)

    # the three BioSimSpace stages ran once, from the single built system
    assert calls["shared"] == [
        (work_dir / "equilibration", ["minimisation", "nvt_heat", "npt"])
    ]
    # production ran once per replicate, from that shared NPT state
    assert calls["production"] == [
        (
            work_dir / "run_01" / prep_module.COMPLEX_PRODUCTION_DIR,
            "run_01_complex_production",
        ),
        (
            work_dir / "run_02" / prep_module.COMPLEX_PRODUCTION_DIR,
            "run_02_complex_production",
        ),
    ]
    # as did both bulk extractions, from that replicate's own complex
    assert calls["bulk"] == [
        ("target", work_dir / "run_01" / "target_bulk", "run_01_"),
        ("receptor", work_dir / "run_01" / "receptor_bulk", "run_01_"),
        ("target", work_dir / "run_02" / "target_bulk", "run_02_"),
        ("receptor", work_dir / "run_02" / "receptor_bulk", "run_02_"),
    ]

    # the manifest lists both, each pointing into its own directory
    assert sorted(prepared.replicates) == [1, 2]
    second = prepared.for_replicate(2)
    assert "run_02" in second.complex_rst7 and "run_02" in second.target_bulk_prm7
    assert second.glue_assign_to == "receptor"  # shared layout carried through
    assert PreparedSystem.load(work_dir) == prepared


def test_prepare_shares_one_equilibration_outside_ensemble_mode(tmp_path, monkeypatch):
    # The default mode fans out only the windows, so prep stays single whatever
    # ensemble_size says - one directory layout serves both modes.
    config = _prep_config(ensemble_size=3)
    prepared, calls, work_dir = _prepare_with_mocked_jobs(tmp_path, monkeypatch, config)

    assert len(calls["production"]) == 1
    assert calls["production"][0][1] == "run_01_complex_production"
    assert [component for component, _dir, _label in calls["bulk"]] == [
        "target",
        "receptor",
    ]
    assert sorted(prepared.replicates) == [1]


# ---- equilibration staging (per-stage jobs) --------------------------------


def test_equilibration_runs_at_the_configured_production_temperature():
    # The heating ramp climbs to it, and NPT and the production run hold it, so
    # the structure is equilibrated at the temperature its windows are sampled
    # and its PMFs integrated at. Every stage used to be pinned to 300 K no
    # matter what sampling.temperature_K said.
    plan = equilibration_stage_plan(PrepConfig(), 310.0)
    by = {s["stage"]: s for s in plan}

    assert by["nvt_heat"]["temperature_end_K"] == 310.0
    for stage in ("npt", "equilibration"):
        assert by[stage]["temperature_start_K"] == 310.0
        assert by[stage]["temperature_end_K"] == 310.0
    assert by["nvt_heat"]["temperature_start_K"] == 10.0  # the ramp still starts cold


def test_prepare_equilibrates_at_the_configured_temperature(tmp_path, monkeypatch):
    # ...and the whole of prep asks for it: the complex production run and both
    # bulk references, not just the plan in isolation.
    config = _prep_config(temperature_K=310.0)
    _prepared, calls, _work_dir = _prepare_with_mocked_jobs(
        tmp_path, monkeypatch, config
    )

    # heating starts cold, NPT starts at the production temperature
    # (minimisation carries no temperature at all)
    assert calls["shared_temperatures"] == [[10.0, 310.0]]
    assert calls["production_temperature"] == [310.0]
    assert calls["bulk_temperature"] == [310.0, 310.0]


def test_equilibration_stage_plan_structure():
    plan = equilibration_stage_plan(PrepConfig())
    stages = [s["stage"] for s in plan]
    # four stages, in order; the old intermediate restrained-NVT stage is gone
    assert stages == ["minimisation", "nvt_heat", "npt", "equilibration"]
    assert "nvt" not in stages

    by = {s["stage"]: s for s in plan}
    assert by["minimisation"]["kind"] == "minimisation"
    assert all(
        by[s]["kind"] == "equilibration" for s in ["nvt_heat", "npt", "equilibration"]
    )
    # NVT heating: ramp 10 K -> production T, backbone-restrained, no barostat
    assert by["nvt_heat"]["temperature_start_K"] == 10.0
    assert by["nvt_heat"]["restraint"] == "backbone"
    assert by["nvt_heat"]["pressure"] is False
    # NPT: barostat on, backbone-restrained
    assert by["npt"]["pressure"] is True
    assert by["npt"]["restraint"] == "backbone"
    # production: unrestrained NVT
    assert by["equilibration"]["pressure"] is False
    assert by["equilibration"]["restraint"] == "none"


def test_prep_stage_spec_roundtrip(tmp_path):
    spec = PrepStageSpec(
        stage="npt",
        kind="equilibration",
        input_prm7="in.prm7",
        input_rst7="in.rst7",
        runtime_ns=0.4,
        temperature_start_K=300.0,
        temperature_end_K=300.0,
        pressure=True,
        restraint="backbone",
    )
    path = spec.dump(tmp_path / PREP_STAGE_SPEC_FILENAME)
    assert PrepStageSpec.load(path) == spec


def test_prep_stage_launch_command():
    cmd = prep_stage_launch_command()
    assert cmd[:2] == ["python", "-c"]
    assert "run_prep_stage" in cmd[2]


class _FakeStageBackend(Backend):
    """Simulates each prep stage without BioSimSpace: writes the output structures
    the next stage (and the orchestrator) expect, then reports the job finished."""

    def __init__(self):
        self.submitted: list[PrepStageSpec] = []
        self._counter = 0

    def submit(self, spec):
        wd = pathlib.Path(spec.work_dir)
        stage_spec = PrepStageSpec.load(wd / PREP_STAGE_SPEC_FILENAME)
        self.submitted.append(stage_spec)
        prefix = wd / stage_spec.output_prefix
        prefix.with_suffix(".prm7").write_text("prm7")
        prefix.with_suffix(".rst7").write_text("rst7")
        if stage_spec.kind == "equilibration":
            prefix.with_suffix(".dcd").write_text("dcd")
        self._counter += 1
        return f"fake-{self._counter}"

    def poll(self, handles):
        return dict.fromkeys(handles, JobState.FINISHED)

    def cancel(self, handle):  # pragma: no cover - not exercised
        pass


def test_run_equilibration_stages_chains_outputs(tmp_path):
    backend = _FakeStageBackend()
    plan = equilibration_stage_plan(PrepConfig())
    (tmp_path / "solvated.prm7").write_text("s")
    (tmp_path / "solvated.rst7").write_text("s")

    final_prm7, final_rst7, traj = run_equilibration_stages(
        tmp_path / "solvated.prm7",
        tmp_path / "solvated.rst7",
        plan,
        tmp_path / "equilibration",
        backend,
        platform="CPU",
        poll_interval=0.0,
    )

    # one job per stage, in order, each in its own numbered subdir
    assert [s.stage for s in backend.submitted] == [
        "minimisation",
        "nvt_heat",
        "npt",
        "equilibration",
    ]
    subdirs = sorted(p.name for p in (tmp_path / "equilibration").iterdir())
    assert subdirs == ["01_minimisation", "02_nvt_heat", "03_npt", "04_equilibration"]

    # each stage's input is the previous stage's output (dependency chain)
    assert backend.submitted[0].input_prm7.endswith("solvated.prm7")
    assert backend.submitted[1].input_prm7.endswith("01_minimisation/output.prm7")
    assert backend.submitted[2].input_prm7.endswith("02_nvt_heat/output.prm7")
    assert backend.submitted[3].input_prm7.endswith("03_npt/output.prm7")

    # final structures come from the last stage; trajectory from the production run
    assert final_prm7.endswith("04_equilibration/output.prm7")
    assert final_rst7.endswith("04_equilibration/output.rst7")
    assert traj is not None and traj.endswith("04_equilibration/output.dcd")


def test_run_equilibration_stages_skips_completed(tmp_path):
    backend = _FakeStageBackend()
    plan = equilibration_stage_plan(PrepConfig())
    (tmp_path / "solvated.prm7").write_text("s")
    (tmp_path / "solvated.rst7").write_text("s")
    # pre-create stage 1 (minimisation) output as if a previous run finished it
    stage1 = tmp_path / "equilibration" / "01_minimisation"
    stage1.mkdir(parents=True)
    (stage1 / "output.prm7").write_text("done")
    (stage1 / "output.rst7").write_text("done")

    final_prm7, _, _ = run_equilibration_stages(
        tmp_path / "solvated.prm7",
        tmp_path / "solvated.rst7",
        plan,
        tmp_path / "equilibration",
        backend,
        platform="CPU",
        poll_interval=0.0,
    )

    # minimisation was skipped (resume); only the remaining stages submitted
    assert [s.stage for s in backend.submitted] == ["nvt_heat", "npt", "equilibration"]
    # and the next stage's input chains from the pre-existing stage-1 output
    assert backend.submitted[0].input_prm7.endswith("01_minimisation/output.prm7")
    assert final_prm7.endswith("04_equilibration/output.prm7")
