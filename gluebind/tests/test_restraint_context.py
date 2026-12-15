"""Tests for durable compute-node restraint-resolution artifacts."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from gluebind.backend import LocalBackend
from gluebind.config import CalculationConfig
from gluebind.restraint_context import (
    RESTRAINT_CONTEXT_FILENAME,
    ResolvedRestraintContext,
    context_from_data,
    context_to_data,
    prepared_hash,
)
from gluebind.runners import Calculation
from gluebind.simulation.restraint_resolution import (
    RESTRAINT_RESOLUTION_RESULT_FILENAME,
    RESTRAINT_RESOLUTION_SPEC_FILENAME,
    RestraintResolutionSpec,
    run_restraint_resolution,
)
from gluebind.spec_builder import AlwaysOn, BulkTarget, RestraintContext
from gluebind.system.prep import PreparedReplicate, PreparedSystem


def _prepared(tmp_path: Path) -> PreparedSystem:
    prepared = PreparedSystem(
        replicates={
            1: PreparedReplicate(
                complex_prm7="complex.prm7",
                complex_rst7="complex.rst7",
                complex_trajectory="complex.dcd",
                target_bulk_prm7="target.prm7",
                target_bulk_rst7="target.rst7",
                receptor_bulk_prm7="receptor.prm7",
                receptor_bulk_rst7="receptor.rst7",
                complex_solute_atoms=100,
                target_bulk_solute_atoms=40,
                receptor_bulk_solute_atoms=60,
                target_molecules=[0],
                receptor_molecules=[1],
            )
        }
    )
    prepared.dump(tmp_path / "prep")
    return prepared


def _prepared_replicates(tmp_path: Path, replicates=(1, 2)) -> PreparedSystem:
    """A manifest whose replicates equilibrated into their own directories."""
    prepared = PreparedSystem(
        replicates={
            replicate: PreparedReplicate(
                complex_prm7="complex.prm7",
                complex_rst7=f"run_{replicate:02d}/complex.rst7",
                complex_trajectory=f"run_{replicate:02d}/complex.dcd",
                target_bulk_prm7="target.prm7",
                target_bulk_rst7=f"run_{replicate:02d}/target.rst7",
                receptor_bulk_prm7="receptor.prm7",
                receptor_bulk_rst7=f"run_{replicate:02d}/receptor.rst7",
                complex_solute_atoms=100,
                target_bulk_solute_atoms=40,
                receptor_bulk_solute_atoms=60,
                target_molecules=[0],
                receptor_molecules=[1],
            )
            for replicate in replicates
        }
    )
    prepared.dump(tmp_path / "prep")
    return prepared


def _context(coordinates: str = "complex.rst7") -> RestraintContext:
    always = AlwaysOn("always", [7, 8], 100.0)
    return RestraintContext(
        complex_topology="complex.prm7",
        complex_coordinates=coordinates,
        rec_group=[1, 2],
        lig_group=[3, 4],
        anchors={"b": 10, "c": 11, "B": 12, "C": 13},
        rmsd_order=["receptor"],
        rmsd_atoms_bound={"receptor": [1, 2]},
        smd_hold={"receptor": [1, 2, 3]},
        rmsd_bulk={
            "receptor": BulkTarget(
                "receptor.prm7",
                "receptor.rst7",
                [1, 2],
                to_complex=[20, 21, 22, 23],
                held=[("held", [3])],
                always_on=[always],
                solute_atoms=1663,
            )
        },
        always_on=[always],
        complex_solute_atoms=3390,
    )


def test_context_round_trip_preserves_nested_restraints():
    context = _context()
    assert context_from_data(context_to_data(context)) == context


def test_the_round_trip_fixture_leaves_no_field_at_its_default():
    """The round trip is only a test of the fields the fixture populates.

    ``context_to_data`` is ``dataclasses.asdict``, so it writes every field,
    while ``context_from_data`` names them one by one. A field added to the
    dataclass but not to the loader is written and silently dropped - and the
    round trip above passes anyway if the fixture left it at its default, since
    the default survives the drop. That is how ``complex_solute_atoms`` was
    lost, which quietly disabled ``strip_solvent`` for every window, and then
    how ``BulkTarget.solute_atoms`` was lost after it, which sent bulk windows
    the complex's count instead of their own.

    Requiring the fixture to set every field is what makes the round trip
    meaningful: a new field fails here until it is populated, and then fails
    the round trip until the loader reads it. Nested dataclasses are checked
    too - the second bug lived in one.
    """
    context = _context()
    defaults = RestraintContext(
        complex_topology="",
        complex_coordinates="",
        rec_group=[],
        lig_group=[],
        anchors={},
        rmsd_order=[],
        rmsd_atoms_bound={},
        rmsd_bulk={},
    )
    at_default = [
        field.name
        for field in dataclasses.fields(context)
        if getattr(context, field.name) == getattr(defaults, field.name)
    ]
    bulk_defaults = BulkTarget("", "", [], to_complex=[])
    at_default += [
        f"rmsd_bulk[{name!r}].{field.name}"
        for name, bulk in context.rmsd_bulk.items()
        for field in dataclasses.fields(bulk)
        if getattr(bulk, field.name) == getattr(bulk_defaults, field.name)
    ]
    assert not at_default, (
        f"fields left at their default in _context(): {at_default}. Populate "
        "them, so the round-trip test actually exercises them."
    )


def test_resolution_worker_persists_context_and_centres(tmp_path, monkeypatch):
    prepared = _prepared(tmp_path)
    context = _context()
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    import gluebind.simulation.restraint_resolution as resolution
    import gluebind.spec_builder as spec_builder
    import gluebind.stage_centres as stage_centres

    monkeypatch.setattr(
        spec_builder, "build_restraint_context", lambda *a, **k: context
    )
    monkeypatch.setattr(
        stage_centres,
        "compute_stage_centres",
        lambda *a, **k: {"thetaA": [1.0], "separation": [1.5]},
    )
    report_calls = []
    monkeypatch.setattr(
        resolution,
        "write_rmsf_report",
        lambda *a, **k: report_calls.append((a, k)) or {},
    )
    replicate_dir = tmp_path / "prep" / "run_01"
    work_dir = replicate_dir / "restraint_resolution"
    output = replicate_dir / RESTRAINT_CONTEXT_FILENAME
    RestraintResolutionSpec(
        config=config,
        prep_dir=str(tmp_path / "prep"),
        replicate_dir=str(replicate_dir),
        config_hash=config.config_hash,
    ).dump(work_dir / RESTRAINT_RESOLUTION_SPEC_FILENAME)

    run_restraint_resolution(work_dir)

    result = ResolvedRestraintContext.load(output)
    assert result.config_hash == config.config_hash
    assert result.prepared_hash == prepared_hash(prepared.for_replicate(1))
    assert context_from_data(result.context) == context
    assert result.stage_centres == {"thetaA": [1.0], "separation": [1.5]}
    assert len(report_calls) == 1
    assert json.loads(
        (work_dir / RESTRAINT_RESOLUTION_RESULT_FILENAME).read_text()
    ) == {"output_path": str(output)}


def test_wire_reuses_context_artifact_without_mdanalysis(tmp_path, monkeypatch):
    prepared = _prepared(tmp_path)
    context = _context()
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    ResolvedRestraintContext(
        config_hash=config.config_hash,
        prepared_hash=prepared_hash(prepared.for_replicate(1)),
        context=context_to_data(context),
        stage_centres={"thetaA": [1.0], "separation": [1.5]},
    ).dump(tmp_path / "prep" / "run_01" / RESTRAINT_CONTEXT_FILENAME)

    import gluebind.simulation.steered_md as steered_md
    import gluebind.spec_builder as spec_builder

    monkeypatch.setattr(
        spec_builder,
        "build_restraint_context",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("must not resolve")
        ),
    )
    captured: dict = {}
    monkeypatch.setattr(
        steered_md,
        "make_steered_md_runner",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    calc = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    calc._wire(prepared)

    # Equilibration is shared here, so every window replicate wires to the one
    # resolved context rather than to a copy of its own.
    replicates = tuple(range(1, config.sampling.ensemble_size + 1))
    assert tuple(calc.spec_builders) == replicates
    assert all(builder.ctx == context for builder in calc.spec_builders.values())
    # One pull, and every replicate's windows start from its frames.
    assert sorted(captured["plans"]) == [1]
    assert all(
        builder.smd_frames_dir == calc.base_dir / "smd_frames" / "run_01"
        for builder in calc.spec_builders.values()
    )
    assert calc.stage_centres == {
        r: {"thetaA": [1.0], "separation": [1.5]} for r in replicates
    }
    from gluebind.state import RunState

    assert RunState.load(tmp_path).anchors == dict.fromkeys(replicates, context.anchors)


def _wire_from_disk(tmp_path, monkeypatch, config=None):
    """A calculation wired from persisted artifacts, as a fresh process does."""
    import gluebind.simulation.steered_md as steered_md

    prepared = _prepared(tmp_path)
    config = config or CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    ResolvedRestraintContext(
        config_hash=config.config_hash,
        prepared_hash=prepared_hash(prepared.for_replicate(1)),
        context=context_to_data(_context()),
        stage_centres={"thetaA": [1.0], "separation": [1.5]},
    ).dump(tmp_path / "prep" / "run_01" / RESTRAINT_CONTEXT_FILENAME)
    monkeypatch.setattr(steered_md, "make_steered_md_runner", lambda **kwargs: object())
    calc = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    calc._wire(prepared)
    return calc


def test_added_windows_survive_into_a_fresh_process(tmp_path, monkeypatch):
    """The resolved context records the grid chosen at resolution time and is
    never rewritten, so an added window would otherwise vanish on the next wire
    - leaving its completed sampling on disk but absent from the PMF."""
    calc = _wire_from_disk(tmp_path, monkeypatch)
    frames = tmp_path / "smd_frames" / "run_01"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "2nm.rst7").write_text("frame")
    calc.add_windows("separation", "separation", [2.0])

    reopened = _wire_from_disk(tmp_path, monkeypatch)

    stage = reopened._group("separation").stages[0]
    assert 2.0 in [w.centre for w in stage.windows_for(1)]
    assert reopened.stage_centres[1]["separation"] == [1.5, 2.0]


def test_added_rmsd_windows_keep_the_scheduled_grid_in_a_fresh_process(
    tmp_path, monkeypatch
):
    """RMSD centres come from the schedule, not the resolved context, so the
    added windows must extend that grid on a re-wire rather than replace it -
    otherwise the original windows drop out of WHAM while still on disk."""
    from gluebind.runners.window import enumerate_centres

    calc = _wire_from_disk(tmp_path, monkeypatch)
    schedule = enumerate_centres(calc.config.sampling.for_cv("rmsd", "receptor_bound"))
    mid = round((schedule[0] + schedule[1]) / 2, 4)
    calc.add_windows("rmsd", "receptor_bound", [mid])

    reopened = _wire_from_disk(tmp_path, monkeypatch)

    stages = {stage.name: stage for stage in reopened._group("rmsd").stages}
    bound = [w.centre for w in stages["receptor_bound"].windows_for(1)]
    assert bound == sorted([*schedule, mid])
    bulk = [w.centre for w in stages["receptor_bulk"].windows_for(1)]
    assert bulk == schedule


def test_added_separation_windows_extend_r_star(tmp_path, monkeypatch):
    """r* is read from the stage centres, so extending the range has to move it
    - otherwise windows added to fix a PMF that has not plateaued change
    nothing."""
    calc = _wire_from_disk(tmp_path, monkeypatch)
    frames = tmp_path / "smd_frames" / "run_01"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "2nm.rst7").write_text("frame")

    calc.add_windows("separation", "separation", [2.0])

    # same process, and after a re-wire
    assert max(calc.stage_centres[1]["separation"]) == 2.0
    assert (
        max(_wire_from_disk(tmp_path, monkeypatch).stage_centres[1]["separation"])
        == 2.0
    )


def test_adding_the_same_centre_twice_does_not_duplicate_it(tmp_path, monkeypatch):
    calc = _wire_from_disk(tmp_path, monkeypatch)
    frames = tmp_path / "smd_frames" / "run_01"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "2nm.rst7").write_text("frame")

    calc.add_windows("separation", "separation", [2.0])
    calc.add_windows("separation", "separation", [2.0])

    from gluebind.state import RunState

    assert RunState.load(tmp_path).extra_centres[1]["separation"] == [2.0]
    stage = _wire_from_disk(tmp_path, monkeypatch)._group("separation").stages[0]
    assert [w.centre for w in stage.windows_for(1)].count(2.0) == 1


def test_add_windows_wires_itself_in_a_fresh_process(tmp_path, monkeypatch):
    """It is normally called after analysing a finished run, so the calculation
    is not wired - as free_energy() also handles."""
    _wire_from_disk(tmp_path, monkeypatch)  # leaves prepared.json and the context
    frames = tmp_path / "smd_frames" / "run_01"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "2nm.rst7").write_text("frame")

    import gluebind.simulation.steered_md as steered_md

    monkeypatch.setattr(steered_md, "make_steered_md_runner", lambda **kwargs: object())
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    unwired = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    assert not unwired.spec_builders

    added = unwired.add_windows("separation", "separation", [2.0])

    assert {w.centre for w in added} == {2.0}
    assert 1 in {w.replicate for w in added}


def test_add_windows_on_an_unprepared_run_says_so(tmp_path):
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    calc = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    with pytest.raises(RuntimeError, match="not prepared"):
        calc.add_windows("separation", "separation", [2.0])


def test_a_state_file_without_extra_centres_loads(tmp_path):
    """Runs started before this field was added carry no record, which means no
    added windows - not a broken state file."""
    from gluebind.state import RunState

    state = RunState(
        calc_id="x",
        submitted_at="now",
        config_hash="h",
        anchorless_config_hash="p",
        config_path=str(tmp_path),
    )
    payload = state.model_dump()
    payload.pop("extra_centres")
    assert RunState.model_validate(payload).extra_centres == {}


def test_wire_gives_each_replicate_its_own_pull_and_frames(tmp_path, monkeypatch):
    # The wiring that nothing else checks: with ensemble equilibration each pull
    # must start from its own replicate's structure and write its own frames, and
    # each replicate's separation windows must be seeded from that pull. Pointing
    # them all at one pull's frames would still run, and still produce plausible
    # numbers, while quietly destroying the independence being measured.
    import gluebind.simulation.steered_md as steered_md

    prepared = _prepared_replicates(tmp_path)
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    config.sampling.ensemble_size = 2
    config.sampling.ensemble_from = "equilibration"

    separation = {1: [1.5], 2: [1.9]}
    for replicate in (1, 2):
        run = f"run_{replicate:02d}"
        ResolvedRestraintContext(
            config_hash=config.config_hash,
            prepared_hash=prepared_hash(prepared.for_replicate(replicate)),
            context=context_to_data(_context(coordinates=f"{run}/complex.rst7")),
            stage_centres={"thetaA": [1.0], "separation": separation[replicate]},
        ).dump(tmp_path / "prep" / run / RESTRAINT_CONTEXT_FILENAME)

    captured: dict = {}
    monkeypatch.setattr(
        steered_md,
        "make_steered_md_runner",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    calc = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    calc._wire(prepared)

    plans = captured["plans"]
    assert sorted(plans) == [1, 2]
    for replicate in (1, 2):
        run = f"run_{replicate:02d}"
        plan = plans[replicate]
        # pulled from that replicate's own equilibrated structure
        assert plan.coordinates == f"{run}/complex.rst7"
        assert plan.work_dir == calc.base_dir / "smd" / run
        # into its own frame directory, towards its own window centres
        assert plan.out_dir == calc.base_dir / "smd_frames" / run
        assert plan.window_centres == tuple(separation[replicate])
        # and its separation windows start from exactly those frames
        builder = calc.spec_builders[replicate]
        assert builder.smd_frames_dir == calc.base_dir / "smd_frames" / run
        assert builder.ctx.complex_coordinates == f"{run}/complex.rst7"


def test_wire_requires_valid_context_artifact(tmp_path):
    prepared = _prepared(tmp_path)
    config = CalculationConfig.model_validate(
        {
            "inputs": {
                "target": {"prm7": "target.prm7", "rst7": "target.rst7"},
                "receptor": {"prm7": "receptor.prm7", "rst7": "receptor.rst7"},
            }
        }
    )
    calc = Calculation.from_config(config, LocalBackend(), base_dir=tmp_path)
    with pytest.raises(RuntimeError, match="run prepare\\(\\) or run\\(\\) first"):
        calc._wire(prepared)


@pytest.mark.parametrize("schema_version", [None, 0, 2])
def test_resolved_context_requires_explicit_current_schema(tmp_path, schema_version):
    path = tmp_path / RESTRAINT_CONTEXT_FILENAME
    ResolvedRestraintContext(
        config_hash="config",
        prepared_hash="prepared",
        context={},
        stage_centres={},
    ).dump(path)
    data = json.loads(path.read_text())
    if schema_version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = schema_version
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="requires v1"):
        ResolvedRestraintContext.load(path)
