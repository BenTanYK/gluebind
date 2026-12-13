"""Tests for the calculation and SLURM configuration models."""

import pathlib

import pydantic
import pytest
import yaml

from gluebind import CalculationConfig, GridEngineConfig, SlurmConfig
from gluebind.config import SamplingConfig
from gluebind.config.slurm import SLURM_CONFIG_FILENAME

MIN_INPUTS = {
    "target": {"prm7": "t.prm7", "rst7": "t.rst7"},
    "receptor": {"prm7": "r.prm7", "rst7": "r.rst7"},
    "glue": {"sdf": "g.sdf", "assign_to": "receptor"},
}


def _min_cfg() -> CalculationConfig:
    return CalculationConfig.model_validate({"inputs": MIN_INPUTS})


def test_zero_config_defaults_to_all_ca():
    assert _min_cfg().restraints.uses_default_all_ca is True


def test_sampling_rejects_removed_save_state_data_option():
    with pytest.raises(ValueError, match="save_state_data"):
        CalculationConfig.model_validate(
            {"inputs": MIN_INPUTS, "sampling": {"save_state_data": True}}
        )


def test_default_config_template_matches_programmatic_defaults():
    template_path = (
        pathlib.Path(__file__).resolve().parents[1] / "data" / "default_config.yaml"
    )
    template = CalculationConfig.model_validate(
        yaml.safe_load(template_path.read_text())
    )
    defaults = _min_cfg()
    assert template.model_dump(exclude={"inputs"}) == defaults.model_dump(
        exclude={"inputs"}
    )


def test_roundtrip_and_hash_stable(tmp_path):
    cfg = _min_cfg()
    cfg.dump_resolved(tmp_path)
    loaded = CalculationConfig.load(tmp_path / "config_resolved.yaml")
    assert loaded == cfg
    assert loaded.config_hash == cfg.config_hash


def test_waters_input_optional_and_paths_resolve(tmp_path):
    # waters is absent by default ...
    assert _min_cfg().inputs.waters is None
    # ... and when present, its prm7/rst7 resolve alongside the other inputs.
    cfg = CalculationConfig.model_validate(
        {"inputs": {**MIN_INPUTS, "waters": {"prm7": "xtal.prm7", "rst7": "xtal.rst7"}}}
    )
    resolved = cfg.with_resolved_input_paths(tmp_path)
    assert resolved.inputs.waters.prm7 == str((tmp_path / "xtal.prm7").resolve())
    assert resolved.inputs.waters.rst7 == str((tmp_path / "xtal.rst7").resolve())
    # the proteins still resolve too (waters didn't disturb the others)
    assert resolved.inputs.target.prm7 == str((tmp_path / "t.prm7").resolve())


def test_mol2_glue_input_and_path_resolution(tmp_path):
    cfg = CalculationConfig.model_validate(
        {
            "inputs": {
                **MIN_INPUTS,
                "glue": {"mol2": "g.mol2", "assign_to": "receptor"},
            }
        }
    )
    assert cfg.inputs.glue.sdf is None
    assert cfg.inputs.glue.mol2 == "g.mol2"
    resolved = cfg.with_resolved_input_paths(tmp_path)
    assert resolved.inputs.glue.mol2 == str((tmp_path / "g.mol2").resolve())


def test_glue_defaults_to_the_conventional_sdf():
    # Naming neither file takes inputs/glue.sdf; naming mol2 alone still works,
    # which a defaulted sdf field would have broken by colliding with it.
    cfg = CalculationConfig.model_validate(
        {"inputs": {**MIN_INPUTS, "glue": {"assign_to": "receptor"}}}
    )
    assert cfg.inputs.glue.sdf == "inputs/glue.sdf"
    assert cfg.inputs.glue.mol2 is None

    cfg = CalculationConfig.model_validate(
        {"inputs": {**MIN_INPUTS, "glue": {"mol2": "g.mol2"}}}
    )
    assert (cfg.inputs.glue.sdf, cfg.inputs.glue.mol2) == (None, "g.mol2")
    assert cfg.inputs.glue.assign_to == "receptor"  # the default partner


def test_glue_requires_exactly_one_file():
    base = {"assign_to": "receptor"}
    with pytest.raises(ValueError, match="exactly one"):
        CalculationConfig.model_validate(
            {
                "inputs": {
                    **MIN_INPUTS,
                    "glue": {**base, "sdf": "g.sdf", "mol2": "g.mol2"},
                }
            }
        )


def test_config_hash_changes_with_content():
    a = _min_cfg()
    b = _min_cfg()
    b.sampling.rmsd.force_constant = 7.0
    assert a.config_hash != b.config_hash


def test_anchorless_config_hash_ignores_only_the_boresch_anchors():
    # Hand-picked anchors are set after a prep-only run; the prepared system
    # never read them. Anything prep does read still changes both hashes.
    auto = _min_cfg()
    manual = _min_cfg()
    manual.restraints.boresch.anchors = {"b": 1, "c": 2, "B": 3, "C": 4}
    assert manual.config_hash != auto.config_hash
    assert manual.anchorless_config_hash == auto.anchorless_config_hash

    changed_prep = _min_cfg()
    changed_prep.prep.box_padding_angstrom = auto.prep.box_padding_angstrom + 5.0
    assert changed_prep.config_hash != auto.config_hash
    assert changed_prep.anchorless_config_hash != auto.anchorless_config_hash


def _write_inputs(directory: pathlib.Path) -> CalculationConfig:
    """Write tiny input files under ``directory``; return a config using them."""
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for name, value in MIN_INPUTS.items():
        inputs[name] = dict(value)
        for key in ("prm7", "rst7", "sdf"):
            if key in value:
                (directory / value[key]).write_text(f"{name} {key}\n")
                inputs[name][key] = str(directory / value[key])
    return CalculationConfig.model_validate({"inputs": inputs})


def test_config_hash_is_independent_of_where_the_inputs_live(tmp_path):
    # Regression: absolute input paths entered the hash, so a run rsynced to
    # another machine failed the hash check and could not be analysed there.
    on_cluster = _write_inputs(tmp_path / "cluster" / "inputs")
    on_workstation = _write_inputs(tmp_path / "workstation" / "copy" / "inputs")
    assert on_cluster.config_hash == on_workstation.config_hash


def test_config_hash_detects_an_input_edited_in_place(tmp_path):
    cfg = _write_inputs(tmp_path)
    before = cfg.config_hash
    pathlib.Path(cfg.inputs.receptor.prm7).write_text("re-parameterised\n")
    assert cfg.config_hash != before


def test_config_hash_no_longer_matches_when_an_input_is_missing(tmp_path):
    cfg = _write_inputs(tmp_path)
    before = cfg.config_hash
    pathlib.Path(cfg.inputs.target.rst7).unlink()
    assert cfg.config_hash != before


def test_sampling_override_resolves_per_stage():
    s = SamplingConfig()
    s.rmsd.overrides = {"BD1_bulk": {"sampling_time_ns": 40.0, "window_max": 4.0}}
    resolved = s.for_cv("rmsd", "BD1_bulk")
    assert resolved.sampling_time_ns == 40.0
    assert resolved.window_max == 4.0
    # a stage with no override gets the base schedule
    assert s.for_cv("rmsd", "other").sampling_time_ns == 20.0


def _sampling_with(**changes) -> SamplingConfig:
    """A default SamplingConfig with its RMSD schedule changed.

    Built through the constructor rather than by assignment, because the check
    under test spans the schedule and the interval settings above it.
    """
    schedule = SamplingConfig().rmsd.model_dump()
    schedule.update(changes)
    return SamplingConfig(rmsd=schedule)


def test_a_window_too_short_to_record_a_sample_is_rejected():
    # One sample interval is 125 steps x 4 fs = 0.0005 ns by default. A shorter
    # window runs, costs its queue time and records nothing, which only shows
    # up much later as an unsampled bin in the middle of a PMF.
    with pytest.raises(pydantic.ValidationError, match="shorter than one sample"):
        _sampling_with(sampling_time_ns=0.0001)

    # the shortest window that still records one sample is allowed
    assert _sampling_with(sampling_time_ns=0.0005)


def test_a_short_window_is_caught_in_a_per_stage_override():
    # Where a one-off short window is usually set, so the base schedule being
    # fine is no reassurance.
    with pytest.raises(pydantic.ValidationError, match="overrides.BD1_bulk"):
        _sampling_with(overrides={"BD1_bulk": {"sampling_time_ns": 0.0001}})


def test_bad_override_key_rejected():
    s = SamplingConfig()
    s.rmsd.overrides = {"BD1_bulk": {"not_a_field": 1}}
    with pytest.raises(ValueError):
        s.for_cv("rmsd", "BD1_bulk")


@pytest.mark.parametrize(
    "cv_type, stage",
    [("rmsd", "BD1_bulk"), ("boresch", "phiA"), ("separation", "separation")],
)
def test_force_constant_override_rejected(cv_type, stage):
    """Regression: a per-stage k reached the WHAM metafile but not the simulated
    bias, held restraints or free-energy integrals - a silently wrong PMF."""
    s = SamplingConfig()
    with pytest.raises(ValueError, match="force_constant cannot be overridden"):
        getattr(s, cv_type).overrides = {stage: {"force_constant": 1.0}}
    # also rejected when the config is loaded, not only on assignment
    data = SamplingConfig().model_dump()
    data[cv_type]["overrides"] = {stage: {"force_constant": 1.0}}
    with pytest.raises(ValueError, match=f"force_constant cannot be .*{stage}"):
        SamplingConfig.model_validate(data)


def test_default_force_constants():
    s = SamplingConfig()
    assert s.boresch.force_constant == 100.0
    assert s.rmsd.force_constant == 5.0
    assert s.separation.force_constant == 10.0


def test_smd_compression_margin_defaults_and_validation():
    s = SamplingConfig()
    assert s.separation.smd_compression_margin == 0.1
    s.separation.smd_compression_margin = 0.0  # compress to exactly window_min
    with pytest.raises(ValueError, match=">= 0"):
        s.separation.smd_compression_margin = -0.1


def test_separation_window_min_defaults_to_auto_and_accepts_a_number():
    s = SamplingConfig()
    assert s.separation.window_min == "auto"
    assert s.separation.window_min_auto_offset == 0.3
    custom = SamplingConfig.model_validate(
        {"separation": {**s.separation.model_dump(), "window_min": 0.9}}
    )
    assert custom.separation.window_min == 0.9  # a user value is kept as given


@pytest.mark.parametrize("cv", ["rmsd", "boresch"])
def test_auto_window_min_is_only_for_the_separation_schedule(cv):
    data = SamplingConfig().model_dump()
    data[cv]["window_min"] = "auto"
    with pytest.raises(ValueError, match="only the separation schedule"):
        SamplingConfig.model_validate(data)


def test_auto_window_min_accepts_a_separation_block_without_the_offset():
    # A user-written separation block replaces the whole default schedule, so keys
    # it omits are unset; the offset then falls back to the default at resolution.
    s = SamplingConfig.model_validate(
        {
            "separation": {
                "force_constant": 10.0,
                "sampling_time_ns": 30.0,
                "window_spacing": 0.05,
                "window_min": "auto",
                "window_max": 3.0,
            }
        }
    )
    assert s.separation.window_min == "auto"
    assert s.separation.window_min_auto_offset is None


def test_auto_window_min_offset_must_be_positive():
    s = SamplingConfig()
    with pytest.raises(ValueError, match="> 0"):
        s.separation.window_min_auto_offset = 0.0


def test_auto_extend_is_rejected():
    with pytest.raises(ValueError, match="auto_extend"):
        SamplingConfig.model_validate({"rmsd": {"auto_extend": True}})


def test_ligand_charge_defaults_to_auto_and_accepts_integer():
    assert _min_cfg().prep.ligand_charge == "auto"
    cfg = CalculationConfig.model_validate(
        {"inputs": MIN_INPUTS, "prep": {"ligand_charge": -1}}
    )
    assert cfg.prep.ligand_charge == -1


def test_ligand_charge_rejects_invalid_value():
    with pytest.raises(ValueError):
        CalculationConfig.model_validate(
            {"inputs": MIN_INPUTS, "prep": {"ligand_charge": "guess"}}
        )


def test_extra_top_level_key_forbidden():
    with pytest.raises(ValueError):
        CalculationConfig.model_validate({"inputs": MIN_INPUTS, "bogus": 1})


def test_rmsd_order_must_be_full_permutation():
    from gluebind.config.restraints import RestraintsConfig, RmsdCVSpec

    cvs = [
        RmsdCVSpec(name="A", protein="target", selection="resid 1"),
        RmsdCVSpec(name="B", protein="target", selection="resid 2"),
    ]
    RestraintsConfig(rmsd_cvs=cvs, rmsd_order=["B", "A"])  # full permutation: ok
    with pytest.raises(ValueError, match="permutation"):
        RestraintsConfig(rmsd_cvs=cvs, rmsd_order=["A"])  # partial subset drops B


def test_rmsd_cv_states_must_be_symmetric():
    from gluebind.config.restraints import RestraintsConfig, RmsdCVSpec

    # both states (the default): a valid confinement cycle
    RestraintsConfig(
        rmsd_cvs=[RmsdCVSpec(name="A", protein="target", selection="resid 1")]
    )
    # asymmetric states (sampled in only one leg) break the cycle -> rejected
    for bad in (["bound"], ["bulk"]):
        with pytest.raises(ValueError, match="both 'bound' and 'bulk'"):
            RestraintsConfig(
                rmsd_cvs=[
                    RmsdCVSpec(
                        name="A", protein="target", selection="resid 1", states=bad
                    )
                ]
            )


def test_always_on_requires_explicit_rmsd_cvs():
    from gluebind.config.restraints import (
        AlwaysOnRestraint,
        RestraintsConfig,
        RmsdCVSpec,
    )

    ao = AlwaysOnRestraint(
        protein="receptor", selection="resid 116-158", force_constant=100.0
    )
    with pytest.raises(ValueError, match="always_on restraints require"):
        RestraintsConfig(always_on=[ao])  # all-CA default + always_on unsupported
    # with explicit rmsd_cvs it is fine
    RestraintsConfig(
        rmsd_cvs=[RmsdCVSpec(name="R", protein="receptor", selection="resid 1")],
        always_on=[ao],
    )


def _cv(protein: str = "target", **extra) -> dict:
    return {
        "name": "BD2",
        "protein": protein,
        "selection": "resid 108-218",
        "include_glue": True,
        **extra,
    }


def test_include_glue_requires_a_glue_input():
    # include_glue spans inputs and restraints, so it cannot be caught on the CV
    # itself. Without this it surfaced only in the restraint-resolution job, i.e.
    # after the system had been built and equilibrated.
    no_glue = {k: v for k, v in MIN_INPUTS.items() if k != "glue"}
    with pytest.raises(ValueError, match="no glue is defined"):
        CalculationConfig.model_validate(
            {"inputs": no_glue, "restraints": {"rmsd_cvs": [_cv()]}}
        )
    # the same CV is accepted once a glue exists and is assigned to that protein
    CalculationConfig.model_validate(
        {
            "inputs": {**MIN_INPUTS, "glue": {"sdf": "g.sdf", "assign_to": "target"}},
            "restraints": {"rmsd_cvs": [_cv()]},
        }
    )


def test_include_glue_must_match_the_glue_assignment():
    # MIN_INPUTS assigns the glue to the receptor; a target CV claiming it would
    # restrain the glue in the bound state while the target bulk topology has none.
    with pytest.raises(ValueError, match="assigned to the receptor"):
        CalculationConfig.model_validate(
            {"inputs": MIN_INPUTS, "restraints": {"rmsd_cvs": [_cv()]}}
        )


def test_include_glue_default_false_needs_no_glue():
    no_glue = {k: v for k, v in MIN_INPUTS.items() if k != "glue"}
    cfg = CalculationConfig.model_validate(
        {
            "inputs": no_glue,
            "restraints": {"rmsd_cvs": [_cv(include_glue=False)]},
        }
    )
    assert cfg.restraints.rmsd_cvs[0].include_glue is False


def test_config_hash_ignores_sampling_scope_flags_but_catches_real_changes():
    # Sampling scope flags are not physics - flipping them must NOT change the
    # hash so a staged run can be upgraded on resume.
    base = CalculationConfig.model_validate({"inputs": MIN_INPUTS})
    base.sampling.run_rmsd_us = False
    base.sampling.run_separation_us = False
    h_off = base.config_hash
    base.sampling.run_rmsd_us = True
    base.sampling.run_separation_us = True
    assert base.config_hash == h_off
    # ...but a genuine physics change still shifts the hash (drift guard intact).
    base.sampling.rmsd.force_constant = 99.0
    assert base.config_hash != h_off


def test_config_hash_ignores_apply_red():
    # It chooses how a finished window's equilibration is removed at analysis,
    # so re-analysing a complete run with it flipped must not read as drift.
    base = CalculationConfig.model_validate({"inputs": MIN_INPUTS})
    before = base.config_hash
    for cv in ("boresch", "rmsd", "separation"):
        schedule = getattr(base.sampling, cv)
        schedule.apply_red = not schedule.apply_red
    assert base.config_hash == before
    # the rest of the schedule is sampling, and still counts
    base.sampling.rmsd.sampling_time_ns += 1.0
    assert base.config_hash != before


def test_inputs_default_to_the_conventional_layout():
    # Every real config already uses these paths, so a config need only name
    # what departs from them.
    inputs = CalculationConfig.model_validate({"inputs": {}}).inputs

    assert (inputs.target.prm7, inputs.target.rst7) == (
        "inputs/target.prm7",
        "inputs/target.rst7",
    )
    assert (inputs.receptor.prm7, inputs.receptor.rst7) == (
        "inputs/receptor.prm7",
        "inputs/receptor.rst7",
    )
    # omitting the glue still means a binary complex, not a defaulted one
    assert inputs.glue is None
    assert inputs.waters is None


def test_config_hash_ignores_the_trajectory_output_settings():
    # They change what a run writes, never what it samples. Hashing them would
    # mean that turning trajectories off to save a filling disk abandons the run.
    base = CalculationConfig.model_validate({"inputs": MIN_INPUTS})
    before = base.config_hash
    base.sampling.trajectory_replicates = base.sampling.ensemble_size
    base.sampling.trajectory_interval_steps *= 2
    base.sampling.production_trajectory_interval_steps *= 2
    assert base.config_hash == before
    # the CV sampling interval is not an output setting, and still counts
    base.sampling.sample_interval_steps *= 2
    assert base.config_hash != before


def test_trajectory_replicates_counts_replicates_not_a_flag():
    from gluebind.config import SamplingConfig

    assert SamplingConfig().trajectory_replicates == 0  # keep nothing by default
    assert SamplingConfig(ensemble_size=3, trajectory_replicates=3)
    with pytest.raises(ValueError, match="between 0 and ensemble_size"):
        SamplingConfig(ensemble_size=3, trajectory_replicates=4)
    with pytest.raises(ValueError, match="between 0 and ensemble_size"):
        SamplingConfig(ensemble_size=3, trajectory_replicates=-1)


def test_ensemble_from_defaults_to_windows_and_derives_the_stage_flags():
    from gluebind.config import SamplingConfig

    assert SamplingConfig().ensemble_from == "windows"
    cases = {
        "windows": (False, False),
        "smd": (False, True),
        "equilibration": (True, True),
    }
    for value, (equilibration, smd) in cases.items():
        s = SamplingConfig(ensemble_from=value)
        assert (s.ensemble_equilibration, s.ensemble_smd) == (equilibration, smd)


def test_ensemble_from_rejects_unknown_stage():
    from gluebind.config import SamplingConfig

    with pytest.raises(ValueError, match="ensemble_from"):
        SamplingConfig(ensemble_from="production")


def test_ensemble_from_requires_more_than_one_replicate():
    from gluebind.config import SamplingConfig

    # a single replicate makes fanning a stage out a silent no-op
    for value in ("smd", "equilibration"):
        with pytest.raises(ValueError, match="requires ensemble_size > 1"):
            SamplingConfig(ensemble_from=value, ensemble_size=1)
    SamplingConfig(ensemble_from="windows", ensemble_size=1)  # fine


def test_ensemble_from_is_part_of_the_config_hash():
    # Unlike run_rmsd_us/run_separation_us, this one changes the physics: a run
    # cannot be switched between ensemble modes and resumed in place.
    base = CalculationConfig.model_validate({"inputs": MIN_INPUTS})
    hashes = {
        value: CalculationConfig.model_validate(
            {"inputs": MIN_INPUTS, "sampling": {"ensemble_from": value}}
        ).config_hash
        for value in ("windows", "smd", "equilibration")
    }
    assert len(set(hashes.values())) == 3
    assert hashes["windows"] == base.config_hash


def test_restraint_atoms_modes_default_and_independent():
    from gluebind.config.restraints import RestraintsConfig

    r = RestraintsConfig()
    assert r.rmsd_atoms == "CA" and r.always_on_atoms == "CA"  # defaults
    r2 = RestraintsConfig(rmsd_atoms="CA", always_on_atoms="backbone")
    assert r2.rmsd_atoms == "CA" and r2.always_on_atoms == "backbone"  # independent
    with pytest.raises(ValueError):
        RestraintsConfig(rmsd_atoms="sidechain")  # only CA | backbone


def test_duplicate_rmsd_cv_names_rejected():
    with pytest.raises(ValueError):
        CalculationConfig.model_validate(
            {
                "inputs": MIN_INPUTS,
                "restraints": {
                    "rmsd_cvs": [
                        {"name": "A", "selection": "resid 1-2"},
                        {"name": "A", "selection": "resid 3-4"},
                    ]
                },
            }
        )


def test_rmsd_order_unknown_name_rejected():
    with pytest.raises(ValueError):
        CalculationConfig.model_validate(
            {
                "inputs": MIN_INPUTS,
                "restraints": {
                    "rmsd_cvs": [{"name": "A", "selection": "resid 1-2"}],
                    "rmsd_order": ["A", "ghost"],
                },
            }
        )


def test_slurm_render_and_submission_cmds(tmp_path):
    slurm = SlurmConfig(
        partition="gpu",
        memory="4G",
        extra_options={"nodelist": "n1,n2"},
    )
    cmds = slurm.get_submission_cmds("python -c pass", tmp_path, "prep_system")
    assert cmds[0] == "sbatch"
    assert cmds[1] == "--parsable"  # prints just the job id
    assert cmds[2] == f"--chdir={tmp_path}"
    script = (tmp_path / "gluebind.sh").read_text()
    assert "#SBATCH --job-name=prep_system" in script
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --mem=4G" in script
    assert "#SBATCH --nodelist=n1,n2" in script


@pytest.mark.parametrize("job_name", ["", "-prep", "prep system", "prep\nnext"])
def test_slurm_rejects_invalid_job_name(tmp_path, job_name):
    with pytest.raises(ValueError, match="SLURM job names"):
        SlurmConfig().get_submission_cmds("python -c pass", tmp_path, job_name)


def test_slurm_config_yaml_roundtrip(tmp_path):
    slurm = SlurmConfig(partition="gpu", queue_len_lim=500)
    slurm.dump(tmp_path / SLURM_CONFIG_FILENAME)
    assert SlurmConfig.load(tmp_path / SLURM_CONFIG_FILENAME) == slurm


@pytest.mark.parametrize("config_class", [SlurmConfig, GridEngineConfig])
def test_a_scheduler_config_loads_from_a_file_under_any_name(config_class, tmp_path):
    # A file is what the user has and what the CLI's --backend flag takes, and
    # a user's YAML is rarely named the way gluebind would have named it.
    config = config_class()
    path = tmp_path / "my_cluster.yaml"
    path.write_text(yaml.safe_dump(config.model_dump()))
    assert config_class.load(path) == config


@pytest.mark.parametrize("config_class", [SlurmConfig, GridEngineConfig])
def test_a_scheduler_config_round_trips_through_a_named_file(config_class, tmp_path):
    config = config_class()
    path = config.dump(tmp_path / "nested" / "cluster.yaml")
    assert config_class.load(path) == config


@pytest.mark.parametrize("config_class", [SlurmConfig, GridEngineConfig])
def test_dumping_a_scheduler_config_to_a_directory_is_refused(config_class, tmp_path):
    # dump() writes one file. A directory used to mean "put the conventional
    # name inside", which is what made load() take a directory too.
    with pytest.raises(IsADirectoryError, match="name it"):
        config_class().dump(tmp_path)


@pytest.mark.parametrize("config_class", [SlurmConfig, GridEngineConfig])
def test_an_empty_scheduler_config_is_refused(config_class, tmp_path):
    # Reading it as "every default" would submit a truncated config's jobs to a
    # default partition without saying so.
    path = tmp_path / "empty.yaml"
    path.write_text("")
    with pytest.raises(ValueError, match="does not hold a scheduler configuration"):
        config_class.load(path)


def test_the_two_scheduler_configs_share_one_loader():
    # They drifted apart once because the serialisation was duplicated.
    assert SlurmConfig.load.__func__ is GridEngineConfig.load.__func__
    assert SlurmConfig.dump is GridEngineConfig.dump


@pytest.mark.parametrize(
    "config_class, typo",
    [(SlurmConfig, {"partiton": "gpu"}), (GridEngineConfig, {"qeuue": "gpu"})],
)
def test_scheduler_config_rejects_unknown_fields(config_class, typo):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        config_class(**typo)


def test_grid_engine_template_matches_programmatic_defaults():
    template_path = (
        pathlib.Path(__file__).resolve().parents[1] / "data" / "grid_engine_config.yaml"
    )
    template = GridEngineConfig.model_validate(
        yaml.safe_load(template_path.read_text())
    )
    assert template == GridEngineConfig()
