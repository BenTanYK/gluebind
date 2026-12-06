"""The single, unified calculation configuration.

:class:`CalculationConfig` is what the user authors (one YAML file) and what
gets dumped, fully resolved, into every run directory for provenance. It bundles
the inputs, the system-prep parameters, the sampling protocol and the restraint
definitions. The SLURM configuration is kept separate (see
:class:`gluebind.config.slurm.SlurmConfig`) because it is cluster-scoped.

Overview:

CalculationConfig
├── inputs
├── prep
├── sampling
└── restraints

"""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Literal

import pydantic
import yaml

from gluebind.config.prep import PrepConfig
from gluebind.config.restraints import RestraintsConfig
from gluebind.config.sampling import SamplingConfig

_CONFIG = pydantic.ConfigDict(extra="forbid", validate_assignment=True)

RESOLVED_CONFIG_FILENAME = "config_resolved.yaml"


def _file_digest(path: str) -> str | None:
    """SHA-256 of a file's contents, or ``None`` if there is no such file."""
    file = pathlib.Path(path)
    if not file.is_file():
        return None
    digest = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


INPUTS_DIR = "inputs"
"""Conventional directory, relative to the config file, holding the inputs."""


class MoleculeInput(pydantic.BaseModel):
    """A pre-parameterised protein, as an AMBER topology/coordinate pair."""

    model_config = _CONFIG

    prm7: str
    rst7: str

    @classmethod
    def conventional(cls, name: str) -> "MoleculeInput":
        """``inputs/<name>.prm7`` and ``inputs/<name>.rst7``."""
        return cls(prm7=f"{INPUTS_DIR}/{name}.prm7", rst7=f"{INPUTS_DIR}/{name}.rst7")


class GlueInput(pydantic.BaseModel):
    """The molecular glue, supplied as an SDF or MOL2, and its protein partner.

    ``assign_to`` records which protein's RMSD CV the glue heavy atoms join
    (chosen by whichever protein the glue binds more strongly). It also drives
    the all-CA default: the assigned protein's default CV includes the glue.

    Requirement: the glue residue must be named ``MOL`` in the input file. gluebind
    resolves the glue's heavy atoms by that residue name throughout (matching the
    template convention), so any other name will silently miss the glue.
    """

    model_config = _CONFIG

    sdf: str | None = None
    mol2: str | None = None
    assign_to: Literal["target", "receptor"] = "receptor"

    @pydantic.model_validator(mode="before")
    @classmethod
    def _default_to_the_conventional_sdf(cls, data):
        """``glue: {}`` means the conventional ``inputs/glue.sdf``.

        Filled in here rather than as a field default so that naming ``mol2``
        alone still works: a defaulted ``sdf`` would collide with it and trip
        the exactly-one rule below.
        """
        if isinstance(data, dict) and not data.get("sdf") and not data.get("mol2"):
            return {**data, "sdf": f"{INPUTS_DIR}/glue.sdf"}
        return data

    @pydantic.model_validator(mode="after")
    def _exactly_one_file(self):
        if (self.sdf is None) == (self.mol2 is None):
            raise ValueError("glue requires exactly one of 'sdf' or 'mol2'")
        return self


class Inputs(pydantic.BaseModel):
    """The two proteins, the optional glue, and optional crystal waters.

    ``waters`` is an optional prm7/rst7 of crystallographic waters to preserve.
    They are appended as the *last* component of the assembled complex (after the
    proteins and glue), so the glue/receptor/target blocks stay contiguous at the
    front and the input->complex atom map is unaffected; the crystal waters are
    kept in the complex as solvent and are not carried into the bulk references.
    """

    model_config = _CONFIG

    target: MoleculeInput = pydantic.Field(
        default_factory=lambda: MoleculeInput.conventional("target")
    )
    receptor: MoleculeInput = pydantic.Field(
        default_factory=lambda: MoleculeInput.conventional("receptor")
    )
    glue: GlueInput | None = None
    """``null`` (the default) for a binary complex. ``{}`` takes the conventional
    ``inputs/glue.sdf``, assigned to the receptor."""
    waters: MoleculeInput | None = None


class CalculationConfig(pydantic.BaseModel):
    """A complete gluebind calculation definition."""

    model_config = _CONFIG

    inputs: Inputs
    prep: PrepConfig = pydantic.Field(default_factory=PrepConfig)
    sampling: SamplingConfig = pydantic.Field(default_factory=SamplingConfig)
    restraints: RestraintsConfig = pydantic.Field(default_factory=RestraintsConfig)

    @pydantic.model_validator(mode="after")
    def _include_glue_matches_inputs(self):
        """If no glue is provided as an input, reject ``include_glue``
        specified for a custom RMSD CV.
        """
        glue = self.inputs.glue
        for cv in self.restraints.rmsd_cvs:
            if not cv.include_glue:
                continue
            if glue is None:
                raise ValueError(
                    f"RMSD CV {cv.name!r} sets include_glue=True but no glue is "
                    "defined (inputs.glue is null). Supply a glue, or drop "
                    "include_glue from this CV."
                )
            if glue.assign_to != cv.protein and "bulk" in cv.states:
                raise ValueError(
                    f"RMSD CV {cv.name!r} is on the {cv.protein} and sets "
                    f"include_glue=True, but the glue is assigned to the "
                    f"{glue.assign_to} (inputs.glue.assign_to). Its bound state "
                    f"would restrain the glue while the {cv.protein} bulk topology "
                    "has none - an inconsistent CV. Assign the glue to this CV's "
                    "protein, or drop include_glue."
                )
        return self

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "CalculationConfig":
        """Load and validate a calculation config from a YAML file."""
        path = pathlib.Path(path)
        with open(path) as f:
            raw = yaml.safe_load(f)
        if raw is None:
            raise ValueError(f"{path} is empty")
        return cls.model_validate(raw)

    def dump(self, path: str | pathlib.Path) -> pathlib.Path:
        """Write this config to ``path`` as YAML."""
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(
                self.model_dump(mode="json"),
                f,
                sort_keys=False,
                default_flow_style=False,
            )
        return path

    def dump_resolved(self, run_dir: str | pathlib.Path) -> pathlib.Path:
        """Dump the fully-resolved config into a run directory for provenance."""
        return self.dump(pathlib.Path(run_dir) / RESOLVED_CONFIG_FILENAME)

    def with_resolved_input_paths(
        self, base: str | pathlib.Path
    ) -> "CalculationConfig":
        """Return a copy with relative input file paths resolved against ``base``.

        Lets a ``config.yaml`` live alongside its AMBER inputs in a self-contained
        directory (paths relative to that directory) - how CalcSet treats each
        per-system subdirectory, and how a single calc can be run from its own
        input directory. Absolute paths are left unchanged.
        """
        base = pathlib.Path(base)

        def _abs(path: str) -> str:
            p = pathlib.Path(path)
            return str(p if p.is_absolute() else (base / p).resolve())

        data = self.model_dump()
        inputs = data["inputs"]
        for molecule in ("target", "receptor"):
            inputs[molecule]["prm7"] = _abs(inputs[molecule]["prm7"])
            inputs[molecule]["rst7"] = _abs(inputs[molecule]["rst7"])
        if inputs.get("glue"):
            for key in ("sdf", "mol2"):
                if inputs["glue"].get(key) is not None:
                    inputs["glue"][key] = _abs(inputs["glue"][key])
        if inputs.get("waters"):
            inputs["waters"]["prm7"] = _abs(inputs["waters"]["prm7"])
            inputs["waters"]["rst7"] = _abs(inputs["waters"]["rst7"])
        return CalculationConfig.model_validate(data)

    @property
    def config_hash(self) -> str:
        """A stable SHA-256 over the canonical config, for drift detection.

        Persisted in the run state; a resume against a mutated config is caught
        by comparing this hash.

        Input files enter the hash as a SHA-256 of their *contents*, not their
        paths. The hash is therefore the same wherever the run and its inputs live
        (e.g. a cluster run rsynced to a workstation for analysis), and an input
        edited in place is detected. A missing input file contributes no digest, so
        a run whose inputs cannot be read no longer matches.

        Two groups of settings are deliberately excluded, both because they
        change what a run *writes*, never what it samples:

        * the scope flags ``sampling.run_rmsd_us`` and
          ``sampling.run_separation_us``, which only control which stages are
          built. Excluding them lets a run be *upgraded* (e.g. a
          separation-PMF-only run to the full cycle) by flipping a flag and
          re-running, which resumes and adds the missing stages rather than
          aborting as config drift;
        * the trajectory-output settings ``sampling.trajectory_replicates``,
          ``sampling.strip_solvent``, ``sampling.trajectory_interval_steps`` and
          ``sampling.production_trajectory_interval_steps``. Hashing these would
          mean that noticing a disk is filling up, and turning trajectories off,
          abandons the run - which is precisely when the setting is wanted;
        * each schedule's ``apply_red``, which chooses how a *finished* window's
          equilibration is removed at analysis. Re-analysing a complete run with
          it on or off is exactly the comparison it exists for, and hashing it
          would abort that.

        Everything a window actually samples stays in the hash. Note that an
        ``apply_red`` set through ``overrides`` is not reachable by this
        exclusion and does enter the hash.
        """
        return self._hash(include_anchors=True)

    @property
    def anchorless_config_hash(self) -> str:
        """:attr:`config_hash` without ``restraints.boresch.anchors``.

        Preparation and equilibration never read the Boresch anchors, so this
        covers everything a prepared system depends on. It lets the manual-anchor
        workflow (prepare without restraints, inspect the RMSF reports, set the
        anchors, run) resume a run whose only change is the anchors.
        """
        return self._hash(include_anchors=False)

    def _hash(self, *, include_anchors: bool) -> str:
        data = self.model_dump(
            mode="json",
            exclude={
                "sampling": {
                    "run_rmsd_us": True,
                    "run_separation_us": True,
                    "trajectory_replicates": True,
                    "strip_solvent": True,
                    "boresch": {"apply_red"},
                    "rmsd": {"apply_red"},
                    "separation": {"apply_red"},
                    "trajectory_interval_steps": True,
                    "production_trajectory_interval_steps": True,
                }
            },
        )
        if not include_anchors:
            del data["restraints"]["boresch"]["anchors"]
        for entry in data["inputs"].values():  # target, receptor, glue, waters
            for key in ("prm7", "rst7", "sdf", "mol2"):
                if isinstance(entry, dict) and entry.get(key) is not None:
                    entry[key] = _file_digest(entry[key])
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()
