# Getting started

This page walks through a complete calculation from scratch: preparing inputs,
writing a configuration, running the sampling on a cluster, and analysing the
result. Every step is given for both the command line and the Python API.

For the method behind it, see [Theory](theory.md).

## Before you start

Install GlueBind and the WHAM binary the analysis needs:

```shell
make env             # creates the "gluebind" conda environment
conda activate gluebind
make wham            # compiles Grossfield WHAM into $CONDA_PREFIX/bin
```

GlueBind is distributed from source into a conda environment rather than from
PyPI, because it drives BioSimSpace, AmberTools, GROMACS and OpenMM.

!!! warning "You need a GPU cluster"
    A single calculation submits hundreds of umbrella-sampling windows and
    accumulates microseconds of sampling. GlueBind is designed to run against a
    Slurm or Grid Engine queue with GPU nodes; `LocalBackend` exists for testing,
    not for production.

## Step 1: Parameterise your inputs

**GlueBind does not parameterise your proteins - you generate the Amber
parameter and coordinate files yourself**, before anything else. GlueBind takes
a `.prm7`/`.rst7` pair for each protein and builds the complex from them.

Useful references:

- [Amber tutorial on protein parameterisation](https://ambermd.org/tutorials/pengfei/index.php) -
  the standard route from a PDB structure to `.prm7`/`.rst7`.
- [ZAFF tutorial for Zn parameterisation](https://ambermd.org/tutorials/advanced/tutorial20/ZAFF.php) -
  needed for zinc-containing systems such as CRBN, where a non-bonded zinc model
  is inadequate.
- [BioSimSpace system setup tutorial](https://github.com/OpenBioSim/biosimspace_tutorials/blob/main/01_introduction/02_molecular_setup.md) -
  parameterisation and solvation through the same toolkit GlueBind uses
  internally.

What GlueBind expects:

| Input | Format | Notes |
| --- | --- | --- |
| Receptor | `.prm7` + `.rst7` | Parameterised, **unsolvated** |
| Target | `.prm7` + `.rst7` | Parameterised, **unsolvated** |
| Glue | `.sdf` or `.mol2` | Optional; omit for a binary complex |
| Crystal waters | `.prm7` + `.rst7` | Optional; waters you want preserved |

Two points that catch people out:

- **Supply the partners unsolvated.** GlueBind solvates the assembled complex
  and each isolated partner itself, using the `prep` settings. Pre-solvated
  inputs will break assembly.
- **The glue is parameterised for you** with OpenFF, from the SDF or MOL2. Only
  the proteins and crystal waters need Amber parameters. The glue residue must
  be named `MOL`.

Write your selections against these **input** topologies, not against the
assembled complex - GlueBind maps them across for you and raises if the mapping
is ambiguous.

## Step 2: Lay out the directory

GlueBind's defaults assume this layout, so following it keeps the configuration
to a couple of lines:

```
my_system/
├── config.yaml
└── inputs/
    ├── receptor.prm7
    ├── receptor.rst7
    ├── target.prm7
    ├── target.rst7
    └── glue.sdf
```

Paths in `config.yaml` resolve relative to the YAML file, so the whole directory
stays portable.

## Step 3: Write the configuration

With the layout above, a complete configuration is two lines. Every other
setting takes its default.

=== "Ternary complex"

    ```yaml title="config.yaml"
    inputs:
      glue: {}
    ```

=== "Binary complex"

    ```yaml title="config.yaml"
    inputs: {}
    ```

=== "Non-default paths"

    ```yaml title="config.yaml"
    inputs:
      receptor:
        prm7: structures/crbn.prm7
        rst7: structures/crbn.rst7
      target:
        prm7: structures/ck1a.prm7
        rst7: structures/ck1a.rst7
      glue:
        sdf: structures/lenalidomide.sdf
        assign_to: receptor
      waters:
        prm7: structures/waters.prm7
        rst7: structures/waters.rst7
    ```

That really is enough to run. The defaults you have just accepted are:

| Setting | Default | Meaning |
| --- | --- | --- |
| `restraints.rmsd_cvs` | `[]` | One all-C$_\alpha$ RMSD restraint per protein |
| `restraints.boresch.anchors` | `auto` | Anchors chosen per replicate from the equilibration trajectory |
| `sampling.ensemble_size` | `3` | Three independent replicates |
| `sampling.ensemble_from` | `windows` | Replicates diverge at the window stage |
| `prep.equilibration_ns` | `50.0` | Production equilibration before sampling |
| `sampling.rmsd.sampling_time_ns` | `20.0` | Per-window sampling for RMSD stages |
| `sampling.boresch.sampling_time_ns` | `5.0` | Per-window sampling for each Boresch DoF |
| `sampling.separation.sampling_time_ns` | `30.0` | Per-window sampling along $r$ |

To see everything you can change, copy the annotated template:

```shell
cp $(python -c "import gluebind, pathlib; print(pathlib.Path(gluebind.__file__).parent)")/data/default_config.yaml config.yaml
```

## Step 4: Configure the scheduler

Scheduler settings are **cluster-specific** and live in a separate YAML file
from `config.yaml`. Keeping them apart is what makes a calculation config
portable between machines - never put queues, accounts, modules or user paths
into `config.yaml`.

The file must declare its `type`, which is how the CLI picks a backend.

=== "Slurm"

    ```yaml title="slurm_config.yaml"
    type: slurm
    partition: gpu
    time: "24:00:00"
    memory: 24G
    gres: gpu:1
    output: slurm-%A.%a.out
    extra_options:
      cpus-per-task: "8"
    ```

=== "Grid Engine"

    ```yaml title="grid_engine_config.yaml"
    type: grid_engine
    queue: gpu
    time: "24:00:00"
    memory: 24G
    resources: {gpu: "1"}
    preamble:
      - . /etc/profile.d/modules.sh
      - module load cuda
      - source /home/USER/miniconda3/etc/profile.d/conda.sh
      - conda activate gluebind
    ```

The `preamble` runs at the top of every job script, so it is where you
initialise modules and activate the environment on sites that do not inherit it.

!!! note "Grid Engine working directories"
    GlueBind writes a script in each job's working directory and invokes `qsub`
    from that directory, so `#$ -cwd` selects the right workspace. Completion
    still requires the expected result artifact on the shared filesystem -
    a job vanishing from `qstat` is never treated as success.

## Step 5: Run

`run()` prepares the system if needed, then works through every sampling stage:
RMSD stages, the five Boresch DoFs sequentially, steered MD, then separation.
It **blocks until the whole calculation finishes**, which will be days, so
detach it.

=== "Command line"

    ```shell
    nohup gluebind run \
      --config config.yaml \
      --backend slurm_config.yaml \
      > gluebind_run.out 2>&1 &
    ```

=== "Python"

    ```python title="run.py"
    from gluebind import Calculation, SlurmBackend, SlurmConfig

    slurm = SlurmConfig.load("slurm_config.yaml")
    calc = Calculation.from_config(
        "config.yaml",
        SlurmBackend(slurm),
        scheduler_config=slurm,
    )
    calc.run()
    ```

    ```shell
    nohup python run.py > gluebind_run.out 2>&1 &
    ```

Swap `SlurmBackend`/`SlurmConfig` for `GridEngineBackend`/`GridEngineConfig` on
a Grid Engine site. The same object must be passed to both the backend and
`scheduler_config`, since it carries the polling and throttling settings as well
as the submission ones.

**`run()` is resumable.** Rerun the identical command after a crash, a timeout
or a `kill` and it reuses finished windows and resubmits only what is missing.
Progress is tracked in `.gluebind-state.json` and success is decided from
results on disk, never from scheduler state.

### Preparing without sampling

To parameterise, solvate and equilibrate but submit no umbrella sampling - worth
doing first on a new system, to check assembly:

=== "Command line"

    ```shell
    gluebind prep --config config.yaml --backend slurm_config.yaml
    ```

=== "Python"

    ```python
    calc.prepare()
    ```

### Stopping a run

=== "Command line"

    ```shell
    gluebind kill --config config.yaml --backend slurm_config.yaml
    ```

=== "Python"

    ```python
    calc.kill()
    ```

This cancels queued and running jobs and blocks further submission. Finished
work is kept, so running again resumes.

## Step 6: Analyse

Analysis runs on your own machine and needs no scheduler - just the `wham`
binary on `PATH`.

=== "Command line"

    ```shell
    gluebind analyse --config config.yaml
    ```

=== "Python"

    ```python
    result = calc.analyse()
    print(result["dg_bind"], "+/-", result["dg_bind_sem"], "kcal/mol")
    ```

This writes `outputs/analysis/analysis.json` with the binding free energy and
its decomposition, plus QC plots and reports alongside it:

```json
{
  "dg_bind": -12.4,
  "dg_bind_sem": 0.8,
  "dg_rmsd": 3.6,
  "dg_boresch": -0.2,
  "dg_sep": -23.2,
  "dg_corr": 7.4,
  "dg_per_replicate": [-11.9, -12.8, -12.5]
}
```

See [Theory](theory.md) for what each term means and how they combine.

## What gets written

Everything lands under `outputs/` beside your config:

```
outputs/
├── .gluebind-state.json   # job handles, anchors, resume state
├── config_resolved.yaml   # the fully resolved configuration, echoed
├── gluebind.log           # driver log
├── prep/                  # parameterisation, solvation, equilibration
│   └── run_01/            # per-replicate anchors, RMSF reports
├── rmsd/                  # RMSD stages, one directory per CV per state
├── boresch/               # one directory per DoF
├── smd/                   # steered-MD pull jobs
├── smd_frames/            # snapshots seeding the separation windows
├── separation/            # separation windows
└── analysis/              # analysis.json, PMFs, QC plots
```

## Next steps

Once you have a number, these are the follow-ups worth running:

=== "Command line"

    ```shell
    # Has each leg stopped moving with more sampling?
    gluebind convergence --config config.yaml

    # Patch a stage whose window overlap was poor
    gluebind add-windows --config config.yaml \
      --cv separation --stage separation --centres 3.05 3.10 3.15

    # Cheap end-point estimate from the production trajectory
    gluebind mmgbsa --config config.yaml --backend slurm_config.yaml
    ```

=== "Python"

    ```python
    calc.convergence()
    calc.add_windows("separation", "separation", [3.05, 3.10, 3.15])
    calc.mmgbsa()
    ```

`add_windows` records the windows but submits nothing - rerun `run` to sample
them, then analyse again.

!!! tip "Check the separation PMF plateaued"
    The most common cause of an overestimated affinity is a separation PMF still
    climbing at the outermost window, which leaves the partners interacting at
    $r^*$. The QC reports flag it; extend the range with `add-windows` rather
    than accepting the number.
