"""Tests for the per-stage GPU-hours report.

The sample logs here reproduce real OpenMM StateDataReporter output: a header
that is not the first line, tab separation, quoted names, and different column
sets per job type.
"""

import csv

import pytest

from gluebind.analysis.context import AnalysisContext
from gluebind.analysis.gpu_hours import (
    FIELDNAMES,
    aggregate_by_stage,
    describe_job,
    gpu_hours_for_job,
    gpu_hours_rows,
    parse_state_data,
    report_gpu_hours,
    write_gpu_hours,
)


def _header(*names):
    """A StateDataReporter header: quoted names, tab separated, '#' prefixed."""
    return "#" + "\t".join(f'"{name}"' for name in names)


def _row(*values):
    return "\t".join(str(v) for v in values)


# A window job: workers print their own notes before the header, and the
# column set differs from production (kinetic/total energy, box volume).
WINDOW_LOG = (
    "\n".join(
        [
            "gluebind: joined 3 solute molecules (3390 atoms) into one unit",
            _header(
                "Progress (%)",
                "Step",
                "Time (ps)",
                "Potential Energy (kJ/mole)",
                "Kinetic Energy (kJ/mole)",
                "Total Energy (kJ/mole)",
                "Temperature (K)",
                "Box Volume (nm^3)",
                "Density (g/mL)",
                "Speed (ns/day)",
                "Time Remaining",
            ),
            _row(
                "0.4%",
                10000,
                40.0,
                -753387.8,
                135941.4,
                -617446.4,
                299.8,
                545.5,
                1.0016,
                0,
                "--",
            ),
            _row(
                "50.0%",
                1375000,
                5500.0,
                -753900.1,
                136100.0,
                -617800.1,
                300.9,
                545.5,
                1.0016,
                949,
                "0:30",
            ),
            _row(
                "100.0%",
                2750000,
                11000.0,
                -753492.1,
                136756.2,
                -616735.9,
                301.6,
                545.5,
                1.0016,
                949,
                "0:00",
            ),
        ]
    )
    + "\n"
)

# A production job: fewer columns.
PRODUCTION_LOG = (
    "\n".join(
        [
            _header(
                "Progress (%)",
                "Step",
                "Time (ps)",
                "Potential Energy (kJ/mole)",
                "Temperature (K)",
                "Density (g/mL)",
                "Speed (ns/day)",
                "Time Remaining",
            ),
            _row("0.8%", 10000, 40.0, -645147.0, 302.6, 1.0157, 0, "--"),
            _row("100.0%", 1250000, 5000.0, -645719.9, 300.2, 1.0157, 1060, "0:00"),
        ]
    )
    + "\n"
)

MINIMISATION_LOG = "Minimising 10000 steps\nDone.\n"


def _job(tmp_path, relative, text, name="slurm-1234.out"):
    job_dir = tmp_path / relative
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / name).write_text(text)
    return job_dir


# ---- parsing ---------------------------------------------------------------


def test_parse_finds_a_header_that_is_not_the_first_line(tmp_path):
    path = tmp_path / "slurm-1.out"
    path.write_text(WINDOW_LOG)

    rows = parse_state_data(path)

    assert len(rows) == 3
    assert rows[-1]["Speed (ns/day)"] == "949"
    assert rows[-1]["Time (ps)"] == "11000.0"


def test_parse_reads_differing_column_sets_by_name(tmp_path):
    """Window and production jobs report different columns, so position-based
    parsing would read the wrong field for one of them."""
    window = tmp_path / "w.out"
    window.write_text(WINDOW_LOG)
    production = tmp_path / "p.out"
    production.write_text(PRODUCTION_LOG)

    assert parse_state_data(window)[-1]["Speed (ns/day)"] == "949"
    assert parse_state_data(production)[-1]["Speed (ns/day)"] == "1060"


def test_parse_returns_none_without_state_data(tmp_path):
    path = tmp_path / "min.out"
    path.write_text(MINIMISATION_LOG)
    assert parse_state_data(path) is None


def test_a_requeued_job_uses_its_last_block(tmp_path):
    """A resubmitted job appends a second block; the first is a dead attempt."""
    path = tmp_path / "slurm-1.out"
    path.write_text(WINDOW_LOG + PRODUCTION_LOG)

    rows = parse_state_data(path)

    assert rows[-1]["Speed (ns/day)"] == "1060"
    assert len(rows) == 2  # only the production block


def test_comma_separated_state_data_is_read(tmp_path):
    """A file reporter would use the default comma rather than the tab the
    stdout copies are configured with."""
    path = tmp_path / "state_data.csv"
    path.write_text(
        '#"Progress (%)","Step","Time (ps)","Speed (ns/day)"\n'
        "50.0%,10000,40.0,0\n"
        "100.0%,20000,5000.0,480\n"
    )

    rows = parse_state_data(path)

    assert rows[-1]["Speed (ns/day)"] == "480"


# ---- the GPU-hours arithmetic ----------------------------------------------


def test_gpu_hours_from_simulated_time_and_speed(tmp_path):
    path = tmp_path / "slurm-1.out"
    path.write_text(PRODUCTION_LOG)

    measured = gpu_hours_for_job(path)

    # 5 ns at 1060 ns/day -> 5/1060 days -> 0.1132 h
    assert measured["simulated_ns"] == pytest.approx(5.0)
    assert measured["speed_ns_per_day"] == pytest.approx(1060.0)
    assert measured["gpu_hours"] == pytest.approx(5.0 / 1060.0 * 24.0)


def test_the_opening_zero_speed_row_is_not_used(tmp_path):
    """The reporter always writes 0 ns/day on its first row, which would divide
    by zero and otherwise look like an infinitely expensive job."""
    path = tmp_path / "slurm-1.out"
    path.write_text('#"Progress (%)"\t"Time (ps)"\t"Speed (ns/day)"\n0.4%\t40.0\t0\n')
    assert gpu_hours_for_job(path) is None


def test_a_job_without_state_data_contributes_nothing(tmp_path):
    path = tmp_path / "min.out"
    path.write_text(MINIMISATION_LOG)
    assert gpu_hours_for_job(path) is None


# ---- attribution -----------------------------------------------------------


def test_a_window_is_attributed_to_its_cv_stage(tmp_path):
    described = describe_job(
        tmp_path, tmp_path / "rmsd" / "target_bulk" / "run_02" / "1.8A"
    )

    assert described["group"] == "rmsd"
    assert described["stage"] == "rmsd/target_bulk"
    assert described["replicate"] == 2


def test_a_replicate_directory_is_not_mistaken_for_a_stage(tmp_path):
    """smd/run_01 is one pull of the smd stage, not a stage called run_01."""
    described = describe_job(tmp_path, tmp_path / "smd" / "run_01")

    assert described["stage"] == "smd"
    assert described["replicate"] == 1


def test_prep_jobs_collapse_into_one_stage(tmp_path):
    described = describe_job(
        tmp_path, tmp_path / "prep" / "run_01" / "equilibration" / "04_production"
    )
    assert described["stage"] == "prep"


# ---- the report ------------------------------------------------------------


def test_rows_cover_every_job_that_reported_a_speed(tmp_path):
    _job(tmp_path, "rmsd/target_bulk/run_01/0A", WINDOW_LOG)
    _job(tmp_path, "rmsd/target_bulk/run_01/0.2A", WINDOW_LOG)
    _job(tmp_path, "prep/run_01/equilibration/04_production", PRODUCTION_LOG)
    _job(tmp_path, "prep/run_01/equilibration/01_minimisation", MINIMISATION_LOG)

    rows = gpu_hours_rows(tmp_path)

    assert len(rows) == 3  # minimisation reports no speed
    assert {r["stage"] for r in rows} == {"rmsd/target_bulk", "prep"}


def test_each_job_is_counted_once_despite_several_matching_globs(tmp_path):
    """A job directory holding both a state_data.csv and a slurm capture is one
    job, not two."""
    job = _job(tmp_path, "rmsd/target_bulk/run_01/0A", WINDOW_LOG)
    (job / "state_data.csv").write_text(PRODUCTION_LOG)

    assert len(gpu_hours_rows(tmp_path)) == 1


def test_analysis_output_is_not_scanned_as_a_job(tmp_path):
    _job(tmp_path, "rmsd/target_bulk/run_01/0A", WINDOW_LOG)
    _job(tmp_path, "analysis/smd", WINDOW_LOG, name="stray.out")

    assert {r["stage"] for r in gpu_hours_rows(tmp_path)} == {"rmsd/target_bulk"}


def test_stages_are_totalled_most_expensive_first():
    rows = [
        {"stage": "boresch/phiA", "group": "boresch", "gpu_hours": 1.0},
        {"stage": "separation/separation", "group": "separation", "gpu_hours": 9.0},
        {"stage": "boresch/phiA", "group": "boresch", "gpu_hours": 2.0},
    ]

    totals = aggregate_by_stage(rows)

    assert [t["stage"] for t in totals] == ["separation/separation", "boresch/phiA"]
    assert totals[1]["gpu_hours"] == pytest.approx(3.0)
    assert totals[1]["jobs"] == 2


def test_write_gpu_hours_has_the_declared_columns(tmp_path):
    _job(tmp_path, "rmsd/target_bulk/run_01/0A", WINDOW_LOG)
    rows = gpu_hours_rows(tmp_path)
    path = write_gpu_hours(rows, tmp_path / "gpu_hours.csv")

    with open(path) as handle:
        loaded = list(csv.DictReader(handle))
    assert set(loaded[0]) == set(FIELDNAMES)


def test_report_writes_a_csv_and_a_chart(tmp_path):
    _job(tmp_path, "rmsd/target_bulk/run_01/0A", WINDOW_LOG)
    _job(tmp_path, "separation/separation/run_01/1nm", PRODUCTION_LOG)
    ctx = AnalysisContext(tmp_path, config=None)

    report = report_gpu_hours(ctx)

    assert report["csv"].is_file()
    assert report["plot"] is not None and report["plot"].is_file()
    assert report["total_gpu_hours"] > 0


def test_a_run_with_no_md_yet_writes_no_chart(tmp_path):
    """An empty bar chart says less than no chart at all."""
    report = report_gpu_hours(AnalysisContext(tmp_path, config=None))

    assert report["plot"] is None
    assert report["csv"].is_file()  # the empty table is still written
    assert report["total_gpu_hours"] == 0
