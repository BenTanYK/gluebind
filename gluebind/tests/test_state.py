"""Tests for the .gluebind-state.json run-state persistence."""

import json

import pytest

from gluebind.state import SCHEMA_VERSION, STATE_FILENAME, RunState, now_utc_iso


def _state(tmp_path) -> RunState:
    return RunState(
        calc_id="c1",
        submitted_at=now_utc_iso(),
        config_hash="abc123",
        anchorless_config_hash="def456",
        config_path=str(tmp_path),
    )


def test_save_load_roundtrip(tmp_path):
    rs = _state(tmp_path)
    rs.boresch_eq_values[1] = {"thetaA": 0.85}
    rs.handles = {"thetaA": {1: {"0.85rad": "1"}, 2: {"0.9rad": "2"}}}
    rs.auxiliary_handles = {"restraint_resolution_run_01": ["3"]}
    rs.superseded_handles = ["4"]
    rs.backend_extra = {"batch_id": "b1", "s3_prefix": "gluebind-batch/x"}
    rs.save(tmp_path)
    assert (tmp_path / STATE_FILENAME).exists()
    assert RunState.load(tmp_path) == rs


def test_save_is_atomic_no_tmp_left(tmp_path):
    _state(tmp_path).save(tmp_path)
    assert list(tmp_path.glob(".gluebind-state.*.tmp")) == []


def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunState.load(tmp_path)


@pytest.mark.parametrize("schema_version", [None, 0, SCHEMA_VERSION + 1])
def test_noncurrent_schema_rejected(tmp_path, schema_version):
    _state(tmp_path).save(tmp_path)
    path = tmp_path / STATE_FILENAME
    data = json.loads(path.read_text())
    if schema_version is None:
        del data["schema_version"]
    else:
        data["schema_version"] = schema_version
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="requires v1"):
        RunState.load(tmp_path)


def test_backend_extra_defaults_empty(tmp_path):
    assert _state(tmp_path).backend_extra == {}


def test_anchor_state_roundtrip_and_rejects_malformed_values(tmp_path):
    # One anchor set per replicate: with ensemble equilibration each resolves its
    # own from its own trajectory.
    rs = _state(tmp_path)
    rs.anchors = {
        1: {"b": 10, "c": 11, "B": 12, "C": 13},
        2: {"b": 20, "c": 21, "B": 22, "C": 23},
    }
    rs.save(tmp_path)
    assert RunState.load(tmp_path).anchors == rs.anchors

    path = tmp_path / STATE_FILENAME
    data = json.loads(path.read_text())
    data["anchors"] = {"1": {"b": 10, "c": 11, "B": 12, "C": "13"}}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="anchor"):
        RunState.load(tmp_path)


def test_anchor_state_rejects_a_partial_anchor_set(tmp_path):
    # Three of four anchors would silently change the restraint geometry.
    rs = _state(tmp_path)
    rs.save(tmp_path)
    path = tmp_path / STATE_FILENAME
    data = json.loads(path.read_text())
    data["anchors"] = {"1": {"b": 10, "c": 11, "B": 12}}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="anchor"):
        RunState.load(tmp_path)
