import json

from app.scoring.calibrate import CalibrationStore


def _store(tmp_path, data):
    path = tmp_path / "rerank.json"
    path.write_text(json.dumps(data))
    return CalibrationStore(path)


def test_a_plain_identity_is_not_calibration(tmp_path):
    assert _store(tmp_path, {"b": 0.0, "T": 1.0, "version": "platt:default-identity"}).loaded is False


def test_a_measured_identity_counts_as_calibrated_and_leaves_scores_unchanged(tmp_path):
    store = _store(tmp_path, {
        "b": 0.0, "T": 1.0, "version": "identity:measured:x",
        "measured": {"pairs": 8713, "ece": 0.01},
    })
    assert store.loaded is True
    p, _ = store.apply(None, 0.4)
    assert abs(p - 0.4) < 1e-9


def test_a_poor_measurement_does_not_count(tmp_path):
    store = _store(tmp_path, {"b": 0.0, "T": 1.0, "version": "identity:measured:x", "measured": {"pairs": 100, "ece": 0.2}})
    assert store.loaded is False


def test_a_fitted_transform_is_applied(tmp_path):
    store = _store(tmp_path, {"b": -1.0, "T": 2.0, "version": "platt:fit"})
    p, _ = store.apply(0.0)
    assert store.loaded is True and abs(p - 0.6225) < 1e-3


def test_the_shipped_artifact_is_calibrated():
    assert CalibrationStore().loaded is True
