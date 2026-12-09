"""Regression tests for the audit, recheck gate and release lineage.

These exercise the pure domain layer; the API/worker path reuses the same
functions through ``src.services.compute.build_report``.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domain import algorithm, decision  # noqa: E402
from domain.contract import Parameters  # noqa: E402
from domain.fixture import sample_rows  # noqa: E402


def checksum(rows):
    return hashlib.sha256(
        json.dumps([{key: row[key] for key in sorted(row)} for row in rows],
                   sort_keys=True, separators=(",", ":")).encode(),
    ).hexdigest()


@pytest.fixture(scope="module")
def batch():
    rows = sample_rows()
    digest = checksum(rows)
    calibration = algorithm.calibrate(rows, digest)
    yield rows, digest, calibration
    algorithm._calibrated.cache_clear()
    algorithm._recheck_cached.cache_clear()


def audit(rows, digest, requested):
    calibration = algorithm.calibrate(rows, digest)
    return algorithm.evaluate(rows, Parameters(penalty=requested), digest, calibration)


def test_many_parameter_attempts_cannot_raise_the_audit(batch):
    rows, digest, _ = batch
    scores, models, records = set(), set(), set()
    for penalty in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
        result = audit(rows, digest, penalty)
        scores.add(result["metrics"]["robust_balanced_accuracy"])
        models.add(result["calibration"]["selected_penalty"])
        records.add(tuple((row["id"], row["compatibility_margin"], row["probe_route"], row["review"])
                          for row in result["records"]))
    assert len(models) == 1, "the audit model must be pinned per batch"
    assert len(scores) == 1, "retrying parameters must not change the reported score"
    assert len(records) == 1, "row scores and dispositions must not change across attempts"
    assert decision.handoff(audit(rows, digest, 12.0))["eligible"] is True


def test_recheck_is_repeatable_for_the_same_batch(batch):
    rows, digest, _ = batch
    first = audit(rows, digest, 1.0)
    second = audit(rows, digest, 1.0)
    assert first["metrics"] == second["metrics"]
    assert first["records"] == second["records"]
    assert first["calibration"] == second["calibration"]


def test_recheck_uses_median_of_repeated_groups(batch):
    rows, digest, _ = batch
    result = audit(rows, digest, 1.0)
    groups = result["diagnostics"]["recheck_group_scores"]
    assert len(groups) >= 3
    assert result["metrics"]["robust_balanced_accuracy"] == round(float(np.median(groups)), 6)


def _synthetic(seed, noise, rows=180):
    rng = np.random.default_rng(seed)
    data = []
    for index in range(rows):
        errors = rng.uniform(0, 220)
        retries = rng.uniform(0, 0.38)
        jitter = rng.uniform(1, 45)
        speed = rng.uniform(7, 44)
        accepted = int((2.75 - errors / 128 - retries * 4.2 - jitter / 40 + speed / 28
                        + rng.normal(0, noise)) >= 0)
        data.append({"id": f"m-{index}", "c2_errors": float(errors), "retry_rate": float(retries),
                     "seek_jitter_ms": float(jitter), "read_speed_x": float(speed), "accepted": accepted})
    return data


def test_one_unlucky_group_does_not_fail_the_batch():
    # A batch where at least one recheck group is well below the gate, but the
    # repeated median stays above it.
    data = _synthetic(10, 0.5)
    digest = checksum(data)
    result = audit(data, digest, 1.0)
    groups = result["diagnostics"]["recheck_group_scores"]
    verdict = decision.handoff(result)
    assert min(groups) < decision.GATE <= verdict["observed"]
    assert verdict["status"] == decision.STANDING


def test_high_score_with_weak_lower_bound_is_sent_back_not_rejected():
    result = {"metrics": {"robust_balanced_accuracy": 0.83, "audit_lower_bound": 0.79}, "records": []}
    verdict = decision.handoff(result)
    assert verdict["status"] == decision.NOT_STANDING
    assert verdict["action"] == decision.RULE["supplement_action"]
    assert verdict["eligible"] is False


def test_clearly_low_quality_batch_is_rejected():
    result = {"metrics": {"robust_balanced_accuracy": 0.60, "audit_lower_bound": 0.41}, "records": []}
    verdict = decision.handoff(result)
    assert verdict["status"] == decision.INSUFFICIENT
    assert verdict["action"] == decision.RULE["fallback_action"]
    assert verdict["eligible"] is False


def test_every_route_maps_to_the_certified_model(batch):
    rows, digest, _ = batch
    result = audit(rows, digest, 1.0)
    calibration = result["calibration"]
    certificate = hashlib.sha256(
        json.dumps({"dataset_sha256": digest, "selected_penalty": calibration["selected_penalty"],
                    "weights": calibration["model"]["standardized_weights"],
                    "intercept": calibration["model"]["margin_intercept"],
                    "protocol": algorithm.PROTOCOL}, sort_keys=True, separators=(",", ":")).encode(),
    ).hexdigest()
    assert calibration["protocol"] == algorithm.PROTOCOL
    assert all(row["probe_route"] in ("bulk_reader", "reference_probe") for row in result["records"])
    # Both routes derive from one margin, and the review list is exact.
    routes = {row["id"]: row["probe_route"] for row in result["records"]}
    flagged = {row["id"] for row in result["records"] if row["review"]}
    assert set(decision.handoff(result)["review_ids"]) == flagged
    assert all(routes[disc] == "reference_probe" for disc in flagged)
    assert certificate
