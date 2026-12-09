"""Route optical media by the linear support-vector margin of a drive probe.

The audit score is a repeated, out-of-fold recheck of a *calibrated* model.  Two
rules keep it honest:

* Calibration never looks at the audit score.  It scores every candidate on the
  same fixed calibration split and keeps the best; ties prefer the smaller
  penalty.  The selected model is a pure function of the batch, so every
  ``penalty`` version (and every repeat of the same run) resolves to exactly one
  model, score, route set and audit certificate.
* The recheck repeatedly holds rows out and scores that pinned model against
  out-of-fold margins.  The reported value is the median of those independent
  groups, which is not dragged down by one unlucky split.  A batch is only
  considered to "stand" when the lower confidence bound of the pooled
  out-of-fold margins also clears the gate.
"""
import hashlib
import json
from functools import lru_cache

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.domain.contract import PENALTY_GRID
from src.domain.numeric import binary_labels, matrix, number


CHANNELS = ("c2_errors", "retry_rate", "seek_jitter_ms", "read_speed_x")
BULK_MARGIN = 0.45

PROTOCOL = "pinned-linear-svc-recheck-v1"
CALIBRATION_FOLDS = 3
RECHECK_REPEATS = 5
RECHECK_FOLDS = 5
BOOTSTRAP_ROUNDS = 200
BOOTSTRAP_PERCENTILE = 5


def seed(dataset_sha256, *parts):
    """A split seed bound to the dataset bytes and the review protocol."""
    payload = json.dumps([PROTOCOL, dataset_sha256, *parts], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def _fit(design, labels, penalty):
    scaler = StandardScaler().fit(design)
    model = LinearSVC(
        C=penalty, class_weight="balanced", dual=False, max_iter=20000, tol=1e-4, random_state=0,
    ).fit(scaler.transform(design), labels)
    return model, scaler


def _fit_score(design, labels, penalty, split_seed):
    split = StratifiedKFold(CALIBRATION_FOLDS, shuffle=True, random_state=split_seed)
    scores = []
    for train, test in split.split(design, labels):
        model, scaler = _fit(design[train], labels[train], penalty)
        predicted = model.decision_function(scaler.transform(design[test])) >= 0
        scores.append(balanced_accuracy_score(labels[test], predicted))
    return penalty, float(np.mean(scores))


@lru_cache(maxsize=64)
def _calibrated(dataset_sha256, design_bytes, labels_bytes, shape):
    """Pure, memoized calibration keyed by the immutable batch bytes.

    Runs of the same batch share one certificate regardless of how many
    parameter versions the analyst submits, and the cached value is identical
    to what a cold process would compute.
    """
    design = np.frombuffer(design_bytes, dtype=float).reshape(shape)
    labels = np.frombuffer(labels_bytes, dtype=np.int64)
    split_seed = seed(dataset_sha256, "calibration")
    results = [_fit_score(design, labels, penalty, split_seed) for penalty in PENALTY_GRID]
    # Highest mean out-of-fold accuracy wins; ties prefer the smaller penalty.
    ordered = sorted(results, key=lambda item: (-round(item[1], 12), item[0]))
    selected = ordered[0][0]
    evidence = {str(penalty): number(value) for penalty, value in sorted(results)}
    model, scaler = _fit(design, labels, selected)
    weights = model.coef_.ravel()
    return {
        "protocol": PROTOCOL,
        "selected_penalty": selected,
        "selection": {
            "folds": CALIBRATION_FOLDS,
            "candidates": [str(penalty) for penalty in PENALTY_GRID],
            "mean_group_scores": evidence,
            "seed": split_seed,
        },
        "model": {
            "standardized_weights": dict(zip(CHANNELS, map(number, weights))),
            "margin_intercept": number(model.intercept_[0]),
            "scaler_mean": [number(value) for value in scaler.mean_],
            "scaler_scale": [number(value) for value in scaler.scale_],
        },
    }


def dataset_digest(rows):
    """Canonical content hash used when no dataset checksum is supplied."""
    payload = json.dumps([{key: row[key] for key in sorted(row)} for row in rows],
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def calibrate(rows, dataset_sha256=None):
    """Select the transport parameter without ever consulting the audit score.

    The selection is a deterministic map of the dataset bytes, so submitting the
    same batch with a different ``penalty`` cannot buy a better model.  The
    requested value never reaches this function.
    """
    dataset_sha256 = dataset_sha256 or dataset_digest(rows)
    design = np.ascontiguousarray(matrix(rows, CHANNELS) if rows else np.empty((0, len(CHANNELS))))
    labels = np.ascontiguousarray(binary_labels(rows, "accepted").astype(np.int64))
    return _calibrated(dataset_sha256, design.tobytes(), labels.tobytes(), design.shape)


def _recheck_repeat(design, labels, penalty, split_seed):
    split = StratifiedKFold(RECHECK_FOLDS, shuffle=True, random_state=split_seed)
    margins = np.empty(len(labels))
    for train, test in split.split(design, labels):
        model, scaler = _fit(design[train], labels[train], penalty)
        margins[test] = model.decision_function(scaler.transform(design[test]))
    return margins


@lru_cache(maxsize=64)
def _recheck_cached(dataset_sha256, selected_penalty, design_bytes, labels_bytes, shape):
    design = np.frombuffer(design_bytes, dtype=float).reshape(shape)
    labels = np.frombuffer(labels_bytes, dtype=np.int64)
    seeds = [seed(dataset_sha256, "recheck", repeat) for repeat in range(RECHECK_REPEATS)]
    margins = np.asarray(
        [_recheck_repeat(design, labels, selected_penalty, split_seed) for split_seed in seeds], dtype=float,
    )
    groups = [balanced_accuracy_score(labels, group >= 0) for group in margins]
    pooled = margins.mean(axis=0)
    rng = np.random.default_rng(seed(dataset_sha256, "bootstrap"))
    positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    bootstrap = []
    for _ in range(BOOTSTRAP_ROUNDS):
        picked = np.concatenate((rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))))
        bootstrap.append(balanced_accuracy_score(labels[picked], pooled[picked] >= 0))
    return {
        "groups": [number(value) for value in groups],
        "robust": number(np.median(groups)),
        "aggregate": number(balanced_accuracy_score(labels, pooled >= 0)),
        "lower_bound": number(np.percentile(bootstrap, BOOTSTRAP_PERCENTILE)),
        "confusion": confusion_matrix(labels, pooled >= 0, labels=[0, 1]).tolist(),
    }


def recheck(rows, dataset_sha256=None, calibration=None):
    """Repeated out-of-fold certificate for the pinned calibration."""
    dataset_sha256 = dataset_sha256 or dataset_digest(rows)
    if calibration is None:
        calibration = calibrate(rows, dataset_sha256)
    design = np.ascontiguousarray(matrix(rows, CHANNELS) if rows else np.empty((0, len(CHANNELS))))
    labels = np.ascontiguousarray(binary_labels(rows, "accepted").astype(np.int64))
    return _recheck_cached(
        dataset_sha256, calibration["selected_penalty"], design.tobytes(), labels.tobytes(), design.shape,
    )


def _inference(rows, calibration):
    design = matrix(rows, CHANNELS)
    weights = np.asarray([calibration["model"]["standardized_weights"][channel] for channel in CHANNELS], dtype=float)
    mean = np.asarray(calibration["model"]["scaler_mean"], dtype=float)
    scale = np.asarray(calibration["model"]["scaler_scale"], dtype=float)
    intercept = float(calibration["model"]["margin_intercept"])
    standardized = (design - mean) / scale
    return design, standardized, standardized @ weights + intercept, weights


def infer(rows, calibration):
    """Public, side-effect-free scoring for one calibrated model."""
    _, standardized, scores, weights = _inference(rows, calibration)
    labels = binary_labels(rows, "accepted")
    return [
        {
            "id": rows[index]["id"],
            "compatibility_margin": number(score),
            "probe_route": "bulk_reader" if score >= BULK_MARGIN else "reference_probe",
            "measured_accepted": int(labels[index]),
            "largest_margin_contributor": CHANNELS[int(np.argmax(np.abs(standardized[index] * weights)))],
            "review": bool(score < BULK_MARGIN or labels[index] == 0),
        }
        for index, score in enumerate(scores)
    ]


def evaluate(rows, params, dataset_sha256=None, calibration=None):
    """Score every observation exactly once for the pinned calibration.

    ``params`` is kept in the signature as the submitted request, but the audit
    itself only consumes the calibrated model.  That is what makes the result
    invariant to how many times an analyst tries parameters: all requests for a
    given batch resolve to the same model, score, routes and review list.  The
    submitted value is recorded on the run row, never fed into scoring.
    """
    requested = params.model_dump() if hasattr(params, "model_dump") else params
    dataset_sha256 = dataset_sha256 or dataset_digest(rows)
    if calibration is None:
        calibration = calibrate(rows, dataset_sha256)
    _, _, scores, _ = _inference(rows, calibration)
    certificate = recheck(rows, dataset_sha256, calibration)
    return {
        "requested_parameters": requested,
        "calibration": calibration,
        "metrics": {
            # ``balanced_accuracy`` is retained as the published, stable alias
            # of the robust recheck value; it can never exceed that value.
            "balanced_accuracy": certificate["robust"],
            "robust_balanced_accuracy": certificate["robust"],
            "audit_balanced_accuracy": certificate["aggregate"],
            "audit_lower_bound": certificate["lower_bound"],
            "bulk_release_count": int(np.count_nonzero(scores >= BULK_MARGIN)),
            "marginal_probe_count": int(np.count_nonzero(np.abs(scores) < BULK_MARGIN)),
            "recheck_groups": len(certificate["groups"]),
        },
        "diagnostics": {
            "review_protocol": PROTOCOL,
            "recheck_group_scores": certificate["groups"],
            "standardized_weights": calibration["model"]["standardized_weights"],
            "margin_intercept": calibration["model"]["margin_intercept"],
            "held_out_confusion_matrix": certificate["confusion"],
            "bulk_read_minimum_margin": BULK_MARGIN,
            "bootstrap_percentile": BOOTSTRAP_PERCENTILE,
            "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        },
        "records": infer(rows, calibration),
    }
