"""Route optical media by the linear support-vector margin of a drive probe."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.domain.numeric import binary_labels, matrix, number


CHANNELS = ("c2_errors", "retry_rate", "seek_jitter_ms", "read_speed_x")
BULK_MARGIN = 0.45


def evaluate(rows, params):
    data = matrix(rows, CHANNELS)
    labels = binary_labels(rows, "accepted")
    train, test = train_test_split(np.arange(len(rows)), test_size=0.27, stratify=labels, random_state=26)
    if (np.std(data[train], axis=0) > 1e-9).sum() < 2:
        raise ValueError("The drive calibration requires variation in at least two probe measurements.")
    scaler = StandardScaler().fit(data[train])
    scaled = scaler.transform(data[test])
    model = LinearSVC(C=params.penalty, class_weight="balanced", dual=False, random_state=13)
    model.fit(scaler.transform(data[train]), labels[train])
    signed = model.decision_function(scaled)
    accepted = signed >= 0
    weights = model.coef_.ravel()
    return {
        "metrics": {
            "balanced_accuracy": number(balanced_accuracy_score(labels[test], accepted)),
            "bulk_release_count": int(np.count_nonzero(signed >= BULK_MARGIN)),
            "marginal_probe_count": int(np.count_nonzero(np.abs(signed) < BULK_MARGIN)),
        },
        "diagnostics": {
            "standardized_weights": dict(zip(CHANNELS, map(number, weights))),
            "margin_intercept": number(model.intercept_[0]),
            "held_out_confusion_matrix": confusion_matrix(labels[test], accepted, labels=[0, 1]).tolist(),
            "bulk_read_minimum_margin": BULK_MARGIN,
        },
        "records": [
            {
                "id": rows[index]["id"],
                "compatibility_margin": number(score),
                "probe_route": "bulk_reader" if score >= BULK_MARGIN else "reference_probe",
                "measured_accepted": int(labels[index]),
                "largest_margin_contributor": CHANNELS[int(np.argmax(np.abs(standardized * weights)))],
                "review": bool(score < BULK_MARGIN or labels[index] == 0),
            }
            for index, score, standardized in zip(test, signed, scaled)
        ],
    }
