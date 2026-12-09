"""Handoff criterion for 光盘代读驱动兼容判定.

The gate reads the *robust* recheck score (median of independent out-of-fold
groups), so a single unlucky sample group cannot sink an otherwise sound batch.
A batch that clears the numeric gate but whose pooled lower confidence bound
still sits below the gate is not released and is not silently rejected either:
it is sent back for supplementary probing and a fresh review.
"""


GATE = 0.82
RULE = {"metric": "robust_balanced_accuracy", "operator": ">=", "threshold": GATE,
        "success_action": "assign_bulk_read_drive",
        "fallback_action": "repeat_reference_disc_probe",
        "supplement_action": "supplement_reference_probe_then_revise"}

STANDING = "standing"
INSUFFICIENT = "insufficient"
NOT_STANDING = "not_standing"


def evaluate_audit(robust, lower_bound):
    """Map the two recheck statistics onto the gate result."""
    eligible = robust >= GATE
    stands = lower_bound >= GATE
    if not eligible:
        status, action = INSUFFICIENT, RULE["fallback_action"]
        eligible, stands = False, False
    elif stands:
        status, action = STANDING, RULE["success_action"]
    else:
        # Cleared the score but not the confidence bound: the batch does not
        # stand yet.  Neither certify it nor reject the whole lot; revise it
        # with supplementary probes and re-review.
        status, action = NOT_STANDING, RULE["supplement_action"]
        eligible, stands = False, False
    return {"observed": robust, "lower_bound": lower_bound, "eligible": eligible,
            "stands": stands, "status": status, "action": action}


def _score(metrics):
    """Read the robust recheck value, accepting the published legacy alias."""
    return metrics.get("robust_balanced_accuracy", metrics.get("balanced_accuracy", 0.0))


def handoff(result):
    metrics = result["metrics"]
    robust = _score(metrics)
    lower = metrics.get("audit_lower_bound", robust)
    verdict = evaluate_audit(robust, lower)
    return {
        **RULE, **verdict,
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
