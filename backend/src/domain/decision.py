"""Handoff criterion for 光盘代读驱动兼容判定."""


RULE = {"metric": 'balanced_accuracy', "operator": '>=', "threshold": 0.82,
        "success_action": 'assign_bulk_read_drive', "fallback_action": 'repeat_reference_disc_probe'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
