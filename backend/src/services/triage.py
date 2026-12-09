"""Return bounded, ordered review candidates from a completed computation."""
from src.enums import RunState
from src.errors import Problem
from src.models import runs
from src.services.runs import detail


def candidates(run_id, limit, offset):
    run = detail(run_id)
    if run["state"] != RunState.SUCCEEDED:
        raise Problem(409, "triage_not_ready", "Triage requires a successful run.")
    result = run["report"]
    handoff = result["handoff"]
    flagged = [record for record in result["artifact"]["records"] if record["review"]]
    return {
        "run_id": run["id"],
        "next_action": handoff["action"],
        "status": handoff["status"],
        "report_sha256": runs.certified_digest(run),
        "review_protocol": result["review_protocol"],
        "selected_penalty": result["calibration"]["selected_penalty"],
        "total": len(flagged),
        "offset": offset,
        "items": flagged[offset:offset + limit],
    }
