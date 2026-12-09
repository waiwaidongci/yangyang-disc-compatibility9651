import json
import logging

from src.database import pool
from src.domain import algorithm, decision
from src.domain.contract import Parameters
from src.models import audit, datasets, runs


logger = logging.getLogger(__name__)


def build_report(rows, dataset_sha256, observations, parameters):
    """Run the audit and assemble the complete, lineage-bearing report."""
    calibration = algorithm.calibrate(rows, dataset_sha256)
    result = algorithm.evaluate(rows, parameters, dataset_sha256, calibration)
    records = result["records"]
    if not records or any(set(record) != set(records[0]) for record in records):
        raise ValueError("Calculation returned inconsistent output rows.")
    handoff = decision.handoff(result)
    report = {
        "dataset_sha256": dataset_sha256,
        "observations": observations,
        # The requested penalty lives on the run row as review intent.  The
        # report records only the calibrated model, so two runs of the same
        # batch are byte-identical however many parameter versions were tried.
        "parameters": {"penalty": result["calibration"]["selected_penalty"]},
        "calibration": result["calibration"],
        "review_protocol": result["diagnostics"]["review_protocol"],
        "metrics": result["metrics"],
        "diagnostics": result["diagnostics"],
        "handoff": handoff,
        "artifact": {"columns": list(records[0]), "records": records},
    }
    if handoff["eligible"]:
        # An eligible handoff certifies exactly one row disposition per disc.
        routed = {record["id"]: record["probe_route"] for record in records}
        flagged = {record["id"] for record in records if record["review"]}
        if len(routed) != len(records) or set(handoff["review_ids"]) != flagged:
            raise ValueError("Handoff routes do not cover the scored observations exactly once.")
    # A failed serialization must never reach the queue as a partial certificate.
    json.dumps(report, allow_nan=False, sort_keys=True)
    return report


def process_one():
    with pool.connection() as conn:
        job = runs.claim(conn)
        if job is None:
            return False
        dataset = datasets.retrieve(conn, job["dataset_id"])
    report = None
    failure = None
    try:
        parameters = Parameters.model_validate(job["parameters"])
        report = build_report(dataset["rows"], dataset["checksum"], dataset["row_count"], parameters)
    except ValueError as error:
        failure = str(error)[:300]
    except Exception:
        logger.exception("Run %s failed", job["id"])
        failure = "Calculation failed. Review the runtime log and submit a new run."
    with pool.connection() as conn:
        saved = runs.finish(conn, job["id"], job["claim_token"], report, failure)
        if saved:
            audit.record(conn, job["created_by"], "run.failed" if failure else "run.succeeded", job["id"],
                         {"attempt": job["attempts"], "report_sha256": runs.report_digest(report) if report else None})
    return True
