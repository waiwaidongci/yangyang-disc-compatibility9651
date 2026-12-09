from src.database import pool
from src.enums import Verdict
from src.errors import Problem
from src.models import audit, reviews, runs


def read(run_id):
    with pool.connection() as conn:
        review = reviews.retrieve(conn, run_id)
    if review is None:
        raise Problem(404, "review_missing", "The run has no final review.")
    return review


def decide(run_id, actor_id, data):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id, lock=True)
        if run is None:
            raise Problem(404, "run_missing", "Run was not found.")
        digest = runs.certified_digest(run)
        existing = reviews.retrieve(conn, run_id)
        if existing is not None:
            if (existing["verdict"] == data.verdict and existing["note"] == data.note
                    and existing["report_sha256"] == digest):
                return existing
            raise Problem(409, "review_finalized", "This run already has a final review.")
        if run["state"] != "succeeded" or run["report"] is None or digest is None:
            raise Problem(409, "run_not_complete", "Review requires a successful run.")
        handoff = run["report"]["handoff"]
        if data.verdict == Verdict.APPROVE and not handoff["eligible"]:
            raise Problem(409, "gate_not_met", "The reported value did not meet the handoff rule.")
        review = reviews.create(conn, run_id, actor_id, data, digest)
        audit.record(conn, actor_id, "review.finalized", run_id, {
            "verdict": data.verdict.value,
            "report_sha256": digest,
            "review_protocol": run["review_protocol"],
            "selected_penalty": run["selected_penalty"],
            "dataset_sha256": run["report"]["dataset_sha256"],
        })
        return review
