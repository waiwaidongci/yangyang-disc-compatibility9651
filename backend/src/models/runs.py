"""Durable run queue plus the exact lineage a handoff must point back to.

Every finished run carries the request that queued it, the parameters that
actually produced the audit, and a digest of the report.  The digest is what a
review and a release link to, so the certified model and review protocol can be
read back byte-for-byte after the fact.
"""
import hashlib
import json
from uuid import uuid4

from psycopg.types.json import Jsonb


SUMMARY = ("id, dataset_id, parameters, effective_parameters, state, attempts, "
           "created_at, finished_at, review_protocol, selected_penalty, report_sha256, failure")


def report_digest(report):
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def certified_digest(run):
    """Digest binding a review/release to the exact report it certified.

    Rows written before the lineage migration have no stored digest; derive the
    same canonical hash from their report so they stay reviewable.
    """
    if run["report_sha256"] is not None:
        return run["report_sha256"]
    return report_digest(run["report"]) if run["report"] is not None else None


def enqueue(conn, dataset_id, parameters, actor, key):
    params = Jsonb(parameters.model_dump())
    created = conn.execute(
        f"""INSERT INTO runs(id,dataset_id,parameters,created_by,request_key)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT(created_by,request_key) DO NOTHING RETURNING {SUMMARY}""",
        (uuid4(), dataset_id, params, actor, key),
    ).fetchone()
    if created:
        return created, True
    existing = conn.execute(
        f"SELECT {SUMMARY} FROM runs WHERE created_by=%s AND request_key=%s", (actor, key),
    ).fetchone()
    return existing, False


def retrieve(conn, run_id, lock=False):
    statement = "SELECT * FROM runs WHERE id=%s FOR UPDATE" if lock else "SELECT * FROM runs WHERE id=%s"
    return conn.execute(statement, (run_id,)).fetchone()


def latest(conn, state, limit, offset):
    if state is None:
        query = f"SELECT {SUMMARY} FROM runs"
        args = ()
    else:
        query = f"SELECT {SUMMARY} FROM runs WHERE state=%s"
        args = (state,)
    return conn.execute(query + " ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s", (*args, limit, offset)).fetchall()


def claim(conn):
    job = conn.execute(
        """WITH candidate AS (
            SELECT id FROM runs
            WHERE state='queued' OR (state='running' AND lease_until<now() AND attempts<3)
            ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
        ) UPDATE runs r SET state='running', attempts=r.attempts+1, claim_token=%s,
            lease_until=now()+interval '3 minutes'
        FROM candidate c WHERE r.id=c.id RETURNING r.*""", (uuid4(),),
    ).fetchone()
    if job is None:
        conn.execute(
            """UPDATE runs SET state='failed', failure='Worker lease expired three times.',
            finished_at=now(), claim_token=NULL, lease_until=NULL
            WHERE state='running' AND lease_until<now() AND attempts>=3"""
        )
    return job


def finish(conn, run_id, claim_token, report, failure):
    state = "failed" if failure else "succeeded"
    payload = Jsonb(report) if report is not None else None
    digest = report_digest(report) if report is not None else None
    protocol = report["review_protocol"] if report is not None else None
    selected = report["calibration"]["selected_penalty"] if report is not None else None
    effective = Jsonb(report["parameters"]) if report is not None else None
    return conn.execute(
        """UPDATE runs SET state=%s, report=%s, failure=%s, finished_at=now(),
        lease_until=NULL, claim_token=NULL, review_protocol=%s, selected_penalty=%s,
        effective_parameters=%s, report_sha256=%s
        WHERE id=%s AND claim_token=%s AND state='running' RETURNING id""",
        (state, payload, failure, protocol, selected, effective, digest, run_id, claim_token),
    ).fetchone()
