from src.cache import wake_worker
from src.database import pool
from src.domain.contract import Parameters
from src.errors import Problem
from src.models import audit, datasets, runs


def submit(data, actor_id, key):
    with pool.connection() as conn:
        if datasets.retrieve(conn, data.dataset_id) is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        requested = Parameters(penalty=data.parameters.penalty)
        run, created = runs.enqueue(conn, data.dataset_id, requested, actor_id, key)
        if run["dataset_id"] != data.dataset_id or run["parameters"] != requested.model_dump():
            raise Problem(409, "request_key_conflict", "Use a different idempotency key for this run.")
        if created:
            # The submitted penalty is review intent, not model steering: the
            # audit calibrates its own transport parameter from the batch bytes.
            audit.record(conn, actor_id, "run.queued", run["id"], {
                "dataset_id": str(data.dataset_id),
                "requested_penalty": data.parameters.penalty,
                "parameters_govern_model": False,
            })
    if created:
        wake_worker()
    return run


def detail(run_id):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    return run


def list_runs(state, limit, offset):
    with pool.connection() as conn:
        return runs.latest(conn, state.value if state else None, limit, offset)
