"""Deterministic simulated observations for the documented workflow."""
import numpy as np


def observation(i, rng):
    errors = rng.uniform(0, 220)
    retries = rng.uniform(0, 0.38)
    jitter = rng.uniform(1, 45)
    speed = rng.uniform(7, 44)
    reserve = 2.75 - errors / 128 - retries * 4.2 - jitter / 40 + speed / 28 + rng.normal(0, 0.15)
    return {"c2_errors": errors, "retry_rate": retries, "seek_jitter_ms": jitter,
            "read_speed_x": speed, "accepted": int(reserve >= 0)}


def sample_rows():
    rng = np.random.default_rng(561)
    rows = []
    for i in range(180):
        observation_data = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value
                  for key, value in observation_data.items()}
        rows.append({"id": f"disc-compa-{i + 1:03d}", **values})
    return rows
