import json
import logging
import os
from uuid import UUID

from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

STREAM = "jobs"
GROUP = "workers"
HEARTBEAT = "worker:heartbeat"
ALIVE = "worker:alive:"  # + worker name; expires 10 s after a worker stops refreshing it
MAX_DELIVERIES = 3
logger = logging.getLogger(__name__)


def redis_client(*, socket_timeout: float = 2.0) -> Redis:
    return Redis.from_url(
        os.environ.get("IMGGEN_REDIS_URL", "redis://127.0.0.1:6379/0"),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=socket_timeout,
        retry=Retry(NoBackoff(), 0),
    )


def progress(cache: Redis, job_id: UUID, event: str, **fields) -> None:
    try:
        cache.publish(f"progress:{job_id}", json.dumps({"type": event, **fields}))
    except RedisError:
        logger.warning("Could not publish %s for %s", event, job_id)
