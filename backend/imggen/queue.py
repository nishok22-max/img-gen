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

STORE_PROGRESS = """
local status = redis.call('HGET', KEYS[1], 'status')
if status == 'done' or status == 'failed' or status == 'blocked' or status == 'cancelled' then
    return 0
end
local event = cjson.decode(ARGV[1])
if event.type == 'queued' and status then return 0 end
event.sequence = redis.call('HINCRBY', KEYS[1], 'sequence', 1)
local payload = cjson.encode(event)
redis.call('HSET', KEYS[1], 'status', event.status, 'event', payload)
redis.call('EXPIRE', KEYS[1], 86400)
return redis.call('PUBLISH', ARGV[2], payload)
"""


def redis_client(*, socket_timeout: float = 2.0) -> Redis:
    return Redis.from_url(
        os.environ.get("IMGGEN_REDIS_URL", "redis://127.0.0.1:6379/0"),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=socket_timeout,
        retry=Retry(NoBackoff(), 0),
    )


def progress(cache: Redis, job_id: UUID, event: str, **fields) -> None:
    status = "running" if event in ("started", "step") else event
    try:
        payload = json.dumps({"type": event, "status": status, **fields})
        cache.eval(STORE_PROGRESS, 1, f"job:{job_id}", payload, f"progress:{job_id}")
    except RedisError:
        logger.warning("Could not publish %s for %s", event, job_id)
