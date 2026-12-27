"""Job broker protocol, Redis Streams implementation, and bounded exponential backoff helper."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Protocol, cast

import redis
from redis.exceptions import ResponseError

from orderpulse.core.logging import mask_pii


def compute_backoff_seconds(
    attempt: int,
    *,
    base_seconds: float = 0.5,
    max_seconds: float = 30.0,
    jitter_ratio: float = 0.25,
) -> float:
    """Compute bounded exponential backoff with symmetric jitter."""
    exp = min(max_seconds, base_seconds * (2.0 ** max(0, attempt - 1)))
    spread = exp * jitter_ratio
    return round(max(0.1, exp + random.uniform(-spread, spread)), 3)


@dataclass(frozen=True)
class BrokerMessage:
    """Message pulled from the durable stream broker."""

    stream_id: str
    event_id: str
    job_id: str
    job_type: str
    trace_id: str
    payload: dict[str, object]


class JobBroker(Protocol):
    """Abstract durable stream broker interface."""

    def ensure_group(self) -> None: ...
    def ping(self, timeout_s: float = 1.5) -> tuple[bool, str]: ...
    def publish(
        self,
        *,
        event_id: str,
        job_id: str,
        job_type: str,
        trace_id: str,
        payload: dict[str, object],
    ) -> str: ...
    def consume(
        self,
        *,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 500,
    ) -> list[BrokerMessage]: ...
    def claim_stale(
        self,
        *,
        consumer_name: str,
        min_idle_ms: int = 30_000,
        count: int = 10,
    ) -> list[BrokerMessage]: ...
    def ack(self, stream_id: str) -> None: ...
    def close(self) -> None: ...


def _parse_stream_entry(stream_id: str, fields: dict[str, Any]) -> BrokerMessage:
    raw_payload = fields.get("payload", "{}")
    parsed = json.loads(raw_payload) if isinstance(raw_payload, str) else {}
    payload_dict = cast(dict[str, object], parsed) if isinstance(parsed, dict) else {}
    return BrokerMessage(
        stream_id=stream_id,
        event_id=str(fields.get("event_id", payload_dict.get("event_id", ""))),
        job_id=str(fields.get("job_id", payload_dict.get("job_id", ""))),
        job_type=str(fields.get("job_type", payload_dict.get("job_type", "notification_delivery"))),
        trace_id=str(fields.get("trace_id", payload_dict.get("trace_id", ""))),
        payload=payload_dict,
    )


class RedisStreamBroker:
    """Durable Redis Streams broker using ``XADD`` / ``XREADGROUP`` / ``XACK`` / ``XAUTOCLAIM``."""

    def __init__(
        self,
        redis_url: str,
        *,
        stream_name: str = "orderpulse:jobs",
        consumer_group: str = "orderpulse-workers",
        socket_timeout_s: float = 2.0,
        socket_connect_timeout_s: float = 2.0,
    ) -> None:
        self.redis_url = redis_url
        self.stream_name = stream_name
        self.consumer_group = consumer_group
        self._client: Any = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=socket_timeout_s,
            socket_connect_timeout=socket_connect_timeout_s,
            retry_on_timeout=False,
        )

    def ensure_group(self) -> None:
        """Create stream and consumer group idempotently."""
        try:
            self._client.xgroup_create(
                name=self.stream_name,
                groupname=self.consumer_group,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def ping(self, timeout_s: float = 1.5) -> tuple[bool, str]:
        """Short-timeout Redis readiness probe."""
        probe_client: Any = None
        try:
            probe_client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_timeout=timeout_s,
                socket_connect_timeout=timeout_s,
                retry_on_timeout=False,
            )
            ok = bool(probe_client.ping())
            return (ok, "ok" if ok else "ping_false")
        except Exception as exc:
            return False, mask_pii(type(exc).__name__)
        finally:
            if probe_client is not None:
                probe_client.close()

    def publish(
        self,
        *,
        event_id: str,
        job_id: str,
        job_type: str,
        trace_id: str,
        payload: dict[str, object],
    ) -> str:
        """Append durable message to Redis Stream."""
        fields: dict[str, str] = {
            "event_id": event_id,
            "job_id": job_id,
            "job_type": job_type,
            "trace_id": trace_id,
            "payload": json.dumps(payload, default=str),
        }
        stream_id = self._client.xadd(self.stream_name, fields)
        return str(stream_id)

    def consume(
        self,
        *,
        consumer_name: str,
        count: int = 10,
        block_ms: int = 500,
    ) -> list[BrokerMessage]:
        """Read pending-new messages from consumer group."""
        self.ensure_group()
        raw = self._client.xreadgroup(
            groupname=self.consumer_group,
            consumername=consumer_name,
            streams={self.stream_name: ">"},
            count=count,
            block=block_ms,
        )
        out: list[BrokerMessage] = []
        if not raw:
            return out
        for _stream, entries in raw:
            for msg_id, fields in entries:
                if isinstance(fields, dict):
                    out.append(_parse_stream_entry(str(msg_id), fields))
        return out

    def claim_stale(
        self,
        *,
        consumer_name: str,
        min_idle_ms: int = 30_000,
        count: int = 10,
    ) -> list[BrokerMessage]:
        """Reclaim abandoned stream messages from crashed consumers via ``XAUTOCLAIM``."""
        self.ensure_group()
        res = self._client.xautoclaim(
            name=self.stream_name,
            groupname=self.consumer_group,
            consumername=consumer_name,
            min_idle_time=min_idle_ms,
            start_id="0-0",
            count=count,
        )
        entries = res[1] if isinstance(res, tuple) and len(res) >= 2 else []
        out: list[BrokerMessage] = []
        for msg_id, fields in entries:
            if isinstance(fields, dict):
                out.append(_parse_stream_entry(str(msg_id), fields))
        return out

    def ack(self, stream_id: str) -> None:
        """Acknowledge message completion in consumer group."""
        self._client.xack(self.stream_name, self.consumer_group, stream_id)

    def stream_length(self) -> int:
        """Return approximate stream length (low-cardinality operational gauge)."""
        try:
            return int(self._client.xlen(self.stream_name))
        except Exception:
            return 0

    def close(self) -> None:
        """Close underlying Redis connection pool."""
        self._client.close()
