"""Transactional outbox publisher moving committed DB events to the durable stream broker."""

from __future__ import annotations

import signal
import threading
import uuid
from typing import Any

from orderpulse.core.logging import get_logger, set_trace_id
from orderpulse.core.schemas import to_int
from orderpulse.jobs.broker import JobBroker, compute_backoff_seconds
from orderpulse.persistence.postgres import PostgresLedgerRepository

_logger = get_logger("orderpulse.jobs.outbox")


class OutboxPublisher:
    """Polls ``outbox_events`` under DB lease and publishes reliably to ``JobBroker``."""

    def __init__(
        self,
        repo: PostgresLedgerRepository,
        broker: JobBroker,
        *,
        publisher_id: str | None = None,
        batch_size: int = 50,
        lease_seconds: int = 30,
        poll_interval_seconds: float = 0.5,
    ) -> None:
        self.repo = repo
        self.broker = broker
        self.publisher_id = publisher_id or f"outbox-{uuid.uuid4().hex[:8]}"
        self.batch_size = batch_size
        self.lease_seconds = lease_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Request graceful stop after current batch completes."""
        self._stop_event.set()

    def publish_once(self) -> dict[str, int]:
        """Claim and publish one batch of pending/lease-expired outbox events."""
        events = self.repo.claim_outbox_events(
            worker_id=self.publisher_id,
            batch_size=self.batch_size,
            lease_seconds=self.lease_seconds,
        )
        published = 0
        failed = 0
        for ev in events:
            event_id = str(ev["event_id"])
            trace_id = str(ev.get("trace_id") or "")
            if trace_id:
                set_trace_id(trace_id)
            raw_payload = ev.get("payload_json")
            payload = dict(raw_payload) if isinstance(raw_payload, dict) else {}
            job_id = str(payload.get("job_id") or ev.get("aggregate_id") or event_id)
            job_type = str(payload.get("job_type") or "notification_delivery")
            attempts = to_int(ev.get("attempts"), 1)
            try:
                self.broker.publish(
                    event_id=event_id,
                    job_id=job_id,
                    job_type=job_type,
                    trace_id=trace_id,
                    payload=payload,
                )
                self.repo.mark_outbox_published(event_id)
                published += 1
            except Exception as exc:
                delay_s = compute_backoff_seconds(attempts, base_seconds=0.5, max_seconds=30.0)
                status = self.repo.mark_outbox_retry(event_id, str(exc), delay_s)
                failed += 1
                _logger.warning(
                    "outbox_publish_failed",
                    event_id=event_id,
                    attempts=attempts,
                    next_status=status,
                    retry_in_s=delay_s,
                    error=type(exc).__name__,
                )
        return {"claimed": len(events), "published": published, "failed": failed}

    def run_forever(self) -> None:
        """Continuously publish pending outbox events with graceful ``SIGTERM``/``SIGINT`` handling."""

        def _handle_sig(_signum: int, _frame: Any) -> None:
            _logger.info("outbox_publisher_stopping", publisher_id=self.publisher_id)
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _handle_sig)
            signal.signal(signal.SIGINT, _handle_sig)

        _logger.info("outbox_publisher_started", publisher_id=self.publisher_id)
        while not self._stop_event.is_set():
            try:
                stats = self.publish_once()
                if stats["claimed"] == 0:
                    self._stop_event.wait(self.poll_interval_seconds)
            except Exception as exc:
                _logger.warning("outbox_loop_error", error=type(exc).__name__)
                self._stop_event.wait(min(2.0, self.poll_interval_seconds * 2))
        _logger.info("outbox_publisher_stopped", publisher_id=self.publisher_id)
