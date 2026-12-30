"""Durable background job worker with leases, backoff+jitter, DLQ, and graceful shutdown."""

from __future__ import annotations

import concurrent.futures
import contextlib
import signal
import threading
import time
import uuid
from typing import Any

from orderpulse.core.logging import get_logger, set_trace_id
from orderpulse.core.schemas import to_float, to_int
from orderpulse.jobs.broker import BrokerMessage, JobBroker, compute_backoff_seconds
from orderpulse.jobs.notifications import (
    NotificationAdapter,
    NotificationDeliveryError,
)
from orderpulse.persistence.postgres import PostgresLedgerRepository

_logger = get_logger("orderpulse.jobs.worker")


class TransientJobError(RuntimeError):
    """Retryable failure (timeout, temporary network/adapter outage)."""


class PermanentJobError(RuntimeError):
    """Non-retryable failure routed directly to terminal DLQ ``failed`` state."""


class JobWorker:
    """Consumes durable stream jobs without any authority to modify wallet credit balances."""

    def __init__(
        self,
        repo: PostgresLedgerRepository,
        broker: JobBroker,
        adapter: NotificationAdapter,
        *,
        worker_id: str | None = None,
        lease_seconds: int = 30,
        execution_timeout_seconds: int = 15,
        stale_idle_ms: int = 30_000,
    ) -> None:
        self.repo = repo
        self.broker = broker
        self.adapter = adapter
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self.execution_timeout_seconds = execution_timeout_seconds
        self.stale_idle_ms = stale_idle_ms
        self._stop_event = threading.Event()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=self.worker_id,
        )

    def stop(self) -> None:
        """Stop accepting new work after current job finishes cleanly."""
        self._stop_event.set()

    def close(self) -> None:
        """Shutdown worker timeout executor."""
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _run_with_timeout(
        self, fn: Any, timeout_s: float, *, job_id: str, generation: int
    ) -> dict[str, object]:
        """Keep ownership until execution settles; a thread deadline is not cancellation.

        Adapters must enforce their own I/O timeouts and durable event-ID deduplication.
        Exceeding the budget logs an overrun but never schedules a concurrent retry.
        """
        future = self._executor.submit(fn)
        started = time.monotonic()
        warned = False
        while True:
            try:
                res = future.result(timeout=max(0.01, self.lease_seconds / 3))
                return dict(res) if isinstance(res, dict) else {"result": res}
            except concurrent.futures.TimeoutError:
                if future.done():
                    # The adapter itself raised TimeoutError; execution has settled.
                    raise
                if not warned and time.monotonic() - started >= timeout_s:
                    _logger.warning("job_execution_budget_exceeded", job_id=job_id)
                    warned = True
                try:
                    owned = self.repo.renew_job_lease(
                        job_id,
                        worker_id=self.worker_id,
                        generation=generation,
                        lease_seconds=self.lease_seconds,
                    )
                except Exception:
                    owned = False
                if not owned:
                    # A running thread cannot be killed. Drain it before accepting work.
                    with contextlib.suppress(Exception):
                        future.result()
                    raise TransientJobError("Job lease lost during execution") from None

    def _execute_notification(self, event_id: str, payload: dict[str, object]) -> dict[str, object]:
        existing = self.repo.get_notification_by_event(event_id)
        if existing is not None and str(existing.get("status")) == "delivered":
            return {
                "status": "deduplicated",
                "adapter": str(existing.get("adapter_name")),
                "receipt_id": str(existing.get("provider_receipt_id") or ""),
            }
        order_id = str(payload.get("order_id", ""))
        channel = str(payload.get("channel", "chat"))
        action = str(payload.get("action", "NOTIFY"))
        message_summary = str(payload.get("message_summary", ""))
        trace_id = str(payload.get("trace_id", ""))
        if not order_id or not message_summary:
            raise PermanentJobError(
                "notification_delivery missing required order_id or message_summary"
            )

        receipt = self.adapter.send(
            event_id=event_id,
            order_id=order_id,
            channel=channel,
            action=action,
            message_summary=message_summary,
            trace_id=trace_id,
        )
        self.repo.mark_notification_delivered(
            event_id=event_id,
            adapter_name=receipt.adapter_name,
            provider_receipt_id=receipt.provider_receipt_id,
        )
        return {
            "status": "delivered",
            "adapter": receipt.adapter_name,
            "delivery_label": receipt.delivery_label,
            "receipt_id": receipt.provider_receipt_id,
        }

    def _execute_eval_task(self, payload: dict[str, object]) -> dict[str, object]:
        """Run bounded read-only evaluation metadata job (zero financial mutation authority)."""
        suite = str(payload.get("suite", "status"))
        if suite not in {"status", "invariant_check"}:
            raise PermanentJobError(f"Unsupported eval_task suite: {suite}")
        invariants = self.repo.check_financial_invariants()
        return {"suite": suite, "invariants": invariants}

    def process_message(self, msg: BrokerMessage) -> str:
        """Process one broker message idempotently and return terminal outcome label."""
        set_trace_id(msg.trace_id)
        job_id = msg.job_id
        event_id = msg.event_id
        if not job_id:
            self.broker.ack(msg.stream_id)
            return "acked_malformed"

        claimed = self.repo.claim_job(
            job_id=job_id,
            worker_id=self.worker_id,
            lease_seconds=self.lease_seconds,
        )
        if claimed is None:
            # Already succeeded, dead-lettered, or actively leased by another healthy worker
            self.broker.ack(msg.stream_id)
            return "skipped_already_handled"

        job_type = str(claimed.get("job_type") or msg.job_type)
        timeout_s = to_float(claimed.get("timeout_seconds"), float(self.execution_timeout_seconds))
        attempts = to_int(claimed.get("attempts"), 1)
        generation = to_int(claimed.get("lease_generation"), 0)
        raw_payload = claimed.get("payload_json")
        payload = dict(raw_payload) if isinstance(raw_payload, dict) else dict(msg.payload)
        t0 = time.perf_counter()

        try:
            if job_type == "notification_delivery":
                result = self._run_with_timeout(
                    lambda: self._execute_notification(event_id, payload),
                    timeout_s=timeout_s,
                    job_id=job_id,
                    generation=generation,
                )
            elif job_type == "eval_task":
                result = self._run_with_timeout(
                    lambda: self._execute_eval_task(payload),
                    timeout_s=timeout_s,
                    job_id=job_id,
                    generation=generation,
                )
            else:
                raise PermanentJobError(f"Unknown job_type '{job_type}'")

            if not self.repo.mark_job_succeeded(
                job_id, result, worker_id=self.worker_id, generation=generation
            ):
                return "lease_lost"
            self.broker.ack(msg.stream_id)
            _logger.info(
                "job_succeeded",
                job_id=job_id,
                job_type=job_type,
                worker_id=self.worker_id,
                attempts=attempts,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return "succeeded"

        except Exception as exc:
            if isinstance(exc, PermanentJobError):
                err_class = "permanent"
            elif isinstance(exc, NotificationDeliveryError):
                err_class = "transient" if exc.transient else "permanent"
            else:
                err_class = "transient"

            backoff_s = compute_backoff_seconds(attempts, base_seconds=0.5, max_seconds=30.0)
            new_status = self.repo.mark_job_retry_or_failed(
                job_id=job_id,
                error=str(exc) or type(exc).__name__,
                error_class=err_class,
                backoff_seconds=backoff_s,
                worker_id=self.worker_id,
                generation=generation,
            )
            if new_status == "lease_lost":
                return new_status
            if job_type == "notification_delivery" and event_id:
                self.repo.mark_notification_attempt_failed(
                    event_id=event_id,
                    adapter_name=self.adapter.name,
                    error=str(exc) or type(exc).__name__,
                    terminal=(new_status == "failed"),
                )
            # Acknowledge current stream entry: retrying jobs are re-published cleanly
            # by recover_due_jobs() once available_at arrives.
            self.broker.ack(msg.stream_id)
            _logger.warning(
                "job_failed_attempt",
                job_id=job_id,
                job_type=job_type,
                worker_id=self.worker_id,
                attempts=attempts,
                error_class=err_class,
                next_status=new_status,
                backoff_s=backoff_s,
                error=type(exc).__name__,
            )
            return new_status

    def recover_and_dispatch_due(self) -> dict[str, int]:
        """Reclaim expired DB leases + stale Redis messages and re-enqueue due retries."""
        expired = self.repo.reclaim_expired_jobs(limit=50)
        requeued = 0
        for row in self.repo.claim_due_retry_jobs(
            worker_id=self.worker_id,
            limit=50,
            lease_seconds=self.lease_seconds,
        ):
            raw_payload = row.get("payload_json")
            payload = dict(raw_payload) if isinstance(raw_payload, dict) else {}
            self.broker.publish(
                event_id=str(row.get("event_id") or ""),
                job_id=str(row["job_id"]),
                job_type=str(row["job_type"]),
                trace_id=str(row.get("trace_id") or ""),
                payload=payload,
            )
            requeued += 1
        stale_msgs = self.broker.claim_stale(
            consumer_name=self.worker_id,
            min_idle_ms=self.stale_idle_ms,
            count=20,
        )
        processed_stale = sum(1 for m in stale_msgs if self.process_message(m) != "")
        return {
            "expired_reclaimed": len(expired),
            "due_requeued": requeued,
            "stale_claimed": processed_stale,
        }

    def run_once(self, *, block_ms: int = 200, count: int = 10) -> int:
        """Consume up to ``count`` messages from the broker and process them."""
        msgs = self.broker.consume(
            consumer_name=self.worker_id,
            count=count,
            block_ms=block_ms,
        )
        for msg in msgs:
            self.process_message(msg)
        return len(msgs)

    def run_forever(self) -> None:
        """Run worker loop until ``SIGTERM``/``SIGINT`` with periodic lease recovery."""

        def _handle_sig(_signum: int, _frame: Any) -> None:
            _logger.info("job_worker_stopping", worker_id=self.worker_id)
            self.stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _handle_sig)
            signal.signal(signal.SIGINT, _handle_sig)

        group_ready = False
        _logger.info("job_worker_started", worker_id=self.worker_id)
        last_recovery = 0.0
        try:
            while not self._stop_event.is_set():
                try:
                    if not group_ready:
                        self.broker.ensure_group()
                        group_ready = True
                    now = time.monotonic()
                    if now - last_recovery >= 5.0:
                        self.recover_and_dispatch_due()
                        last_recovery = now
                    self.run_once(block_ms=500, count=10)
                except Exception as exc:
                    _logger.warning("worker_loop_error", error=type(exc).__name__)
                    self._stop_event.wait(1.0)
        finally:
            self.close()
            _logger.info("job_worker_stopped", worker_id=self.worker_id)
