"""Notification delivery adapters — explicitly labeled local recording, zero external sends."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from orderpulse.core.logging import mask_pii


class NotificationDeliveryError(RuntimeError):
    """Raised by notification adapters with explicit transient/permanent classification."""

    def __init__(self, message: str, *, transient: bool = True) -> None:
        self.transient = transient
        super().__init__(mask_pii(message))


@dataclass(frozen=True)
class NotificationReceipt:
    """Result returned by a notification adapter upon successful delivery or local recording."""

    adapter_name: str
    provider_receipt_id: str
    delivery_label: str


class NotificationAdapter(Protocol):
    """Delivery adapter contract supporting stable ``event_id`` idempotency."""

    name: str

    def health_check(self) -> tuple[bool, str]: ...

    def send(
        self,
        *,
        event_id: str,
        order_id: str,
        channel: str,
        action: str,
        message_summary: str,
        trace_id: str,
    ) -> NotificationReceipt: ...


class LocalRecordingNotificationAdapter:
    """Local file/memory recording adapter for safe verification — sends NO real customer messages."""

    name = "local_recording"

    def __init__(self, record_path: Path | None = None) -> None:
        self.record_path = record_path
        self._lock = threading.Lock()
        self._receipts: dict[str, NotificationReceipt] = {}
        self.records: list[dict[str, object]] = []

    def health_check(self) -> tuple[bool, str]:
        return True, "local_recording_ready"

    def send(
        self,
        *,
        event_id: str,
        order_id: str,
        channel: str,
        action: str,
        message_summary: str,
        trace_id: str,
    ) -> NotificationReceipt:
        """Record sanitized customer notification locally (idempotent by ``event_id``)."""
        with self._lock:
            existing = self._receipts.get(event_id)
            if existing is not None:
                return existing

            receipt_id = "LOC-" + hashlib.sha256(event_id.encode("utf-8")).hexdigest()[:12].upper()
            record: dict[str, object] = {
                "event_id": event_id,
                "receipt_id": receipt_id,
                "order_id": order_id,
                "channel": channel,
                "action": action,
                "message_summary": mask_pii(message_summary)[:280],
                "delivery_label": "recorded_locally_not_sent",
                "trace_id": trace_id,
                "recorded_at": datetime.now(UTC).isoformat(),
            }
            self.records.append(record)
            if self.record_path is not None:
                self.record_path.parent.mkdir(parents=True, exist_ok=True)
                with self.record_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            receipt = NotificationReceipt(
                adapter_name=self.name,
                provider_receipt_id=receipt_id,
                delivery_label="recorded_locally_not_sent",
            )
            self._receipts[event_id] = receipt
            return receipt


class DisabledNotificationAdapter:
    """Explicitly disabled adapter surfacing optional outage without rolling back credits."""

    name = "disabled"

    def health_check(self) -> tuple[bool, str]:
        return False, "notification_adapter_disabled"

    def send(
        self,
        *,
        event_id: str,
        order_id: str,
        channel: str,
        action: str,
        message_summary: str,
        trace_id: str,
    ) -> NotificationReceipt:
        raise NotificationDeliveryError(
            f"Notification adapter disabled for event {event_id} ({order_id}).",
            transient=False,
        )
