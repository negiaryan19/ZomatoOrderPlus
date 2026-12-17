"""Locust load testing profile for OrderPulse risk scoring and guarded resolution API."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime

from locust import HttpUser, between, task


class OrderPulseUser(HttpUser):
    """Simulated caller exercising health, risk scoring, and authenticated agent resolution."""

    wait_time = between(0.2, 1.0)

    def on_start(self) -> None:
        """Cache auth headers and sample order identifiers from environment variables."""
        self.api_token = os.getenv("API_AUTH_TOKEN", "orderpulse-local-dev-token")
        self.order_id = os.getenv("LOCUST_ORDER_ID", "ZMT-BLR-20260615-000001")
        self.customer_id = os.getenv("LOCUST_CUSTOMER_ID", "CUS-00000001")

    @task(5)
    def score_risk(self) -> None:
        """Benchmark CPU-bound ``OrderPulsePredictor`` via ``POST /v1/risk/score``."""
        self.client.post(
            "/v1/risk/score",
            json={
                "order_id": self.order_id,
                "order_placed_at": datetime.now(UTC).isoformat(),
                "distance_km": 4.8,
                "weather": "Stormy",
                "traffic_density": "Jam",
                "is_festival": True,
                "kitchen_note": "biryani batch delayed",
            },
            name="/v1/risk/score",
        )

    @task(2)
    def resolve_agent(self) -> None:
        """Benchmark authenticated LangGraph agent via ``POST /v1/agent/resolve``."""
        self.client.post(
            "/v1/agent/resolve",
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "X-Customer-Id": self.customer_id,
            },
            json={
                "order_id": self.order_id,
                "customer_id": self.customer_id,
                "channel": "chat",
                "message": "order kab tak aayega, traffic update please",
                "idempotency_key": f"locust-{uuid.uuid4().hex}",
            },
            name="/v1/agent/resolve",
        )

    @task(1)
    def health(self) -> None:
        """Verify lightweight readiness probe via ``GET /v1/health``."""
        self.client.get("/v1/health", name="/v1/health")
