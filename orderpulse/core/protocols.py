"""Protocol interfaces for dependency inversion across prediction, RAG, LLM, and actions."""

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from orderpulse.core.schemas import (
    ActionResult,
    LLMResponse,
    Message,
    OrderFeatures,
    PolicyChunk,
    ResolutionDecision,
    RiskPrediction,
    ToolSpec,
)


@runtime_checkable
class Predictor(Protocol):
    """Protocol for delivery delay and SLA breach prediction engines."""

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Score an order for expected delay and SLA breach probability.

        Args:
            order: Typed order features.

        Returns:
            Calibrated ``RiskPrediction`` response.
        """
        ...


@runtime_checkable
class Retriever(Protocol):
    """Protocol for policy document retrieval engines."""

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
    ) -> list[PolicyChunk]:
        """Retrieve top-k relevant policy chunks for a query.

        Args:
            query: Natural-language customer or agent query.
            k: Maximum number of clauses to return.
            filters: Optional metadata filters (e.g., ``{"section": "gold"}``).

        Returns:
            Ranked list of ``PolicyChunk`` matches.
        """
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Protocol abstracting OpenAI, Anthropic, or local Ollama chat clients."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Generate a completion or structured tool response asynchronously.

        Args:
            messages: Ordered chat history.
            tools: Available tool schemas.
            response_model: Optional Pydantic model enforcing structured output.

        Returns:
            Unified ``LLMResponse``.
        """
        ...

    def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream assistant tokens asynchronously.

        Args:
            messages: Ordered chat history.

        Returns:
            Asynchronous iterator yielding text chunks.
        """
        ...


@runtime_checkable
class ActionExecutor(Protocol):
    """Strategy interface for executing a concrete order-resolution action."""

    async def execute(
        self,
        decision: ResolutionDecision,
        order_id: str,
    ) -> ActionResult:
        """Execute a validated resolution decision for an order.

        Args:
            decision: Guardrail-approved resolution decision.
            order_id: Target Zomato order identifier.

        Returns:
            Execution outcome including ledger or escalation IDs.
        """
        ...
