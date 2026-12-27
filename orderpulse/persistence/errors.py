"""Typed domain errors for persistence, idempotency, concurrency, and migrations."""

from __future__ import annotations


class PersistenceError(RuntimeError):
    """Base error for repository and migration failures."""


class IdempotencyConflictError(PersistenceError):
    """Raised when an idempotency key is reused with a different canonical request payload."""

    def __init__(self, operation_scope: str, idempotency_key: str) -> None:
        self.operation_scope = operation_scope
        self.idempotency_key = idempotency_key
        super().__init__(
            f"Idempotency key '{idempotency_key}' in scope '{operation_scope}' was already used with a different request payload."
        )


class OperationInProgressError(PersistenceError):
    """Raised when a matching idempotent operation is actively executing under a live lease."""

    def __init__(self, operation_scope: str, idempotency_key: str, retry_after_s: int = 1) -> None:
        self.operation_scope = operation_scope
        self.idempotency_key = idempotency_key
        self.retry_after_s = retry_after_s
        super().__init__(
            f"Operation '{idempotency_key}' in scope '{operation_scope}' is currently in progress."
        )


class DuplicateOrderCreditError(PersistenceError):
    """Raised when an autonomous credit attempts to double-credit an already credited order."""


class MigrationConflictError(PersistenceError):
    """Raised when SQLite import or schema migration detects conflicting existing records."""
