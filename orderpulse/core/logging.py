"""Structured JSON logging with trace ID binding and PII masking."""

import logging
import re
from contextvars import ContextVar

import structlog

_TRACE_ID_CTX: ContextVar[str] = ContextVar("trace_id", default="")

_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BEARER_PATTERN = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}")
_DSN_CRED_PATTERN = re.compile(r"((?:postgres(?:ql)?|redis(?:s)?)://[^:/\s]+:)([^@\s]+)(@)")
_API_KEY_PATTERN = re.compile(
    r"\b(sk-ant-[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{16,})\b"
)


def mask_pii(text: str) -> str:
    """Redact phone numbers, emails, bearer tokens, API keys, and DSN passwords before logging.

    Args:
        text: Input customer or log text.

    Returns:
        Sanitized text with sensitive values replaced by redaction placeholders.
    """
    masked = _PHONE_PATTERN.sub("[PHONE]", text)
    masked = _EMAIL_PATTERN.sub("[EMAIL]", masked)
    masked = _BEARER_PATTERN.sub(r"\1[REDACTED]", masked)
    masked = _DSN_CRED_PATTERN.sub(r"\1[REDACTED]\3", masked)
    return _API_KEY_PATTERN.sub("[API_KEY]", masked)


def _redact_event_pii(
    _logger: object,
    _method_name: str,
    event_dict: structlog.typing.EventDict,
) -> structlog.typing.EventDict:
    """Structlog processor masking PII inside string fields and injecting ``trace_id``."""
    trace_id = _TRACE_ID_CTX.get()
    if trace_id and "trace_id" not in event_dict:
        event_dict["trace_id"] = trace_id

    for key, value in list(event_dict.items()):
        if isinstance(value, str):
            event_dict[key] = mask_pii(value)
    return event_dict


def set_trace_id(trace_id: str) -> None:
    """Bind a request-scoped ``trace_id`` to the current async context.

    Args:
        trace_id: Unique trace identifier (e.g., ``tr_01J9K2...``).
    """
    _TRACE_ID_CTX.set(trace_id)


def get_trace_id() -> str:
    """Return the active context ``trace_id`` if set.

    Returns:
        Active trace identifier string or empty string.
    """
    return _TRACE_ID_CTX.get()


def configure_logging(level: str = "INFO") -> None:
    """Configure global ``structlog`` JSON output and standard logging bridge.

    Args:
        level: Standard logging level name (e.g., ``INFO``, ``DEBUG``).
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=numeric_level)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact_event_pii,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "orderpulse") -> structlog.stdlib.BoundLogger:
    """Return a configured ``structlog`` logger bound to ``name``.

    Args:
        name: Logger module name.

    Returns:
        Bound structlog logger instance.
    """
    return structlog.get_logger(name)  # type: ignore[no-any-return]
