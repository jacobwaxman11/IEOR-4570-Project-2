"""Per-run state for the rental agent.

The object is shared with tool calls. Guardrails and Places tools mutate it.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RentalContext:
    account_id: str
    profile: dict = field(default_factory=dict)
    saved_listings: str = ""
    sql_search_done: bool = False
    places_calls: int = 0
    user_message: str = ""
    trace_id: str | None = None


CURRENT: contextvars.ContextVar[RentalContext | None] = contextvars.ContextVar(
    "rental_context",
    default=None,
)


def as_rental(obj: Any) -> RentalContext | None:
    """Find the run context on a tool wrapper, a context wrapper, or this task."""
    if isinstance(obj, RentalContext):
        return obj
    inner = getattr(obj, "context", None)
    if isinstance(inner, RentalContext):
        return inner
    return CURRENT.get()


def bind(obj: Any) -> RentalContext | None:
    rental = as_rental(obj)
    if rental is not None:
        CURRENT.set(rental)
    return rental
