"""Langfuse traces for a chat turn, and scores for each SQL call.

The OpenAI Agents SDK instrumentation records the agent, each Gemini call, and
each tool. Database lookups are retrievers. SQL calls still get the same
deterministic scores. Missing keys leave every function as a no-op so the chat
still runs. LANGFUSE_HOST is accepted as an alias for LANGFUSE_BASE_URL.
"""

from __future__ import annotations

import os
import re
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

_installed = False
_client = None
_experiment: dict | None = None
_TURN_IO: Any = None
# Runner task spans repeat the trace and have no input or output. Their id is
# pointed at the root observation so children still nest, without a second node.
_TASK_ALIASES: set[str] = set()

TRACE_NAME = "answer-rental-question"
_RETRIEVERS = (
    "run_sql",
    "read_mappings",
    "get_enum_values",
    "search_listings",
    "get_building_amenities",
    "get_deals",
    "cheapest_in_neighborhood",
    "best_deals_in_neighborhood",
    "compare_neighborhoods",
    "summarize_neighborhood",
    "average_rent_by_neighborhood",
    "average_rent_by_unit_type",
    "listing_mix",
    "neighborhood_price_map",
)


def _load_env() -> None:
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
    host = os.environ.get("LANGFUSE_HOST", "").strip()
    base = os.environ.get("LANGFUSE_BASE_URL", "").strip()
    if host and not base:
        os.environ["LANGFUSE_BASE_URL"] = host
        base = host
    elif base and not host:
        os.environ["LANGFUSE_HOST"] = base
    if not os.environ.get("LANGFUSE_TRACING_ENVIRONMENT", "").strip():
        os.environ["LANGFUSE_TRACING_ENVIRONMENT"] = _environment()


def _enabled() -> bool:
    public = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    return bool(public and secret)


def _environment() -> str:
    raw = os.environ.get("LANGFUSE_TRACING_ENVIRONMENT", "").strip().lower()
    if raw:
        return raw
    app = os.environ.get("APP_ENV", "local").strip().lower()
    if app == "prod":
        return "production"
    if app in {"local", "development", "staging", "production", "experiment"}:
        return "local" if app == "local" else app
    cleaned = re.sub(r"[^a-z0-9_-]", "-", app).strip("-")[:40]
    return cleaned or "local"


def client():
    global _client
    if not _enabled():
        return None
    if _client is None:
        _load_env()
        from langfuse import get_client

        _client = get_client()
    return _client


def install() -> None:
    """Send Agents SDK spans to Langfuse, or disable SDK tracing when keys are absent.

    The default Agents processor uploads to OpenAI. The OpenInference processor
    replaces it, so a Gemini run does not need an OpenAI key.
    """
    global _installed
    _load_env()
    from agents import set_tracing_disabled

    if not _enabled():
        set_tracing_disabled(True)
        return
    if _installed:
        return
    set_tracing_disabled(False)
    client()
    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    instrumentor = OpenAIAgentsInstrumentor()
    instrumentor.instrument(tool_span_kinds={name: "RETRIEVER" for name in _RETRIEVERS})
    _rename_generations()
    _capture_reasoning()
    processor = getattr(instrumentor, "_processor", None)
    if processor is not None:
        _patch_processor(processor)
    _installed = True


def _rename_generations() -> None:
    import openinference.instrumentation.openai_agents._processor as processor_module

    if getattr(processor_module, "_rental_names", False):
        return
    original = processor_module._get_span_name

    def _get_span_name(obj):
        data = getattr(obj, "span_data", None)
        if type(data).__name__ == "GenerationSpanData":
            model = str(getattr(data, "model", "") or "")
            if model.startswith("vertex_ai/"):
                data.model = model.split("/", 1)[1]
            return "generate-response"
        # One model step. The SDK calls this "turn", which is not a stable action name.
        if type(data).__name__ == "TurnSpanData":
            return "plan-next-step"
        return original(obj)

    processor_module._get_span_name = _get_span_name
    processor_module._rental_names = True


def _capture_reasoning() -> None:
    """Put Gemini reasoning text on the generation as a reasoning content part.

    The chat-completions mapper only copies text parts. A reasoning part is what
    Langfuse renders as the model's thinking.
    """
    import openinference.instrumentation.openai_agents._processor as processor_module

    if getattr(processor_module, "_rental_reasoning", False):
        return
    original = processor_module._get_attributes_from_chat_completions_message_content_item
    content_type = processor_module.MESSAGE_CONTENT_TYPE
    content_text = processor_module.MESSAGE_CONTENT_TEXT

    def _content_item(obj, prefix=""):
        yield from original(obj, prefix)
        if obj.get("type") == "reasoning" and (text := obj.get("text")):
            yield f"{prefix}{content_type}", "reasoning"
            yield f"{prefix}{content_text}", text

    processor_module._get_attributes_from_chat_completions_message_content_item = _content_item
    processor_module._rental_reasoning = True


def _step_output(data) -> str:
    """Assistant text or tool names from a generation, for the step that contains it."""
    output = getattr(data, "output", None)
    if not isinstance(output, list):
        return ""
    texts: list[str] = []
    tools: list[str] = []
    for message in output:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                    texts.append(str(part["text"]).strip())
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(name, str) and name:
                tools.append(name)
    if texts:
        return texts[-1]
    if tools:
        return "Called " + ", ".join(tools)
    return ""


def _reasoning_text(message: dict) -> str:
    parts: list[str] = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        parts.append(reasoning.strip())
    blocks = message.get("thinking_blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            text = block.get("thinking") or block.get("text") or ""
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n\n".join(parts)


def _lift_reasoning(data) -> None:
    """Move reasoning onto a content part and drop opaque thought signatures."""
    output = getattr(data, "output", None)
    if not isinstance(output, list):
        return
    cleaned = []
    for message in output:
        if not isinstance(message, dict):
            cleaned.append(message)
            continue
        message = dict(message)
        message.pop("provider_specific_fields", None)
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            message["tool_calls"] = [
                {key: value for key, value in call.items() if key != "provider_specific_fields"}
                if isinstance(call, dict)
                else call
                for call in calls
            ]
        reasoning = _reasoning_text(message)
        message.pop("reasoning_content", None)
        message.pop("thinking_blocks", None)
        if reasoning:
            content = message.get("content")
            parts: list = [{"type": "reasoning", "text": reasoning}]
            if isinstance(content, str) and content:
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                parts.extend(content)
            message["content"] = parts
        cleaned.append(message)
    data.output = cleaned


def _patch_processor(processor) -> None:
    original_start = processor.on_trace_start
    original_end = processor.on_trace_end
    original_span_start = processor.on_span_start
    original_span_end = processor.on_span_end

    def on_trace_start(trace) -> None:
        original_start(trace)
        span = processor._root_spans.get(trace.trace_id)
        io = _turn_io()
        if span is None or io is None:
            return
        context = span.get_span_context()
        io["trace_id"] = format(context.trace_id, "032x")
        io["observation_id"] = format(context.span_id, "016x")
        _set_io(span, io, root=True)

    def on_trace_end(trace) -> None:
        span = processor._root_spans.get(trace.trace_id)
        io = _turn_io()
        if span is not None and io is not None and io.get("output") is not None:
            span.set_attribute("output.value", str(io["output"]))
        original_end(trace)

    def on_span_start(span) -> None:
        if type(span.span_data).__name__ == "TaskSpanData":
            root = processor._root_spans.get(span.trace_id)
            if root is not None:
                processor._otel_spans[span.span_id] = root
                _TASK_ALIASES.add(span.span_id)
            return
        original_span_start(span)
        otel = processor._otel_spans.get(span.span_id)
        io = _turn_io()
        if otel is None or io is None:
            return
        if getattr(span.span_data, "type", None) == "agent":
            message = str(io.get("input") or "")
            if message:
                otel.set_attribute("input.value", message)
        _set_io(otel, io, root=False)

    def _annotate_span_end(span, processor) -> None:
        if type(span.span_data).__name__ == "GenerationSpanData":
            _lift_reasoning(span.span_data)
            io = _turn_io()
            step_output = _step_output(span.span_data)
            if io is not None and step_output:
                io["step_output"] = step_output
                if not step_output.startswith("Called "):
                    io["assistant"] = step_output
            return
        otel = processor._otel_spans.get(span.span_id)
        io = _turn_io()
        if otel is None or io is None:
            return
        if type(span.span_data).__name__ == "TurnSpanData":
            if io.get("input"):
                otel.set_attribute("input.value", str(io["input"]))
            if io.get("step_output"):
                otel.set_attribute("output.value", str(io["step_output"]))
                io["step_output"] = None
        elif getattr(span.span_data, "type", None) == "agent" and io.get("assistant"):
            otel.set_attribute("output.value", str(io["assistant"]))

    def on_span_end(span) -> None:
        if span.span_id in _TASK_ALIASES:
            _TASK_ALIASES.discard(span.span_id)
            processor._otel_spans.pop(span.span_id, None)
            return
        try:
            _annotate_span_end(span, processor)
        except Exception as exc:
            print(f"  langfuse: {type(exc).__name__}: {exc}")
        try:
            original_span_end(span)
        except Exception as exc:
            print(f"  langfuse end: {type(exc).__name__}: {exc}")
            raise

    processor.on_trace_start = on_trace_start
    processor.on_trace_end = on_trace_end
    processor.on_span_start = on_span_start
    processor.on_span_end = on_span_end


def _turn_io() -> dict | None:
    if _TURN_IO is None:
        return None
    io = _TURN_IO.get()
    return io if isinstance(io, dict) else None


def _set_io(span, io: dict, *, root: bool) -> None:
    if root:
        span.set_attribute("input.value", str(io.get("input") or ""))
    item_id = io.get("experiment_item_id")
    experiment = _experiment
    if not item_id or not experiment:
        return
    span.set_attribute("langfuse.experiment.id", experiment["id"])
    span.set_attribute("langfuse.experiment.name", experiment["name"])
    if experiment.get("dataset_id"):
        span.set_attribute("langfuse.experiment.dataset.id", experiment["dataset_id"])
    span.set_attribute("langfuse.experiment.item.id", item_id)
    root_id = io.get("observation_id")
    if root_id:
        span.set_attribute("langfuse.experiment.item.root_observation_id", root_id)
    if root:
        span.set_attribute("langfuse.experiment.description", experiment["description"])
        expected = io.get("expected_output")
        if expected is not None:
            import json

            span.set_attribute(
                "langfuse.experiment.item.expected_output",
                json.dumps(expected, default=str),
            )


class TurnTrace:
    def __init__(self, user_message: str = ""):
        self.user_message = user_message
        self._io: dict | None = None
        self._stack: ExitStack | None = None
        self._token = None
        self._closed = False

    @property
    def trace_id(self) -> str | None:
        if self._io:
            return self._io.get("trace_id")
        return None

    def tool(self, name: str, args: dict, result: str, seconds: float) -> None:
        langfuse = client()
        if langfuse is None or name != "run_sql":
            return
        query = str((args or {}).get("query") or "")
        neighborhoods, amenities = _enums()
        try:
            for score in sql_scores(query, result, self.user_message, neighborhoods, amenities):
                langfuse.score_current_span(
                    name=score["name"],
                    value=float(score["value"]),
                    data_type="NUMERIC",
                    comment=score.get("comment") or None,
                )
        except Exception as exc:
            print(f"  langfuse: {type(exc).__name__}: {exc}")
            return

    def score(self, name: str, value: float, comment: str = "") -> None:
        langfuse = client()
        if langfuse is None or not self.trace_id:
            return
        try:
            langfuse.create_score(
                name=name,
                value=float(value),
                data_type="NUMERIC",
                trace_id=self.trace_id,
                observation_id=None if self._io is None else self._io.get("observation_id"),
                comment=comment or None,
            )
        except Exception:
            return

    def finish(self, output: str) -> None:
        if self._closed:
            return
        self._closed = True
        if self._io is not None:
            self._io["output"] = output or ""
        stack = self._stack
        self._stack = None
        if stack is not None:
            stack.close()
        if self._token is not None and _TURN_IO is not None:
            _TURN_IO.reset(self._token)
            self._token = None
        langfuse = client()
        if langfuse is not None:
            try:
                langfuse.flush()
            except Exception:
                return


@contextmanager
def begin_turn(
    account_id: str,
    session_id: str | None,
    message: str,
    *,
    feature: str = "chat",
    tags: list[str] | None = None,
    environment: str | None = None,
    experiment_item_id: str | None = None,
    expected_output: Any = None,
) -> Iterator[TurnTrace]:
    """One chat turn. The context stays open until finish(), which flushes."""
    global _TURN_IO
    install()
    turn = TurnTrace(message)
    langfuse = client()
    if langfuse is None:
        yield turn
        turn._closed = True
        return
    import contextvars

    from agents import trace as agent_trace
    from langfuse import propagate_attributes

    if _TURN_IO is None:
        _TURN_IO = contextvars.ContextVar("rental_langfuse_turn", default=None)
    io = {
        "input": message,
        "output": None,
        "trace_id": None,
        "observation_id": None,
        "experiment_item_id": experiment_item_id,
        "expected_output": expected_output,
    }
    token = _TURN_IO.set(io)
    turn._io = io
    turn._token = token
    attributes = {
        "trace_name": TRACE_NAME,
        "tags": tags or ["rental-chat"],
        "metadata": {"feature": feature},
        "environment": environment or _environment(),
    }
    if account_id:
        attributes["user_id"] = account_id
    if session_id:
        attributes["session_id"] = session_id
    stack = ExitStack()
    turn._stack = stack
    stack.enter_context(propagate_attributes(**attributes))
    if experiment_item_id and _experiment and _experiment.get("id"):
        from langfuse._client.propagation import (
            PropagatedExperimentAttributes,
            _propagate_attributes,
        )

        dataset_id = _experiment.get("dataset_id")
        stack.enter_context(
            _propagate_attributes(
                experiment=PropagatedExperimentAttributes(
                    experiment_id=_experiment["id"],
                    experiment_name=_experiment["name"],
                    experiment_metadata=None,
                    experiment_dataset_id=str(dataset_id) if dataset_id else None,
                    experiment_item_id=experiment_item_id,
                    experiment_item_metadata=None,
                    experiment_item_root_observation_id=experiment_item_id,
                )
            )
        )
    stack.enter_context(
        agent_trace(TRACE_NAME, group_id=session_id) if session_id else agent_trace(TRACE_NAME)
    )
    try:
        yield turn
    finally:
        turn.finish("" if io.get("output") is None else str(io.get("output")))


def prepare_experiment(dataset_name: str, description: str) -> None:
    """One experiment id for this process, linked to the Langfuse dataset."""
    global _experiment
    install()
    langfuse = client()
    if langfuse is None:
        _experiment = None
        return
    dataset_id = None
    try:
        try:
            dataset = langfuse.create_dataset(name=dataset_name, description=description)
        except Exception:
            dataset = langfuse.get_dataset(dataset_name)
        dataset_id = getattr(dataset, "id", None)
    except Exception as exc:
        print(f"  langfuse: {type(exc).__name__}: {exc}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _experiment = {
        "id": uuid.uuid4().hex,
        "name": f"{dataset_name}-{stamp}",
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "description": description,
    }


def upsert_gold_item(case_id: str, question: str, expected: dict) -> str | None:
    langfuse = client()
    if langfuse is None or _experiment is None:
        return None
    item_id = f"rental-sql-{case_id}"
    langfuse.create_dataset_item(
        dataset_name=_experiment["dataset_name"],
        id=item_id,
        input={"question": question},
        expected_output=expected,
        metadata={"case": case_id},
    )
    return item_id


def record_gold(case_id: str, question: str, expected: dict, hit: bool, output: str) -> None:
    """A gold check that does not call the model. One evaluator trace per case."""
    langfuse = client()
    if langfuse is None:
        return
    try:
        item_id = upsert_gold_item(case_id, question, expected)
        io = {
            "input": question,
            "output": output,
            "trace_id": None,
            "observation_id": None,
            "experiment_item_id": item_id,
            "expected_output": expected,
        }
        global _TURN_IO
        import contextvars

        from langfuse import propagate_attributes

        if _TURN_IO is None:
            _TURN_IO = contextvars.ContextVar("rental_langfuse_turn", default=None)
        token = _TURN_IO.set(io)
        try:
            with propagate_attributes(
                user_id="eval",
                tags=["sql-eval"],
                metadata={"feature": "sql-eval", "case": case_id},
                environment="experiment",
                trace_name="check-gold-answer",
            ):
                with langfuse.start_as_current_observation(
                    name="check-gold-answer",
                    as_type="evaluator",
                    input={"question": question},
                    metadata={"case": case_id},
                ) as span:
                    otel = getattr(span, "_otel_span", None)
                    if otel is not None:
                        context = otel.get_span_context()
                        io["trace_id"] = format(context.trace_id, "032x")
                        io["observation_id"] = format(context.span_id, "016x")
                    from langfuse._client.propagation import (
                        PropagatedExperimentAttributes,
                        _propagate_attributes,
                    )

                    experiment = _experiment or {}
                    propagated = None
                    if item_id and experiment.get("id"):
                        propagated = _propagate_attributes(
                            experiment=PropagatedExperimentAttributes(
                                experiment_id=experiment["id"],
                                experiment_name=experiment["name"],
                                experiment_metadata=None,
                                experiment_dataset_id=experiment.get("dataset_id"),
                                experiment_item_id=item_id,
                                experiment_item_metadata=None,
                                experiment_item_root_observation_id=io["observation_id"] or span.id,
                            )
                        )
                    if propagated is None:
                        from contextlib import nullcontext

                        propagated = nullcontext()
                    with propagated:
                        if otel is not None:
                            _set_io(otel, io, root=True)
                            otel.set_attribute("output.value", str(output)[:2000])
                        span.update(output={"hit": bool(hit), "preview": str(output)[:500]})
                        span.score(
                            name="sql_expected_hit",
                            value=1 if hit else 0,
                            data_type="NUMERIC",
                            comment=case_id,
                        )
        finally:
            _TURN_IO.reset(token)
        langfuse.flush()
    except Exception as exc:
        print(f"  langfuse: {type(exc).__name__}: {exc}")


def _current_span():
    from opentelemetry import trace

    span = trace.get_current_span()
    if span.get_span_context().span_id == 0:
        return None
    return span


_STATUS_WORDS = ("rented", "delisted", "in-contract", "in contract", "off-market", "off market")
_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_EQ = {
    "neighborhood": re.compile(r"neighborhood\s*=\s*'((?:[^']|'')*)'", re.IGNORECASE),
    "amenity": re.compile(r"amenity\s*=\s*'((?:[^']|'')*)'", re.IGNORECASE),
}
_IN = {
    "neighborhood": re.compile(r"neighborhood\s+in\s*\(([^)]*)\)", re.IGNORECASE),
    "amenity": re.compile(r"amenity\s+in\s*\(([^)]*)\)", re.IGNORECASE),
}
_ACTIVE = re.compile(r"""listing_status\s*=\s*['"]active['"]""", re.IGNORECASE)


def _sql_literals(query: str, column: str) -> list[str]:
    """Equality and IN literals, with a doubled apostrophe turned back into one."""
    found = [raw.replace("''", "'") for raw in _EQ[column].findall(query or "")]
    for group in _IN[column].findall(query or ""):
        found.extend(raw.replace("''", "'") for raw in _QUOTED.findall(group))
    return found


def sql_scores(query: str, result: str, user_message: str, neighborhoods: set[str] | None = None, amenities: set[str] | None = None) -> list[dict]:
    """Deterministic scores for one run_sql call. Values are 0 or 1, plus row count."""
    import json

    text = result or ""
    rejected = text.startswith("Rejected:")
    parsed = None
    if not rejected:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    executed = isinstance(parsed, dict) and "columns" in parsed and "error" not in parsed
    rows = parsed.get("rows") if isinstance(parsed, dict) and isinstance(parsed.get("rows"), list) else []
    lowered = (query or "").casefold()
    asked = (user_message or "").casefold()
    mentions_listings = "listings" in lowered
    other_status = any(word in asked for word in _STATUS_WORDS)
    if not mentions_listings or other_status or _ACTIVE.search(query or ""):
        active_score = 1
    else:
        active_score = 0

    known = 1
    comments = []
    if neighborhoods is not None:
        for name in _sql_literals(query or "", "neighborhood"):
            if name not in neighborhoods:
                known = 0
                comments.append(name)
    if amenities is not None:
        for name in _sql_literals(query or "", "amenity"):
            if name not in amenities:
                known = 0
                comments.append(name)

    return [
        {"name": "sql_read_only", "value": 0 if rejected else 1, "comment": "guardrail" if rejected else ""},
        {"name": "sql_executed", "value": 1 if executed else 0, "comment": ""},
        {"name": "sql_active_filter", "value": active_score, "comment": ""},
        {
            "name": "sql_known_enums",
            "value": known,
            "comment": ", ".join(comments[:8]),
        },
        {"name": "sql_row_count", "value": float(len(rows)), "comment": ""},
    ]


def _enums() -> tuple[set[str] | None, set[str] | None]:
    try:
        from tools import load_mappings
        import json
        catalog = json.loads(load_mappings())
    except Exception:
        return None, None
    neighborhoods = set()
    amenities = set()
    for column in catalog.get("columns") or []:
        values = column.get("enum_values") or []
        if column.get("name") == "neighborhood":
            neighborhoods.update(str(value) for value in values)
        if column.get("name") == "amenity":
            amenities.update(str(value) for value in values)
    return neighborhoods, amenities
