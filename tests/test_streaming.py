"""Offline SSE tests: python -m unittest discover -s tests."""

import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.dict(os.environ, APP_ENV="local", LITELLM_LOCAL_MODEL_COST_MAP="True",
                LANGFUSE_SECRET_KEY="", LANGFUSE_PUBLIC_KEY=""):
    import present
    with patch.object(present, "init_ui"):
        import app


def raw(kind, **fields):
    return SimpleNamespace(type="raw_response_event", data=SimpleNamespace(type=kind, **fields))


class StreamingTest(unittest.IsolatedAsyncioTestCase):
    async def test_text_arrives_before_completion_and_resets_across_tools(self):
        hooks = app.RecordToolCalls()
        release = asyncio.Event()

        async def events():
            yield raw("response.reasoning_summary_text.delta", delta="private")
            yield raw("response.output_text.delta", delta="Draft")
            yield raw("response.output_item.added", item=SimpleNamespace(type="function_call"))
            yield raw("response.function_call_arguments.delta", delta="arguments")
            yield raw("response.created")
            yield raw("response.output_text.delta", delta="Two ")
            await release.wait()
            yield raw("response.output_text.delta", delta="matches.")

        result = SimpleNamespace(stream_events=events, final_output="Two matches.")

        async def run():
            text = await app._stream_answer(result, hooks)
            await app._emit_done(hooks, None, "Find rentals", text, "session", "user", {})

        response = app._event_stream(hooks, run)
        stream = response.body_iterator

        async def read():
            frame = await asyncio.wait_for(stream.__anext__(), 2)
            self.assertTrue(frame.startswith("data: ") and frame.endswith("\n\n"))
            return json.loads(frame[6:])

        self.assertEqual(await read(), {"type": "answer_delta", "text": "Draft"})
        self.assertEqual(await read(), {"type": "answer_reset"})
        self.assertEqual(await read(), {"type": "answer_delta", "text": "Two "})
        release.set()
        self.assertEqual(await read(), {"type": "answer_delta", "text": "matches."})
        done = await read()
        self.assertEqual((done["type"], done["response"]), ("done", "Two matches."))
        self.assertEqual([e async for e in stream], [])

    async def test_disconnect_cancels_sdk(self):
        hooks = app.RecordToolCalls()

        async def events():
            yield raw("response.output_text.delta", delta="Partial")
            await asyncio.Event().wait()

        result = SimpleNamespace(stream_events=events, cancel=Mock())
        stream = app._event_stream(hooks, lambda: app._stream_answer(result, hooks)).body_iterator
        await asyncio.wait_for(stream.__anext__(), 2)
        await stream.aclose()
        result.cancel.assert_called_once_with()

    async def test_history_only_shows_confirmed_listing_and_pin(self):
        cards = [
            {"listing_id": "a", "building": "First House", "rent": 4500, "lat": 40.7, "lng": -74},
            {"listing_id": "b", "building": "Second House", "rent": 4200, "lat": 40.8, "lng": -74},
        ]
        items = [
            {"role": "user", "content": "What is the cheapest apartment?"},
            {"role": "assistant", "content": "Checking First House."},
            {"type": "function_call", "name": "search_listings", "call_id": "search"},
            {"type": "function_call_output", "call_id": "search", "output": json.dumps({"listings": cards})},
            {"role": "assistant", "content": "Second House."},
        ]
        with patch.object(present, "_resolve_refs", return_value=["a", "b"]), \
             patch.object(present, "_cards", return_value=cards), \
             patch.object(present, "favorite_ids", return_value=set()):
            turn, = present._turns(items)
        self.assertEqual(turn["response"], "Second House.")
        self.assertEqual(turn["listings"], [cards[1]])
        self.assertEqual([pin["listing_id"] for pin in turn["map"]["pins"]], ["b"])
