import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx
from pydantic import SecretStr

from bootstrap import api_resources
from core.config import ApiSettings, ModelSettings
from core.errors import AppError, ErrorCode
from models.openai_compatible import open_model
from models.smoke import ProbeResult

MESSAGES = [{"role": "user", "content": "synthetic test request"}]


def model_settings(name="probe", timeout=2):
    return ModelSettings(
        enabled=True,
        name=name,
        timeout_seconds=timeout,
        base_url="https://model.invalid/v1",
        api_key=SecretStr("synthetic-model-key"),
    )


def deadline():
    return datetime.now(timezone.utc) + timedelta(seconds=10)


def chat_reply(content):
    return httpx.Response(
        200,
        json={
            "id": "probe",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "model": "probe",
            "created": 0,
            "object": "chat.completion",
        },
    )


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self, finish):
        self.finish = finish
        self.closed = False

    async def __aiter__(self):
        payload = {
            "id": "probe", "model": "probe", "created": 0, "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(payload)}\n\n".encode()
        if self.finish:
            payload["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            yield f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()

    async def aclose(self):
        self.closed = True


class TrackedTransport(httpx.MockTransport):
    closed = False

    async def aclose(self):
        self.closed = True


class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_and_structured_request_share_pool_and_close_resources(self):
        stream = TrackedStream(finish=True)
        sent = []

        def upstream(request):
            payload = json.loads(request.content)
            sent.append(payload)
            self.assertEqual(str(request.url), "https://model.invalid/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-model-key")
            if payload.get("stream"):
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
            return chat_reply('{"status":"ok"}')

        transport = TrackedTransport(upstream)
        async with open_model(model_settings(), transport=transport) as model:
            async with model.stream_text(MESSAGES, deadline_at=deadline()) as deltas:
                self.assertEqual([delta async for delta in deltas], ["OK"])
            self.assertTrue(stream.closed)
            result = await model.complete_structured(MESSAGES, ProbeResult, deadline_at=deadline())
            self.assertEqual(result.status, "ok")
            self.assertFalse(transport.closed)
        self.assertTrue(transport.closed)
        self.assertEqual(sent[1]["response_format"], {"type": "json_object"})
        self.assertIn("JSON Schema", sent[1]["messages"][0]["content"])
        self.assertEqual(sent[1]["messages"][1:], MESSAGES)

    async def test_stream_truncation_and_early_consumer_exit_close_response(self):
        for stop_early in (False, True):
            with self.subTest(stop_early=stop_early):
                stream = TrackedStream(finish=False)
                transport = TrackedTransport(lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=stream
                ))
                async with open_model(model_settings(), transport=transport) as model:
                    if stop_early:
                        async with model.stream_text(MESSAGES, deadline_at=deadline()) as deltas:
                            self.assertEqual(await anext(deltas), "OK")
                    else:
                        with self.assertRaises(AppError) as failure:
                            async with model.stream_text(MESSAGES, deadline_at=deadline()) as deltas:
                                _ = [delta async for delta in deltas]
                        self.assertEqual(failure.exception.code, ErrorCode.UPSTREAM_INTERRUPTED)
                    self.assertTrue(stream.closed)

    async def test_controlled_errors_are_not_retried_or_leaked(self):
        for reply, code in (
            (httpx.Response(401, text="private-upstream-data"), ErrorCode.UPSTREAM_AUTH_FAILED),
            (httpx.Response(429, text="private-upstream-data"), ErrorCode.RATE_LIMITED),
            (httpx.Response(200, json={"choices": [{"finish_reason": "stop"}]}), ErrorCode.UPSTREAM_INVALID_RESULT),
            (chat_reply('{"status":"private-upstream-data"}'), ErrorCode.UPSTREAM_INVALID_RESULT),
        ):
            with self.subTest(code=code):
                calls = []

                def upstream(request):
                    calls.append(request)
                    return reply

                async with open_model(model_settings(), transport=TrackedTransport(upstream)) as model:
                    with self.assertRaises(AppError) as failure:
                        await model.complete_structured(MESSAGES, ProbeResult, deadline_at=deadline())
                self.assertEqual(failure.exception.code, code)
                self.assertNotIn("private-upstream-data", str(failure.exception))
                self.assertEqual(len(calls), 1)

    async def test_model_timeout_covers_total_call(self):
        async def slow_upstream(_):
            await asyncio.sleep(1)
            return chat_reply('{"status":"ok"}')

        async with open_model(
            model_settings(timeout=0.02), transport=TrackedTransport(slow_upstream)
        ) as model:
            with self.assertRaises(AppError) as failure:
                await model.complete_structured(MESSAGES, ProbeResult, deadline_at=deadline())
            self.assertEqual(failure.exception.code, ErrorCode.TIMEOUT)

    async def test_partial_startup_closes_already_opened_model(self):
        actions = []

        @asynccontextmanager
        async def partially_available(settings):
            if settings.name == "assessment":
                raise AppError(ErrorCode.UPSTREAM_UNAVAILABLE)
            actions.append("open")
            try:
                yield object()
            finally:
                actions.append("close")

        settings = ApiSettings(
            _env_file=None,
            chat_model=model_settings("chat"),
            jev_model=model_settings("jev"),
            assessment_model=model_settings("assessment"),
            chat_token="synthetic-chat-machine-token-001-local",
            assessment_token="synthetic-assessment-machine-token-002-local",
        )
        with patch("bootstrap.open_model", partially_available):
            with self.assertRaises(AppError):
                async with api_resources(settings):
                    self.fail("Both models must start before resources become available")
        self.assertEqual(actions, ["open", "close"])
