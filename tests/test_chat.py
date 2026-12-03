import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from bootstrap import create_app
from core.config import ApiSettings, ModelSettings
from core.context import RequestContext, Scope
from models.openai_compatible import open_model
from rag.retrieval import Evidence, SearchResult
from scenarios.customer_service.routes import chat_events
from test_contracts import fixture
from test_http import CHAT_TOKEN
from transport.http.contracts import ChatRunRequest
from transport.http.chat_events import InternalCitationData


class ModelStream(httpx.AsyncByteStream):
    def __init__(self, text, *, finish=True, stall=False):
        self.text = text
        self.finish = finish
        self.stall = stall
        self.closed = False

    async def __aiter__(self):
        base = {"id": "synthetic", "model": "test", "created": 1, "object": "chat.completion.chunk"}
        choices = [{"index": 0, "delta": {"role": "assistant", "content": self.text}, "finish_reason": None}]
        yield f"data: {json.dumps({**base, 'choices': choices})}\n\n".encode()
        if self.stall:
            await asyncio.Event().wait()
        if self.finish:
            choices = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            yield f"data: {json.dumps({**base, 'choices': choices})}\n\ndata: [DONE]\n\n".encode()

    async def aclose(self):
        self.closed = True


def events(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


class CustomerServiceTests(unittest.IsolatedAsyncioTestCase):
    async def setup_model(self, streams, timeout=3):
        self.sent = []
        pending = iter(streams)

        def upstream(request):
            self.sent.append(json.loads(request.content))
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=next(pending)
            )

        @asynccontextmanager
        async def provider(settings):
            async with open_model(settings, transport=httpx.MockTransport(upstream)) as model:
                yield model

        settings = ApiSettings(
            _env_file=None,
            chat_token=CHAT_TOKEN,
            chat_model=ModelSettings(enabled=True, name="test", timeout_seconds=timeout,
                                     base_url="https://model.invalid", api_key="synthetic-provider-key"),
        )
        self.app = create_app(settings)
        with patch("bootstrap.open_model", provider):
            await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        )
        self.headers = {**fixture("chat")["headers"], "Authorization": f"Bearer {CHAT_TOKEN}"}
        self.request = fixture("chat")["request"]

    async def test_two_turns_preserve_roles_with_one_internal_done_each(self):
        first = ModelStream("您好")
        second = ModelStream("记得")
        await self.setup_model([first, second])
        request = {**self.request, "history": []}
        response = await self.client.post("/v1/chat/runs", json=request, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([event["type"] for event in events(response.text)], ["text_delta", "done"])
        request.update(
            runId="run-second",
            history=[{"role": "user", "content": request["prompt"]}, {"role": "assistant", "content": "您好"}],
            prompt="你还记得吗？",
        )
        response = await self.client.post("/v1/chat/runs", json=request, headers=self.headers)
        outgoing = events(response.text)
        self.assertEqual([event["data"] for event in outgoing], [{"text": "记得"}, {"status": "completed"}])
        self.assertEqual([msg["role"] for msg in self.sent[-1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertTrue(first.closed and second.closed)

    async def test_upstream_eof_is_failed(self):
        upstream = ModelStream("未结束", finish=False)
        await self.setup_model([upstream])
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        actual = events(response.text)
        self.assertEqual([event["type"] for event in actual], ["text_delta", "error", "done"])
        self.assertEqual(actual[1]["data"]["code"], "UPSTREAM_INTERRUPTED")
        self.assertEqual(actual[-1]["data"]["status"], "failed")
        self.assertTrue(upstream.closed)

    async def test_authorized_evidence_reaches_model_and_application_emits_citation(self):
        await self.setup_model([ModelStream("请填写评估表。[citation:forged]")])
        citation = InternalCitationData(citationId="known-citation", knowledgeId="7", title="入住须知",
                                        sourceVersion="2", buildId="active", chunkId="a" * 64,
                                        receipt="b" * 64, page=2, excerpt="须填写评估表。")
        search = AsyncMock(return_value=SearchResult([Evidence("入住前须填写评估表。", citation)], "found"))
        self.app.state.customer_service._knowledge = SimpleNamespace(search=search)
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        outgoing = events(response.text)
        self.assertEqual([event["type"] for event in outgoing], ["citation", "text_delta", "done"])
        self.assertEqual(outgoing[0]["data"]["page"], 2)
        self.assertEqual(outgoing[1]["data"]["text"], "请填写评估表。")
        self.assertIn("入住前须填写评估表。", self.sent[0]["messages"][-2]["content"])
        self.assertEqual(self.sent[0]["messages"][-1]["content"], self.request["prompt"])
        self.assertNotIn(citation.receipt, json.dumps(self.sent[0]))

    async def test_model_timeout_is_terminal_and_closes_response(self):
        upstream = ModelStream("先返回", stall=True)
        await self.setup_model([upstream], timeout=0.15)
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        actual = events(response.text)
        self.assertEqual(actual[-2]["data"]["code"], "TIMEOUT")
        self.assertEqual(actual[-1]["data"]["status"], "failed")
        self.assertTrue(upstream.closed)

    async def test_closing_consumer_cancels_model_read(self):
        upstream = ModelStream("先返回", stall=True)
        await self.setup_model([upstream])
        context = RequestContext(Scope.CHAT, "test-trace", datetime.now(timezone.utc) + timedelta(seconds=3), "1")
        consumer = chat_events(self.app.state.customer_service, ChatRunRequest.model_validate(self.request), context)
        self.assertEqual(events(await anext(consumer))[0]["type"], "text_delta")
        await consumer.aclose()
        self.assertTrue(upstream.closed)
