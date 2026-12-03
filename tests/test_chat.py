import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from bootstrap import create_app
from core.config import ApiSettings, ChatRagSettings, ModelSettings, RagSettings
from core.context import RequestContext, Scope
from models.jev import open_jev
from models.openai_compatible import open_model
from rag.evidence import SignedCitation
from rag.retrieval import Evidence, SearchResult
from scenarios.customer_service.catalog import CatalogDetail, CatalogItem, CatalogPage, ScheduledProject
from scenarios.customer_service.routes import chat_events
from test_contracts import fixture
from test_http import CHAT_TOKEN
from transport.http.contracts import ChatRunRequest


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
    async def setup_model(self, streams, timeout=3, *, routes=(), rewritten=(), search=None, catalog=None):
        self.sent = []
        self.calls = []
        pending = iter(streams)
        decisions = iter(routes)
        rewrites = iter(rewritten)
        catalog_conditions = []

        def route_upstream(request):
            body = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/systemone")
            self.assertEqual(body["model"], "jev-latest")
            self.assertEqual(body["questions"]["intent"]["type"], "choice")
            self.calls.append((request.url.host, "jev", request.headers["Authorization"], body))
            decision = next(decisions, {"intent": "chitchat"})
            if isinstance(decision, Exception):
                raise decision
            if decision["intent"] == "nursing":
                catalog_conditions.append(decision)
            return httpx.Response(200, json={"answers": {"intent": {"type": "choice", "choice": decision["intent"]}}})

        def upstream(request):
            body = json.loads(request.content)
            name = body["model"]
            self.calls.append((request.url.host, name, request.headers["Authorization"], body))
            if name == "rewrite" or not body.get("stream"):
                output = next(rewrites, {}) if name == "rewrite" else catalog_conditions.pop(0)
                if isinstance(output, Exception):
                    raise output
                return httpx.Response(200, json={
                    "id": "synthetic", "model": name, "created": 1, "object": "chat.completion",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)}}],
                })
            self.sent.append(body)
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=next(pending)
            )

        @asynccontextmanager
        async def provider(settings):
            async with open_model(settings, transport=httpx.MockTransport(upstream)) as model:
                yield model

        @asynccontextmanager
        async def route_provider(settings):
            async with open_jev(settings, transport=httpx.MockTransport(route_upstream)) as model:
                yield model

        def model(name, max_seconds):
            return ModelSettings(enabled=True, name=name, timeout_seconds=max_seconds,
                                 base_url=f"https://{name}.invalid" + ("/v1/systemone" if name == "jev" else ""),
                                 api_key=f"synthetic-{name}-key")

        settings = ApiSettings(
            _env_file=None, chat_token=CHAT_TOKEN, chat_model=model("test", timeout),
            jev_model=model("jev", timeout),
            chat_rag=ChatRagSettings(rewrite_model=model("rewrite", timeout)),
            java_base_url="http://java.invalid",
            retrieval_token="r" * 36,
            rag=RagSettings(enabled=search is not None, model_path=Path(__file__).parent,
                            model_revision="a" * 40, milvus_uri="http://milvus.invalid"),
        )
        self.app = create_app(settings)
        with (patch("bootstrap.open_model", provider),
              patch("bootstrap.open_jev", route_provider),
              patch("bootstrap.open_search", AsyncMock(return_value=SimpleNamespace(search=search))),
              patch("bootstrap.open_catalog", AsyncMock(return_value=catalog))):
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
        self.assertEqual(outgoing[0]["data"], {"text": "记得"})
        self.assertEqual(outgoing[-1]["data"]["status"], "completed")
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
        citation = SignedCitation(citation_id="known-citation", knowledge_id="7", title="入住须知",
                                        source_version="2", build_id="active", chunk_id="a" * 64,
                                        receipt="b" * 64, page=2, excerpt="须填写评估表。")
        search = AsyncMock(return_value=SearchResult([Evidence("入住前须填写评估表。", citation)], "found"))
        await self.setup_model(
            [ModelStream("请填写评估表。[citation:forged]")], routes=[{"intent": "knowledge"}], search=search,
            rewritten=[{"standalone_query": "入住需要填写哪些表格？", "keywords": "入住 表格"}],
        )
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        outgoing = events(response.text)
        self.assertEqual([event["type"] for event in outgoing], ["citation", "text_delta", "done"])
        self.assertEqual(outgoing[0]["data"], {
            "citationId": "known-citation", "knowledgeId": "7", "title": "入住须知",
            "sourceVersion": "2", "buildId": "active", "page": 2, "excerpt": "须填写评估表。",
            "chunkId": "a" * 64, "receipt": "b" * 64,
        })
        self.assertEqual(outgoing[1]["data"]["text"], "请填写评估表。")
        self.assertIn("入住前须填写评估表。", self.sent[0]["messages"][-2]["content"])
        self.assertEqual(self.sent[0]["messages"][-1]["content"], self.request["prompt"])
        self.assertNotIn(citation.receipt, json.dumps(self.sent[0]))
        self.assertEqual(search.await_count, 1)
        self.assertEqual(search.await_args.args[0].semantic, "入住需要填写哪些表格？")
        self.assertEqual([name for _, name, _, _ in self.calls], ["jev", "rewrite", "test"])

    async def test_model_timeout_is_terminal_and_closes_response(self):
        upstream = ModelStream("先返回", stall=True)
        await self.setup_model([upstream], timeout=0.8)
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

    async def test_chitchat_limit_and_topic_change_reset_count(self):
        await self.setup_model([ModelStream("聊聊养老服务也可以。") for _ in range(4)],
                               routes=[{"intent": "chitchat"}] * 4 + [{"intent": "human"}, {"intent": "chitchat"}])
        request = {**self.request, "history": []}
        for index in range(6):
            request["runId"] = f"run-chat-{index}"
            response = await self.client.post("/v1/chat/runs", json=request, headers=self.headers)
            actual = events(response.text)
            self.assertEqual([event["type"] for event in actual], ["text_delta", "done"])
            request["previousState"] = actual[-1]["data"]["workflowState"]
            if index == 3:
                self.assertIn("我主要协助", actual[0]["data"]["text"])
            if index == 4:
                self.assertIn("护理部", actual[0]["data"]["text"])
        self.assertEqual(len(self.sent), 4)
        self.assertEqual(request["previousState"]["chitchat_count"], 1)
        self.assertTrue(all(host == "jev.invalid" and token == "Bearer synthetic-jev-key"
                            for host, name, token, _ in self.calls if name == "jev"))

    async def test_invalid_route_is_one_controlled_failure(self):
        await self.setup_model([], routes=[{"intent": "unknown"}])
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        actual = events(response.text)
        self.assertEqual([event["type"] for event in actual], ["error", "done"])
        self.assertEqual(actual[0]["data"]["code"], "UPSTREAM_INVALID_RESULT")

    async def test_catalog_followup_uses_current_run_and_session_candidates(self):
        catalog = SimpleNamespace(
            list=AsyncMock(return_value=CatalogPage((CatalogItem(47, "甲计划"), CatalogItem(48, "乙计划")), 2)),
            detail=AsyncMock(return_value=CatalogDetail(
                48, "乙计划", projects=(ScheduledProject("巡查", cycle=0, frequency=2),),
            )),
        )
        route = {"intent": "nursing", "catalog": {"resource": "plan", "action": "detail", "ordinal": 2}}
        await self.setup_model([], routes=[{"intent": "nursing", "catalog": {}}, route, route], catalog=catalog)
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        actual = events(response.text)
        self.assertIn("2. 乙计划", actual[0]["data"]["text"])
        state = actual[-1]["data"]["workflowState"]
        followup = {**self.request, "runId": "run-catalog-detail", "prompt": "第二个"}
        response = await self.client.post("/v1/chat/runs", json={**followup, "previousState": state}, headers=self.headers)
        self.assertIn("每天 2 次", events(response.text)[0]["data"]["text"])
        self.assertIn("执行时段：未登记", events(response.text)[0]["data"]["text"])
        detail = catalog.detail.await_args.args
        self.assertEqual(detail[1], 48)
        self.assertEqual(detail[2].run_id, "run-catalog-detail")
        response = await self.client.post("/v1/chat/runs", json={**followup, "chatId": "other-chat"}, headers=self.headers)
        self.assertIn("序号", events(response.text)[0]["data"]["text"])
        catalog.list.assert_awaited_once()
        catalog.detail.assert_awaited_once()

    async def test_knowledge_invalid_rewrite_uses_original_and_empty_result_skips_generation(self):
        search = AsyncMock(return_value=SearchResult([], "insufficient"))
        await self.setup_model(
            [], routes=[{"intent": "knowledge"}], search=search,
            rewritten=[{"standalone_query": "夜间巡视要求", "keywords": "夜间巡视"}],
        )
        prompt = "《护理规范》A12 每天 2 次以上的夜间巡视要求是什么？"
        response = await self.client.post("/v1/chat/runs", json={**self.request, "prompt": prompt}, headers=self.headers)
        actual = events(response.text)
        self.assertEqual([event["type"] for event in actual], ["text_delta", "done"])
        self.assertIn("资料不足", actual[0]["data"]["text"])
        query = search.await_args.args[0]
        self.assertEqual((query.semantic, query.lexical), (prompt, prompt))
        self.assertEqual(self.sent, [])

    async def test_jev_timeout_does_not_call_generation(self):
        await self.setup_model([], routes=[httpx.ReadTimeout("synthetic")])
        response = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        actual = events(response.text)
        self.assertEqual([event["type"] for event in actual], ["error", "done"])
        self.assertEqual(actual[0]["data"]["code"], "TIMEOUT")
        self.assertEqual(self.sent, [])

    async def test_closing_knowledge_consumer_releases_authorized_generation_stream(self):
        upstream = ModelStream("部分回复", stall=True)
        citation = SignedCitation(citation_id="known", knowledge_id="7", title="护理规范",
                                        source_version="1", build_id="active", chunk_id="a" * 64,
                                        receipt="b" * 64, page=1, excerpt="护理记录")
        search = AsyncMock(return_value=SearchResult([Evidence("护理记录", citation)], "found"))
        await self.setup_model([upstream], routes=[{"intent": "knowledge"}], search=search)
        context = RequestContext(Scope.CHAT, "trace-rag", datetime.now(timezone.utc) + timedelta(seconds=3), "1")
        consumer = chat_events(self.app.state.customer_service, ChatRunRequest.model_validate(self.request), context)
        self.assertEqual(events(await anext(consumer))[0]["type"], "citation")
        self.assertEqual(events(await anext(consumer))[0]["type"], "text_delta")
        await consumer.aclose()
        self.assertTrue(upstream.closed)

    async def test_basic_and_ambiguous_routes_return_controlled_replies(self):
        await self.setup_model([], routes=[{"intent": "simple"}, {"intent": "nursing"}])
        simple = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        unclear = await self.client.post("/v1/chat/runs", json=self.request, headers=self.headers)
        for response, kind in ((simple, "simple"), (unclear, "clarify")):
            actual = events(response.text)
            self.assertEqual([event["type"] for event in actual], ["text_delta", "done"])
            self.assertEqual(actual[-1]["data"]["workflowState"]["workflow"], kind)
