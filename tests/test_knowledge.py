import json
"""用合成资料覆盖知识接入的版本、授权和恢复边界。"""

import asyncio
import hashlib
import io
import unittest
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from pydantic import SecretStr, ValidationError

from bootstrap import open_search
from core.config import LEGACY_KNOWLEDGE_PIPELINE, ApiSettings, ChatRagSettings, ModelSettings, RagSettings
from core.context import RequestContext, Scope
from core.errors import AppError, ErrorCode
from integrations.java.knowledge_access import JavaKnowledgeAccess
from rag.build import KnowledgeBuilder
from rag.embedding import BgeReranker, Embedding
from rag.evidence import Candidate, CitationRequest, SignedCitation
from rag.pdf import MAX_BYTES, split_pdf
from rag.retrieval import KnowledgeSearch, SearchQuery, parent_text, rrf
from rag.runtime import BlockingPool
from scenarios.customer_service.service import CitationTextFilter
from transport.http.worker_contracts import BuildJobLease, FinishCleanupRequest, JobState
from workers.knowledge import KnowledgeWorker


def pdf_bytes(*, text=None, encrypted=False, image=False):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    page = writer.add_blank_page(200, 200)
    if text is not None:
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
    if text is not None or image:
        stream = DecodedStreamObject()
        stream.set_data((f"BT /F1 12 Tf 5 60 Td ({text}) Tj ET".encode() if not image else
                         b"q 1 0 0 1 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x01 EI Q"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("synthetic")
    content = io.BytesIO()
    writer.write(content)
    return content.getvalue()


class PdfAndFusionTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pypdf"), "PDF parsing requires the rag extra")
    def test_stable_ids_physical_page_and_overlapping_offsets(self):
        content = "synthetic eligibility handbook " * 45
        data = pdf_bytes(text=content)
        first = split_pdf(data, "1", "2", "hybrid")
        self.assertEqual(first, split_pdf(data, "1", "2", "hybrid"))
        self.assertNotEqual(first[0].chunk_id, split_pdf(data, "1", "3", "hybrid")[0].chunk_id)
        self.assertEqual({2}, {chunk.page for chunk in first})
        self.assertGreater(len(first), 2)
        rows = [{"start": item.start, "end": item.end, "text": item.text} for item in first]
        self.assertEqual(content, parent_text(rows, rows[0]))

    @unittest.skipUnless(find_spec("pypdf"), "PDF parsing requires the rag extra")
    def test_distinct_pdf_failures(self):
        for data, code in [
            (pdf_bytes(encrypted=True), ErrorCode.PDF_ENCRYPTED),
            (pdf_bytes(), ErrorCode.PDF_EMPTY),
            (pdf_bytes(image=True), ErrorCode.PDF_SCANNED),
            (b"x" * (MAX_BYTES + 1), ErrorCode.PDF_LIMIT),
            (b"%PDF- broken", ErrorCode.PDF_INVALID),
        ]:
            with self.subTest(code=code):
                with self.assertRaises(AppError) as error:
                    split_pdf(data, "1", "1", "hybrid")
                self.assertEqual(error.exception.code, code)

    def test_rrf_rebuilds_ranks_after_auth_and_uses_stable_ties(self):
        denied, a, b = [Candidate("1", "1", key, key) for key in ("old", "a", "b")]
        self.assertEqual([a, b], rrf([[denied, a, a, b], [b, a]], {a, b}, 60))

    def test_stream_filters_forged_marker_across_chunks(self):
        cleaner = CitationTextFilter()
        self.assertEqual("正文 保留。", "".join(cleaner.push(block) for block in
                         ["正文 [cit", "ation:fake", "]保留。"]) + cleaner.push("", final=True))


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = BlockingPool(1, "test-model")
        self.io = BlockingPool(2, "test-index")
        self.addCleanup(self.model.close)
        self.addCleanup(self.io.close)
        self.allowed = Candidate("1", "2", "active", "a" * 64)
        self.denied = Candidate("1", "1", "obsolete", "b" * 64)
        self.context = RequestContext(Scope.CHAT, "trace", datetime.now(timezone.utc) + timedelta(seconds=10), "10",
                                      run_id="run")
        self.calls = []
        self.verified = False

    def index(self, both_fail=False):
        def search(lane, vector, size):
            if both_fail or lane == "sparse":
                raise RuntimeError("synthetic index failure")
            return [self.denied] if size == 20 else [self.denied, self.allowed]

        def get(keys):
            self.calls.append(tuple(keys))
            return [dict(row_id=key.row_id, knowledge_id=key.knowledge_id, source_version=key.source_version,
                         build_id=key.build_id, chunk_id=key.chunk_id, parent_id="parent", page=2,
                         start=0, end=14, text="synthetic text") for key in keys]

        return SimpleNamespace(search=search, get=get)

    def search_service(self, both_fail=False, authorization_fails=False):
        async def permit(context, run_id, candidates):
            if authorization_fails:
                raise httpx.ReadTimeout("synthetic")
            self.assertIn(self.denied, candidates)
            return {self.allowed} & set(candidates)

        async def attest(context, run_id, evidence):
            self.verified = True
            return [SignedCitation(title="测试原文", receipt="a" * 64, citation_id=item.citation_id,
                                   page=item.page, excerpt=item.excerpt, knowledge_id=item.candidate.knowledge_id,
                                   source_version=item.candidate.source_version, build_id=item.candidate.build_id,
                                   chunk_id=item.candidate.chunk_id) for item in evidence]

        return KnowledgeSearch(SimpleNamespace(encode=lambda _: [Embedding([0.1], {1: 1})]), self.index(both_fail),
                               SimpleNamespace(permit=permit, attest=attest), self.model, self.io, 80, 60)

    async def test_only_authorized_text_is_fetched_and_cited_on_lane_failure(self):
        result = await self.search_service().search(SearchQuery("policy", "policy"), self.context, 1)
        self.assertEqual("degraded", result.status)
        self.assertEqual([(), (self.allowed,)], self.calls)
        self.assertTrue(self.verified)
        self.assertEqual("active", result.evidence[0].citation.build_id)
        self.assertEqual(2, result.evidence[0].citation.page)

    async def test_all_lanes_or_authorization_unavailable(self):
        for settings in ({"both_fail": True}, {"authorization_fails": True}):
            with self.assertRaises(AppError) as exc:
                await self.search_service(**settings).search(SearchQuery("x", "x"), self.context, 1)
            self.assertEqual(ErrorCode.KNOWLEDGE_UNAVAILABLE, exc.exception.code)
        self.assertFalse(self.calls)


class RerankerSwitchTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def settings(enabled: str | None, reranker_path: Path | None) -> ApiSettings:
        env = {} if enabled is None else {"XHZB_API_RAG_RERANKER_ENABLED": enabled}

        def model(name: str) -> ModelSettings:
            return ModelSettings(enabled=True, name=name, base_url="https://model.invalid", api_key="synthetic")

        with patch.dict("os.environ", env, clear=True):
            return ApiSettings(
                _env_file=None,
                chat_token="c" * 32,
                chat_model=model("chat"),
                jev_model=model("jev"),
                chat_rag=ChatRagSettings(rewrite_model=model("rewrite")),
                java_base_url="https://java.invalid",
                retrieval_token="r" * 32,
                rag=RagSettings(enabled=True, model_path=Path(__file__).parent, model_revision="a" * 40,
                                milvus_uri="https://milvus.invalid", reranker_path=reranker_path),
            )

    def test_reranker_path_is_only_required_when_enabled(self):
        missing_directory = Path(__file__)
        self.assertFalse(self.settings(None, missing_directory).rag_reranker_enabled)
        self.assertFalse(self.settings("false", missing_directory).rag_reranker_enabled)
        for path in (None, missing_directory):
            with self.subTest(path=path), self.assertRaisesRegex(ValidationError, "启用知识重排需要配置"):
                self.settings("true", path)

    async def test_open_search_loads_reranker_only_when_enabled(self):
        for enabled in ("false", "true"):
            with self.subTest(enabled=enabled):
                settings = self.settings(enabled, Path(__file__).parent)
                rerank_pool = SimpleNamespace(run=AsyncMock())
                async with AsyncExitStack() as resources:
                    with (patch("bootstrap.rag_resources", new_callable=AsyncMock, return_value=(object(),) * 4),
                          patch("bootstrap.open_pool", return_value=rerank_pool) as open_rerank_pool):
                        await open_search(resources, settings)
                    if enabled == "true":
                        open_rerank_pool.assert_called_once_with(resources, 1, "rag-rerank")
                        rerank_pool.run.assert_awaited_once_with(BgeReranker, settings.rag)
                    else:
                        open_rerank_pool.assert_not_called()
                        rerank_pool.run.assert_not_awaited()


class JavaKnowledgeAccessTests(unittest.IsolatedAsyncioTestCase):
    async def test_authorization_and_attestation_preserve_wire_fields(self):
        candidate = Candidate("1", "2", "active", "a" * 64)
        key = {"knowledgeId": "1", "sourceVersion": "2", "buildId": "active", "chunkId": "a" * 64}
        context = RequestContext(Scope.CHAT, "trace", datetime.now(timezone.utc) + timedelta(seconds=10),
                                 "10", SecretStr("synthetic-user"), run_id="run")
        calls = []
        correct_page = True

        def java(request):
            calls.append(request)
            if request.url.path.endswith("/authorize"):
                return httpx.Response(200, json={"ok": True, "data": [key, {**key, "buildId": "unrequested"}]})
            receipt = {**key, "citationId": "cit", "page": 2 if correct_page else 3,
                       "excerpt": "规范", "title": "已授权资料", "receipt": "b" * 64}
            return httpx.Response(200, json={"ok": True, "data": [receipt]})

        async with httpx.AsyncClient(base_url="https://java.invalid", transport=httpx.MockTransport(java)) as client:
            access = JavaKnowledgeAccess(client, "synthetic-retrieval")
            self.assertEqual(await access.permit(context, "run", [candidate]), {candidate})
            evidence = CitationRequest(candidate, "cit", 2, "规范")
            receipt, = await access.attest(context, "run", [evidence])
            self.assertEqual((receipt.build_id, receipt.page, receipt.receipt), ("active", 2, "b" * 64))
            self.assertEqual(json.loads(calls[0].content), {"runId": "run", "candidates": [key]})
            self.assertEqual(json.loads(calls[1].content), {"runId": "run", "evidence": [
                {"candidate": key, "citationId": "cit", "page": 2, "excerpt": "规范"},
            ]})
            self.assertEqual(calls[1].headers["Authorization"], "Bearer synthetic-user")
            self.assertEqual(calls[1].headers["X-Retrieval-Token"], "synthetic-retrieval")
            correct_page = False
            with self.assertRaises(ValueError):
                await access.attest(context, "run", [evidence])


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_lost_finish_receipt_is_resolved_by_attempt_status(self):
        deadline = datetime.now(timezone.utc) + timedelta(seconds=15)
        lease = BuildJobLease(jobId="job", jobType="build", attemptId="attempt", knowledgeId="1",
                              sourceVersion="2", buildId="build", pipelineVersion="hybrid",
                              leaseExpiresAt=deadline, sourceSha256="a" * 64, sourceSizeBytes=10)
        java = SimpleNamespace(finish=AsyncMock(side_effect=httpx.ReadTimeout("receipt lost")),
                               status=AsyncMock(return_value=JobState(jobId="job", attemptId="attempt",
                                                   status="completed", attemptStatus="completed",
                                                   activeBuildId="build")))
        worker = KnowledgeWorker(java, None, "hybrid", 1, 1, 10)
        result = FinishCleanupRequest(schemaVersion=1, attemptId="attempt", result="cleaned")
        await worker._finish(lease, result, deadline)
        java.finish.assert_awaited_once()
        java.status.assert_awaited_once_with(lease, deadline)

    @unittest.skipUnless(find_spec("pypdf"), "PDF parsing requires the rag extra")
    async def test_failed_vector_readback_cannot_produce_built_receipt(self):
        deadline = datetime.now(timezone.utc) + timedelta(seconds=15)
        pdf = pdf_bytes(text="synthetic enrollment policy")
        lease = BuildJobLease(jobId="job", jobType="build", attemptId="attempt", knowledgeId="1",
                              sourceVersion="2", buildId="build", pipelineVersion=LEGACY_KNOWLEDGE_PIPELINE,
                              leaseExpiresAt=deadline, sourceSha256=hashlib.sha256(pdf).hexdigest(),
                              sourceSizeBytes=len(pdf))

        def reject_readback(_rows):
            raise ValueError("synthetic missing sparse vector")

        io = BlockingPool(1, "test-build")
        self.addCleanup(io.close)
        index = SimpleNamespace(upsert=lambda _rows: None, verify_batch=reject_readback)
        embedder = SimpleNamespace(encode=lambda texts, **_: [Embedding([0.1], {1: 1}) for _ in texts])
        builder = KnowledgeBuilder(embedder, index, io, io, io, 16, parser=Mock(), chunker=Mock())
        worker = KnowledgeWorker(SimpleNamespace(source=AsyncMock(return_value=pdf)), builder,
                                 LEGACY_KNOWLEDGE_PIPELINE, 1, 1, 10)
        result = await worker._work(lease, deadline, lambda _stage: None)
        self.assertEqual("failed", result.result)
        self.assertTrue(result.error.retryable)
