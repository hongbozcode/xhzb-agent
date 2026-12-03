"""用合成资料覆盖知识接入的版本、授权和恢复边界。"""

import asyncio
import hashlib
import io
import unittest
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from core.context import RequestContext, Scope
from core.errors import AppError, ErrorCode
from rag.build import KnowledgeBuilder
from rag.embedding import Embedding
from rag.milvus import Candidate
from rag.pdf import MAX_BYTES, split_pdf
from rag.retrieval import KnowledgeSearch, SearchQuery, parent_text, rrf
from rag.runtime import BlockingPool
from scenarios.customer_service.agent import CitationTextFilter
from transport.http.chat_events import InternalCitationData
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
            return [InternalCitationData(title="测试原文", receipt="a" * 64, citationId=item["citationId"],
                                         page=item["page"], excerpt=item["excerpt"], **item["candidate"])
                    for item in evidence]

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
                              sourceVersion="2", buildId="build", pipelineVersion="hybrid",
                              leaseExpiresAt=deadline, sourceSha256=hashlib.sha256(pdf).hexdigest(),
                              sourceSizeBytes=len(pdf))

        def reject_readback(_rows):
            raise ValueError("synthetic missing sparse vector")

        io = BlockingPool(1, "test-build")
        self.addCleanup(io.close)
        index = SimpleNamespace(upsert=lambda _rows: None, verify_batch=reject_readback)
        embedder = SimpleNamespace(encode=lambda texts, **_: [Embedding([0.1], {1: 1}) for _ in texts])
        builder = KnowledgeBuilder(embedder, index, io, io, io, 16)
        worker = KnowledgeWorker(SimpleNamespace(source=AsyncMock(return_value=pdf)), builder, "hybrid", 1, 1, 10)
        result = await worker._work(lease, deadline, lambda _stage: None)
        self.assertEqual("failed", result.result)
        self.assertTrue(result.error.retryable)
