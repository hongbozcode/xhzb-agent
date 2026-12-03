"""使用合成 PDF 和 MinerU HTTP 替身验证 A23 的构建入口。"""

import asyncio
import hashlib
import json
import unittest
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import httpx
from pydantic import ValidationError

from core.config import (
    LEGACY_KNOWLEDGE_PIPELINE, MINERU_KNOWLEDGE_PIPELINE,
    MarkdownChunkSettings, MinerUSettings, RagSettings, WorkerSettings,
)
from core.errors import AppError, ErrorCode
from rag.build import KnowledgeBuilder
from rag.chunking import MarkdownChunker
from rag.embedding import Embedding
from rag.mineru import MinerUParser, read_pages
from rag.retrieval import parent_text
from rag.runtime import BlockingPool
from test_knowledge import pdf_bytes
from transport.http.worker_contracts import BuildJobLease
from workers.knowledge import KnowledgeWorker


def result_archive(items) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("source/source_content_list.json", json.dumps(items, ensure_ascii=False))
        archive.writestr("source/full.md", "此文件没有物理页坐标")
    return output.getvalue()


class MinerUConfigTests(unittest.TestCase):
    def test_enabled_worker_requires_secret_and_chunk_sizes_must_fit(self):
        with self.assertRaisesRegex(ValidationError, "需要 MinerU 令牌"):
            WorkerSettings(_env_file=None, enabled=True, java_base_url="https://java.invalid", java_token="a" * 40)
        for options in ({"child_chars": 80}, {"child_overlap": -1}, {"parent_chars": 499}):
            with self.assertRaises(ValidationError):
                MarkdownChunkSettings(**options)
        settings = MinerUSettings(token="synthetic-token")
        self.assertNotIn("synthetic-token", repr(settings))
        legacy = RagSettings(pipeline_version=LEGACY_KNOWLEDGE_PIPELINE)
        self.assertEqual(legacy.collection_version, RagSettings().collection_version)

    def test_archive_requires_valid_physical_pages_and_searchable_text(self):
        for items, expected in [
            ([], ErrorCode.PDF_EMPTY),
            ([{"page_idx": 0, "type": "image", "img_path": "images/scan.jpg"}], ErrorCode.PDF_EMPTY),
            ([{"page_idx": 2, "type": "text", "text": "错误页码"}], ErrorCode.MINERU_INVALID_RESULT),
            ([{"page_idx": True, "type": "text", "text": "错误索引"}], ErrorCode.MINERU_INVALID_RESULT),
        ]:
            with self.subTest(items=items), self.assertRaises(AppError) as raised:
                read_pages(result_archive(items), 2)
            self.assertEqual(expected, raised.exception.code)


class MinerUQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_polls_both_compatible_pipeline_versions(self):
        stop = asyncio.Event()

        async def claim(_worker, pipeline):
            if pipeline == LEGACY_KNOWLEDGE_PIPELINE:
                stop.set()
            return None

        java = SimpleNamespace(claim=AsyncMock(side_effect=claim))
        worker = KnowledgeWorker(java, Mock(), MINERU_KNOWLEDGE_PIPELINE, 1, 1, 10,
                                 legacy_pipeline=LEGACY_KNOWLEDGE_PIPELINE)
        async with asyncio.timeout(2):
            await worker._consume(stop)
        self.assertEqual([MINERU_KNOWLEDGE_PIPELINE, LEGACY_KNOWLEDGE_PIPELINE],
                         [call.args[1] for call in java.claim.await_args_list])


@unittest.skipUnless(find_spec("langchain_text_splitters") and find_spec("pypdf"), "requires the rag extra")
class MinerUBuildTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = BlockingPool(1, "mineru-test")
        self.addCleanup(self.pool.close)
        self.pdf = pdf_bytes(image=True)
        self.settings = MinerUSettings(token="synthetic-token", poll_seconds=0.001)
        self.chunker = MarkdownChunker(MarkdownChunkSettings())
        self.pipeline = MINERU_KNOWLEDGE_PIPELINE

    def lease(self, data: bytes, deadline: datetime) -> BuildJobLease:
        return BuildJobLease(jobId="job", jobType="build", attemptId="attempt", knowledgeId="1",
                             sourceVersion="2", buildId="new-build", pipelineVersion=self.pipeline,
                             leaseExpiresAt=deadline, sourceSha256=hashlib.sha256(data).hexdigest(),
                             sourceSizeBytes=len(data))

    async def test_worker_uploads_scan_and_indexes_page_text_and_heading_context(self):
        long_body = "甲乙丙丁" * 275
        table = "<table><tr><td>夜间</td><td>两次</td></tr></table>"
        items = [
            {"page_idx": 0, "type": "text", "text_level": 1, "text": "护理制度"},
            {"page_idx": 0, "type": "text", "text": "第一章 夜间巡视"},
            {"page_idx": 0, "type": "text", "text": "第一节 巡视要求"},
            {"page_idx": 0, "type": "text", "text": "首节正文。"},
            {"page_idx": 1, "type": "text", "text": long_body},
            {"page_idx": 1, "type": "text", "text_level": 2, "text": "表一 频次"},
            {"page_idx": 1, "type": "table", "table_body": table},
            {"page_idx": 1, "type": "text", "text_level": 3, "text": "记录交接"},
            {"page_idx": 1, "type": "text", "text": "交接正文。"},
        ]
        archive = result_archive(items)
        requests = []

        def mineru(request):
            requests.append(request)
            if request.url.host == "mineru.net":
                self.assertEqual("Bearer synthetic-token", request.headers["Authorization"])
                if request.method == "POST":
                    self.assertEqual("/api/v4/file-urls/batch", request.url.path)
                    self.assertEqual({"files": [{"name": "source.pdf", "is_ocr": True}],
                                      "model_version": "pipeline", "language": "ch"}, json.loads(request.content))
                    return httpx.Response(200, json={"code": 0, "data": {
                        "batch_id": "batch", "file_urls": ["https://files.invalid/upload?signature=upload"],
                    }})
                self.assertEqual("/api/v4/extract-results/batch/batch", request.url.path)
                state = {"state": "running"} if len(requests) == 3 else {
                    "state": "done", "full_zip_url": "https://files.invalid/result?signature=download",
                }
                return httpx.Response(200, json={"code": 0, "data": {"extract_result": [state]}})
            self.assertNotIn("Authorization", request.headers)
            if request.method == "PUT":
                self.assertEqual(self.pdf, request.content)
                return httpx.Response(200)
            return httpx.Response(200, content=archive)

        rows = []
        index = SimpleNamespace(
            upsert=rows.extend, verify_batch=lambda batch: [row["chunk_id"] for row in batch], verify_build=Mock(),
        )
        encode = Mock(side_effect=lambda texts, **_: [Embedding([0.1], {1: 1}) for _ in texts])
        deadline = datetime.now(timezone.utc) + timedelta(seconds=15)
        lease = self.lease(self.pdf, deadline)
        async with httpx.AsyncClient(transport=httpx.MockTransport(mineru)) as client:
            builder = KnowledgeBuilder(SimpleNamespace(encode=encode), index, self.pool, self.pool, self.pool, 16,
                                       parser=MinerUParser(client, self.settings, self.pool), chunker=self.chunker)
            worker = KnowledgeWorker(SimpleNamespace(source=AsyncMock(return_value=self.pdf)), builder,
                                     self.pipeline, 1, 1, 10)
            result = await worker._work(lease, deadline, lambda _stage: None)
            self.assertEqual(["POST", "PUT", "GET", "GET", "GET"], [request.method for request in requests])
            requests.clear()
            first_rows = rows[:]
            rows.clear()
            replay = await worker._work(lease, deadline, lambda _stage: None)

        self.assertEqual("built", result.result)
        self.assertEqual(result.manifest, replay.manifest)
        self.assertEqual(first_rows, rows)
        index.verify_build.assert_called_with(lease.build_id, len(rows), rows[0])
        first, *middle, last = rows
        self.assertEqual((1, "首节正文。"), (first["page"], first["text"]))
        self.assertEqual((2, "交接正文。"), (last["page"], last["text"]))
        self.assertEqual({2}, {row["page"] for row in middle})
        self.assertEqual(1, len({row["parent_id"] for row in middle}))
        self.assertTrue(all(len(row["text"]) <= 500 for row in middle))
        self.assertEqual(80, middle[0]["end"] - middle[1]["start"])
        self.assertEqual(f"{long_body}\n\n表一 频次\n\n{table}", parent_text(middle, middle[1]))
        pages = {page.number: page.text for page in read_pages(archive, 2)}
        self.assertTrue(all(pages[row["page"]][row["start"]:row["end"]] == row["text"] for row in rows))
        indexed = encode.call_args.args[0]
        self.assertEqual("护理制度\n第一章 夜间巡视\n第一节 巡视要求\n\n首节正文。", indexed[0])
        self.assertTrue(all(text.startswith("护理制度\n第一章 夜间巡视\n第一节 巡视要求\n\n")
                            for text in indexed[1:-1]))
        self.assertEqual("护理制度\n第一章 夜间巡视\n记录交接\n\n交接正文。", indexed[-1])

    async def test_failed_parse_has_no_index_writes_or_publish_receipt(self):
        async def reply(request):
            if request.method == "POST":
                return httpx.Response(200, json={"code": 0, "data": {
                    "batch_id": "batch", "file_urls": ["https://files.invalid/upload"],
                }})
            if request.method == "PUT":
                return httpx.Response(200)
            if mode in ("mineru_timeout", "worker_timeout"):
                await asyncio.sleep(1)
            state = {"state": "failed", "err_msg": "provider-only diagnostics"}
            return httpx.Response(200, json={"code": 0, "data": {"extract_result": [state]}})

        for mode, data, expected in [
            ("failed", self.pdf, ErrorCode.MINERU_FAILED),
            ("mineru_timeout", self.pdf, ErrorCode.TIMEOUT),
            ("worker_timeout", self.pdf, ErrorCode.TIMEOUT),
            ("encrypted", pdf_bytes(encrypted=True), ErrorCode.PDF_ENCRYPTED),
        ]:
            with self.subTest(mode=mode):
                settings = MinerUSettings(token="synthetic-token", timeout_seconds=0.05 if mode == "mineru_timeout" else 5)
                index = Mock()
                embedder = Mock()
                transport = AsyncMock(side_effect=reply)
                java = SimpleNamespace(source=AsyncMock(return_value=data))
                deadline = datetime.now(timezone.utc) + timedelta(seconds=5.25 if mode == "worker_timeout" else 15)
                async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
                    builder = KnowledgeBuilder(embedder, index, self.pool, self.pool, self.pool, 16,
                                               parser=MinerUParser(client, settings, self.pool), chunker=self.chunker)
                    worker = KnowledgeWorker(java, builder, self.pipeline, 1, 1, 10)
                    result = await worker._work(self.lease(data, deadline), deadline, lambda _stage: None)
                self.assertEqual("failed", result.result)
                self.assertEqual(expected.name, result.error.code)
                self.assertNotIn("provider-only", result.error.message)
                index.upsert.assert_not_called()
                embedder.encode.assert_not_called()
                if mode == "encrypted":
                    transport.assert_not_called()
                if mode == "worker_timeout":
                    self.assertEqual(3, transport.await_count)

    async def test_untitled_page_starts_at_zero_and_large_section_has_bounded_parents(self):
        text = "肆" * 2000
        pages = read_pages(result_archive([{"page_idx": 1, "type": "text", "text": text}]), 2)
        chunks = self.chunker.split(pages, "1", "2", self.pipeline)
        self.assertEqual((2, 0, ()), (chunks[0].page, chunks[0].start, chunks[0].section_path))
        self.assertEqual({0, 1500}, {min(chunk.start for chunk in chunks if chunk.parent_id == key)
                                     for key in {chunk.parent_id for chunk in chunks}})
        self.assertEqual(len(text), chunks[-1].end)
