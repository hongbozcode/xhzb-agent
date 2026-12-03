"""验证任务源文件、构建双路索引并提交可核对的清单。"""

import hashlib
from collections.abc import Callable

from core.config import LEGACY_KNOWLEDGE_PIPELINE
from core.errors import AppError, ErrorCode
from rag.chunking import MarkdownChunker
from rag.embedding import BgeM3
from rag.milvus import Candidate, MilvusChunks
from rag.mineru import MinerUParser
from rag.pdf import MAX_BYTES, split_pdf, validate_pdf
from rag.runtime import BlockingPool
from transport.http.worker_contracts import BuildJobLease, BuildManifest


class KnowledgeBuilder:
    def __init__(self, embedder: BgeM3, index: MilvusChunks, cpu: BlockingPool,
                 model: BlockingPool, io: BlockingPool, batch_size: int, *,
                 parser: MinerUParser, chunker: MarkdownChunker) -> None:
        self._embedder = embedder
        self._index = index
        self._cpu = cpu
        self._model = model
        self._io = io
        self._batch_size = batch_size
        self._parser = parser
        self._chunker = chunker

    async def build(self, lease: BuildJobLease, pdf: bytes, phase: Callable[[str], None]) -> BuildManifest:
        if (len(pdf) > MAX_BYTES or len(pdf) != lease.source_size_bytes
                or hashlib.sha256(pdf).hexdigest() != lease.source_sha256):
            raise AppError(ErrorCode.SOURCE_INVALID)
        phase("parsing")
        key = (lease.knowledge_id, lease.source_version, lease.pipeline_version)
        if lease.pipeline_version == LEGACY_KNOWLEDGE_PIPELINE:
            chunks = await self._cpu.run(split_pdf, pdf, *key)
        else:
            page_count = await self._cpu.run(validate_pdf, pdf)
            pages = await self._parser.parse(pdf, page_count)
            chunks = await self._cpu.run(self._chunker.split, pages, *key)
        digests = []
        probe = None
        # 每个尝试的 buildId 作为行键的一部分。稳定 chunkId 使同一构建的重放成为 upsert。
        for offset in range(0, len(chunks), self._batch_size):
            batch = chunks[offset:offset + self._batch_size]
            phase("embedding")
            vectors = await self._model.run(self._embedder.encode, [item.index_text for item in batch],
                                            require_sparse=True)
            rows = []
            for chunk, vector in zip(batch, vectors, strict=True):
                key = Candidate(lease.knowledge_id, lease.source_version, lease.build_id, chunk.chunk_id)
                rows.append(dict(row_id=key.row_id, knowledge_id=key.knowledge_id, source_version=key.source_version,
                                 build_id=key.build_id, chunk_id=key.chunk_id, parent_id=chunk.parent_id,
                                 page=chunk.page, start=chunk.start, end=chunk.end, text=chunk.text,
                                 dense=vector.dense, sparse=vector.sparse))
            phase("indexing")
            await self._io.run(self._index.upsert, rows)
            phase("verifying")
            digests.extend(await self._io.run(self._index.verify_batch, rows))
            probe = probe or rows[0]
        await self._io.run(self._index.verify_build, lease.build_id, len(chunks), probe)
        digest = hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()
        return BuildManifest(buildId=lease.build_id, chunkCount=len(chunks), manifestSha256=digest)

    async def cleanup(self, build_id: str) -> None:
        await self._io.run(self._index.delete, build_id)
