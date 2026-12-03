"""候选仅带定位键。Java 授权后才取正文、排序及签发本轮引用。"""

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import uuid4

from core.config import MAX_PARENT_CHARS
from core.context import RequestContext
from core.errors import AppError, ErrorCode
from rag.embedding import BgeM3, BgeReranker
from rag.evidence import Candidate, CitationRequest, SignedCitation
from rag.milvus import MilvusChunks
from rag.runtime import BlockingPool

log = logging.getLogger("xhzb_agent.retrieval")
MAX_CONTEXT_CHARS = 6000


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """A22 可传入改写后的语义问题及保留专名、编号的检索词。"""

    semantic: str
    lexical: str


@dataclass(frozen=True, slots=True)
class Evidence:
    text: str
    citation: SignedCitation


@dataclass(frozen=True, slots=True)
class SearchResult:
    evidence: list[Evidence]
    status: Literal["found", "insufficient", "degraded"]


class KnowledgeAccess(Protocol):
    async def permit(self, context: RequestContext, run_id: str, candidates: list[Candidate]) -> set[Candidate]: ...

    async def attest(self, context: RequestContext, run_id: str, requests: list[CitationRequest]) -> list[SignedCitation]: ...


def rrf(rankings: list[list[Candidate]], allowed: set[Candidate], k: int) -> list[Candidate]:
    scores: dict[Candidate, float] = defaultdict(float)
    for lane in rankings:
        ordered = list(dict.fromkeys(item for item in lane if item in allowed))
        for rank, item in enumerate(ordered, 1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item.key))


def parent_text(rows: list[dict], representative: dict) -> str:
    text = ""
    end = None
    for row in sorted(rows, key=lambda item: item["start"]):
        if row["end"] - row["start"] != len(row["text"]):
            return representative["text"]
        if end is not None and row["start"] > end:
            # 切片之间存在空白或数据缺失时，保守使用代表子块。
            return representative["text"]
        overlap = max(0, end - row["start"]) if end is not None else 0
        compared = min(overlap, len(row["text"]))
        if compared and text[-overlap:][:compared] != row["text"][:compared]:
            return representative["text"]
        if end is None or row["end"] > end:
            text += row["text"][overlap:]
            end = row["end"]
    return text if representative["text"] in text and len(text) <= MAX_PARENT_CHARS else representative["text"]


def parent_key(row: dict) -> tuple:
    return tuple(row[field] for field in ("build_id", "knowledge_id", "source_version", "page", "parent_id"))


class KnowledgeSearch:
    def __init__(self, embedder: BgeM3, index: MilvusChunks, access: KnowledgeAccess, model_pool: BlockingPool,
                 io_pool: BlockingPool, limit: int, k: int, *,
                 reranker: BgeReranker | None = None, rerank_pool: BlockingPool | None = None,
                 rerank_timeout: float = 1.5, model_revision: str | None = None) -> None:
        self._embedder = embedder
        self._index = index
        self._access = access
        self._model = model_pool
        self._io = io_pool
        self._limit = limit
        self._k = k
        self._reranker = reranker
        self._rerank_pool = rerank_pool
        self._rerank_timeout = rerank_timeout
        self._model_revision = model_revision

    async def search(self, query: SearchQuery, context: RequestContext, top_k: int) -> SearchResult:
        """同一截止时间覆盖所有检索阶段，超时后保留生成所需预算。"""
        start = time.monotonic()
        budget = context.remaining_seconds()
        reserve = min(8.0, budget * 0.25)
        try:
            if context.run_id is None:
                raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
            async with asyncio.timeout(max(0.0, budget - reserve)):
                result = await self._retrieve(query, context, max(1, min(top_k, 5)), context.run_id)
        except Exception:
            log.warning("traceId=%s stage=retrieval status=unavailable elapsedMs=%d revision=%s",
                        context.trace_id, (time.monotonic() - start) * 1000, self._model_revision)
            raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE) from None
        log.info("traceId=%s stage=retrieval status=%s evidenceCount=%d elapsedMs=%d revision=%s",
                 context.trace_id, result.status, len(result.evidence),
                 (time.monotonic() - start) * 1000, self._model_revision)
        return result

    async def _retrieve(self, query: SearchQuery, context: RequestContext, top_k: int, run_id: str) -> SearchResult:
        same = query.semantic == query.lexical
        vectors = await self._model.run(self._embedder.encode, [query.semantic] if same
                                        else [query.semantic, query.lexical])
        dense, sparse = vectors[0].dense, vectors[-1].sparse
        size = 20
        degraded = False
        while True:
            stages = [self._io.run(self._index.search, "dense", dense, size)]
            if sparse:
                stages.append(self._io.run(self._index.search, "sparse", sparse, size))
            started = time.monotonic()
            lanes = await asyncio.gather(*stages, return_exceptions=True)
            rankings = [lane for lane in lanes if not isinstance(lane, BaseException)]
            if not rankings:
                raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
            partial = len(rankings) != len(stages)
            degraded |= partial
            candidates = list(dict.fromkeys(candidate for lane in rankings for candidate in lane))
            allowed = await self._access.permit(context, run_id, candidates) if candidates else set()
            ranked = rrf(rankings, allowed, self._k)
            fetched = await self._io.run(self._index.get, ranked)
            by_row = {row["row_id"]: row for row in fetched}
            # 回表按构建与切片主键进行，额外复核元数据，防止混用版本。
            rows = [by_row[item.row_id] for item in ranked if item.row_id in by_row
                    and Candidate.from_row(by_row[item.row_id]) == item]
            degraded |= len(rows) != len(ranked)
            log.info("traceId=%s stage=recall candidates=%d authorized=%d limit=%d elapsedMs=%d reason=%s",
                     context.trace_id, len(candidates), len(rows), size,
                     (time.monotonic() - started) * 1000, "lane_unavailable" if partial else "none")
            if (len({parent_key(row) for row in rows}) >= top_k or size >= self._limit
                    or context.remaining_seconds() < 3):
                break
            size = min(size * 2, self._limit)
        if not rows:
            if degraded:
                raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
            return SearchResult([], "insufficient")
        if self._reranker is not None and context.remaining_seconds() <= self._rerank_timeout + 2:
            degraded = True
            log.info("traceId=%s stage=rerank reason=budget", context.trace_id)
        elif self._reranker is not None:
            ranked_rows = rows[:20]
            try:
                async with asyncio.timeout(self._rerank_timeout):
                    scores = await self._rerank_pool.run(self._reranker.score, query.semantic,
                                                         [row["text"] for row in ranked_rows])
                ranked_rows = [row for _, row in sorted(zip(scores, ranked_rows, strict=True), key=lambda pair: -pair[0])]
                rows = ranked_rows + rows[20:]
                log.info("traceId=%s stage=rerank candidates=%d status=success", context.trace_id, len(ranked_rows))
            except Exception as error:
                degraded = True
                log.info("traceId=%s stage=rerank reason=%s", context.trace_id, type(error).__name__)
        return await self._assemble(rows, context, run_id, top_k, degraded)

    async def _assemble(self, rows: list[dict], context: RequestContext, run_id: str,
                        top_k: int, degraded: bool) -> SearchResult:
        grouped = defaultdict(list)
        for row in rows:
            grouped[parent_key(row)].append(row)
        representatives = [group[0] for group in list(grouped.values())[:top_k]]
        expanded = [row for row in representatives if len(grouped[parent_key(row)]) > 1]
        parents = defaultdict(list)
        if expanded:
            try:
                for row in await self._io.run(self._index.parents, expanded):
                    parents[parent_key(row)].append(row)
            except Exception as error:
                degraded = True
                log.info("traceId=%s stage=parent reason=%s", context.trace_id, type(error).__name__)

        budget = MAX_CONTEXT_CHARS
        evidence: dict[str, str] = {}
        requested = []
        for row in representatives:
            if budget <= 0:
                break
            selected = parent_text(parents[parent_key(row)], row)[:budget]
            if not selected.strip():
                continue
            budget -= len(selected)
            citation_id = str(uuid4())
            evidence[citation_id] = selected
            excerpt = row["text"].strip().encode("utf-16-le")[:1000].decode("utf-16-le", errors="ignore").strip()
            requested.append(CitationRequest(Candidate.from_row(row), citation_id, row["page"], excerpt))
        # 授权后正文回表和重排期间，Java 指针可能已改变。在进入模型前再次核对并签发引用。
        receipts = await self._access.attest(context, run_id, requested)
        result = [Evidence(evidence[receipt.citation_id], receipt) for receipt in receipts]
        if not result and degraded:
            raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
        return SearchResult(result, "degraded" if degraded else ("found" if result else "insufficient"))
