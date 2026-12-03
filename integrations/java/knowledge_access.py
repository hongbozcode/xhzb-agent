"""Java 检索授权与签发引用的出站 HTTP 适配器。"""

import httpx

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from rag.evidence import Candidate, CitationRequest, SignedCitation

CANDIDATE_FIELDS = {
    "knowledgeId": "knowledge_id", "sourceVersion": "source_version", "buildId": "build_id", "chunkId": "chunk_id",
}
RECEIPT_FIELDS = {**CANDIDATE_FIELDS, "citationId": "citation_id", "page": "page", "title": "title",
                  "excerpt": "excerpt", "receipt": "receipt"}


class JavaKnowledgeAccess:
    def __init__(self, client: httpx.AsyncClient, token: str, user_header: str = "Authorization") -> None:
        self._client = client
        self._token = token
        self._user_header = user_header

    async def _post(self, path: str, context: RequestContext, body: dict) -> list[dict]:
        if context.user_token is None:
            raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
        response = await self._client.post(
            f"/internal/ai/knowledge/retrieval/{path}", json=body,
            headers={self._user_header: f"Bearer {context.user_token.get_secret_value()}",
                     "X-Retrieval-Token": self._token, "X-Trace-Id": context.trace_id,
                     "X-Deadline-At": context.deadline_at.isoformat()},
        )
        response.raise_for_status()
        envelope = response.json()
        data = envelope.get("data") if isinstance(envelope, dict) and envelope.get("ok") is True else None
        if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
            raise AppError(ErrorCode.KNOWLEDGE_UNAVAILABLE)
        return data

    async def permit(self, context: RequestContext, run_id: str, candidates: list[Candidate]) -> set[Candidate]:
        data = await self._post("authorize", context, {
            "runId": run_id,
            "candidates": [_candidate_payload(candidate) for candidate in candidates],
        })
        allowed = {Candidate(**{field: item[key] for key, field in CANDIDATE_FIELDS.items()}) for item in data}
        return set(candidates) & allowed

    async def attest(self, context: RequestContext, run_id: str, requests: list[CitationRequest]) -> list[SignedCitation]:
        data = await self._post("attest", context, {
            "runId": run_id,
            "evidence": [
                {"candidate": _candidate_payload(item.candidate), "citationId": item.citation_id,
                 "page": item.page, "excerpt": item.excerpt}
                for item in requests
            ],
        })
        receipts = [SignedCitation.model_validate({RECEIPT_FIELDS[key]: value for key, value in item.items()})
                    for item in data]
        requested = {item.citation_id: item for item in requests}
        if len({item.citation_id for item in receipts}) != len(receipts):
            raise ValueError("引用回执重复")
        for item in receipts:
            expected = requested.get(item.citation_id)
            candidate = Candidate(item.knowledge_id, item.source_version, item.build_id, item.chunk_id)
            if (expected is None or candidate != expected.candidate
                    or item.page != expected.page or item.excerpt != expected.excerpt):
                raise ValueError("引用回执和证据定位不匹配")
        return receipts


def _candidate_payload(candidate: Candidate) -> dict[str, str]:
    return {key: getattr(candidate, field) for key, field in CANDIDATE_FIELDS.items()}
