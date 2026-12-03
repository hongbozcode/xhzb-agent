"""Worker 仅访问固定 Java 路由，携带尝试键和请求截止时间。"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
from pydantic import TypeAdapter

from core.errors import AppError, ErrorCode
from rag.pdf import MAX_BYTES
from transport.http.worker_contracts import (
    BuildJobLease, ClaimedJob, ClaimRequest, FinishRequest, HeartbeatRequest, HeartbeatResult, JobLease, JobState,
)

CLAIM = TypeAdapter(ClaimedJob | None)
PREFIX = "/internal/ai/knowledge/jobs"


class JavaWorkerClient:
    def __init__(self, client: httpx.AsyncClient, token: str) -> None:
        self._client = client
        self._token = token

    def _headers(self, deadline: datetime, trace: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "X-Trace-Id": trace,
                "X-Deadline-At": deadline.isoformat()}

    @staticmethod
    def _check(response: httpx.Response) -> None:
        if response.status_code != 200:
            raise AppError({401: ErrorCode.UNAUTHENTICATED, 404: ErrorCode.NOT_FOUND,
                            409: ErrorCode.CONFLICT, 504: ErrorCode.TIMEOUT}.get(
                                response.status_code, ErrorCode.UPSTREAM_UNAVAILABLE))

    async def _json(self, method: str, path: str, deadline: datetime, trace: str, **kwargs):
        response = await self._client.request(method, f"{PREFIX}/{path}",
                                               headers=self._headers(deadline, trace), **kwargs)
        self._check(response)
        envelope = response.json()
        if envelope.get("ok") is not True or envelope.get("traceId") != trace or "data" not in envelope:
            raise ValueError("Worker 接口响应与契约不符")
        return envelope["data"]

    async def claim(self, worker_id: str, pipeline: str) -> ClaimedJob | None:
        body = ClaimRequest(schemaVersion=1, workerId=worker_id, pipelineVersion=pipeline)
        data = await self._json("POST", "claim", datetime.now(timezone.utc) + timedelta(seconds=10),
                                uuid4().hex, json=body.model_dump())
        return CLAIM.validate_python(data)

    async def heartbeat(self, lease: JobLease, stage: str, deadline: datetime) -> HeartbeatResult:
        body = HeartbeatRequest(schemaVersion=1, attemptId=lease.attempt_id, stage=stage)
        data = await self._json("POST", f"{lease.job_id}/heartbeat", deadline, lease.attempt_id,
                                json=body.model_dump())
        result = HeartbeatResult.model_validate(data)
        if result.job_id != lease.job_id or result.attempt_id != lease.attempt_id:
            raise ValueError("续租回执与尝试不符")
        return result

    async def source(self, lease: BuildJobLease, deadline: datetime) -> bytes:
        if lease.source_size_bytes > MAX_BYTES:
            raise AppError(ErrorCode.PDF_LIMIT)
        content = bytearray()
        async with self._client.stream(
            "GET", f"{PREFIX}/{lease.job_id}/source", headers=self._headers(deadline, lease.attempt_id),
            params={"attemptId": lease.attempt_id},
        ) as response:
            self._check(response)
            if response.headers.get("content-type", "").split(";")[0] != "application/pdf":
                raise AppError(ErrorCode.SOURCE_INVALID)
            async for part in response.aiter_bytes(64 * 1024):
                content.extend(part)
                if len(content) > lease.source_size_bytes:
                    raise AppError(ErrorCode.SOURCE_INVALID)
        return bytes(content)

    async def finish(self, lease: JobLease, result: FinishRequest, deadline: datetime) -> JobState:
        data = await self._json("POST", f"{lease.job_id}/finish", deadline, lease.attempt_id,
                                json=result.model_dump())
        return self._state(data, lease)

    async def status(self, lease: JobLease, deadline: datetime) -> JobState:
        data = await self._json("GET", lease.job_id, deadline, lease.attempt_id,
                                params={"attemptId": lease.attempt_id})
        return self._state(data, lease)

    @staticmethod
    def _state(data: dict, lease: JobLease) -> JobState:
        result = JobState.model_validate(data)
        if result.job_id != lease.job_id or result.attempt_id != lease.attempt_id:
            raise ValueError("任务查询与尝试不符")
        return result
