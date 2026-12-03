"""轮询持久队列，续租与阻塞构建分离，未知回执由 Java 查证。"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from itertools import cycle
from uuid import uuid4

import httpx

from core.errors import AppError, ErrorCode
from rag.build import KnowledgeBuilder
from transport.http.contracts import ErrorDetail
from transport.http.worker_contracts import (
    BuildJobLease, ClaimedJob, FinishBuildRequest, FinishCleanupRequest, FinishFailedRequest,
)
from workers.java import JavaWorkerClient

log = logging.getLogger("xhzb_agent.worker")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeWorker:
    def __init__(self, java: JavaWorkerClient, builder: KnowledgeBuilder, pipeline: str,
                 concurrency: int, poll_seconds: float, budget_seconds: float,
                 *, legacy_pipeline: str | None = None) -> None:
        self._java = java
        self._builder = builder
        self._pipelines = (pipeline, legacy_pipeline) if legacy_pipeline else (pipeline,)
        self._concurrency = concurrency
        self._poll_seconds = poll_seconds
        self._budget = timedelta(seconds=budget_seconds)
        self._worker_id = uuid4().hex

    async def run(self, stop: asyncio.Event) -> None:
        consumers = [asyncio.create_task(self._consume(stop)) for _ in range(self._concurrency)]
        try:
            await stop.wait()
        finally:
            # 停止领取和续租，已发出的未知请求由 Java 实测状态与租约处理。
            for task in consumers:
                task.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)

    async def _consume(self, stop: asyncio.Event) -> None:
        pipelines = cycle(self._pipelines)
        while not stop.is_set():
            try:
                for _ in self._pipelines:
                    lease = await self._java.claim(self._worker_id, next(pipelines))
                    if lease is not None:
                        break
                if lease is not None:
                    await self._execute(lease)
                    continue
            except Exception as error:
                log.warning("领取或执行未完成 error=%s", type(error).__name__)
            try:
                await asyncio.wait_for(stop.wait(), self._poll_seconds)
            except TimeoutError:
                pass

    async def _execute(self, lease: ClaimedJob) -> None:
        deadline = _now() + self._budget
        if lease.deadline_at is not None:
            deadline = min(deadline, lease.deadline_at)
        lease_expiry = lease.lease_expires_at
        stage = "downloading" if isinstance(lease, BuildJobLease) else "cleaning"

        def phase(value: str) -> None:
            nonlocal stage
            stage = value

        async def maintain_lease() -> None:
            nonlocal lease_expiry
            while True:
                remaining = (min(lease_expiry, deadline) - _now()).total_seconds()
                if remaining <= 0:
                    raise AppError(ErrorCode.CONFLICT)
                await asyncio.sleep(min(8.0, remaining / 3))
                try:
                    async with asyncio.timeout(max(0, (min(lease_expiry, deadline) - _now()).total_seconds())):
                        receipt = await self._java.heartbeat(lease, stage, deadline)
                    lease_expiry = receipt.lease_expires_at
                except (httpx.TransportError, TimeoutError):
                    continue
                except AppError as error:
                    if not error.code.retryable:
                        raise

        if min(deadline, lease_expiry) <= _now():
            return
        work = asyncio.create_task(self._work(lease, deadline, phase))
        heartbeat = asyncio.create_task(maintain_lease())
        try:
            async with asyncio.timeout(max(0, (deadline - _now()).total_seconds())):
                complete, _ = await asyncio.wait({work, heartbeat}, return_when=asyncio.FIRST_COMPLETED)
                if work in complete and heartbeat not in complete and lease_expiry > _now():
                    # 回执发送期间继续续租。超时或丢包时只查询并原样重发回执。
                    await self._finish(lease, work.result(), deadline)
        except TimeoutError:
            log.info("jobId=%s attemptId=%s errorCode=TIMEOUT", lease.job_id, lease.attempt_id)
        finally:
            work.cancel()
            heartbeat.cancel()
            await asyncio.gather(work, heartbeat, return_exceptions=True)

    async def _work(self, lease: ClaimedJob, deadline: datetime, phase):
        fields = {"schemaVersion": 1, "attemptId": lease.attempt_id}
        try:
            # 为结果回执预留窗口。丢失租约时绝不由 Worker 自行清理构建。
            async with asyncio.timeout(max(0, (deadline - _now()).total_seconds() - 5)):
                if isinstance(lease, BuildJobLease):
                    if lease.pipeline_version not in self._pipelines:
                        raise AppError(ErrorCode.CONFIG_INVALID)
                    source = await self._java.source(lease, deadline)
                    manifest = await self._builder.build(lease, source, phase)
                    return FinishBuildRequest(result="built", manifest=manifest, **fields)
                await self._builder.cleanup(lease.build_id)
                return FinishCleanupRequest(result="cleaned", **fields)
        except TimeoutError:
            error = ErrorCode.TIMEOUT
        except AppError as exc:
            error = exc.code
        except Exception:
            error = ErrorCode.UPSTREAM_UNAVAILABLE
        log.warning("jobId=%s attemptId=%s errorCode=%s", lease.job_id, lease.attempt_id, error.name)
        return FinishFailedRequest(result="failed", error=ErrorDetail.from_code(error), **fields)

    async def _finish(self, lease: ClaimedJob, result, deadline: datetime) -> None:
        for _ in range(3):
            try:
                state = await self._java.finish(lease, result, deadline)
                if state.attempt_status != "running":
                    return
            except (AppError, httpx.TransportError, ValueError):
                pass
            try:
                state = await self._java.status(lease, deadline)
                if state.attempt_status != "running":
                    return
            except (AppError, httpx.TransportError, ValueError):
                pass
            await asyncio.sleep(0.5)
        log.warning("jobId=%s attemptId=%s receipt=unknown", lease.job_id, lease.attempt_id)
