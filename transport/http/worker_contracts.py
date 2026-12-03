"""Java 持有任务、尝试及租约，Python Worker 按受控契约调用。"""

from typing import Annotated, Literal

from pydantic import Field

from core.context import WireId
from transport.http.contracts import ErrorDetail, SchemaVersion, WireModel, WireTimestamp

JobType = Literal["build", "cleanup"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
AttemptStatus = Literal["running", "completed", "failed", "expired", "cancelled"]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ClaimRequest(WireModel):
    schema_version: SchemaVersion
    worker_id: WireId
    pipeline_version: WireId | None = None


class JobLease(WireModel):
    """同一 jobId 可再次领取，已分配的 attemptId 永远不复用。"""

    job_id: WireId
    attempt_id: WireId
    knowledge_id: WireId
    build_id: WireId
    lease_expires_at: WireTimestamp
    deadline_at: WireTimestamp | None = None


class BuildJobLease(JobLease):
    job_type: Literal["build"]
    source_version: WireId
    source_sha256: Sha256
    source_size_bytes: Annotated[int, Field(gt=0)]
    pipeline_version: WireId


class CleanupJobLease(JobLease):
    """Java 仅下发已经核实不再活动的精确 buildId。"""

    job_type: Literal["cleanup"]


ClaimedJob = Annotated[BuildJobLease | CleanupJobLease, Field(discriminator="job_type")]


class JobAttempt(WireModel):
    attempt_id: WireId


class HeartbeatRequest(JobAttempt):
    schema_version: SchemaVersion
    stage: Literal["downloading", "parsing", "embedding", "indexing", "verifying", "cleaning"]


class HeartbeatResult(JobAttempt):
    job_id: WireId
    lease_expires_at: WireTimestamp


class BuildManifest(WireModel):
    build_id: WireId
    chunk_count: Annotated[int, Field(gt=0)]
    manifest_sha256: Sha256


class FinishBuildRequest(JobAttempt):
    schema_version: SchemaVersion
    result: Literal["built"]
    manifest: BuildManifest


class FinishCleanupRequest(JobAttempt):
    schema_version: SchemaVersion
    result: Literal["cleaned"]


class FinishFailedRequest(JobAttempt):
    schema_version: SchemaVersion
    result: Literal["failed"]
    error: ErrorDetail


FinishRequest = Annotated[
    FinishBuildRequest | FinishCleanupRequest | FinishFailedRequest, Field(discriminator="result")
]


class JobState(JobAttempt):
    """回执丢失时查询该尝试，以 Java 记录确认完成、过期或取消。"""

    job_id: WireId
    status: JobStatus
    attempt_status: AttemptStatus
    active_build_id: WireId | None = None
