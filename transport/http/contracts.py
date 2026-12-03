"""v1 JSON 请求、响应与跨服务元数据。"""

import re
from datetime import datetime
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints
from pydantic.alias_generators import to_camel

from core.context import WireId
from core.errors import ErrorCode
from scenarios.health_assessment.schemas import (
    AbilityInput, AbilityResult, DiseaseDiagnosis, MedicalReportResult, Recent30Days,
)


def require_wire_timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        value,
    ):
        raise ValueError("需要含时区的 ISO 8601 时间")
    return datetime.fromisoformat(value)


WireTimestamp = Annotated[AwareDatetime, BeforeValidator(require_wire_timestamp)]
SchemaVersion = Annotated[int, Field(ge=1, le=1)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
RunStatus = Literal["completed", "failed", "cancelled"]
T = TypeVar("T")


class WireModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        serialize_by_alias=True,
        strict=True,
        extra="forbid",
        hide_input_in_errors=True,
    )


class ErrorDetail(WireModel):
    code: str
    message: str
    retryable: bool

    @classmethod
    def from_code(cls, code: ErrorCode) -> "ErrorDetail":
        return cls(code=code.name, message=code.message, retryable=code.retryable)


class ErrorResponse(WireModel):
    ok: Literal[False] = False
    error: ErrorDetail
    trace_id: WireId


RUN_ERROR_RESPONSES = {
    status: {"model": ErrorResponse}
    for status in (400, 401, 403, 503, 504, "4XX")
}


class SuccessResponse(WireModel, Generic[T]):
    ok: Literal[True] = True
    data: T
    trace_id: WireId


class ChatHistoryMessage(WireModel):
    role: Literal["user", "assistant"]
    content: Annotated[Text, Field(max_length=12_000)]


class ChatWorkflowState(BaseModel):
    """协议 v1 保存的会话快照。嵌套字段使用既有 snake_case。"""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    workflow: Literal["knowledge", "nursing", "chitchat", "simple", "clarify", "human"]
    chitchat_count: Annotated[int, Field(strict=True, ge=0, le=3)] = 0
    resource: Literal["plan", "level", "project"] | None = None
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    level_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    candidate_ids: Annotated[list[Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]],
                             Field(max_length=10)] = Field(default_factory=list)
    page: Annotated[int, Field(strict=True, ge=1, le=100)] = 1
    pending: Annotated[str, StringConstraints(max_length=200)] | None = None


class ChatRunRequest(WireModel):
    """Java 在持久化运行并复核历史访问范围后提交本轮输入。"""

    schema_version: SchemaVersion
    request_id: WireId
    run_id: WireId
    chat_id: WireId
    prompt: Annotated[Text, Field(max_length=12_000)]
    history: Annotated[list[ChatHistoryMessage], Field(max_length=32)]
    previous_state: ChatWorkflowState | None = None


class HealthAssessmentRequest(WireModel):
    """体检文本由 Java 授权读取并脱敏后提交。"""

    schema_version: SchemaVersion
    request_id: WireId
    run_id: WireId
    assessment_id: WireId
    input_revision: WireId
    ability: AbilityInput
    recent_30_days: Recent30Days
    disease_diagnosis: DiseaseDiagnosis
    clock_drawing_indicates_impairment: bool
    medical_report_text: Annotated[Text, Field(max_length=100_000)]


class HealthAssessmentResult(WireModel):
    schema_version: SchemaVersion
    run_id: WireId
    assessment_id: WireId
    input_revision: WireId
    ability: AbilityResult
    medical_report: MedicalReportResult
