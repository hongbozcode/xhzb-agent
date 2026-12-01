"""v1 JSON 请求、响应与跨服务元数据。"""

import re
from datetime import datetime
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints
from pydantic.alias_generators import to_camel

from core.context import WireId
from core.errors import ErrorCode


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


class ChatRunRequest(WireModel):
    """Java 在持久化运行并复核历史访问范围后提交本轮输入。"""

    schema_version: SchemaVersion
    request_id: WireId
    run_id: WireId
    chat_id: WireId
    prompt: Annotated[Text, Field(max_length=12_000)]
    history: Annotated[list[ChatHistoryMessage], Field(max_length=32)]


Level = Annotated[int, Field(ge=0, le=3)]
Count = Annotated[int, Field(ge=0)]
Score = Annotated[int, Field(ge=0, le=100)]
AbilityLevel = Literal["能力完好", "轻度失能", "中度失能", "重度失能"]
RiskLevel = Literal["健康", "提示", "风险", "危险", "严重危险"]


class AbilityInput(WireModel):
    daily_living_level: Level
    mental_state_level: Level
    perception_communication_level: Level
    social_participation_level: Level


class Recent30Days(WireModel):
    fall: Count
    choking: Count
    suicide_attempt: Count
    lost: Count
    coma: Count


class DiseaseDiagnosis(WireModel):
    dementia: bool
    mental_illness: bool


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


class AbilityResult(WireModel):
    pre_level: AbilityLevel
    final_level: AbilityLevel
    reason: str


class AbnormalData(WireModel):
    conclusion: str
    examination_item: str
    result: str
    reference_value: str
    unit: str
    interpret: str
    advice: str


class SystemScore(WireModel):
    breathing_system: Score
    digestive_system: Score
    endocrine_system: Score
    immune_system: Score
    circulatory_system: Score
    urinary_system: Score
    motion_system: Score
    sense_system: Score


class MedicalReportResult(WireModel):
    health_score: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
    risk_level: RiskLevel
    abnormal_data: list[AbnormalData]
    system_score: SystemScore
    summarize: Text


class HealthAssessmentResult(WireModel):
    schema_version: SchemaVersion
    run_id: WireId
    assessment_id: WireId
    input_revision: WireId
    ability: AbilityResult
    medical_report: MedicalReportResult
