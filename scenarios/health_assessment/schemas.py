"""业务输入及双阶段评估使用的类型。"""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic.alias_generators import to_camel

Level = Annotated[int, Field(ge=0, le=3)]
Count = Annotated[int, Field(ge=0)]
Score = Annotated[int, Field(ge=0, le=100)]
AbilityLevel = Literal["能力完好", "轻度失能", "中度失能", "重度失能"]
RiskLevel = Literal["健康", "提示", "风险", "危险", "严重危险"]


class AssessmentData(BaseModel):
    """评估字段沿用模型与 Java 契约的 camelCase 序列化。"""

    model_config = ConfigDict(
        alias_generator=to_camel, serialize_by_alias=True, strict=True, extra="forbid", hide_input_in_errors=True,
    )


class AbilityInput(AssessmentData):
    daily_living_level: Level
    mental_state_level: Level
    perception_communication_level: Level
    social_participation_level: Level


class Recent30Days(AssessmentData):
    fall: Count
    choking: Count
    suicide_attempt: Count
    lost: Count
    coma: Count


class DiseaseDiagnosis(AssessmentData):
    dementia: bool
    mental_illness: bool


@dataclass(frozen=True, slots=True)
class AssessmentInput:
    ability: AbilityInput
    recent_30_days: Recent30Days
    disease_diagnosis: DiseaseDiagnosis
    clock_drawing_indicates_impairment: bool
    medical_report_text: str


class AbilityResult(AssessmentData):
    pre_level: AbilityLevel
    final_level: AbilityLevel
    reason: str


class AbnormalData(AssessmentData):
    conclusion: str
    examination_item: str
    result: str
    reference_value: str
    unit: str
    interpret: str
    advice: str


class SystemScore(AssessmentData):
    breathing_system: Score
    digestive_system: Score
    endocrine_system: Score
    immune_system: Score
    circulatory_system: Score
    urinary_system: Score
    motion_system: Score
    sense_system: Score


class MedicalReportResult(AssessmentData):
    health_score: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]
    risk_level: RiskLevel
    abnormal_data: list[AbnormalData]
    system_score: SystemScore
    summarize: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@dataclass(frozen=True, slots=True)
class AssessmentResult:
    ability: AbilityResult
    medical_report: MedicalReportResult
