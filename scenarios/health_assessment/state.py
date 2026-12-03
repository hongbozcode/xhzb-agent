"""健康评估图的单轮状态与阶段执行上下文。"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypedDict

from core.errors import ErrorCode
from scenarios.health_assessment.schemas import AbilityResult, AssessmentInput, AssessmentResult, MedicalReportResult

AssessmentStage = Literal["ABILITY", "MEDICAL"]


class AssessmentState(TypedDict, total=False):
    request: AssessmentInput
    ability: AbilityResult
    medical: MedicalReportResult
    error: ErrorCode
    result: AssessmentResult


@dataclass
class AssessmentRuntime:
    deadline_at: datetime
    stage: AssessmentStage = "ABILITY"
