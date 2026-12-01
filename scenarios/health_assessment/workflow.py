"""独立的双阶段评估图，无持久化状态和外部工具。"""

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from pydantic import RootModel

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from models.openai_compatible import OpenAICompatibleModel
from scenarios.health_assessment.prompts import ABILITY_PROMPT_V1, MEDICAL_PROMPT_V1, PROMPT_VERSION
from transport.http.contracts import (
    AbilityResult,
    HealthAssessmentRequest,
    HealthAssessmentResult,
    MedicalReportResult,
    WireModel,
)


class InsufficientEvidence(WireModel):
    insufficient_evidence: Literal[True]


class MedicalOutput(RootModel[MedicalReportResult | InsufficientEvidence]):
    """体检节点可以显式拒绝材料不足，成功契约保留原有字段。"""


class AssessmentState(TypedDict, total=False):
    request: HealthAssessmentRequest
    ability: AbilityResult
    medical: MedicalReportResult
    error: ErrorCode
    result: HealthAssessmentResult


@dataclass
class AssessmentRuntime:
    deadline_at: datetime
    stage: Literal["ABILITY", "MEDICAL"] = "ABILITY"


EVIDENCE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mmhg|mmol|mg|g/l|kg|cm|%|次/分|米|公斤)"
    r"|(?:未见|未发现|阳性|阴性|正常|异常|偏高|偏低|参考值|发现|诊断|检查所见)",
    re.IGNORECASE,
)


class HealthAssessmentAgent:
    """启动时编译固定图，阶段失败直接沿条件边结束。"""

    def __init__(self, model: OpenAICompatibleModel) -> None:
        self._model = model
        self._graph = (
            StateGraph(AssessmentState, context_schema=AssessmentRuntime)
            .add_node("ability", self._ability)
            .add_node("medical", self._medical)
            .add_node("merge", self._merge)
            .add_edge(START, "ability")
            .add_conditional_edges("ability", lambda state: END if "error" in state else "medical",
                                   [END, "medical"])
            .add_conditional_edges("medical", lambda state: END if "error" in state else "merge",
                                   [END, "merge"])
            .add_edge("merge", END)
            .compile(name=PROMPT_VERSION)
        )

    async def run(self, body: HealthAssessmentRequest, context: RequestContext) -> HealthAssessmentResult:
        """同一截止时间覆盖整个图，跟踪仅由 HTTP 层记录无正文的元数据。"""
        runtime = AssessmentRuntime(context.deadline_at)
        try:
            with tracing_context(enabled=False):
                async with asyncio.timeout(max(0.0, context.remaining_seconds())):
                    state = await self._graph.ainvoke(
                        {"request": body}, context=runtime
                    )
        except TimeoutError:
            raise AppError(stage_error(ErrorCode.TIMEOUT, runtime.stage)) from None
        if "error" in state:
            raise AppError(state["error"])
        return state["result"]

    async def _ability(
        self, state: AssessmentState, runtime: Runtime[AssessmentRuntime]
    ) -> AssessmentState:
        # 显式投影能力字段，避免体检、标识符或身份进入第一阶段。
        payload = state["request"].model_dump(
            include={"ability", "recent_30_days", "disease_diagnosis", "clock_drawing_indicates_impairment"}
        )
        try:
            result = await self._model.complete_structured(
                [{"role": "system", "content": ABILITY_PROMPT_V1},
                 {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                AbilityResult,
                deadline_at=runtime.context.deadline_at,
            )
        except AppError as error:
            return {"error": stage_error(error.code, "ABILITY")}
        return {"ability": result}

    async def _medical(
        self, state: AssessmentState, runtime: Runtime[AssessmentRuntime]
    ) -> AssessmentState:
        # 第二阶段只接收本次体检文本，能力评级和其他表单字段不能影响体检分析。
        runtime.context.stage = "MEDICAL"
        report = state["request"].medical_report_text
        if not EVIDENCE.search(report):
            return {"error": ErrorCode.ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE}
        try:
            result = await self._model.complete_structured(
                [{"role": "system", "content": MEDICAL_PROMPT_V1},
                 {"role": "user", "content": report}],
                MedicalOutput,
                deadline_at=runtime.context.deadline_at,
            )
        except AppError as error:
            return {"error": stage_error(error.code, "MEDICAL")}
        if isinstance(result.root, InsufficientEvidence):
            return {"error": ErrorCode.ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE}
        return {"medical": result.root}

    @staticmethod
    def _merge(state: AssessmentState) -> AssessmentState:
        # 仅两个节点都校验通过时进入合并节点，由原请求回填关联标识。
        body = state["request"]
        return {"result": HealthAssessmentResult(
            schemaVersion=1, runId=body.run_id, assessmentId=body.assessment_id,
            inputRevision=body.input_revision, ability=state["ability"], medicalReport=state["medical"],
        )}


def stage_error(code: ErrorCode, stage: Literal["ABILITY", "MEDICAL"]) -> ErrorCode:
    kind = {
        ErrorCode.TIMEOUT: "TIMEOUT",
        ErrorCode.UPSTREAM_INVALID_RESULT: "INVALID_RESULT",
    }.get(code, "UNAVAILABLE" if code.retryable else "MODEL_ERROR")
    return ErrorCode[f"ASSESSMENT_{stage}_{kind}"]
