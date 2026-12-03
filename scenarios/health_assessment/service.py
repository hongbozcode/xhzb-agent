"""执行一轮健康评估，统一处理总预算及阶段错误。"""

import asyncio

from langsmith import tracing_context

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from models.openai_compatible import OpenAICompatibleModel
from scenarios.health_assessment.main_graph import build_main_graph
from scenarios.health_assessment.schemas import AssessmentInput, AssessmentResult
from scenarios.health_assessment.state import AssessmentRuntime, AssessmentStage


class HealthAssessmentAgent:
    def __init__(self, model: OpenAICompatibleModel) -> None:
        self._graph = build_main_graph(model)

    async def run(self, assessment: AssessmentInput, context: RequestContext) -> AssessmentResult:
        runtime = AssessmentRuntime(context.deadline_at)
        try:
            # 日志只保留 HTTP 层的无正文运行元数据。
            with tracing_context(enabled=False):
                async with asyncio.timeout(max(0.0, context.remaining_seconds())):
                    state = await self._graph.ainvoke({"request": assessment}, context=runtime)
        except TimeoutError:
            raise AppError(_stage_error(ErrorCode.TIMEOUT, runtime.stage)) from None
        if "error" in state:
            raise AppError(_stage_error(state["error"], runtime.stage))
        return state["result"]


def _stage_error(code: ErrorCode, stage: AssessmentStage) -> ErrorCode:
    if code == ErrorCode.ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE:
        return code
    kind = {
        ErrorCode.TIMEOUT: "TIMEOUT",
        ErrorCode.UPSTREAM_INVALID_RESULT: "INVALID_RESULT",
    }.get(code, "UNAVAILABLE" if code.retryable else "MODEL_ERROR")
    return ErrorCode[f"ASSESSMENT_{stage}_{kind}"]
