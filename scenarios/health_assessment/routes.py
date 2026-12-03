"""健康评估 Agent 内部入口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from scenarios.health_assessment.schemas import AssessmentInput
from transport.http.auth import AssessmentMachineRoute, request_context
from transport.http.contracts import (
    RUN_ERROR_RESPONSES,
    ErrorResponse,
    HealthAssessmentRequest,
    HealthAssessmentResult,
    SuccessResponse,
)

router = APIRouter(tags=["health-assessment"], route_class=AssessmentMachineRoute)


@router.post(
    "/v1/assessments/health",
    response_model=SuccessResponse[HealthAssessmentResult],
    responses={**RUN_ERROR_RESPONSES, 422: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)
async def assess_health(
    body: HealthAssessmentRequest, context: Annotated[RequestContext, Depends(request_context)],
    request: Request,
) -> SuccessResponse[HealthAssessmentResult]:
    """场景只使用允许的评估字段构造模型输入，身份、版本和运行 ID 由应用关联。"""
    agent = request.app.state.health_assessment
    if agent is None:
        raise AppError(ErrorCode.CAPABILITY_UNAVAILABLE)
    assessment = AssessmentInput(
        ability=body.ability,
        recent_30_days=body.recent_30_days,
        disease_diagnosis=body.disease_diagnosis,
        clock_drawing_indicates_impairment=body.clock_drawing_indicates_impairment,
        medical_report_text=body.medical_report_text,
    )
    result = await agent.run(assessment, context)
    data = HealthAssessmentResult(
        schemaVersion=1,
        runId=body.run_id,
        assessmentId=body.assessment_id,
        inputRevision=body.input_revision,
        ability=result.ability,
        medicalReport=result.medical_report,
    )
    return SuccessResponse[HealthAssessmentResult](data=data, traceId=context.trace_id)
