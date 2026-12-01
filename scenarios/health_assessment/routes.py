"""预留健康评估内部入口。"""

from typing import Annotated

from fastapi import APIRouter, Depends

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from transport.http.auth import AssessmentMachineRoute, request_context
from transport.http.contracts import (
    RUN_ERROR_RESPONSES,
    HealthAssessmentRequest,
    HealthAssessmentResult,
    SuccessResponse,
)

router = APIRouter(tags=["health-assessment"], route_class=AssessmentMachineRoute)


@router.post(
    "/v1/assessments/health",
    response_model=SuccessResponse[HealthAssessmentResult],
    responses=RUN_ERROR_RESPONSES,
)
async def assess_health(
    body: HealthAssessmentRequest, context: Annotated[RequestContext, Depends(request_context)]
) -> SuccessResponse[HealthAssessmentResult]:
    """工作流接通前明确报告能力不可用。"""
    raise AppError(ErrorCode.CAPABILITY_UNAVAILABLE)
