"""挂载健康检查、业务入口与统一 HTTP 错误映射。"""

import logging
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from core.errors import AppError, ErrorCode
from scenarios.customer_service.routes import router as chat_router
from scenarios.health_assessment.routes import router as assessment_router
from transport.http.contracts import ErrorDetail, ErrorResponse, SuccessResponse, WireModel

logger = logging.getLogger("xhzb_agent.http")


class ReadinessData(WireModel):
    status: Literal["ready"] = "ready"
    model_clients: list[str]
    routes: dict[str, str]


LivenessResponse = SuccessResponse[dict[str, str]]
ReadinessResponse = SuccessResponse[ReadinessData]


def _error_response(
    request: Request, code: ErrorCode, headers: dict[str, str] | None = None
) -> JSONResponse:
    request.state.error_code = code.name
    response = ErrorResponse(error=ErrorDetail.from_code(code), traceId=request.state.trace_id)
    return JSONResponse(response.model_dump(mode="json"), status_code=code.status, headers=headers)


def configure_http(app: FastAPI) -> None:
    @app.middleware("http")
    async def record_request(request: Request, call_next):
        request.state.trace_id = uuid4().hex
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # 框架异常可能包含请求内容，统一返回错误码且避免由服务器输出原异常。
            response = _error_response(request, ErrorCode.INTERNAL)
        route = request.scope.get("route")
        logger.info(
            "operation=%s traceId=%s status=%s errorCode=%s elapsedMs=%.0f",
            getattr(route, "name", "unmatched"),
            request.state.trace_id,
            response.status_code,
            getattr(request.state, "error_code", "-"),
            (perf_counter() - start) * 1000,
        )
        return response

    @app.exception_handler(AppError)
    async def app_error(request: Request, error: AppError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if error.code == ErrorCode.UNAUTHENTICATED else None
        return _error_response(request, error.code, headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, _: RequestValidationError) -> JSONResponse:
        return _error_response(request, ErrorCode.INVALID_ARGUMENT)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        code = {
            400: ErrorCode.INVALID_ARGUMENT,
            404: ErrorCode.NOT_FOUND,
            405: ErrorCode.METHOD_NOT_ALLOWED,
        }.get(error.status_code, ErrorCode.INTERNAL)
        return _error_response(request, code, error.headers if code == ErrorCode.METHOD_NOT_ALLOWED else None)

    @app.get("/health/live")
    async def liveness(request: Request) -> LivenessResponse:
        return LivenessResponse(data={"status": "live"}, traceId=request.state.trace_id)

    @app.get("/health/ready", responses={503: {"model": ErrorResponse}})
    async def readiness(request: Request) -> ReadinessResponse:
        models = request.app.state.models
        if not models:
            raise AppError(ErrorCode.CAPABILITY_UNAVAILABLE)
        return ReadinessResponse(
            data=ReadinessData(
                modelClients=sorted(scope.value for scope in models),
                routes={
                    "customerService": "available" if request.app.state.customer_service else "unavailable",
                    "healthAssessment": "available" if request.app.state.health_assessment else "unavailable",
                },
            ),
            traceId=request.state.trace_id,
        )

    app.include_router(chat_router)
    app.include_router(assessment_router)
