"""按入口验证机器凭据，再读取 Java 提供的请求上下文。"""

from collections.abc import Awaitable, Callable
from hmac import compare_digest

from fastapi import Request, Response
from fastapi.routing import APIRoute
from pydantic import SecretStr, TypeAdapter, ValidationError

from core.config import ApiSettings, BEARER_PATTERN
from core.context import RequestContext, Scope, WireId
from core.errors import AppError, ErrorCode
from transport.http.contracts import WireTimestamp

id_adapter = TypeAdapter(WireId)
timestamp_adapter = TypeAdapter(WireTimestamp)


def _header(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) > 1:
        raise AppError(ErrorCode.INVALID_ARGUMENT)
    return values[0] if values else None


def authorize(request: Request, scope: Scope) -> RequestContext:
    """把当前用户的令牌留在上下文，只能交给未来固定的 Java 护理客户端。"""
    settings: ApiSettings = request.app.state.settings
    allowed = settings.chat_token if scope == Scope.CHAT else settings.assessment_token
    other = settings.assessment_token if scope == Scope.CHAT else settings.chat_token

    headers = request.headers.getlist("authorization")
    auth = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
    scheme, _, token = auth
    if scheme.lower() != "bearer" or len(token) > 256 or not BEARER_PATTERN.fullmatch(token):
        raise AppError(ErrorCode.UNAUTHENTICATED)
    if allowed is None or not compare_digest(token, allowed.get_secret_value()):
        if other is not None and compare_digest(token, other.get_secret_value()):
            raise AppError(ErrorCode.FORBIDDEN)
        raise AppError(ErrorCode.UNAUTHENTICATED)

    try:
        trace_id = id_adapter.validate_python(_header(request, "x-trace-id"))
        request.state.trace_id = trace_id
        actor_user_id = id_adapter.validate_python(_header(request, "x-actor-user-id"))
        deadline_at = timestamp_adapter.validate_python(_header(request, "x-deadline-at"))
    except ValidationError:
        raise AppError(ErrorCode.INVALID_ARGUMENT) from None

    user_token = _header(request, "x-user-token")
    if user_token is not None and (
        scope != Scope.CHAT or len(user_token) > 4096 or not BEARER_PATTERN.fullmatch(user_token)
    ):
        raise AppError(ErrorCode.INVALID_ARGUMENT)
    context = RequestContext(
        scope=scope,
        trace_id=trace_id,
        deadline_at=deadline_at,
        actor_user_id=actor_user_id,
        user_token=SecretStr(user_token) if user_token is not None else None,
    )
    if context.remaining_seconds() <= 0:
        raise AppError(ErrorCode.TIMEOUT)
    return context


class MachineRoute(APIRoute):
    """在框架读取 JSON 前拒绝未认证的请求。"""

    scope: Scope

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            request.state.context = authorize(request, self.scope)
            return await handler(request)

        return handle


class ChatMachineRoute(MachineRoute):
    scope = Scope.CHAT


class AssessmentMachineRoute(MachineRoute):
    scope = Scope.ASSESSMENT


def request_context(request: Request) -> RequestContext:
    context: RequestContext = request.state.context
    if context.remaining_seconds() <= 0:
        raise AppError(ErrorCode.TIMEOUT)
    return context
