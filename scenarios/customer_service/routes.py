"""将客服 Agent 的增量与终止结果转换为 Python 内部 SSE。"""

from collections.abc import AsyncIterator
from contextlib import aclosing
import logging
from typing import Annotated
from uuid import uuid4

from anyio import CancelScope
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from scenarios.customer_service.agent import CustomerServiceAgent
from transport.http.auth import ChatMachineRoute, request_context
from transport.http.chat_events import (
    DoneData, DoneEvent, ErrorEvent, InternalCitationData, InternalCitationEvent, TextDeltaData, TextDeltaEvent,
)
from transport.http.contracts import RUN_ERROR_RESPONSES, ChatRunRequest, ErrorDetail

router = APIRouter(tags=["customer-service"], route_class=ChatMachineRoute)
logger = logging.getLogger("xhzb_agent.chat")


class ChatStreamingResponse(StreamingResponse):
    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            # 发送帧时断开也会关闭暂停在 yield 的生成器，取消上游请求。
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


async def chat_events(
    agent: CustomerServiceAgent, body: ChatRunRequest, context: RequestContext
) -> AsyncIterator[str]:
    def envelope() -> dict:
        return {"schemaVersion": 1, "eventId": uuid4().hex, "runId": body.run_id}

    error = None
    try:
        async with aclosing(agent.stream(body, context)) as deltas:
            async for delta in deltas:
                if isinstance(delta, InternalCitationData):
                    yield InternalCitationEvent(type="citation", data=delta, **envelope()).to_sse()
                else:
                    yield TextDeltaEvent(type="text_delta", data=TextDeltaData(text=delta), **envelope()).to_sse()
    except AppError as exc:
        error = exc.code
    except Exception:
        error = ErrorCode.INTERNAL
    if error is not None:
        logger.warning("traceId=%s runId=%s errorCode=%s", context.trace_id, body.run_id, error.name)
        yield ErrorEvent(type="error", data=ErrorDetail.from_code(error), **envelope()).to_sse()
    status = "failed" if error else "completed"
    yield DoneEvent(type="done", data=DoneData(status=status), **envelope()).to_sse()


@router.post(
    "/v1/chat/runs",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "Python 内部聊天事件流"},
        **RUN_ERROR_RESPONSES,
    },
)
async def start_chat(
    request: Request,
    body: ChatRunRequest,
    context: Annotated[RequestContext, Depends(request_context)],
) -> StreamingResponse:
    """Java 按 requestId 去重与持久化，Python 只处理受理后的 runId。"""
    agent = request.app.state.customer_service
    if agent is None:
        raise AppError(ErrorCode.CAPABILITY_UNAVAILABLE)
    return ChatStreamingResponse(
        chat_events(agent, body, context),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
