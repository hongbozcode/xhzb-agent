"""执行一轮客服主图并产出正文、已授权引用和续轮状态。"""

import asyncio
import re
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import httpx
from langgraph.errors import GraphRecursionError
from langsmith import tracing_context
from openai import APIError

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from models.openai_compatible import model_error
from rag.evidence import SignedCitation
from scenarios.customer_service.main_graph import build_main_graph
from scenarios.customer_service.message_history import history_messages
from scenarios.customer_service.schemas import ConversationState, TurnInput
from scenarios.customer_service.workflows.chitchat import build_chitchat
from scenarios.customer_service.workflows.knowledge import build_knowledge
from scenarios.customer_service.workflows.nursing import build_nursing


class CustomerServiceAgent:
    def __init__(self, model, timeout_seconds: float, jev, catalog_model, chitchat,
                 knowledge=None, rewrite=None, catalog=None) -> None:
        self._timeout = timeout_seconds
        self._graph = build_main_graph(
            jev, catalog_model, build_knowledge(model, knowledge, rewrite), build_nursing(catalog), build_chitchat(chitchat),
        )

    async def stream(
        self, turn: TurnInput, context: RequestContext,
    ) -> AsyncIterator[str | SignedCitation | ConversationState]:
        context = _run_context(context, turn.run_id, self._timeout)
        filtered = CitationTextFilter()
        result = None
        has_text = False
        try:
            # 自定义图增量只承载正文与已授权引用。路由和改写模型输出留在图内。
            with tracing_context(enabled=False):
                async with asyncio.timeout(context.remaining_seconds()):
                    output = self._graph.astream(
                        {"messages": history_messages(turn.prompt, turn.history), "previous": turn.previous_state},
                        context=context, stream_mode=["custom", "updates"], subgraphs=True, version="v1",
                    )
                    async with aclosing(output):
                        async for namespace, mode, payload in output:
                            if mode == "custom":
                                if isinstance(payload, SignedCitation):
                                    yield payload
                                elif isinstance(payload, str) and (text := filtered.push(payload)):
                                    has_text = True
                                    yield text
                            elif not namespace:
                                for update in payload.values():
                                    if isinstance(update, dict) and "result" in update:
                                        result = update["result"]
                    if text := filtered.push("", final=True):
                        has_text = True
                        yield text
        except (TimeoutError, httpx.TimeoutException):
            raise AppError(ErrorCode.TIMEOUT) from None
        except APIError as error:
            raise model_error(error) from None
        except httpx.TransportError:
            raise AppError(ErrorCode.UPSTREAM_INTERRUPTED) from None
        except (GraphRecursionError, ValueError):
            raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT) from None
        if result is None or not has_text:
            raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)
        yield result


def _run_context(context: RequestContext, run_id: str, timeout: float) -> RequestContext:
    budget = min(context.remaining_seconds(), timeout)
    if budget <= 0:
        raise AppError(ErrorCode.TIMEOUT)
    deadline = min(context.deadline_at, datetime.now(timezone.utc) + timedelta(seconds=budget))
    return replace(context, run_id=run_id, deadline_at=deadline)


class CitationTextFilter:
    """跨增量识别内联标记。引用只由应用发送，模型正文无法创建引用。"""

    prefix = "[citation:"
    pattern = re.compile(re.escape(prefix), re.IGNORECASE | re.ASCII)

    def __init__(self) -> None:
        self._tail = ""
        self._inside = False

    def push(self, value: str, *, final: bool = False) -> str:
        buffer = self._tail + value
        self._tail = ""
        text = []
        while buffer:
            if self._inside:
                _, closing, buffer = buffer.partition("]")
                self._inside = not closing
                continue
            match = self.pattern.search(buffer)
            if match:
                text.append(buffer[:match.start()])
                buffer = buffer[match.end():]
                self._inside = True
                continue
            if not final:
                for length in range(min(len(buffer), len(self.prefix) - 1), 0, -1):
                    if buffer[-length:].lower() == self.prefix[:length]:
                        self._tail, buffer = buffer[-length:], buffer[:-length]
                        break
            text.append(buffer)
            break
        return "".join(text)
