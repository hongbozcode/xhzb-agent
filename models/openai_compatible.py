"""OpenAI 兼容 Chat Completions 适配器。"""

import asyncio
import json
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing, asynccontextmanager
from datetime import datetime, timezone
from typing import TypeVar

import httpx
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    Omit,
)
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from core.config import ModelSettings, fixed_base_url
from core.errors import AppError, ErrorCode

Result = TypeVar("Result", bound=BaseModel)


def model_error(error: APIError) -> AppError:
    """区分上游凭据、限流、连接及协议错误，丢弃上游正文和异常细节。"""
    if isinstance(error, APITimeoutError):
        return AppError(ErrorCode.TIMEOUT)
    if isinstance(error, APIConnectionError):
        return AppError(ErrorCode.UPSTREAM_UNAVAILABLE)
    if isinstance(error, APIStatusError):
        if error.status_code in (401, 403):
            return AppError(ErrorCode.UPSTREAM_AUTH_FAILED)
        if error.status_code == 429:
            return AppError(ErrorCode.RATE_LIMITED)
        if error.status_code == 408:
            return AppError(ErrorCode.TIMEOUT)
        if error.status_code >= 500:
            return AppError(ErrorCode.UPSTREAM_UNAVAILABLE)
        return AppError(ErrorCode.UPSTREAM_REQUEST_REJECTED)
    return AppError(ErrorCode.UPSTREAM_INVALID_RESULT)


class OpenAICompatibleModel:
    """由 bootstrap 按场景创建一次，所有调用复用该场景的连接池。"""

    def __init__(self, settings: ModelSettings, client: AsyncOpenAI) -> None:
        assert settings.name is not None
        self.name = settings.name
        self.timeout_seconds = settings.timeout_seconds
        self._client = client

    def _budget(self, deadline_at: datetime) -> float:
        remaining = (deadline_at - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise AppError(ErrorCode.TIMEOUT)
        return min(self.timeout_seconds, remaining)

    def as_langchain(self, sync_client: httpx.Client, output_tokens: int) -> ChatOpenAI:
        """LangChain 异步调用复用当前场景已经装配好的模型连接池。"""
        return ChatOpenAI(
            model=self.name,
            api_key=self._client.api_key,
            base_url=str(self._client.base_url),
            http_client=sync_client,
            http_socket_options=(),
            async_client=self._client.chat.completions,
            root_async_client=self._client,
            max_retries=0,
            max_tokens=output_tokens,
            use_responses_api=False,
        )

    @asynccontextmanager
    async def stream_text(
        self, messages: Iterable[ChatCompletionMessageParam], *, deadline_at: datetime
    ) -> AsyncIterator[AsyncIterator[str]]:
        """在同一任务里消费流，退出时释放响应，预算覆盖连接及完整读取。"""
        try:
            async with asyncio.timeout(self._budget(deadline_at)):
                stream = await self._client.chat.completions.create(
                    model=self.name, messages=messages, stream=True
                )
                async with stream, aclosing(self._text_deltas(stream)) as deltas:
                    yield deltas
        except (TimeoutError, httpx.TimeoutException):
            raise AppError(ErrorCode.TIMEOUT) from None
        except APIError as error:
            raise model_error(error) from None
        except httpx.TransportError:
            raise AppError(ErrorCode.UPSTREAM_INTERRUPTED) from None
        except json.JSONDecodeError:
            raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT) from None

    async def _text_deltas(self, stream: AsyncStream[ChatCompletionChunk]) -> AsyncIterator[str]:
        has_text = False
        async for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not isinstance(choices, list):
                raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)
            if not choices:
                continue
            choice = choices[0]
            content = getattr(getattr(choice, "delta", None), "content", None)
            if isinstance(content, str) and content:
                has_text = True
                yield content
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason == "stop" and has_text:
                return
            if finish_reason is not None:
                raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)
        raise AppError(ErrorCode.UPSTREAM_INTERRUPTED)

    async def complete_structured(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        response_model: type[Result],
        *,
        deadline_at: datetime,
    ) -> Result:
        """使用兼容 JSON 模式，并以本地 DTO 校验完整模型输出。"""
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        instruction: ChatCompletionMessageParam = {
            "role": "system",
            "content": f"仅输出一个满足以下 JSON Schema 的 JSON 对象。\n{schema}",
        }
        try:
            async with asyncio.timeout(self._budget(deadline_at)):
                response = await self._client.chat.completions.create(
                    model=self.name,
                    messages=[instruction, *messages],
                    response_format={"type": "json_object"},
                )
                choices = getattr(response, "choices", None)
                if isinstance(choices, list) and choices:
                    choice = choices[0]
                    content = getattr(getattr(choice, "message", None), "content", None)
                    if getattr(choice, "finish_reason", None) == "stop" and isinstance(content, str):
                        return response_model.model_validate_json(content)
        except (TimeoutError, httpx.TimeoutException):
            raise AppError(ErrorCode.TIMEOUT) from None
        except APIError as error:
            raise model_error(error) from None
        except httpx.TransportError:
            raise AppError(ErrorCode.UPSTREAM_UNAVAILABLE) from None
        except (ValidationError, json.JSONDecodeError):
            raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT) from None
        raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)


@asynccontextmanager
async def open_model(
    settings: ModelSettings, *, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[OpenAICompatibleModel]:
    assert settings.enabled and settings.base_url is not None and settings.api_key is not None
    # 只有配置的模型密钥发到固定模型地址，禁用代理环境和跨地址重定向。
    async with httpx.AsyncClient(
        transport=transport,
        timeout=settings.timeout_seconds,
        trust_env=False,
        follow_redirects=False,
    ) as http_client:
        client = AsyncOpenAI(
            base_url=fixed_base_url(settings.base_url),
            api_key=settings.api_key.get_secret_value(),
            http_client=http_client,
            default_headers={"OpenAI-Organization": Omit(), "OpenAI-Project": Omit()},
            max_retries=0,
        )
        yield OpenAICompatibleModel(settings, client)
