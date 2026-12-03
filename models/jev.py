"""Jev System One choice API, with a connection pool dedicated to intent routing."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx

from core.config import ModelSettings, fixed_base_url
from core.errors import AppError, ErrorCode


class JevModel:
    def __init__(self, client: httpx.AsyncClient, endpoint: str, model: str, timeout: float) -> None:
        self._client = client
        self._endpoint = endpoint
        self._model = model
        self._timeout = timeout

    async def choose(self, state: dict, instruction: str, choices: dict[str, str], *, deadline_at: datetime) -> str:
        remaining = (deadline_at - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            raise AppError(ErrorCode.TIMEOUT)
        request = {
            "model": self._model,
            "state": state,
            "questions": {"intent": {"type": "choice", "instructions": instruction, "criteria": choices}},
        }
        try:
            async with asyncio.timeout(min(self._timeout, remaining)):
                response = await self._client.post(self._endpoint, json=request)
            response.raise_for_status()
            answer = response.json()["answers"]["intent"]
            selected = answer["choice"]
            if answer["type"] == "choice" and isinstance(selected, str) and selected in choices:
                return selected
        except (TimeoutError, httpx.TimeoutException):
            raise AppError(ErrorCode.TIMEOUT) from None
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (401, 403):
                code = ErrorCode.UPSTREAM_AUTH_FAILED
            elif status == 429:
                code = ErrorCode.RATE_LIMITED
            elif status == 408:
                code = ErrorCode.TIMEOUT
            elif status >= 500:
                code = ErrorCode.UPSTREAM_UNAVAILABLE
            else:
                code = ErrorCode.UPSTREAM_REQUEST_REJECTED
            raise AppError(code) from None
        except httpx.TransportError:
            raise AppError(ErrorCode.UPSTREAM_UNAVAILABLE) from None
        except (TypeError, ValueError, KeyError):
            raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT) from None
        raise AppError(ErrorCode.UPSTREAM_INVALID_RESULT)


@asynccontextmanager
async def open_jev(settings: ModelSettings, *, transport: httpx.AsyncBaseTransport | None = None):
    assert settings.enabled and settings.base_url and settings.name and settings.api_key
    # 配置地址是 System One 的完整端点，客户端不跟随重定向，也不读取环境代理配置。
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + settings.api_key.get_secret_value()},
        timeout=settings.timeout_seconds, transport=transport, trust_env=False, follow_redirects=False,
    ) as client:
        name = "jev-latest" if settings.name == "jev" else settings.name
        yield JevModel(client, fixed_base_url(settings.base_url), name, settings.timeout_seconds)
