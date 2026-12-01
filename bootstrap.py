"""API 与 Worker 分进程运行，在同一组合根装配各自的资源。"""

import logging
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TypeVar

import httpx
from fastapi import FastAPI
from pydantic import ValidationError
from pydantic_settings import SettingsError

from core.config import ApiSettings, ProcessSettings, WorkerSettings
from core.context import Scope
from core.errors import AppError, ErrorCode
from models.openai_compatible import open_model
from scenarios.customer_service.agent import CustomerServiceAgent
from scenarios.health_assessment.workflow import HealthAssessmentAgent
from transport.http.app import configure_http

Settings = TypeVar("Settings", bound=ProcessSettings)


def load_settings(settings_type: type[Settings]) -> Settings:
    try:
        return settings_type()
    except (ValidationError, SettingsError, OSError):
        # 配置错误可能包含原始环境变量值，进程退出只暴露固定错误码。
        raise AppError(ErrorCode.CONFIG_INVALID) from None


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    for name in ("openai", "httpx", "httpcore", "langchain", "langchain_core",
                 "langchain_openai", "langgraph", "langsmith"):
        # 第三方调试日志可能包含请求正文、出站地址或响应头。
        logger = logging.getLogger(name)
        logger.handlers = [logging.NullHandler()]
        logger.propagate = False


@asynccontextmanager
async def api_resources(settings: ApiSettings):
    """按场景分配连接，启动部分失败或关闭时按分配的逆序释放。"""
    async with AsyncExitStack() as resources:
        models = {}
        for scope, model_settings in (
            (Scope.CHAT, settings.chat_model),
            (Scope.ASSESSMENT, settings.assessment_model),
        ):
            if model_settings.enabled:
                models[scope] = await resources.enter_async_context(open_model(model_settings))
        yield models


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        app.state.settings = settings if settings is not None else load_settings(ApiSettings)
        async with api_resources(app.state.settings) as models, AsyncExitStack() as resources:
            app.state.models = models
            assessment = models.get(Scope.ASSESSMENT)
            app.state.health_assessment = HealthAssessmentAgent(assessment) if assessment else None
            app.state.customer_service = None
            if Scope.CHAT in models:
                chat = models[Scope.CHAT]
                sync_client = resources.enter_context(httpx.Client(
                    trust_env=False, follow_redirects=False, timeout=chat.timeout_seconds
                ))
                app.state.customer_service = CustomerServiceAgent(
                    chat.as_langchain(sync_client, app.state.settings.chat_max_output_tokens),
                    chat.timeout_seconds,
                )
            yield

    app = FastAPI(title="xhzb-agent", version="0.1.0", lifespan=lifespan)
    configure_http(app)
    return app


def bootstrap_worker() -> WorkerSettings:
    """启动前校验 Worker 专用配置，领取循环与其资源在 A15 装配。"""
    return load_settings(WorkerSettings)
