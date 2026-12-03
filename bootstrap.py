"""API 与 Worker 分进程运行，在同一组合根装配各自的资源。"""

import logging
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TypeVar

import httpx
from fastapi import FastAPI
from pydantic import ValidationError
from pydantic_settings import SettingsError

from core.config import (
    LEGACY_KNOWLEDGE_PIPELINE, MINERU_KNOWLEDGE_PIPELINE,
    ApiSettings, ProcessSettings, RagSettings, WorkerSettings, fixed_base_url,
)
from core.context import Scope
from core.errors import AppError, ErrorCode
from integrations.java.knowledge_access import JavaKnowledgeAccess
from integrations.java.nursing_catalog import JavaNursingCatalog
from models.openai_compatible import open_model
from models.jev import open_jev
from rag.build import KnowledgeBuilder
from rag.chunking import MarkdownChunker
from rag.embedding import BgeM3, BgeReranker
from rag.milvus import MilvusChunks
from rag.mineru import MinerUParser
from rag.retrieval import KnowledgeSearch
from rag.runtime import BlockingPool
from scenarios.customer_service.catalog import NursingCatalog
from scenarios.customer_service.service import CustomerServiceAgent
from scenarios.health_assessment.service import HealthAssessmentAgent
from transport.http.app import configure_http
from workers.java import JavaWorkerClient
from workers.knowledge import KnowledgeWorker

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
                 "langchain_openai", "langgraph", "langsmith", "pypdf", "pymilvus"):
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


def open_pool(resources: AsyncExitStack, workers: int, name: str) -> BlockingPool:
    pool = BlockingPool(workers, name)
    resources.callback(pool.close)
    return pool


async def rag_resources(resources: AsyncExitStack, settings: RagSettings):
    model_pool = open_pool(resources, 1, "rag-embedding")
    io_pool = open_pool(resources, 4, "rag-milvus")
    try:
        embedder = await model_pool.run(BgeM3, settings)
        index = await io_pool.run(MilvusChunks, settings)
    except Exception as exc:
        logging.getLogger(__name__).error("知识模型或索引初始化失败 error=%s", type(exc).__name__)
        raise AppError(ErrorCode.CONFIG_INVALID) from None
    resources.callback(index.close)
    return embedder, index, model_pool, io_pool


async def open_search(resources: AsyncExitStack, settings: ApiSettings) -> KnowledgeSearch:
    rag = settings.rag
    embedder, index, model_pool, io_pool = await rag_resources(resources, rag)
    reranker = rerank_pool = None
    if settings.rag_reranker_enabled:
        rerank_pool = open_pool(resources, 1, "rag-rerank")
        try:
            reranker = await rerank_pool.run(BgeReranker, rag)
        except Exception as exc:
            logging.getLogger(__name__).error("知识重排模型初始化失败 error=%s", type(exc).__name__)
            raise AppError(ErrorCode.CONFIG_INVALID) from None
    logging.getLogger(__name__).info("知识重排模型 loaded=%s", reranker is not None)
    java = await resources.enter_async_context(httpx.AsyncClient(
        base_url=fixed_base_url(settings.java_base_url), trust_env=False, follow_redirects=False, timeout=5.0,
    ))
    access = JavaKnowledgeAccess(java, settings.retrieval_token.get_secret_value(), settings.java_user_token_header)
    return KnowledgeSearch(embedder, index, access, model_pool, io_pool, rag.candidate_limit, rag.rrf_k,
                           reranker=reranker, rerank_pool=rerank_pool, rerank_timeout=rag.rerank_timeout,
                           model_revision=rag.model_revision)


async def open_catalog(resources: AsyncExitStack, settings: ApiSettings) -> NursingCatalog | None:
    if settings.java_base_url is None:
        return None
    java = await resources.enter_async_context(httpx.AsyncClient(
        base_url=fixed_base_url(settings.java_base_url), trust_env=False, follow_redirects=False, timeout=5.0,
    ))
    return JavaNursingCatalog(java, settings.java_user_token_header)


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
                    jev=await resources.enter_async_context(open_jev(app.state.settings.jev_model)),
                    catalog_model=chat,
                    chitchat=await resources.enter_async_context(open_model(app.state.settings.chitchat_model))
                    if app.state.settings.chitchat_model.enabled else chat,
                    rewrite=await resources.enter_async_context(open_model(app.state.settings.chat_rag.rewrite_model))
                    if app.state.settings.rag.enabled else None,
                    catalog=await open_catalog(resources, app.state.settings),
                    knowledge=await open_search(resources, app.state.settings) if app.state.settings.rag.enabled else None,
                )
            yield

    app = FastAPI(title="xhzb-agent", version="0.1.0", lifespan=lifespan)
    configure_http(app)
    return app


def bootstrap_worker() -> WorkerSettings:
    """首先校验静态配置，再在独立进程加载模型和连接资源。"""
    settings = load_settings(WorkerSettings)
    if settings.enabled and not settings.rag.enabled:
        raise AppError(ErrorCode.CONFIG_INVALID)
    return settings


@asynccontextmanager
async def worker_resources(settings: WorkerSettings):
    async with AsyncExitStack() as resources:
        rag = settings.rag
        try:
            chunker = MarkdownChunker(settings.chunking)
        except ImportError:
            raise AppError(ErrorCode.CONFIG_INVALID) from None
        embedder, index, model_pool, io_pool = await rag_resources(resources, rag)
        cpu = open_pool(resources, settings.concurrency, "rag-pdf")
        java = await resources.enter_async_context(httpx.AsyncClient(
            base_url=fixed_base_url(settings.java_base_url), trust_env=False, follow_redirects=False, timeout=5.0,
        ))
        mineru = await resources.enter_async_context(httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=settings.mineru.timeout_seconds,
        ))
        parser = MinerUParser(mineru, settings.mineru, cpu)
        builder = KnowledgeBuilder(embedder, index, cpu, model_pool, io_pool, rag.batch_size,
                                   parser=parser, chunker=chunker)
        legacy = LEGACY_KNOWLEDGE_PIPELINE if rag.pipeline_version == MINERU_KNOWLEDGE_PIPELINE else None
        yield KnowledgeWorker(JavaWorkerClient(java, settings.java_token.get_secret_value()), builder,
                              rag.pipeline_version, settings.concurrency, settings.poll_seconds, settings.budget_seconds,
                              legacy_pipeline=legacy)
