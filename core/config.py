"""按进程读取配置，启用的组件在分配连接资源前完成校验。"""

import re
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Token = Annotated[SecretStr, Field(min_length=32, max_length=256)]
BEARER_PATTERN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
LEGACY_KNOWLEDGE_PIPELINE = "bge-m3-hybrid-v1"
MINERU_KNOWLEDGE_PIPELINE = "bge-m3-hybrid-v2"
MAX_PARENT_CHARS = 1500


def fixed_base_url(value: HttpUrl) -> str:
    url = str(value)
    parts = urlsplit(url)
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("连接地址不允许携带凭据、查询参数或片段")
    return url.rstrip("/")


class ModelSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    base_url: HttpUrl | None = None
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    api_key: SecretStr | None = None
    timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 30

    @model_validator(mode="after")
    def validate_enabled(self) -> "ModelSettings":
        if self.enabled:
            if self.base_url is None or self.name is None or self.api_key is None:
                raise ValueError("启用模型需要 base_url、name 和 api_key")
            if not BEARER_PATTERN.fullmatch(self.api_key.get_secret_value()):
                raise ValueError("模型 api_key 格式无效")
            fixed_base_url(self.base_url)
        return self


class ProcessSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )


class RagSettings(BaseModel):
    """Worker 与 API 使用相同的本地模型快照、流水线和 Milvus 集合。"""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    model_path: Path | None = None
    model_revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")] | None = None
    device: str = "cpu"
    batch_size: Annotated[int, Field(ge=1, le=64)] = 16
    milvus_uri: HttpUrl | None = None
    milvus_token: SecretStr | None = None
    collection_prefix: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")] = "xhzb_knowledge"
    pipeline_version: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")] = MINERU_KNOWLEDGE_PIPELINE
    candidate_limit: Annotated[int, Field(ge=20, le=80)] = 80
    rrf_k: Annotated[int, Field(ge=1, le=200)] = 60
    reranker_path: Path | None = None
    rerank_timeout: Annotated[float, Field(gt=0, le=10)] = 1.5

    @property
    def collection_version(self) -> str:
        # 新旧流水线使用同一模型和行结构，保留旧活动构建的查询入口。
        if self.pipeline_version == MINERU_KNOWLEDGE_PIPELINE:
            return LEGACY_KNOWLEDGE_PIPELINE
        return self.pipeline_version

    @model_validator(mode="after")
    def validate_local_resources(self) -> "RagSettings":
        if self.enabled:
            if self.model_path is None or not self.model_path.is_dir() or self.model_revision is None:
                raise ValueError("启用知识检索需要本地模型快照和 revision")
            if self.model_path.parent.name == "snapshots" and self.model_path.name != self.model_revision:
                raise ValueError("本地模型快照与 revision 不匹配")
            if self.milvus_uri is None:
                raise ValueError("启用知识检索需要固定 Milvus 地址")
            fixed_base_url(self.milvus_uri)
        return self


class ChatRagSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    rewrite_model: ModelSettings = Field(default_factory=ModelSettings)


class ApiSettings(ProcessSettings):
    model_config = SettingsConfigDict(env_prefix="XHZB_API_")

    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8000
    reload: bool = True
    chat_token: Token | None = None
    assessment_token: Token | None = None
    chat_max_output_tokens: Annotated[int, Field(ge=128, le=8192)] = 1024
    chat_model: ModelSettings = Field(default_factory=ModelSettings)
    jev_model: ModelSettings = Field(default_factory=ModelSettings)
    chitchat_model: ModelSettings = Field(default_factory=ModelSettings)
    chat_rag: ChatRagSettings = Field(default_factory=ChatRagSettings)
    assessment_model: ModelSettings = Field(default_factory=ModelSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    rag_reranker_enabled: bool = False
    java_base_url: HttpUrl | None = None
    retrieval_token: Token | None = None
    java_user_token_header: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9-]{0,63}$")] = "Authorization"

    @model_validator(mode="after")
    def validate_scopes(self) -> "ApiSettings":
        # 每个入口持有独立凭据，启用的模型必须有对应入口凭据。
        for model, token in (
            (self.chat_model, self.chat_token),
            (self.assessment_model, self.assessment_token),
        ):
            if model.enabled and token is None:
                raise ValueError("启用模型需要对应入口的机器凭据")
            if token is not None and not BEARER_PATTERN.fullmatch(token.get_secret_value()):
                raise ValueError("机器凭据格式无效")
        if self.chat_token is not None and self.chat_token == self.assessment_token:
            raise ValueError("客服与评估必须使用不同机器凭据")
        if self.chat_model.enabled and (not self.jev_model.enabled or self.jev_model.name != "jev"):
            raise ValueError("启用客服必须独立配置 jev 意图识别模型")
        if self.java_base_url is not None:
            fixed_base_url(self.java_base_url)
            if self.java_user_token_header.lower() in {"x-retrieval-token", "x-deadline-at", "x-trace-id", "x-run-id"}:
                raise ValueError("用户令牌头与内部元数据冲突")
        if self.rag.enabled:
            if not self.chat_rag.rewrite_model.enabled:
                raise ValueError("启用客服知识检索必须配置查询改写模型")
            if not self.chat_model.enabled or self.java_base_url is None or self.retrieval_token is None:
                raise ValueError("知识检索需要启用客服模型及 Java 授权客户端")
            if (self.retrieval_token in (self.chat_token, self.assessment_token)
                    or not BEARER_PATTERN.fullmatch(self.retrieval_token.get_secret_value())):
                raise ValueError("检索须使用独立的机器凭据")
            if self.rag_reranker_enabled and (self.rag.reranker_path is None or not self.rag.reranker_path.is_dir()):
                raise ValueError("启用知识重排需要配置本地重排模型快照目录")
        return self


class MinerUSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    base_url: HttpUrl = Field(default="https://mineru.net/api/v4", validate_default=True)
    token: SecretStr | None = None
    timeout_seconds: Annotated[float, Field(gt=0, le=900)] = 600
    poll_seconds: Annotated[float, Field(gt=0, le=30)] = 2

    @model_validator(mode="after")
    def validate_connection(self) -> "MinerUSettings":
        fixed_base_url(self.base_url)
        if self.base_url.scheme != "https":
            raise ValueError("MinerU 服务地址须使用 HTTPS")
        if self.token is not None and not BEARER_PATTERN.fullmatch(self.token.get_secret_value()):
            raise ValueError("MinerU 令牌格式无效")
        return self


class MarkdownChunkSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    parent_chars: Annotated[int, Field(gt=0, le=MAX_PARENT_CHARS)] = MAX_PARENT_CHARS
    child_chars: Annotated[int, Field(gt=0, le=1024)] = 500
    child_overlap: Annotated[int, Field(ge=0)] = 80

    @model_validator(mode="after")
    def validate_lengths(self) -> "MarkdownChunkSettings":
        if not self.child_overlap < self.child_chars <= self.parent_chars:
            raise ValueError("切片长度须满足 child_overlap < child_chars <= parent_chars")
        return self


class WorkerSettings(ProcessSettings):
    model_config = SettingsConfigDict(env_prefix="XHZB_WORKER_")

    enabled: bool = False
    java_base_url: HttpUrl | None = None
    java_token: Token | None = None
    rag: RagSettings = Field(default_factory=RagSettings)
    mineru: MinerUSettings = Field(default_factory=MinerUSettings)
    chunking: MarkdownChunkSettings = Field(default_factory=MarkdownChunkSettings)
    concurrency: Annotated[int, Field(ge=1, le=4)] = 1
    poll_seconds: Annotated[float, Field(gt=0, le=30)] = 2
    budget_seconds: Annotated[float, Field(ge=5, le=900)] = 870

    @model_validator(mode="after")
    def validate_enabled(self) -> "WorkerSettings":
        if self.enabled:
            if self.java_base_url is None or self.java_token is None:
                raise ValueError("启用 Worker 需要固定 Java 地址和 Worker 专用机器凭据")
            if not BEARER_PATTERN.fullmatch(self.java_token.get_secret_value()):
                raise ValueError("Worker 机器凭据格式无效")
            fixed_base_url(self.java_base_url)
            if self.mineru.token is None:
                raise ValueError("启用 Worker 需要 MinerU 令牌")
            if self.rag.pipeline_version == LEGACY_KNOWLEDGE_PIPELINE:
                raise ValueError("Worker 须配置 MinerU 流水线版本，旧版任务由默认新流水线兼容")
        return self
