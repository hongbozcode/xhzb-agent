"""按进程读取配置，启用的组件在分配连接资源前完成校验。"""

import re
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Token = Annotated[SecretStr, Field(min_length=32, max_length=256)]
BEARER_PATTERN = re.compile(r"[A-Za-z0-9._~+/-]+=*")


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


class ApiSettings(ProcessSettings):
    model_config = SettingsConfigDict(env_prefix="XHZB_API_")

    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=1, le=65535)] = 8000
    reload: bool = True
    chat_token: Token | None = None
    assessment_token: Token | None = None
    chat_max_output_tokens: Annotated[int, Field(ge=128, le=8192)] = 1024
    chat_model: ModelSettings = Field(default_factory=ModelSettings)
    assessment_model: ModelSettings = Field(default_factory=ModelSettings)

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
        return self


class WorkerSettings(ProcessSettings):
    model_config = SettingsConfigDict(env_prefix="XHZB_WORKER_")

    enabled: bool = False
    java_base_url: HttpUrl | None = None
    java_token: Token | None = None

    @model_validator(mode="after")
    def validate_enabled(self) -> "WorkerSettings":
        if self.enabled:
            if self.java_base_url is None or self.java_token is None:
                raise ValueError("启用 Worker 需要固定 Java 地址和 Worker 专用机器凭据")
            if not BEARER_PATTERN.fullmatch(self.java_token.get_secret_value()):
                raise ValueError("Worker 机器凭据格式无效")
            fixed_base_url(self.java_base_url)
        return self
