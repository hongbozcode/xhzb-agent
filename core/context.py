"""调用链元数据与经过机器身份验证的请求上下文。"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated

from pydantic import Field, SecretStr

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
WireId = Annotated[str, Field(strict=True, pattern=ID_PATTERN)]


class Scope(StrEnum):
    CHAT = "chat"
    ASSESSMENT = "assessment"


@dataclass(frozen=True, slots=True)
class RequestContext:
    """由已认证的 Java 调用构造，凭据仅用于固定的 Java 业务授权路由。"""

    scope: Scope
    trace_id: str
    deadline_at: datetime
    actor_user_id: str
    user_token: SecretStr | None = field(default=None, repr=False)
    run_id: str | None = None

    def remaining_seconds(self) -> float:
        return (self.deadline_at - datetime.now(timezone.utc)).total_seconds()
