"""客服运行使用的输入、意图和会话状态。"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
RecordId = Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]
Page = Annotated[int, Field(strict=True, ge=1, le=100)]


class Intent(StrEnum):
    KNOWLEDGE = "knowledge"
    NURSING = "nursing"
    CHITCHAT = "chitchat"
    SIMPLE = "simple"
    CLARIFY = "clarify"
    HUMAN = "human"


class Resource(StrEnum):
    PLAN = "plan"
    LEVEL = "level"
    PROJECT = "project"


class CatalogAction(StrEnum):
    LIST = "list"
    DETAIL = "detail"
    COMPARE = "compare"


class CatalogSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource: Resource = Resource.PLAN
    action: CatalogAction = CatalogAction.LIST
    name: Name | None = None
    level_name: Name | None = None
    record_id: RecordId | None = None
    names: Annotated[list[Name], Field(max_length=3)] = Field(default_factory=list)
    ordinals: Annotated[list[Annotated[int, Field(strict=True, ge=1, le=10)]], Field(max_length=3)] = Field(default_factory=list)
    ordinal: Annotated[int, Field(strict=True, ge=1, le=10)] | None = None
    page: Page | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    catalog: CatalogSelection | None = None
    clarification: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None


class ConversationState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow: Intent
    chitchat_count: Annotated[int, Field(strict=True, ge=0, le=3)] = 0
    resource: Resource | None = None
    name: Name | None = None
    level_name: Name | None = None
    candidate_ids: Annotated[list[RecordId], Field(max_length=10)] = Field(default_factory=list)
    page: Page = 1
    pending: Annotated[str, StringConstraints(max_length=200)] | None = None

@dataclass(frozen=True, slots=True)
class HistoryMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class TurnInput:
    run_id: str
    prompt: str
    history: tuple[HistoryMessage, ...]
    previous_state: ConversationState | None = None
