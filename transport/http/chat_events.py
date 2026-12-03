"""Python 内部流与 Java 浏览器流的 v1 事件模型。"""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from core.context import WireId
from transport.http.contracts import (
    ChatWorkflowState,
    ErrorDetail,
    RunStatus,
    SchemaVersion,
    Text,
    WireModel,
)


class ChatEvent(WireModel):
    schema_version: SchemaVersion
    event_id: WireId
    run_id: WireId
    type: str

    def to_sse(self) -> str:
        """SSE 帧的 event 与 JSON type 一致，id 取独立事件标识。"""
        data = self.model_dump_json(exclude_none=True)
        return f"id: {self.event_id}\nevent: {self.type}\ndata: {data}\n\n"


class AcceptedData(WireModel):
    chat_id: WireId
    request_id: WireId


class AcceptedEvent(ChatEvent):
    """Java 持久化会话和运行后才发出 accepted。"""

    type: Literal["accepted"]
    data: AcceptedData


class TextDeltaData(WireModel):
    text: Annotated[str, Field(min_length=1)]


class TextDeltaEvent(ChatEvent):
    type: Literal["text_delta"]
    data: TextDeltaData


class ToolStartedData(WireModel):
    tool_name: WireId
    call_id: WireId
    status: Literal["running"]


class ToolStartedEvent(ChatEvent):
    type: Literal["tool_started"]
    data: ToolStartedData


class ToolFinishedData(WireModel):
    tool_name: WireId
    call_id: WireId
    status: Literal["completed", "failed"]
    error_code: WireId | None = None

    @model_validator(mode="after")
    def validate_error_code(self) -> "ToolFinishedData":
        if (self.status == "failed") != (self.error_code is not None):
            raise ValueError("工具失败时必须提供 errorCode")
        return self


class ToolFinishedEvent(ChatEvent):
    type: Literal["tool_finished"]
    data: ToolFinishedData


class CitationData(WireModel):
    citation_id: WireId
    knowledge_id: WireId
    title: Text
    source_version: WireId
    build_id: WireId
    page: Annotated[int, Field(ge=1)]
    excerpt: Annotated[Text, Field(max_length=500)]


class CitationEvent(ChatEvent):
    type: Literal["citation"]
    data: CitationData


class InternalCitationData(CitationData):
    """Java 复核片段定位和运行绑定的收据并剥离内部字段。"""

    title: Annotated[str, Field(min_length=1, max_length=255)]
    chunk_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    receipt: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class InternalCitationEvent(ChatEvent):
    type: Literal["citation"]
    data: InternalCitationData


class ErrorEvent(ChatEvent):
    type: Literal["error"]
    data: ErrorDetail


class DoneData(WireModel):
    status: RunStatus


class InternalDoneData(DoneData):
    workflow_state: ChatWorkflowState | None = None


class InternalDoneEvent(ChatEvent):
    type: Literal["done"]
    data: InternalDoneData


class DoneEvent(ChatEvent):
    """Python done 结束生成，Java 提交最终状态后另发浏览器 done。"""

    type: Literal["done"]
    data: DoneData


PythonChatEvent = Annotated[
    TextDeltaEvent | ToolStartedEvent | ToolFinishedEvent | InternalCitationEvent | ErrorEvent | InternalDoneEvent,
    Field(discriminator="type"),
]
BrowserChatEvent = Annotated[
    AcceptedEvent | TextDeltaEvent | ToolStartedEvent | ToolFinishedEvent | CitationEvent | ErrorEvent | DoneEvent,
    Field(discriminator="type"),
]
