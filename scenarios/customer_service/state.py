"""主图和子图共享的单轮输入与输出。"""

from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage

from scenarios.customer_service.schemas import ConversationState, Decision


class CustomerState(TypedDict, total=False):
    messages: list[HumanMessage | AIMessage]
    previous: ConversationState | None
    decision: Decision
    result: ConversationState
