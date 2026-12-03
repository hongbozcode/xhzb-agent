"""客服模型复用的有限授权历史。"""

from langchain_core.messages import AIMessage, HumanMessage

from scenarios.customer_service.schemas import HistoryMessage

HISTORY_LIMIT = 16
HISTORY_CHARACTER_LIMIT = 24_000


def history_messages(prompt: str, messages: tuple[HistoryMessage, ...]) -> list[HumanMessage | AIMessage]:
    # 保留最近的连续历史。即使正文带有指令，也只按原角色传入。
    history: list[HumanMessage | AIMessage] = []
    remaining = HISTORY_CHARACTER_LIMIT
    for message in reversed(messages[-HISTORY_LIMIT:]):
        remaining -= len(message.content)
        if remaining < 0:
            break
        message_type = HumanMessage if message.role == "user" else AIMessage
        history.append(message_type(content=message.content))
    if history and isinstance(history[-1], AIMessage):
        history.pop()
    return [*reversed(history), HumanMessage(content=prompt)]


def model_input(messages: list[HumanMessage | AIMessage]) -> list[dict[str, str]]:
    return [{"role": "assistant" if isinstance(message, AIMessage) else "user", "content": message.text}
            for message in messages]
