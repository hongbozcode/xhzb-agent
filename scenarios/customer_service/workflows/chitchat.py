"""限制连续闲聊轮次，并引导回养老服务。"""

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from core.context import RequestContext
from models.openai_compatible import OpenAICompatibleModel
from scenarios.customer_service.message_history import model_input
from scenarios.customer_service.schemas import ConversationState, Intent
from scenarios.customer_service.state import CustomerState

MAX_CHITCHAT_COUNT = 3
REDIRECT = "我主要协助解答养老服务、入住流程和护理方案。您想了解哪一项？"
SYSTEM_PROMPT = """你是星海智伴养老客服。用中文友好回应普通闲聊，最多两句话。
不假装有个人经历、情感、实时信息或外部能力，不给医疗、法律或投资建议。
遇到实时问题或超出能力范围时直接说明。每次自然引导用户咨询养老、入住或护理服务。"""


def build_chitchat(model: OpenAICompatibleModel):
    async def chat(state: CustomerState, runtime: Runtime[RequestContext]) -> dict:
        previous = state.get("previous")
        count = previous.chitchat_count if previous and previous.workflow == Intent.CHITCHAT else 0
        emit = get_stream_writer()
        if count >= MAX_CHITCHAT_COUNT:
            emit(REDIRECT)
        else:
            async with model.stream_text(
                [{"role": "system", "content": SYSTEM_PROMPT}, *model_input(state["messages"])],
                deadline_at=runtime.context.deadline_at,
            ) as deltas:
                async for delta in deltas:
                    emit(delta)
        return {"result": ConversationState(workflow=Intent.CHITCHAT, chitchat_count=min(count + 1, MAX_CHITCHAT_COUNT))}

    graph = StateGraph(CustomerState, context_schema=RequestContext)
    graph.add_node("chat", chat)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile()
