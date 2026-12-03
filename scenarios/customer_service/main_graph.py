"""一次构建主图，每轮独立执行，跨轮状态由 Java 保存。"""

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from core.context import RequestContext
from scenarios.customer_service.intent_identify import IntentIdentify
from scenarios.customer_service.schemas import ConversationState, Intent
from scenarios.customer_service.state import CustomerState


SIMPLE = "您好，我可以协助查询护理目录、养老服务资料和入住流程。您想了解什么？"
CLARIFY = "您想了解哪项养老服务？请补充具体的制度、护理等级或项目名称。"
HUMAN = "请通过机构前台联系值班客服。入住办理可咨询入住接待，护理安排可咨询护理部。"


def build_main_graph(jev, catalog_model, knowledge, nursing, chitchat):
    graph = StateGraph(CustomerState, context_schema=RequestContext)
    graph.add_node("route", IntentIdentify(jev, catalog_model).__call__)
    graph.add_node("knowledge", knowledge)
    graph.add_node("nursing", nursing)
    graph.add_node("chitchat", chitchat)
    graph.add_node("reply", _common_reply)
    graph.add_edge(START, "route")
    # 枚举映射到固定节点，不把模型输出解释成节点名或工具地址。
    graph.add_conditional_edges("route", lambda state: state["decision"].intent, {
        Intent.KNOWLEDGE: "knowledge", Intent.NURSING: "nursing", Intent.CHITCHAT: "chitchat",
        Intent.SIMPLE: "reply", Intent.CLARIFY: "reply", Intent.HUMAN: "reply",
    })
    for node in ("knowledge", "nursing", "chitchat", "reply"):
        graph.add_edge(node, END)
    return graph.compile()


def _common_reply(state: CustomerState) -> dict:
    decision = state["decision"]
    reply = {
        Intent.SIMPLE: SIMPLE,
        Intent.CLARIFY: decision.clarification or CLARIFY,
        Intent.HUMAN: HUMAN,
    }[decision.intent]
    get_stream_writer()(reply)
    return {"result": ConversationState(
        workflow=decision.intent, pending=reply if decision.intent == Intent.CLARIFY else None,
    )}
