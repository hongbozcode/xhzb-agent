"""编排能力评级、体检分析和结果合并。"""

from langgraph.graph import END, START, StateGraph

from models.openai_compatible import OpenAICompatibleModel
from scenarios.health_assessment.schemas import AssessmentResult
from scenarios.health_assessment.state import AssessmentRuntime, AssessmentState
from scenarios.health_assessment.workflows.ability import build_ability_node
from scenarios.health_assessment.workflows.medical_report import build_medical_node

PROMPT_VERSION = "health-assessment-v1"


def build_main_graph(model: OpenAICompatibleModel):
    return (
        StateGraph(AssessmentState, context_schema=AssessmentRuntime)
        .add_node("ability", build_ability_node(model))
        .add_node("medical", build_medical_node(model))
        .add_node("merge", _merge)
        .add_edge(START, "ability")
        .add_conditional_edges("ability", lambda state: END if "error" in state else "medical", [END, "medical"])
        .add_conditional_edges("medical", lambda state: END if "error" in state else "merge", [END, "merge"])
        .add_edge("merge", END)
        .compile(name=PROMPT_VERSION)
    )


def _merge(state: AssessmentState) -> AssessmentState:
    return {"result": AssessmentResult(ability=state["ability"], medical_report=state["medical"])}
