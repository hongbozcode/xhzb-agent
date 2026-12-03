"""能力评级节点及其专用提示词。"""

import json

from langgraph.runtime import Runtime

from core.errors import AppError
from models.openai_compatible import OpenAICompatibleModel
from scenarios.health_assessment.schemas import AbilityResult
from scenarios.health_assessment.state import AssessmentRuntime, AssessmentState


ABILITY_PROMPT_V1 = """按以下规则对四项能力等级（0–3）进行初步和最终评级。
初步评级：
- 能力完好：日常生活、精神状态、感知沟通均为 0，社会参与为 0 或 1。
- 轻度失能：日常生活为 0，且精神状态或感知沟通至少一项 ≥1，或社会参与为 2；
  或日常生活为 1，且其余三项至少一项为 0 或 1。
- 中度失能：日常生活为 1，且其余三项均为 2 或存在 3；
  或日常生活为 2，且其余三项有 1–2 项为 1 或 2。
- 重度失能：日常生活为 3，或四项均为 2，或日常生活为 2 且其余三项存在 3。
最终评级：
1. 有认知障碍、痴呆或精神疾病，提高一个等级。
2. 近 30 天跌倒、噎食、自杀尝试、走失任一项达到 2 次，提高一个等级。
3. 昏迷直接评为重度失能。重度失能为最高等级。
reason 只填写触发的调整规则，未调整时填空字符串。仅使用提供的结构化事实。
"""


def build_ability_node(model: OpenAICompatibleModel):
    async def rate_ability(state: AssessmentState, runtime: Runtime[AssessmentRuntime]) -> AssessmentState:
        # 只投影能力评估字段。体检文本与运行标识不进入第一阶段。
        assessment = state["request"]
        facts = {
            "ability": assessment.ability.model_dump(),
            "recent30Days": assessment.recent_30_days.model_dump(),
            "diseaseDiagnosis": assessment.disease_diagnosis.model_dump(),
            "clockDrawingIndicatesImpairment": assessment.clock_drawing_indicates_impairment,
        }
        try:
            result = await model.complete_structured(
                [{"role": "system", "content": ABILITY_PROMPT_V1},
                 {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}],
                AbilityResult,
                deadline_at=runtime.context.deadline_at,
            )
        except AppError as error:
            return {"error": error.code}
        return {"ability": result}

    return rate_ability
