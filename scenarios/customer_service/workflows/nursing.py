"""护理目录筛选、序号承接与已授权详情。"""

import re
from collections.abc import Sequence

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from scenarios.customer_service.catalog import CATALOG_PAGE_SIZE, CatalogDetail, CatalogItem, NursingCatalog
from scenarios.customer_service.schemas import CatalogAction, ConversationState, Intent, Resource
from scenarios.customer_service.state import CustomerState

RESOURCE_LABEL = {Resource.PLAN: "护理计划", Resource.LEVEL: "护理等级", Resource.PROJECT: "护理项目"}


def resolve_selection(state: CustomerState) -> dict:
    selection = state["decision"].catalog
    previous = state.get("previous")
    if previous is None or previous.workflow != Intent.NURSING or previous.resource != selection.resource:
        previous = None
    ordinals = selection.ordinals or ([selection.ordinal] if selection.ordinal is not None else [])
    candidates = previous.candidate_ids if previous else []
    ids = [selection.record_id] if selection.record_id is not None else []
    if ordinals:
        ids = [candidates[ordinal - 1] for ordinal in ordinals] if max(ordinals) <= len(candidates) else []
    return {"resolved": {
        "selection": selection, "previous": previous, "ids": list(dict.fromkeys(ids)), "ordinals": ordinals,
    }}


class NursingState(CustomerState, total=False):
    resolved: dict


def build_nursing(catalog: NursingCatalog | None):
    async def lookup(state: NursingState, runtime: Runtime[RequestContext]) -> dict:
        if catalog is None:
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        resolved = state["resolved"]
        selection, previous = resolved["selection"], resolved["previous"]
        resource = selection.resource
        result = ConversationState(workflow=Intent.NURSING, resource=resource)
        context = runtime.context
        label = RESOURCE_LABEL[resource]

        if selection.action in (CatalogAction.DETAIL, CatalogAction.COMPARE):
            result = previous.model_copy() if previous else result
            ids = resolved["ids"]
            names = selection.names or ([selection.name] if selection.name else [])
            if resolved["ordinals"] and not ids:
                return reply("这个序号未出现在上一轮列表中，请重新选择。", result)
            if not ids and names:
                for name in names:
                    matching = await catalog.list(resource, context, name=name, page_size=4)
                    rows = matching.rows
                    exact = tuple(row for row in rows if row.name == name)
                    if len(exact) == 1:
                        rows = exact
                    elif matching.total > 1:
                        result.candidate_ids = [row.id for row in rows]
                        return reply(numbered(rows) + "\n请告诉我想查看哪一个。", result)
                    if rows:
                        ids.append(rows[0].id)
                    else:
                        return reply(f"没有找到与「{markdown_value(name)}」匹配的{label}，请检查名称。", result)
            if not ids and selection.action == CatalogAction.COMPARE and previous:
                ids = previous.candidate_ids[:3]
            if not ids:
                result.pending = f"请提供{label}名称，或选择列表中的序号。"
                return reply(result.pending, result)
            # 保存的候选只负责定位。每条记录使用当前用户令牌和当前活动运行重新查询 Java。
            details = [await catalog.detail(resource, item, context)
                       for item in dict.fromkeys(ids)]
            text = [describe(resource, record) for record in details if record is not None]
            if any(record is None for record in details):
                text.append("部分所选条目当前已不可用。" if text else "所选条目当前已不可用。")
            return reply("\n\n".join(text), result)

        # 翻页继承原筛选。用户给出新名称或等级时从第一页开始。
        paging = selection.page is not None and previous is not None
        result.name = selection.name or (previous.name if paging else None)
        result.level_name = selection.level_name or (previous.level_name if paging else None)
        result.page = selection.page or 1
        if resource == Resource.PLAN and result.level_name:
            levels = await catalog.list(Resource.LEVEL, context, name=result.level_name)
            rows = levels.rows
            exact = [row for row in rows if row.name == result.level_name]
            level = exact[0] if len(exact) == 1 else rows[0] if len(rows) == 1 and levels.total == 1 else None
            if level is None:
                result.pending = "请提供一个明确的护理等级名称。"
                choices = "、".join(markdown_value(row.name) for row in rows)
                return reply(f"匹配到的护理等级有 {choices}。{result.pending}" if choices else
                             f"没有找到该护理等级。{result.pending}", result)
            plan = await catalog.detail(Resource.PLAN, level.plan_id, context) if level.plan_id is not None else None
            rows = (plan,) if plan and (result.name is None or result.name in plan.name) else ()
            total = len(rows)
        else:
            found = await catalog.list(resource, context, name=result.name, page=result.page)
            rows, total = found.rows, found.total
        result.candidate_ids = [row.id for row in rows]
        if not rows:
            return reply(f"当前筛选下没有可查看的{label}。您可以调整名称或护理等级。", result)
        more = "\n还有更多匹配项，可以说「下一页」。" if total > result.page * CATALOG_PAGE_SIZE and result.page < 100 else ""
        return reply(f"找到以下{label}\n{numbered(rows)}\n可以告诉我想查看哪个序号。{more}", result)

    graph = StateGraph(NursingState, context_schema=RequestContext)
    graph.add_node("resolve", resolve_selection)
    graph.add_node("lookup", lookup)
    graph.add_edge(START, "resolve")
    graph.add_edge("resolve", "lookup")
    graph.add_edge("lookup", END)
    return graph.compile()


def reply(text: str, result: ConversationState) -> dict:
    get_stream_writer()(text)
    return {"result": result}


def markdown_value(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>()#|!~])", r"\\\1", value)


def numbered(rows: Sequence[CatalogItem]) -> str:
    return "\n".join(f"{index}. {markdown_value(row.name)}" for index, row in enumerate(rows, start=1))


def describe(resource: Resource, record: CatalogDetail) -> str:
    title = markdown_value(record.name)
    if resource == Resource.LEVEL:
        details = [markdown_value(record.description or "")]
        if record.fee is not None:
            details.append(f"费用：{record.fee}")
    elif resource == Resource.PROJECT:
        details = [markdown_value(record.requirement or "")]
        if record.price is not None:
            details.append(f"价格：{record.price}")
    else:
        details = []
        cycle_units = {0: "天", 1: "周", 2: "月"}
        for item in record.projects:
            unit = cycle_units.get(item.cycle)
            frequency_text = f"每{unit} {item.frequency} 次" if item.frequency is not None and unit else "频次未登记"
            time = markdown_value(item.time or "未登记")
            details.append(f"- {markdown_value(item.name)}：{frequency_text}，执行时段：{time}")
        if not details:
            details = ["当前没有可用的护理项目安排。"]
        elif record.projects_truncated:
            details.append("这里只展示前 20 项，完整安排请联系护理部。")
    return "\n".join([f"**{title}**", *(detail for detail in details if detail)])
