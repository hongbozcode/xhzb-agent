"""Java 护理项目、等级和计划的只读 HTTP 适配器。"""

import json
import math
from typing import Annotated

import httpx
from pydantic import BaseModel, Field, TypeAdapter

from core.context import RequestContext
from core.errors import AppError, ErrorCode
from scenarios.customer_service.catalog import (
    CATALOG_PAGE_SIZE, CatalogDetail, CatalogItem, CatalogPage, ScheduledProject,
)
from scenarios.customer_service.schemas import Name, Page, RecordId, Resource

MAX_RESPONSE_BYTES = 48_000
RESOURCE_PATHS = {Resource.PROJECT: "projects", Resource.LEVEL: "levels", Resource.PLAN: "plans"}
RECORD_ID = TypeAdapter(RecordId)


class _ListFilters(BaseModel):
    name: Name | None
    page: Page
    page_size: Annotated[int, Field(strict=True, ge=1, le=10)]


class JavaNursingCatalog:
    def __init__(self, client: httpx.AsyncClient, token_header: str) -> None:
        self._client = client
        self._token_header = token_header

    async def list(
        self, resource: Resource, context: RequestContext, *, name: str | None = None,
        page: int = 1, page_size: int = CATALOG_PAGE_SIZE,
    ) -> CatalogPage:
        filters = _ListFilters(name=name, page=page, page_size=page_size)
        params = {"pageNum": filters.page, "pageSize": filters.page_size}
        if filters.name is not None:
            params["planName" if resource == Resource.PLAN else "name"] = filters.name
        result = await self._get(resource, "list", context, params=params)
        if result is None:
            return CatalogPage((), 0)
        rows, total = result.get("rows"), result.get("total")
        if not isinstance(rows, list) or len(rows) > filters.page_size or type(total) is not int or total < 0:
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        return CatalogPage(tuple(_catalog_item(row, resource) for row in rows), total)

    async def detail(self, resource: Resource, record_id: int, context: RequestContext) -> CatalogDetail | None:
        identifier = RECORD_ID.validate_python(record_id)
        result = await self._get(resource, str(identifier), context)
        if result is None:
            return None
        raw = result.get("data")
        item = _catalog_item(raw, resource)
        if item.id != identifier:
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        if resource == Resource.LEVEL:
            return CatalogDetail(item.id, item.name, item.plan_id, description=_optional_text(raw.get("description")),
                                 fee=_amount(raw.get("fee")))
        if resource == Resource.PROJECT:
            return CatalogDetail(item.id, item.name, requirement=_optional_text(raw.get("requirement")),
                                 price=_amount(raw.get("price")))
        projects = raw.get("projects")
        truncated = raw.get("projectsTruncated", False)
        if not isinstance(projects, list) or len(projects) > 20 or type(truncated) is not bool:
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        return CatalogDetail(item.id, item.name, projects=tuple(_schedule(project) for project in projects),
                             projects_truncated=truncated)

    async def _get(
        self, resource: Resource, suffix: str, context: RequestContext,
        *, params: dict[str, str | int] | None = None,
    ) -> dict | None:
        path = RESOURCE_PATHS[resource]
        if context.user_token is None or context.run_id is None:
            raise AppError(ErrorCode.CATALOG_ACCESS_DENIED)
        remaining = context.remaining_seconds()
        if remaining <= 0:
            raise AppError(ErrorCode.TIMEOUT)
        # 令牌只发送到组合根配置的 Java 地址。目录与操作路径固定，身份来自当前运行。
        headers = {
            self._token_header: "Bearer " + context.user_token.get_secret_value(),
            "X-Run-Id": context.run_id, "X-Trace-Id": context.trace_id,
        }
        try:
            async with self._client.stream(
                "GET", f"/ai/chat/catalog/{path}/{suffix}", headers=headers, params=params,
                timeout=min(5, remaining),
            ) as response:
                if response.status_code in (401, 403):
                    raise AppError(ErrorCode.CATALOG_ACCESS_DENIED)
                if response.status_code == 404:
                    return None
                if response.status_code != 200:
                    raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
                    body.extend(chunk)
                result = json.loads(body)
        except (httpx.HTTPError, ValueError):
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE) from None
        if not isinstance(result, dict):
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        if result.get("code") in (401, 403):
            # 若依可能将权限错误包装在 HTTP 200 响应中。
            raise AppError(ErrorCode.CATALOG_ACCESS_DENIED)
        if result.get("code") != 200:
            raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
        return result


def _record_id(value: object) -> int:
    if not isinstance(value, str) or len(value) > 19 or not value.isascii() or not value.isdecimal():
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    identifier = int(value)
    if not 0 < identifier <= 2**63 - 1:
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    return identifier


def _name(raw: dict) -> str:
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    return name


def _catalog_item(raw: object, resource: Resource) -> CatalogItem:
    if not isinstance(raw, dict):
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    identifier = _record_id(raw.get("id"))
    plan_id = raw.get("planId") if resource == Resource.LEVEL else None
    return CatalogItem(identifier, _name(raw), _record_id(plan_id) if plan_id is not None else None)


def _schedule(raw: object) -> ScheduledProject:
    if not isinstance(raw, dict):
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    cycle, frequency = raw.get("cycle"), raw.get("frequency")
    if any(value is not None and type(value) is not int for value in (cycle, frequency)):
        raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
    return ScheduledProject(_name(raw), cycle, frequency, _optional_text(raw.get("time")))


def _optional_text(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise AppError(ErrorCode.CATALOG_UNAVAILABLE)


def _amount(value: object) -> int | float | None:
    if value is None or type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    raise AppError(ErrorCode.CATALOG_UNAVAILABLE)
