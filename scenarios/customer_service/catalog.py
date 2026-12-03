"""护理子图使用的只读目录接口及记录。"""

from dataclasses import dataclass
from typing import Protocol

from core.context import RequestContext
from scenarios.customer_service.schemas import Resource

CATALOG_PAGE_SIZE = 8


@dataclass(frozen=True, slots=True)
class CatalogItem:
    id: int
    name: str
    plan_id: int | None = None


@dataclass(frozen=True, slots=True)
class CatalogPage:
    rows: tuple[CatalogItem, ...]
    total: int


@dataclass(frozen=True, slots=True)
class ScheduledProject:
    name: str
    cycle: int | None = None
    frequency: int | None = None
    time: str | None = None


@dataclass(frozen=True, slots=True)
class CatalogDetail(CatalogItem):
    description: str | None = None
    fee: int | float | None = None
    requirement: str | None = None
    price: int | float | None = None
    projects: tuple[ScheduledProject, ...] = ()
    projects_truncated: bool = False


class NursingCatalog(Protocol):
    async def list(
        self, resource: Resource, context: RequestContext, *, name: str | None = None,
        page: int = 1, page_size: int = CATALOG_PAGE_SIZE,
    ) -> CatalogPage: ...

    async def detail(self, resource: Resource, record_id: int, context: RequestContext) -> CatalogDetail | None: ...
