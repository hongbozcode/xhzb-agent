import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import httpx
from pydantic import SecretStr, ValidationError

from core.context import RequestContext, Scope
from core.errors import AppError, ErrorCode
from integrations.java.nursing_catalog import JavaNursingCatalog
from scenarios.customer_service.catalog import CatalogItem, ScheduledProject
from scenarios.customer_service.schemas import Resource


class JavaNursingCatalogTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.context = RequestContext(
            Scope.CHAT, "trace-123", datetime.now(timezone.utc) + timedelta(seconds=30),
            "2", SecretStr("catalog-user-token"), "run-123",
        )
        self.calls = []
        self.response = None

        def java(request):
            self.calls.append(request)
            if self.response is not None:
                return self.response
            record = {"id": "12", "name": "护理条目", "projects": []}
            listing = request.url.path.endswith("/list")
            body = {"rows": [record], "total": 1} if listing else {"data": record}
            return httpx.Response(200, json={"code": 200, **body})

        client = await self.enterAsyncContext(httpx.AsyncClient(
            base_url="https://java.invalid", transport=httpx.MockTransport(java), follow_redirects=False,
        ))
        self.catalog = JavaNursingCatalog(client, "Authorization")

    async def test_six_registered_reads_use_fixed_paths_and_user_context(self):
        for resource, path, field in (
            (Resource.PROJECT, "projects", "name"),
            (Resource.LEVEL, "levels", "name"),
            (Resource.PLAN, "plans", "planName"),
        ):
            result = await self.catalog.list(resource, self.context, name="护理", page=2)
            response = await self.catalog.detail(resource, 12, self.context)
            listing, detail = self.calls[-2:]
            self.assertEqual(listing.url.path, f"/ai/chat/catalog/{path}/list")
            self.assertEqual(dict(listing.url.params), {field: "护理", "pageNum": "2", "pageSize": "8"})
            self.assertEqual(detail.url.path, f"/ai/chat/catalog/{path}/12")
            self.assertEqual(result.rows, (CatalogItem(12, "护理条目"),))
            self.assertEqual(response.id, 12)
        for request in self.calls:
            self.assertEqual(request.headers["Authorization"], "Bearer catalog-user-token")
            self.assertEqual(request.headers["X-Run-Id"], "run-123")
            self.assertEqual(request.headers["X-Trace-Id"], "trace-123")
            self.assertEqual(request.url.host, "java.invalid")

    async def test_forbidden_and_expired_tokens_are_explicit_failures(self):
        for response in (httpx.Response(403), httpx.Response(200, json={"code": 401})):
            self.response = response
            with self.assertRaises(AppError) as denied:
                await self.catalog.list(Resource.PLAN, self.context)
            self.assertEqual(denied.exception.code, ErrorCode.CATALOG_ACCESS_DENIED)
        with self.assertRaises(AppError) as missing:
            await self.catalog.list(Resource.PLAN, replace(self.context, user_token=None))
        self.assertEqual(missing.exception.code, ErrorCode.CATALOG_ACCESS_DENIED)
        self.assertEqual(len(self.calls), 2)

    async def test_invalid_arguments_and_oversized_result(self):
        for args in ({"name": " "}, {"name": "x" * 65}, {"page": 0}, {"page_size": 11}):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                await self.catalog.list(Resource.PROJECT, self.context, **args)
        with self.assertRaises(ValidationError):
            await self.catalog.detail(Resource.PROJECT, -1, self.context)
        self.assertEqual(self.calls, [])
        self.response = httpx.Response(200, content=b"x" * 48_001)
        with self.assertRaises(AppError) as invalid:
            await self.catalog.list(Resource.PROJECT, self.context)
        self.assertEqual(invalid.exception.code, ErrorCode.CATALOG_UNAVAILABLE)

    async def test_detail_decodes_schedule_and_rejects_malformed_result(self):
        def response_for(project):
            return httpx.Response(200, json={
                "code": 200, "data": {"id": "12", "name": "护理条目", "projects": [project], "projectsTruncated": True},
            })

        self.response = response_for({"name": "巡视", "cycle": 0, "frequency": 2, "time": None})
        detail = await self.catalog.detail(Resource.PLAN, 12, self.context)
        self.assertEqual(detail.projects, (ScheduledProject("巡视", 0, 2),))
        self.assertTrue(detail.projects_truncated)
        self.response = response_for({"name": "巡视", "frequency": "2"})
        with self.assertRaises(AppError) as malformed:
            await self.catalog.detail(Resource.PLAN, 12, self.context)
        self.assertEqual(malformed.exception.code, ErrorCode.CATALOG_UNAVAILABLE)
