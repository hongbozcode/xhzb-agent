import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx
from pydantic import SecretStr, ValidationError

from test_contracts import fixture
from bootstrap import create_app, load_settings
from core.config import ApiSettings, ModelSettings, WorkerSettings
from core.errors import AppError, ErrorCode

CHAT_TOKEN = "synthetic-chat-machine-token-001-local"
ASSESSMENT_TOKEN = "synthetic-assessment-machine-token-002-local"


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        settings = ApiSettings(_env_file=None, chat_token=CHAT_TOKEN, assessment_token=ASSESSMENT_TOKEN)
        app = create_app(settings)
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )
        self.chat = fixture("chat")
        self.assessment = fixture("assessment")

    async def test_health_and_openapi(self):
        self.assertEqual((await self.client.get("/health/live")).json()["data"], {"status": "live"})
        self.assertEqual((await self.client.get("/health/ready")).status_code, 503)
        spec = (await self.client.get("/openapi.json")).json()
        responses = spec["paths"]["/v1/chat/runs"]["post"]["responses"]
        self.assertIn("text/event-stream", responses["200"]["content"])

    async def test_valid_requests_reach_their_own_unavailable_handler(self):
        for path, sample, token in (
            ("/v1/chat/runs", self.chat, CHAT_TOKEN),
            ("/v1/assessments/health", self.assessment, ASSESSMENT_TOKEN),
        ):
            with self.subTest(path=path):
                headers = {**sample["headers"], "Authorization": f"Bearer {token}"}
                response = await self.client.post(path, headers=headers, json=sample["request"])
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["traceId"], headers["X-Trace-Id"])
                self.assertEqual(response.json()["error"]["code"], "CAPABILITY_UNAVAILABLE")
        response = await self.client.post(
            "/v1/chat/runs",
            headers={**self.chat["headers"], "Authorization": f"Bearer {CHAT_TOKEN}"},
            json=self.chat["request"],
        )
        self.assertEqual(response.json(), self.chat["httpFailure"]["body"])

    async def test_identity_errors(self):
        for token, status, code in (
            (None, 401, "UNAUTHENTICATED"),
            ("wrong-token", 401, "UNAUTHENTICATED"),
            (ASSESSMENT_TOKEN, 403, "FORBIDDEN"),
        ):
            with self.subTest(code=code):
                headers = dict(self.chat["headers"])
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                response = await self.client.post("/v1/chat/runs", headers=headers, json=self.chat["request"])
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotEqual(response.json()["traceId"], headers["X-Trace-Id"])
        response = await self.client.post(
            "/v1/assessments/health",
            headers={**self.assessment["headers"], "Authorization": f"Bearer {CHAT_TOKEN}"},
            json=self.assessment["request"],
        )
        self.assertEqual(response.status_code, 403)
        response = await self.client.post(
            "/v1/chat/runs", headers={"Content-Type": "application/json"}, content=b"{"
        )
        self.assertEqual(response.status_code, 401)

    async def test_deadline_request_validation_and_log_redaction(self):
        headers = {**self.assessment["headers"], "Authorization": f"Bearer {ASSESSMENT_TOKEN}"}
        past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
        response = await self.client.post(
            "/v1/assessments/health",
            headers={**headers, "X-Deadline-At": past},
            json=self.assessment["request"],
        )
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json(), self.assessment["failure"]["body"])

        pii_marker = "synthetic-private-report-content"
        incoming = {**self.assessment["request"], "medicalReportText": pii_marker}
        del incoming["assessmentId"]
        with self.assertLogs("xhzb_agent.http", level="INFO") as logs:
            response = await self.client.post("/v1/assessments/health", headers=headers, json=incoming)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_ARGUMENT")
        self.assertIn("trace-assessment-001", logs.output[0])
        for secret in (pii_marker, ASSESSMENT_TOKEN):
            self.assertNotIn(secret, response.text)
            self.assertNotIn(secret, "\n".join(logs.output))
        response = await self.client.post(
            "/v1/assessments/health",
            headers={**headers, "X-User-Token": "synthetic-user-token"},
            json=self.assessment["request"],
        )
        self.assertEqual(response.status_code, 400)

    async def test_readiness_reflects_independently_configured_clients(self):
        settings = ApiSettings(
            _env_file=None,
            chat_token=CHAT_TOKEN,
            jev_model=ModelSettings(enabled=True, base_url="http://jev.invalid", name="jev", api_key="test"),
            chat_model=ModelSettings(
                enabled=True, base_url="http://mock.invalid", name="chat-test", api_key=SecretStr("test")
            ),
        )
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.get("/health/ready")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["modelClients"], ["chat"])
        self.assertEqual(response.json()["data"]["routes"]["customerService"], "available")


class SettingsTests(unittest.TestCase):
    def test_enabled_component_requires_credentials_and_fixed_address(self):
        with self.assertRaises(ValidationError):
            ModelSettings(enabled=True, base_url="https://model.invalid", name="chat")
        with self.assertRaises(ValidationError):
            ModelSettings(enabled=True, base_url="https://model.invalid/?key=hidden", name="chat", api_key="test")
        with self.assertRaises(ValidationError):
            ApiSettings(_env_file=None, chat_token=CHAT_TOKEN, assessment_token=CHAT_TOKEN)
        without_dotenv = {**WorkerSettings.model_config, "env_file": None}
        with (patch.dict("os.environ", {"XHZB_WORKER_ENABLED": "true"}, clear=True),
              patch.object(WorkerSettings, "model_config", without_dotenv)):
            with self.assertRaises(AppError) as failure:
                load_settings(WorkerSettings)
        self.assertEqual(failure.exception.code, ErrorCode.CONFIG_INVALID)
