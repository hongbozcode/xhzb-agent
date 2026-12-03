import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import httpx

from bootstrap import create_app
from core.config import ApiSettings, ModelSettings
from models.openai_compatible import open_model
from test_contracts import fixture
from test_http import ASSESSMENT_TOKEN


class HealthAssessmentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.sample = fixture("assessment")
        self.answers = [self.sample["success"]["data"][key] for key in ("ability", "medicalReport")]
        self.calls = []
        self.delay = {}
        settings = ApiSettings(
            _env_file=None,
            assessment_token=ASSESSMENT_TOKEN,
            assessment_model=ModelSettings(
                enabled=True, base_url="http://mock.invalid", name="assessment-test", api_key="test",
            ),
        )
        with patch("bootstrap.open_model", side_effect=lambda config: open_model(
            config, transport=httpx.MockTransport(self.upstream)
        )):
            app = create_app(settings)
            await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        )

    async def upstream(self, request):
        index = len(self.calls)
        self.calls.append(json.loads(request.content))
        if index in self.delay:
            await asyncio.sleep(self.delay[index])
        value = self.answers[index]
        if isinstance(value, int):
            return httpx.Response(value, json={"error": {"message": "upstream details"}})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(value)}, "finish_reason": "stop"}],
        })

    async def assess(self, *, deadline=None):
        headers = {**self.sample["headers"], "Authorization": f"Bearer {ASSESSMENT_TOKEN}"}
        if deadline:
            headers["X-Deadline-At"] = deadline.isoformat()
        return await self.client.post("/v1/assessments/health", headers=headers, json=self.sample["request"])

    async def test_order_projection_and_compatible_result(self):
        self.assertEqual((await self.client.get("/health/ready")).json()["data"]["routes"]["healthAssessment"],
                         "available")
        response = await self.assess()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.sample["success"])
        first, second = self.calls
        self.assertEqual([first["model"], second["model"]], ["assessment-test", "assessment-test"])
        facts = json.loads(first["messages"][-1]["content"])
        fact_fields = ("ability", "recent30Days", "diseaseDiagnosis", "clockDrawingIndicatesImpairment")
        self.assertEqual(facts, {field: self.sample["request"][field] for field in fact_fields})
        self.assertEqual(second["messages"][-1]["content"], self.sample["request"]["medicalReportText"])
        self.assertNotIn(self.sample["request"]["assessmentId"], json.dumps(self.calls))

    async def test_invalid_ability_stops_graph(self):
        self.answers[0]["preLevel"] = "错误等级"
        response = await self.assess()
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "ASSESSMENT_ABILITY_INVALID_RESULT")
        self.assertEqual(len(self.calls), 1)

    async def test_second_stage_model_error(self):
        self.answers[1] = 503
        response = await self.assess()
        self.assertEqual(response.json()["error"]["code"], "ASSESSMENT_MEDICAL_UNAVAILABLE")
        self.assertNotIn("data", response.json())
        self.assertNotIn("upstream details", response.text)

    async def test_second_stage_rejects_invalid_output(self):
        valid = self.answers[1]
        examples = [
            {**valid, "riskLevel": "无效"},
            {key: value for key, value in valid.items() if key != "summarize"},
            {**valid, "healthScore": 100.01},
            {**valid, "healthScore": float("inf")},
            {**valid, "systemScore": {**valid["systemScore"], "breathingSystem": -1}},
        ]
        for invalid in examples:
            self.calls.clear()
            self.answers[1] = invalid
            response = await self.assess()
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["error"]["code"], "ASSESSMENT_MEDICAL_INVALID_RESULT")

    async def test_insufficient_evidence(self):
        self.answers[1] = {"insufficientEvidence": True}
        response = await self.assess()
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE")
        self.calls.clear()
        self.sample["request"]["medicalReportText"] = "体检报告封面"
        response = await self.assess()
        self.assertEqual(response.json()["error"]["code"], "ASSESSMENT_MEDICAL_INSUFFICIENT_EVIDENCE")
        self.assertEqual(len(self.calls), 1)

    async def test_both_stages_share_the_total_budget(self):
        for index, stage in ((0, "ABILITY"), (1, "MEDICAL")):
            with self.subTest(stage=stage):
                self.calls.clear()
                self.delay = {index: 10}
                response = await self.assess(deadline=datetime.now(timezone.utc) + timedelta(seconds=2))
                self.assertEqual(response.status_code, 504)
                self.assertEqual(response.json()["error"]["code"], f"ASSESSMENT_{stage}_TIMEOUT")
                self.assertEqual(len(self.calls), index + 1)
