import json
import unittest
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from transport.http.chat_events import BrowserChatEvent, PythonChatEvent
from transport.http.contracts import (
    ChatRunRequest,
    ErrorResponse,
    HealthAssessmentRequest,
    HealthAssessmentResult,
    SuccessResponse,
)
from transport.http.worker_contracts import (
    ClaimedJob,
    ClaimRequest,
    FinishRequest,
    HeartbeatRequest,
    HeartbeatResult,
    JobAttempt,
    JobState,
)


def fixture(name):
    path = Path(__file__).resolve().parents[1] / "contracts" / "v1" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


class ContractTests(unittest.TestCase):
    def test_chat_requests_and_id_representation(self):
        original = fixture("chat")["request"]
        request = ChatRunRequest.model_validate(original)
        self.assertEqual(request.chat_id, "9007199254740994")
        self.assertEqual(request.model_dump(mode="json", exclude_none=True), original)
        for invalid in ({**original, "chatId": int(request.chat_id)}, {**original, "schemaVersion": "1"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ChatRunRequest.model_validate(invalid)
        without_run_id = {key: value for key, value in original.items() if key != "runId"}
        with self.assertRaises(ValidationError):
            ChatRunRequest.model_validate(without_run_id)

    def test_sse_producers_terminators_and_unknown_event(self):
        chat = fixture("chat")
        python_event = TypeAdapter(PythonChatEvent)
        browser_event = TypeAdapter(BrowserChatEvent)
        accepted = browser_event.validate_python(chat["browserAccepted"])
        java_done = browser_event.validate_python(chat["browserDone"])
        for key in ("pythonEvents", "pythonFailedEvents"):
            events = [python_event.validate_python(raw) for raw in chat[key]]
            self.assertEqual([event.type for event in events].count("done"), 1)
            self.assertEqual(events[-1].type, "done")
            self.assertEqual({event.run_id for event in events}, {accepted.run_id})
            self.assertNotEqual(events[-1].event_id, java_done.event_id)
        delta = python_event.validate_python(chat["pythonEvents"][0])
        self.assertIn("event: text_delta\n", delta.to_sse())
        self.assertIn("您好", delta.to_sse())
        self.assertTrue(delta.to_sse().endswith("\n\n"))
        for invalid in (chat["browserAccepted"], {**chat["pythonEvents"][0], "type": "unknown"}):
            with self.subTest(event=invalid["type"]), self.assertRaises(ValidationError):
                python_event.validate_python(invalid)

    def test_existing_workflow_state_keeps_nested_wire_names(self):
        state = {"workflow": "nursing", "chitchat_count": 0, "resource": "plan", "name": "基础护理",
                 "candidate_ids": [9_007_199_254_740_994], "page": 2}
        request = ChatRunRequest.model_validate({**fixture("chat")["request"], "previousState": state})
        self.assertEqual(request.model_dump(mode="json", exclude_none=True)["previousState"], state)
        done = fixture("chat")["pythonEvents"][-1]
        emitted = TypeAdapter(PythonChatEvent).validate_python({
            **done, "data": {"status": "completed", "workflowState": state},
        })
        self.assertEqual(emitted.model_dump(mode="json", exclude_none=True)["data"]["workflowState"], state)


    def test_assessment_result_matches_java_fields_and_rejects_invalid_scores(self):
        assessment = fixture("assessment")
        request = HealthAssessmentRequest.model_validate(assessment["request"])
        result = SuccessResponse[HealthAssessmentResult].model_validate(assessment["success"])
        self.assertEqual(request.input_revision, result.data.input_revision)
        self.assertEqual(result.model_dump(mode="json"), assessment["success"])
        report = assessment["success"]["data"]["medicalReport"]
        report["systemScore"]["breathingSystem"] = 101
        with self.assertRaises(ValidationError):
            SuccessResponse[HealthAssessmentResult].model_validate(assessment["success"])
        invalid_request = {**assessment["request"], "medicalReportText": " ", "userToken": "synthetic"}
        with self.assertRaises(ValidationError):
            HealthAssessmentRequest.model_validate(invalid_request)
        ErrorResponse.model_validate(assessment["failure"]["body"])

    def test_worker_claim_lease_finish_and_receipt_samples(self):
        worker = fixture("worker")
        ClaimRequest.model_validate(worker["claimRequest"])
        for key in ("claimBuild", "claimCleanup", "claimEmpty"):
            claim = SuccessResponse[ClaimedJob | None].model_validate(worker[key])
            self.assertEqual(claim.model_dump(mode="json"), worker[key])
        HeartbeatRequest.model_validate(worker["heartbeatRequest"])
        SuccessResponse[HeartbeatResult].model_validate(worker["heartbeatResult"])
        JobAttempt.model_validate(worker["sourceQuery"])
        JobAttempt.model_validate(worker["statusQuery"])
        for key in ("finishBuilt", "finishCleaned", "finishFailed"):
            TypeAdapter(FinishRequest).validate_python(worker[key])
        for key in ("finishResponse", "statusResponse"):
            SuccessResponse[JobState].model_validate(worker[key])
        ErrorResponse.model_validate(worker["staleAttempt"]["body"])
        with self.assertRaises(ValidationError):
            TypeAdapter(FinishRequest).validate_python({"schemaVersion": 1, "result": "built"})
