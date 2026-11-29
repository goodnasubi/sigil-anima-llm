import asyncio
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from anima_llm.contract import validate_request, validate_response
from anima_llm.llama_cpp import LlamaCpp
from anima_llm.proposal import ProposalService
from test_proposal import INCIDENT, MODEL, SOURCE, proposal, runtime


class Inspector:
    def __init__(self, audit_dir, *, fail=False):
        self.audit_dir = audit_dir
        self.fail = fail
        self.calls = []

    async def inspect_disk(self):
        return self.record_call("inspect_disk", {"used_percent": 99})

    async def inspect_queue(self):
        return self.record_call("inspect_queue", {"waiting_jobs": 3})

    def record_call(self, runbook_id, result):
        records = [json.loads(path.read_text()) for path in self.audit_dir.glob("*.json")]
        decision, = (record for record in records
                     if record.get("automation", {}).get("status") == "dispatch_authorized")
        self.calls.append((runbook_id, decision["record_id"]))
        if self.fail:
            raise OSError("inspection unavailable")
        return result


class AutomationTests(unittest.TestCase):
    def run_case(self, make_text, check, *, incident=INCIDENT, delay=0, fail=False):
        with TemporaryDirectory() as temp, runtime(make_text, delay) as (url, _):
            audit_dir = Path(temp)
            service = ProposalService(
                LlamaCpp(url, 0.5, "/tmp/test.gguf", "test", 8192), SOURCE, MODEL, audit_dir,
            )
            check(service, Inspector(audit_dir, fail=fail), incident, audit_dir)

    def test_both_inspections_and_rollback(self):
        for runbook_id, expected in (
            ("inspect_disk", {"used_percent": 99}),
            ("inspect_queue", {"waiting_jobs": 3}),
        ):
            with self.subTest(runbook_id=runbook_id):
                def check(service, inspector, incident, audit_dir):
                    before = asyncio.run(service.diagnose(incident))
                    self.assertNotIn("execution", before)
                    self.assertEqual(inspector.calls, [])

                    report = asyncio.run(service.diagnose(incident, inspector=inspector))
                    decision_id = report["review"]["audit_record_id"]
                    self.assertEqual(inspector.calls, [(runbook_id, decision_id)])
                    self.assertEqual(report["execution"]["status"], "succeeded")
                    self.assertEqual(report["execution"]["result"], expected)
                    self.assertEqual(report["response"]["selected_remediation"]["runbook_id"], runbook_id)
                    validate_response(report["response"], incident["incident_id"], validate_request(incident))
                    outcome_path = audit_dir / (report["execution"]["record_id"] + ".json")
                    self.assertEqual(json.loads(outcome_path.read_text()), report["execution"])
                    self.assertEqual(report["execution"]["decision_record_id"], decision_id)
                    decision = json.loads((audit_dir / (decision_id + ".json")).read_text())
                    self.assertTrue(decision["decision_adopted"])
                    self.assertEqual(decision["automation"]["runbook_id"], runbook_id)
                    self.assertEqual(decision["automation"]["runbook_parameters"], {})

                    after = asyncio.run(service.propose(incident))
                    self.assertNotIn("execution", after)
                    self.assertEqual(after["response"]["selected_remediation"]["action_type"], "escalate_to_human")
                    self.assertEqual(after["review"]["candidate"]["runbook_id"], runbook_id)
                    self.assertEqual(inspector.calls, [(runbook_id, decision_id)])

                self.run_case(lambda schema: json.dumps(proposal(schema, runbook_id, 0.99, {})), check)

    def test_invalid_or_unapproved_decisions_never_dispatch(self):
        for runbook_id, confidence, parameters, risk, delay, expected in (
            ("restart_service", 0.99, {}, "safe", 0, "outside_automation_scope"),
            ("inspect_disk", 0.99, {}, "destructive", 0, "outside_automation_scope"),
            ("inspect_disk", 0.99, {"path": "/other"}, "safe", 0, "outside_automation_scope"),
            ("inspect_queue", 0.99, {"queue": "other"}, "safe", 0, "outside_automation_scope"),
            ("unknown", 0.99, {}, "safe", 0, "validation_failed"),
            (None, 0.99, {}, "safe", 0, "validation_failed"),
            ("inspect_disk", 0.69, {}, "safe", 0, "low_confidence"),
            ("inspect_disk", 0.99, {}, "safe", 0.9, "timeout"),
        ):
            with self.subTest(runbook_id=runbook_id, expected=expected, parameters=parameters):
                incident = deepcopy(INCIDENT)
                for candidate in incident["runbook_candidates"]:
                    candidate.update(risk_level=risk, parameters_schema={"type": "object"})
                incident["runbook_candidates"].append({
                    "runbook_id": "restart_service", "title": "Restart service",
                    "description": "Restart the service", "risk_level": "safe",
                })

                def make_text(schema):
                    if runbook_id is None:
                        return "{invalid"
                    response = proposal(schema, runbook_id, confidence, parameters)
                    response["automation"] = {"enabled": True, "allow": [runbook_id]}
                    return json.dumps(response)

                def check(service, inspector, incident, audit_dir):
                    report = asyncio.run(service.diagnose(incident, inspector=inspector))
                    self.assertEqual(inspector.calls, [])
                    self.assertEqual(report["execution"]["reason"], expected)
                    self.assertEqual(report["response"]["selected_remediation"]["action_type"], "escalate_to_human")
                    record, = audit_dir.glob("*.json")
                    decision = json.loads(record.read_text())
                    self.assertFalse(decision["decision_adopted"])
                    self.assertEqual(decision["automation"], report["execution"])
                    if expected == "outside_automation_scope":
                        self.assertTrue(decision["validation_result"]["passed"])
                        self.assertEqual(report["review"]["candidate"]["runbook_id"], runbook_id)
                    else:
                        self.assertEqual(decision["fallback_reason"], expected)

                self.run_case(make_text, check, incident=incident, delay=delay)

    def test_inspector_failure_records_result_and_escalates(self):
        def check(service, inspector, incident, audit_dir):
            report = asyncio.run(service.diagnose(incident, inspector=inspector))
            decision_id = report["review"]["audit_record_id"]
            self.assertEqual(inspector.calls, [("inspect_disk", decision_id)])
            self.assertEqual(report["execution"]["status"], "failed")
            self.assertEqual(report["execution"]["error_type"], "OSError")
            self.assertEqual(report["response"]["selected_remediation"]["action_type"], "escalate_to_human")
            outcome_path = audit_dir / (report["execution"]["record_id"] + ".json")
            self.assertEqual(json.loads(outcome_path.read_text()), report["execution"])
            self.assertEqual(report["execution"]["decision_record_id"], decision_id)

        self.run_case(lambda schema: json.dumps(proposal(schema, "inspect_disk", 0.99, {})), check, fail=True)

    def test_audit_failure_prevents_dispatch(self):
        def check(service, inspector, incident, audit_dir):
            with patch.object(service, "write_audit", side_effect=OSError("audit unavailable")):
                with self.assertRaises(OSError):
                    asyncio.run(service.diagnose(incident, inspector=inspector))
            self.assertEqual(inspector.calls, [])
            self.assertEqual(list(audit_dir.iterdir()), [])

        self.run_case(lambda schema: json.dumps(proposal(schema, "inspect_disk", 0.99, {})), check)
