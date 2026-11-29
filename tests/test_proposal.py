import asyncio
from contextlib import contextmanager
from copy import deepcopy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import unittest

from anima_llm.contract import validate_request, validate_response
from anima_llm.llama_cpp import LlamaCpp
from anima_llm.proposal import ProposalService

INCIDENT = json.loads(Path(__file__).with_name("fixtures").joinpath("disk-pressure.json").read_text())
SOURCE = {
    "provider": "llama.cpp", "runtime_version": "test", "instance_id": "test",
    "host_environment": "test",
}
MODEL = {
    "model_name": "test", "weights_version": "test", "weights_sha256": "0" * 64,
    "quantization": "test", "context_window_tokens": 8192,
}


def proposal(schema, runbook_id, confidence, parameters):
    fields = schema["properties"]
    return {
        "diagnosis_id": fields["diagnosis_id"]["const"],
        "incident_id": fields["incident_id"]["const"],
        "root_cause_analysis": {"primary_cause": "Disk full"},
        "selected_remediation": {
            "action_type": "execute_runbook", "runbook_id": runbook_id,
            "runbook_parameters": parameters,
        },
        "rationale": "ENOSPC and 99 percent use indicate disk pressure.",
        "confidence": confidence,
    }


@contextmanager
def runtime(make_text, delay, *, build_info="test", weights="/tmp/test.gguf", context_window=8192):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({
                "build_info": build_info, "model_path": str(weights),
                "default_generation_settings": {"n_ctx": context_window},
            }).encode())

        def do_POST(self):
            requests.append(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = make_text(body["response_format"]["schema"])
            sleep(delay)
            self.send_response(200)
            self.end_headers()
            try:
                self.wfile.write(json.dumps({
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                }).encode())
            except BrokenPipeError:
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            worker.join()


class ProposalTests(unittest.TestCase):
    def test_no_action_needed_is_escalated_for_review(self):
        model_remediation = {
            "action_type": "no_action_needed", "runbook_id": None, "runbook_parameters": {},
        }

        def make_text(schema):
            response = proposal(schema, None, 0.99, {})
            response["selected_remediation"] = model_remediation
            return json.dumps(response)

        with TemporaryDirectory() as temp, runtime(make_text, 0) as (url, _):
            audit_dir = Path(temp)
            service = ProposalService(LlamaCpp(url, 0.25, "/tmp/test.gguf", "test", 8192), SOURCE, MODEL, audit_dir)
            result = asyncio.run(service.propose(INCIDENT))
            review = result["review"]
            audit = json.loads((audit_dir / f"{review['audit_record_id']}.json").read_text())

        self.assertEqual(result["response"]["selected_remediation"], {
            "action_type": "escalate_to_human", "runbook_id": None, "runbook_parameters": {},
        })
        self.assertIsNone(review["candidate"])
        self.assertIsNone(review["fallback_reason"])
        self.assertEqual(audit["parsed_response"]["selected_remediation"], model_remediation)
        self.assertFalse(audit["decision_adopted"])

    def test_runtime_identity_mismatch_stops_before_generation(self):
        with TemporaryDirectory() as temp, runtime(None, 0, build_info="unexpected") as (url, requests):
            audit_dir = Path(temp)
            service = ProposalService(LlamaCpp(url, 0.25, "/tmp/test.gguf", "test", 8192), SOURCE, MODEL, audit_dir)
            result = asyncio.run(service.propose(INCIDENT))
            review = result["review"]
            audit = json.loads((audit_dir / f"{review['audit_record_id']}.json").read_text())

        self.assertEqual(requests, ["/props"])
        self.assertEqual(result["response"]["selected_remediation"], {
            "action_type": "escalate_to_human", "runbook_id": None, "runbook_parameters": {},
        })
        self.assertIsNone(review["candidate"])
        self.assertEqual(review["fallback_reason"], "runtime_identity_mismatch")
        self.assertTrue(audit["fallback_triggered"])
        self.assertEqual(audit["fallback_reason"], "runtime_identity_mismatch")
        self.assertFalse(audit["decision_adopted"])

    def test_stage1_decisions(self):
        for reason, valid, runbook_id, confidence, parameters, risk, present in (
            (None, True, "inspect_disk", 0.99, {}, "safe", True),
            (None, True, "inspect_disk", 0.90, {}, "destructive", True),
            ("validation_failed", False, None, 0.99, {}, "safe", False),
            ("validation_failed", False, "unknown", 0.99, {}, "safe", False),
            ("validation_failed", False, "inspect_disk", 0.99, {"count": "2"}, "safe", False),
            ("validation_failed", False, "inspect_disk", True, {}, "safe", False),
            ("low_confidence", True, "inspect_disk", 0.69, {}, "safe", False),
            ("low_confidence", True, "inspect_disk", 0.89, {}, "destructive", False),
            ("timeout", False, "inspect_disk", 0.99, {}, "safe", False),
        ):
            with self.subTest(reason=reason, runbook=runbook_id, confidence=confidence, parameters=parameters):
                incident = deepcopy(INCIDENT)
                candidate = incident["runbook_candidates"][0]
                candidate["risk_level"] = risk
                candidate["parameters_schema"] = {
                    "type": "object", "properties": {"count": {"type": "integer"}},
                }

                def make_text(schema):
                    if runbook_id is None:
                        return "{not-json"
                    return json.dumps(proposal(schema, runbook_id, confidence, parameters))

                delay = 0.75 if reason == "timeout" else 0
                with TemporaryDirectory() as temp, runtime(make_text, delay) as (url, requests):
                    audit_dir = Path(temp)
                    service = ProposalService(LlamaCpp(url, 0.25, "/tmp/test.gguf", "test", 8192), SOURCE, MODEL, audit_dir)
                    review = asyncio.run(service.propose(incident))
                    self.assertEqual(requests, ["/props", "/v1/chat/completions"])
                    record_id = review["review"]["audit_record_id"]
                    records = list(audit_dir.iterdir())
                    self.assertEqual(records, [audit_dir / f"{record_id}.json"])
                    audit = json.loads(records[0].read_text())

                response = review["response"]
                validate_response(response, incident["incident_id"], validate_request(incident))
                self.assertEqual(response["selected_remediation"], {
                    "action_type": "escalate_to_human", "runbook_id": None, "runbook_parameters": {},
                })
                candidate_review = review["review"]["candidate"]
                self.assertEqual(candidate_review is not None, present)
                if present:
                    self.assertEqual(candidate_review["runbook_id"], runbook_id)
                self.assertEqual(review["review"]["fallback_reason"], reason)
                self.assertEqual(review["review"]["log_extracts"], incident["telemetry_summary"]["log_extracts"])
                self.assertEqual(audit["fallback_reason"], reason)
                self.assertEqual(audit["fallback_triggered"], reason is not None)
                self.assertFalse(audit["decision_adopted"])
                self.assertEqual(audit["validation_result"]["passed"], valid)
                self.assertEqual(audit["threshold_applied"], 0.90 if risk == "destructive" else 0.70)
                if reason != "timeout" and runbook_id is not None:
                    self.assertEqual(audit["parsed_response"]["selected_remediation"]["runbook_id"], runbook_id)
                if reason == "timeout":
                    self.assertEqual(audit["raw_response_text"], "")
                elif runbook_id is None:
                    self.assertEqual(audit["raw_response_text"], "{not-json")
                else:
                    self.assertEqual(json.loads(audit["raw_response_text"]), audit["parsed_response"])


if __name__ == "__main__":
    unittest.main()
