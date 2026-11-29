"""Exercise the unchanged callers across the stage-3 backend switches."""

import asyncio
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import httpx

from anima_llm.__main__ import main
from anima_llm.classification import ClassificationError, ClassificationService, SelfHosted, TypeSafe
from anima_llm.contract import validate_request, validate_response
from anima_llm.native import RUNTIME_VERSION, NativeRuntime
from anima_llm.systemone import handler_for
from test_proposal import INCIDENT, MODEL, SOURCE, proposal, runtime

QUESTIONS = {
    "binary": {"type": "noul", "description": "Disk near capacity?"},
    "select": {"type": "choice", "criteria": {"disk": "Disk", "cpu": "CPU"}},
    "severity": {"type": "score", "scale": {"min": 1, "max": 3}},
}
ANSWERS = {
    "binary": {"probabilities": {"yes": 0.9, "no": 0.1}, "confidence": 0.8},
    "select": {"probabilities": {"disk": 0.7, "cpu": 0.3}, "confidence": 0.6},
    "severity": {"probabilities": {"1": 0.25, "2": 0.25, "3": 0.5}, "confidence": 0.7},
}


@contextmanager
def worker_output(completions, delay=0):
    real_spawn = asyncio.create_subprocess_exec
    program = (
        "import json, sys, time; prompts = json.load(sys.stdin); "
        f"time.sleep({delay!r}); result = {completions!r}; "
        "responses = [json.dumps(dict(json.loads(item), "
        "diagnosis_id=prompt[2]['properties']['diagnosis_id']['const'])) "
        "if isinstance(prompt, list) and item.startswith('{\"diagnosis_id\"') else item "
        "for prompt, item in zip(prompts, result)]; print(json.dumps(responses))"
    )

    async def start(executable, module_switch, module, *args, **options):
        assert module_switch == "-m" and module == "anima_llm.native_worker"
        return await real_spawn(executable, "-c", program, **options)

    with patch("asyncio.create_subprocess_exec", side_effect=start):
        yield


class ClassificationContractTests(unittest.TestCase):
    def test_switch_and_rollback_with_the_same_http_caller(self):
        answers = {**ANSWERS, "severity": {**ANSWERS["severity"], "score": 2.25}}
        upstream_calls = []

        def upstream(request):
            body = json.loads(request.content)
            upstream_calls.append(body)
            self.assertEqual(request.headers["Authorization"], "Bearer upstream-token")
            self.assertEqual(body["model"], "jev-1.13.0")
            self.assertEqual(request.url.path, "/v1/systemone")
            if body["state"] == "failure":
                return httpx.Response(500)
            self.assertEqual(body["questions"]["0"]["instructions"], QUESTIONS["binary"]["description"])
            self.assertEqual(body["questions"]["2"]["criteria"], ["Rating 1", "Rating 2", "Rating 3"])
            payload = {
                "0": {"noul": 0.9}, "confidence_0": {"noul": 0.8},
                "1": answers["select"],
                "2": {"probabilities": {"0": 0.25, "1": 0.25, "2": 0.5}, "confidence": 0.7},
            }
            return httpx.Response(200, json={"model": "jev-1.13.0", "answers": payload})

        temporary = TypeSafe("upstream-token", httpx.MockTransport(upstream))
        selfhost = SelfHosted(NativeRuntime("test.gguf", 4096, 1), "anima-cls-v1")
        request = {"state": "Disk near capacity", "questions": QUESTIONS}
        for backend in (temporary, selfhost, temporary):
            with self.subTest(backend=backend.model):
                service = ClassificationService(backend, timeout=1)
                with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(service, "local-token")) as server:
                    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                    thread.start()
                    url = f"http://127.0.0.1:{server.server_port}/v1/systemone"

                    def call(payload, token="local-token"):
                        message = Request(url, json.dumps(payload).encode(), {
                            "Authorization": f"Bearer {token}", "Content-Type": "application/json",
                        })
                        try:
                            response = urlopen(message, timeout=3)
                        except HTTPError as error:
                            response = error
                        with response:
                            return response.status, json.load(response)

                    try:
                        with worker_output([json.dumps(answer) for answer in ANSWERS.values()]):
                            for identifier in (None, "anima-systemone", "jev-1.13.0", "anima-cls-v1"):
                                payload = request if identifier is None else {**request, "model": identifier}
                                status, response = call(payload)
                                self.assertEqual(status, 200)
                                self.assertEqual(response["model"], backend.model)
                                binary = response["answers"]["binary"]["probabilities"]
                                binary["no"] = round(binary["no"], 12)
                                self.assertEqual(response["answers"], answers)
                        for payload, expected, code in (
                            ({**request, "questions": []}, 422, "invalid_schema"),
                            ({**request, "state": ""}, 400, "invalid_parameter"),
                            ({**request, "state": "failure"}, 500, "inference_failed"),
                        ):
                            with worker_output(["invalid"] * len(QUESTIONS)):
                                status, response = call(payload)
                            self.assertEqual(status, expected)
                            self.assertEqual(response["error"]["code"], code)
                            self.assertTrue(response["error"]["message"])
                        self.assertEqual(call(request, token="wrong")[0], 401)
                    finally:
                        server.shutdown()
                        thread.join()
        self.assertEqual(len(upstream_calls), 10)

    def test_deadline_returns_systemone_inference_error(self):
        request = {"state": "data", "questions": {"binary": QUESTIONS["binary"]}}

        async def slow_upstream(_):
            await asyncio.sleep(2)

        for backend in (TypeSafe("test", httpx.MockTransport(slow_upstream)),
                        SelfHosted(NativeRuntime("test.gguf", 4096, 1), "anima-cls-v1")):
            with self.subTest(backend=backend.model), worker_output(["unused"], delay=2):
                with self.assertRaises(ClassificationError) as failure:
                    asyncio.run(ClassificationService(backend, timeout=0.25).classify(request))
                self.assertEqual((failure.exception.status, failure.exception.code), (500, "timeout"))

    def test_invalid_distributions_are_rejected(self):
        request = {"state": "data", "questions": {"binary": QUESTIONS["binary"]}}
        for probabilities in ({"yes": 0.4, "no": 0.4}, {"yes": True, "no": 0}, {"yes": 1}):
            answer = {"probabilities": probabilities, "confidence": 0.8}
            transports = httpx.MockTransport(lambda _: httpx.Response(200, json={
                "answers": {"0": answer},
            }))
            for backend in (TypeSafe("test", transports),
                            SelfHosted(NativeRuntime("test.gguf", 4096, 1), "anima-cls-v1")):
                with self.subTest(probabilities=probabilities, backend=backend.model):
                    with worker_output([json.dumps(answer)]), self.assertRaisesRegex(
                        ClassificationError, "invalid probability distribution"
                    ):
                        asyncio.run(ClassificationService(backend).classify(request))


class GenerationContractTests(unittest.TestCase):
    def test_switch_and_rollback_through_the_same_cli(self):
        for provider in ("llama.cpp", "sigil-native", "llama.cpp"):
            for reason, confidence, valid in (
                (None, 0.99, True), ("validation_failed", 0.99, False),
                ("low_confidence", 0.2, True), ("timeout", 0.99, False),
            ):
                with self.subTest(provider=provider, reason=reason), TemporaryDirectory() as directory:
                    path = Path(directory)
                    weights = path / "test.gguf"
                    weights.write_bytes(b"test weights")
                    config = {
                        "weights_path": str(weights), "timeout_seconds": 0.5,
                        "decision_source": {
                            **SOURCE, "provider": provider,
                            "runtime_version": RUNTIME_VERSION if provider == "sigil-native" else "test",
                        },
                        "model_metadata": {
                            **MODEL, "context_window_tokens": 4096,
                            "weights_sha256": sha256(b"test weights").hexdigest(),
                        },
                    }
                    delay = 2 if reason == "timeout" else 0

                    def make_text(schema):
                        if reason == "validation_failed":
                            return "{broken"
                        return json.dumps(proposal(schema, "inspect_disk", confidence, {}))

                    fields = {"properties": {"diagnosis_id": {"const": "unused"},
                                              "incident_id": {"const": INCIDENT["incident_id"]}}}
                    native_output = make_text(fields)
                    with runtime(make_text, delay, weights=weights, context_window=4096) as (url, requests):
                        config["url"] = url
                        config_file = path / "config.json"
                        config_file.write_text(json.dumps(config))
                        incident_file = Path(__file__).with_name("fixtures") / "disk-pressure.json"
                        audit_dir = path / "audit"
                        output = io.StringIO()
                        with worker_output([native_output], delay), redirect_stdout(output), redirect_stderr(io.StringIO()), patch.object(
                            sys, "argv", ["anima_llm", "--config", str(config_file),
                                          "--audit-dir", str(audit_dir), str(incident_file)]
                        ):
                            main()
                        expected_calls = ["/props", "/v1/chat/completions"] if provider == "llama.cpp" else []
                        self.assertEqual(requests, expected_calls)
                    report = json.loads(output.getvalue())
                    validate_response(report["response"], INCIDENT["incident_id"], validate_request(INCIDENT))
                    self.assertEqual(report["response"]["selected_remediation"]["action_type"], "escalate_to_human")
                    self.assertEqual(report["review"]["fallback_reason"], reason)
                    self.assertEqual(report["review"]["candidate"] is not None, reason is None)
                    record = audit_dir / (report["review"]["audit_record_id"] + ".json")
                    self.assertEqual(list(audit_dir.iterdir()), [record])
                    audit = json.loads(record.read_text())
                    self.assertEqual(audit["decision_source"], config["decision_source"])
                    self.assertEqual(audit["model_metadata"], config["model_metadata"])
                    self.assertEqual(audit["fallback_reason"], reason)
                    self.assertEqual(audit["validation_result"]["passed"], valid)
                    self.assertFalse(audit["decision_adopted"])
                    if valid:
                        self.assertEqual(json.loads(audit["raw_response_text"]), audit["parsed_response"])
                    else:
                        self.assertEqual(audit["raw_response_text"], "" if reason == "timeout" else "{broken")
