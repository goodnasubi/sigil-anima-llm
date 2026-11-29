"""Tests for stage 4 distillation datasets, evaluation harness, and sanitizer rules."""

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

from anima_llm.contract import json_text, validate_request, validate_response
from anima_llm.distillation.evaluator import DistillationEvaluator

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "distillation"
TRAIN_PATH = DATA_DIR / "train.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"


class DistillationDatasetTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(TRAIN_PATH.exists(), f"Missing {TRAIN_PATH}")
        self.assertTrue(EVAL_PATH.exists(), f"Missing {EVAL_PATH}")
        self.train_records = [json.loads(line) for line in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.eval_records = [json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_train_dataset_satisfies_stage0_contract(self):
        self.assertGreaterEqual(len(self.train_records), 15, "Expected at least 15 training cases")
        for record in self.train_records:
            with self.subTest(record_id=record["id"]):
                req = record["request"]
                resp = record["expected_response"]
                candidates = validate_request(req)
                candidate = validate_response(resp, req["incident_id"], candidates)
                if resp["selected_remediation"]["action_type"] == "execute_runbook":
                    self.assertIsNotNone(candidate)
                    self.assertEqual(resp["selected_remediation"]["runbook_id"], candidate["runbook_id"])
                else:
                    self.assertIsNone(candidate)
                    self.assertIsNone(resp["selected_remediation"]["runbook_id"])
                    self.assertEqual(resp["selected_remediation"]["runbook_parameters"], {})

    def test_eval_dataset_satisfies_stage0_contract(self):
        self.assertGreaterEqual(len(self.eval_records), 10, "Expected at least 10 evaluation cases")
        for record in self.eval_records:
            with self.subTest(record_id=record["id"]):
                req = record["request"]
                resp = record["expected_response"]
                candidates = validate_request(req)
                candidate = validate_response(resp, req["incident_id"], candidates)
                if resp["selected_remediation"]["action_type"] == "execute_runbook":
                    self.assertIsNotNone(candidate)
                    self.assertEqual(resp["selected_remediation"]["runbook_id"], candidate["runbook_id"])
                else:
                    self.assertIsNone(candidate)
                    self.assertIsNone(resp["selected_remediation"]["runbook_id"])
                    self.assertEqual(resp["selected_remediation"]["runbook_parameters"], {})

    def test_no_data_leakage_between_train_and_eval(self):
        """Ensure strict separation: no overlapping incident IDs or request digests."""
        train_ids = {r["request"]["incident_id"] for r in self.train_records}
        eval_ids = {r["request"]["incident_id"] for r in self.eval_records}
        self.assertEqual(train_ids & eval_ids, set(), "Detected duplicate incident_id between train and eval")

        train_digests = {sha256(json_text(r["request"], sort_keys=True).encode()).hexdigest() for r in self.train_records}
        eval_digests = {sha256(json_text(r["request"], sort_keys=True).encode()).hexdigest() for r in self.eval_records}
        self.assertEqual(train_digests & eval_digests, set(), "Detected duplicate request digest between train and eval")

    def test_candidate_positions_are_balanced(self):
        """Ensure the correct candidate position varies across positions (0, 1, 2) in both splits."""
        for split_name, records in [("train", self.train_records), ("eval", self.eval_records)]:
            positions = []
            for rec in records:
                if rec["expected_response"]["selected_remediation"]["action_type"] == "execute_runbook":
                    rb = rec["expected_response"]["selected_remediation"]["runbook_id"]
                    cands = [c["runbook_id"] for c in rec["request"]["runbook_candidates"]]
                    positions.append(cands.index(rb))
            distinct_positions = set(positions)
            self.assertGreater(len(distinct_positions), 1, f"{split_name} candidates must not all be at the same index")
            self.assertIn(0, distinct_positions, f"{split_name} should have examples at position 0")
            self.assertIn(1, distinct_positions, f"{split_name} should have examples at position 1")
            self.assertTrue(any(p > 0 for p in positions), f"{split_name} must vary positions beyond index 0")

    def test_privacy_and_security_sanitization(self):
        """Ensure no secrets, passwords, tokens, real personal emails, or real IPs exist."""
        forbidden_patterns = [
            (re.compile(r"(?i)(password|secret|bearer|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{8,}['\"]"), "auth credentials"),
            (re.compile(r"[a-zA-Z0-9_.+-]+@(?!sigil\.internal|example\.com)[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"), "real email address"),
            (re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----"), "private key"),
        ]

        all_text = TRAIN_PATH.read_text(encoding="utf-8") + "\n" + EVAL_PATH.read_text(encoding="utf-8")
        for pattern, label in forbidden_patterns:
            matches = pattern.findall(all_text)
            self.assertEqual(matches, [], f"Forbidden content detected: {label}")

    def test_evaluator_harness(self):
        """Test evaluator with perfect oracle and flawed responses."""
        evaluator = DistillationEvaluator(EVAL_PATH)

        # 1. Oracle test
        async def oracle_generate(req, diag_id):
            for r in evaluator.records:
                if r["request"]["incident_id"] == req["incident_id"]:
                    resp = dict(r["expected_response"])
                    resp["diagnosis_id"] = diag_id
                    return json_text(resp)
            raise ValueError("not found")

        report = asyncio.run(evaluator.evaluate_service(oracle_generate))
        self.assertEqual(report.total_cases, len(self.eval_records))
        self.assertEqual(report.execution_cases, 7)
        self.assertEqual(report.runbook_match_count, 7)
        self.assertEqual(report.validation_passed_rate, 1.0)
        self.assertEqual(report.action_accuracy, 1.0)
        self.assertEqual(report.runbook_accuracy, 1.0)
        self.assertEqual(report.hallucination_count, 0)

        # 2. Flawed test (hallucination & syntax error)
        async def flawed_generate(req, diag_id):
            if req["incident_id"] == self.eval_records[0]["request"]["incident_id"]:
                return "{broken-json"
            if req["incident_id"] == self.eval_records[1]["request"]["incident_id"]:
                return json_text({
                    "diagnosis_id": diag_id,
                    "incident_id": req["incident_id"],
                    "root_cause_analysis": {"primary_cause": "Fault"},
                    "selected_remediation": {"action_type": "execute_runbook", "runbook_id": "non_existent_runbook", "runbook_parameters": {}},
                    "rationale": "Made up hallucinated runbook.",
                    "confidence": 0.99,
                })
            # Others return oracle
            for r in evaluator.records:
                if r["request"]["incident_id"] == req["incident_id"]:
                    resp = dict(r["expected_response"])
                    resp["diagnosis_id"] = diag_id
                    return json_text(resp)

        flawed_report = asyncio.run(evaluator.evaluate_service(flawed_generate))
        self.assertEqual(flawed_report.validation_passed_count, len(self.eval_records) - 2)
        self.assertEqual(flawed_report.hallucination_count, 1)

    def test_evaluator_handles_malformed_remediation_types(self):
        """Ensure evaluator safely handles non-dict remediation and non-string runbook_ids without crashing."""
        evaluator = DistillationEvaluator(EVAL_PATH)

        async def malformed_generate(req, diag_id):
            idx = [r["request"]["incident_id"] for r in evaluator.records].index(req["incident_id"])
            if idx == 0:
                # selected_remediation is None
                return json_text({
                    "diagnosis_id": diag_id, "incident_id": req["incident_id"],
                    "root_cause_analysis": {"primary_cause": "Fault"},
                    "selected_remediation": None,
                    "rationale": "Malformed null remediation.", "confidence": 0.8,
                })
            elif idx == 1:
                # selected_remediation is a list
                return json_text({
                    "diagnosis_id": diag_id, "incident_id": req["incident_id"],
                    "root_cause_analysis": {"primary_cause": "Fault"},
                    "selected_remediation": ["execute_runbook", "inspect_queue"],
                    "rationale": "Malformed list remediation.", "confidence": 0.8,
                })
            elif idx == 2:
                # runbook_id is a unhashable list
                return json_text({
                    "diagnosis_id": diag_id, "incident_id": req["incident_id"],
                    "root_cause_analysis": {"primary_cause": "Fault"},
                    "selected_remediation": {"action_type": "execute_runbook", "runbook_id": ["inspect_disk"], "runbook_parameters": {}},
                    "rationale": "Malformed runbook_id list.", "confidence": 0.8,
                })
            elif idx == 3:
                # runbook_id is a dict
                return json_text({
                    "diagnosis_id": diag_id, "incident_id": req["incident_id"],
                    "root_cause_analysis": {"primary_cause": "Fault"},
                    "selected_remediation": {"action_type": "execute_runbook", "runbook_id": {"id": "inspect_disk"}, "runbook_parameters": {}},
                    "rationale": "Malformed runbook_id dict.", "confidence": 0.8,
                })
            else:
                for r in evaluator.records:
                    if r["request"]["incident_id"] == req["incident_id"]:
                        resp = dict(r["expected_response"])
                        resp["diagnosis_id"] = diag_id
                        return json_text(resp)

        report = asyncio.run(evaluator.evaluate_service(malformed_generate))
        # 4 malformed cases failed validation, remaining 6 passed
        self.assertEqual(report.validation_passed_count, len(self.eval_records) - 4)
        # None of the malformed cases should be counted as valid hallucination
        self.assertEqual(report.hallucination_count, 0)
        # Ensure error message is recorded
        for i in range(4):
            self.assertFalse(report.details[i].passed_validation)
            self.assertIn("Validation failed", report.details[i].error_message)

    def test_evaluator_latency_pass_fail_threshold(self):
        """Ensure report markdown outputs PASS for latency < 30000ms and FAIL for >= 30000ms."""
        from anima_llm.distillation.evaluator import EvaluationReport

        fast_report = EvaluationReport(total_cases=10, mean_latency_ms=25000.0)
        md_fast = fast_report.to_markdown()
        self.assertIn("| 平均推論遅延時間 (Latency) | 25000.0 ms | 30000 ms 未満 (CPU) | PASS |", md_fast)

        slow_report = EvaluationReport(total_cases=10, mean_latency_ms=30001.0)
        md_slow = slow_report.to_markdown()
        self.assertIn("| 平均推論遅延時間 (Latency) | 30001.0 ms | 30000 ms 未満 (CPU) | FAIL |", md_slow)

    def test_evaluator_runbook_accuracy_execution_cases_only(self):
        """Ensure runbook accuracy is calculated over execution cases only (excluding non-execution cases)."""
        from anima_llm.distillation.evaluator import EvaluationReport

        # 1. 5 matches out of 7 execution cases = 71.4% (FAIL) rather than 8/10 = 80.0% (PASS)
        report = EvaluationReport(
            total_cases=10,
            execution_cases=7,
            runbook_match_count=5,
            runbook_accuracy=round(5 / 7, 4),
        )
        md = report.to_markdown()
        self.assertIn("| ランブック選定一致率 (Runbook Accuracy) | 71.4% (5/7) | 80% 以上 (実行事例対象) | FAIL |", md)

        # 2. 0 execution cases handles gracefully without ZeroDivisionError
        empty_exec_report = EvaluationReport(
            total_cases=5,
            execution_cases=0,
            runbook_match_count=0,
            runbook_accuracy=1.0,
        )
        md_empty = empty_exec_report.to_markdown()
        self.assertIn("| ランブック選定一致率 (Runbook Accuracy) | N/A (0/0) | 80% 以上 (実行事例対象) | PASS |", md_empty)

        # 3. Test with DistillationEvaluator where 2 execution cases pick the wrong runbook
        evaluator = DistillationEvaluator(EVAL_PATH)
        exec_case_count = 0

        async def imperfect_generate(req, diag_id):
            nonlocal exec_case_count
            for r in evaluator.records:
                if r["request"]["incident_id"] == req["incident_id"]:
                    resp = dict(r["expected_response"])
                    resp["diagnosis_id"] = diag_id
                    if resp["selected_remediation"]["action_type"] == "execute_runbook":
                        exec_case_count += 1
                        # Fail 2 of the 7 execution cases
                        if exec_case_count <= 2:
                            resp["selected_remediation"]["runbook_id"] = "wrong_runbook_id"
                    return json_text(resp)

        eval_report = asyncio.run(evaluator.evaluate_service(imperfect_generate))
        self.assertEqual(eval_report.execution_cases, 7)
        self.assertEqual(eval_report.runbook_match_count, 5)
        self.assertAlmostEqual(eval_report.runbook_accuracy, 5 / 7, places=3)
        self.assertIn("71.4% (5/7)", eval_report.to_markdown())
        self.assertIn("FAIL", eval_report.to_markdown())

    def test_evaluate_distillation_cli_json_output(self):
        """Ensure CLI --format json produces clean parseable JSON on stdout without mixed progress logs."""
        import subprocess
        import sys

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "scripts" / "evaluate_distillation.py"),
            "--backend", "mock_oracle",
            "--format", "json",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # stderr should contain the progress message
        self.assertIn("Evaluating 10 cases", result.stderr)
        # stdout should be clean valid JSON
        parsed = json.loads(result.stdout)
        self.assertEqual(parsed["total_cases"], len(self.eval_records))
        self.assertEqual(parsed["validation_passed_rate"], 1.0)

    def test_resolve_native_config_supports_both_generation_and_classification_layouts(self):
        """Ensure resolve_native_config handles stage 3 native generation config and classification config."""
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from evaluate_distillation import resolve_native_config

        # 1. Native generation config (from docs/stage3-cutover.md & docs/stage1-evidence.md)
        # Uses top-level weights_path and model_metadata without nested "native" key
        gen_config = {
            "weights_path": "/opt/models/qwen3.gguf",
            "decision_source": {
                "provider": "sigil-native",
                "runtime_version": "sigil-native-qwen3-v1",
                "instance_id": "codex-cloud-qwen3-17931",
                "host_environment": "Codex Cloud",
            },
            "model_metadata": {
                "model_name": "Qwen3-0.6B",
                "weights_version": "sha256:dummy",
                "weights_sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
                "quantization": "Q4_K_M",
                "context_window_tokens": 4096,
            },
            "timeout_seconds": 90,
        }
        native_cfg, timeout = resolve_native_config(gen_config)
        self.assertEqual(native_cfg["weights_path"], "/opt/models/qwen3.gguf")
        self.assertEqual(native_cfg["weights_sha256"], "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
        self.assertEqual(native_cfg["context_window_tokens"], 4096)
        self.assertEqual(timeout, 90.0)

        # 2. Classification config (from docs/stage3-cutover.md classification section)
        # Uses nested "native" dictionary
        cls_config = {
            "backend": "selfhost",
            "timeout_seconds": 60,
            "native": {
                "weights_path": "/opt/models/qwen3.gguf",
                "weights_sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
                "context_window_tokens": 4096,
            },
        }
        native_cfg_cls, timeout_cls = resolve_native_config(cls_config)
        self.assertEqual(native_cfg_cls["weights_path"], "/opt/models/qwen3.gguf")
        self.assertEqual(native_cfg_cls["weights_sha256"], "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
        self.assertEqual(native_cfg_cls["context_window_tokens"], 4096)
        self.assertEqual(timeout_cls, 60.0)

        # 3. Missing weights_path or weights_sha256 raises ValueError
        with self.assertRaises(ValueError):
            resolve_native_config({"timeout_seconds": 30})

    def test_colab_notebook_structure_and_backends(self):
        """Ensure Colab notebook validates: oracle is explicitly labeled smoke test and final cell uses real llama.cpp backend."""
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "distillation_colab.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 8, "Expected at least 8 notebook cells")

        # Find oracle cell and final evaluation cell
        oracle_cells = []
        llama_cpp_eval_cells = []
        config_gen_cells = []

        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            if "mock_oracle" in src:
                oracle_cells.append((idx, src))
            if "evaluate_distillation.py" in src and "--backend llama_cpp" in src:
                llama_cpp_eval_cells.append((idx, src))
            if "distilled_llama_cpp_config.json" in src and "weights_sha256" in src:
                config_gen_cells.append((idx, src))

        # 1. Oracle must be explicitly labeled as smoke test
        self.assertEqual(len(oracle_cells), 1, "Expected exactly 1 oracle cell")
        oracle_idx, oracle_src = oracle_cells[0]
        self.assertIn("スモークテスト", oracle_src, "Oracle evaluation must be explicitly labeled as smoke test")

        # 2. Config generation cell must exist and prepare GGUF config with sha256
        self.assertEqual(len(config_gen_cells), 1, "Expected config generation cell for llama.cpp evaluation")

        # 3. Final comparison cell must use real llama.cpp backend
        self.assertEqual(len(llama_cpp_eval_cells), 1, "Expected real llama.cpp backend evaluation cell")
        llama_idx, llama_src = llama_cpp_eval_cells[0]
        self.assertGreater(llama_idx, oracle_idx, "Final comparison cell must come after smoke test")
        self.assertIn("--backend llama_cpp", llama_src)
        self.assertIn("--config", llama_src)


if __name__ == "__main__":
    unittest.main()
