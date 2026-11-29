"""Evaluation harness for stage 4 distillation models against stage-0 contract."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Dict, List, Optional

from anima_llm.contract import parse_json, validate_request, validate_response


@dataclass
class CaseResult:
    case_id: str
    category: str
    passed_validation: bool
    action_match: bool
    runbook_match: bool
    hallucination: bool
    raw_response: str
    parsed_response: Optional[Dict[str, Any]]
    expected_action: str
    actual_action: Optional[str]
    expected_runbook: Optional[str]
    actual_runbook: Optional[str]
    confidence: Optional[float]
    latency_ms: float
    error_message: Optional[str] = None


@dataclass
class EvaluationReport:
    total_cases: int = 0
    validation_passed_count: int = 0
    validation_passed_rate: float = 0.0
    action_match_count: int = 0
    action_accuracy: float = 0.0
    execution_cases: int = 0
    runbook_match_count: int = 0
    runbook_accuracy: float = 0.0
    hallucination_count: int = 0
    hallucination_rate: float = 0.0
    mean_confidence: float = 0.0
    mean_latency_ms: float = 0.0
    details: List[CaseResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown(self, title: str = "Distillation Evaluation Report") -> str:
        if self.execution_cases > 0:
            runbook_ratio_str = f"{self.runbook_accuracy * 100:.1f}% ({self.runbook_match_count}/{self.execution_cases})"
            runbook_pass = "PASS" if self.runbook_accuracy >= 0.8 else "FAIL"
        else:
            runbook_ratio_str = "N/A (0/0)"
            runbook_pass = "PASS"

        lines = [
            f"# {title}",
            "",
            "| 指標 | 測定値 | 合格目標 / 契約要件 | 判定 |",
            "|---|---|---|---|",
            f"| 評価事例数 | {self.total_cases} 件 | 10 件以上 | {'PASS' if self.total_cases >= 10 else 'WARN'} |",
            f"| 段0 契約適合率 (Schema Compliance) | {self.validation_passed_rate * 100:.1f}% ({self.validation_passed_count}/{self.total_cases}) | 100% 必須 | {'PASS' if self.validation_passed_rate == 1.0 else 'FAIL'} |",
            f"| アクション種別一致率 (Action Accuracy) | {self.action_accuracy * 100:.1f}% ({self.action_match_count}/{self.total_cases}) | 80% 以上 | {'PASS' if self.action_accuracy >= 0.8 else 'FAIL'} |",
            f"| ランブック選定一致率 (Runbook Accuracy) | {runbook_ratio_str} | 80% 以上 (実行事例対象) | {runbook_pass} |",
            f"| ハルシネーション発生率 (Unknown Runbook) | {self.hallucination_rate * 100:.1f}% ({self.hallucination_count} 件) | 0% 必須 | {'PASS' if self.hallucination_count == 0 else 'FAIL'} |",
            f"| 平均確信度 (Mean Confidence) | {self.mean_confidence:.3f} | 0.70 以上 | {'PASS' if self.mean_confidence >= 0.7 else 'WARN'} |",
            f"| 平均推論遅延時間 (Latency) | {self.mean_latency_ms:.1f} ms | 30000 ms 未満 (CPU) | {'PASS' if self.mean_latency_ms < 30000.0 else 'FAIL'} |",
            "",
            "## 個別事例の判定詳細",
            "",
            "| ID | カテゴリ | 契約検証 | 期待アクション | 判定アクション | 期待ランブック | 判定ランブック | 確信度 | 遅延 (ms) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in self.details:
            val_str = "OK" if c.passed_validation else "FAIL"
            act_str = c.actual_action or "-"
            rb_str = c.actual_runbook or "-"
            conf_str = f"{c.confidence:.2f}" if c.confidence is not None else "-"
            lines.append(
                f"| `{c.case_id}` | `{c.category}` | {val_str} | `{c.expected_action}` | `{act_str}` | `{c.expected_runbook or '-'}` | `{rb_str}` | {conf_str} | {c.latency_ms:.1f} |"
            )
        return "\n".join(lines)


class DistillationEvaluator:
    def __init__(self, eval_dataset_path: Path):
        self.dataset_path = Path(eval_dataset_path)
        self.records = self._load_dataset()

    def _load_dataset(self) -> List[Dict[str, Any]]:
        records = []
        with self.dataset_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    # Validate on load
                    candidates = validate_request(record["request"])
                    validate_response(record["expected_response"], record["request"]["incident_id"], candidates)
                    records.append(record)
        return records

    async def evaluate_service(self, generate_fn: Callable[[Dict[str, Any], str], Any]) -> EvaluationReport:
        """Run evaluation on each record using an async generate_fn(request, diagnosis_id)."""
        report = EvaluationReport(total_cases=len(self.records))
        total_latency = 0.0
        total_confidence = 0.0
        valid_confidence_count = 0

        for record in self.records:
            case_id = record["id"]
            category = record["category"]
            req = record["request"]
            exp_resp = record["expected_response"]
            candidates = {c["runbook_id"]: c for c in req["runbook_candidates"]}
            incident_id = req["incident_id"]
            diagnosis_id = exp_resp["diagnosis_id"]

            start_t = monotonic()
            raw_text = ""
            error_msg = None
            try:
                raw_text = await generate_fn(req, diagnosis_id)
            except Exception as e:
                error_msg = f"Inference error: {type(e).__name__}: {e}"
            elapsed_ms = round((monotonic() - start_t) * 1000, 2)
            total_latency += elapsed_ms

            passed_val = False
            parsed = None
            actual_action = None
            actual_runbook = None
            confidence = None
            hallucination = False

            if not error_msg and raw_text:
                try:
                    parsed = parse_json(raw_text)
                    validate_response(parsed, incident_id, candidates)
                    passed_val = True
                    actual_action = parsed["selected_remediation"]["action_type"]
                    actual_runbook = parsed["selected_remediation"].get("runbook_id")
                    confidence = parsed.get("confidence")
                except Exception as e:
                    error_msg = f"Validation failed: {type(e).__name__}: {e}"
                    # Check for hallucination specifically with safe type checks
                    if isinstance(parsed, dict):
                        remediation = parsed.get("selected_remediation")
                        if isinstance(remediation, dict):
                            rb = remediation.get("runbook_id")
                            if isinstance(rb, str) and rb and rb not in candidates:
                                hallucination = True
                                actual_runbook = rb

            if passed_val:
                report.validation_passed_count += 1
                if confidence is not None:
                    total_confidence += confidence
                    valid_confidence_count += 1

            exp_remediation = exp_resp["selected_remediation"]
            exp_action = exp_remediation["action_type"]
            exp_runbook = exp_remediation.get("runbook_id")

            action_match = (actual_action == exp_action)
            is_execution_case = (exp_action == "execute_runbook")

            if is_execution_case:
                report.execution_cases += 1
                runbook_match = (actual_runbook == exp_runbook)
                if runbook_match and passed_val:
                    report.runbook_match_count += 1
            else:
                runbook_match = (actual_runbook is None)

            if action_match:
                report.action_match_count += 1
            if hallucination:
                report.hallucination_count += 1

            report.details.append(CaseResult(
                case_id=case_id,
                category=category,
                passed_validation=passed_val,
                action_match=action_match,
                runbook_match=runbook_match,
                hallucination=hallucination,
                raw_response=raw_text,
                parsed_response=parsed,
                expected_action=exp_action,
                actual_action=actual_action,
                expected_runbook=exp_runbook,
                actual_runbook=actual_runbook,
                confidence=confidence,
                latency_ms=elapsed_ms,
                error_message=error_msg,
            ))

        if report.total_cases > 0:
            report.validation_passed_rate = round(report.validation_passed_count / report.total_cases, 4)
            report.action_accuracy = round(report.action_match_count / report.total_cases, 4)
            if report.execution_cases > 0:
                report.runbook_accuracy = round(report.runbook_match_count / report.execution_cases, 4)
            else:
                report.runbook_accuracy = 1.0
            report.hallucination_rate = round(report.hallucination_count / report.total_cases, 4)
            report.mean_latency_ms = round(total_latency / report.total_cases, 2)
            report.mean_confidence = round(total_confidence / max(valid_confidence_count, 1), 3)

        return report
