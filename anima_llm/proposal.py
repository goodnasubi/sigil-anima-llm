"""Validate, record and present stage-1 decisions for human review."""

import os
from datetime import datetime, timezone
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from .contract import json_text, parse_json, validate_request, validate_response
from .llama_cpp import RuntimeFailure


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ProposalService:
    def __init__(self, backend, decision_source, model_metadata, audit_dir, threshold=0.70):
        if not 0 <= threshold <= 1:
            raise ValueError("confidence threshold must be between 0 and 1")
        self.backend = backend
        self.decision_source = decision_source
        self.model_metadata = model_metadata
        self.audit_dir = audit_dir
        self.threshold = threshold

    async def propose(self, request):
        request_json = json_text(request, sort_keys=True, separators=(",", ":"))
        candidates = validate_request(request)
        incident_id = request["incident_id"]
        diagnosis_id = str(uuid4())
        raw, parsed, candidate, reason = "", None, None, None
        valid, errors, threshold, confidence = False, [], self.threshold, None
        started = monotonic()
        try:
            raw = await self.backend.generate(request, diagnosis_id)
        except RuntimeFailure as error:
            raw, reason = error.raw, str(error)
        latency_ms = round((monotonic() - started) * 1000, 3)

        if reason is None:
            if not raw.strip():
                reason = "empty_response"
            else:
                try:
                    parsed = parse_json(raw)
                    candidate = validate_response(parsed, incident_id, candidates)
                    valid = True
                except (ValueError, RecursionError) as error:
                    reason = "validation_failed"
                    errors.append(str(error))
        if valid:
            confidence = parsed["confidence"]
            if candidate and candidate["risk_level"] == "destructive":
                threshold = max(threshold, 0.90)
            if confidence < threshold:
                reason = "low_confidence"
        elif not errors:
            errors.append(reason)

        review_candidate = None
        if reason is None and candidate is not None:
            review_candidate = {
                "runbook_id": candidate["runbook_id"],
                "title": candidate["title"],
                "description": candidate["description"],
                "risk_level": candidate["risk_level"],
                "runbook_parameters": parsed["selected_remediation"].get("runbook_parameters", {}),
            }
        if valid:
            response = {
                key: parsed[key] for key in (
                    "diagnosis_id", "incident_id", "root_cause_analysis", "rationale", "confidence",
                )
            }
            action = parsed["selected_remediation"]["action_type"]
        else:
            response = {
                "diagnosis_id": diagnosis_id, "incident_id": incident_id,
                "root_cause_analysis": {"primary_cause": "Diagnosis unavailable."},
                "rationale": f"Human investigation required ({reason}).",
                "confidence": 0,
            }
            action = "escalate_to_human"
        if reason is not None or action == "execute_runbook":
            action = "escalate_to_human"
        response["selected_remediation"] = {
            "action_type": action, "runbook_id": None, "runbook_parameters": {},
        }
        validate_response(response, incident_id, candidates)

        audit = {
            "record_id": str(uuid4()), "incident_id": incident_id, "timestamp": utc_now(),
            "decision_source": self.decision_source, "model_metadata": self.model_metadata,
            "request_digest": sha256(request_json.encode()).hexdigest(),
            "raw_response_text": raw, "parsed_response": parsed if isinstance(parsed, dict) else None,
            "validation_result": {"passed": valid, "errors": errors},
            "confidence": confidence, "threshold_applied": threshold,
            "decision_adopted": False, "fallback_triggered": reason is not None,
            "fallback_reason": reason, "latency_ms": latency_ms,
        }
        self.write_audit(audit)
        return {
            "response": response,
            "review": {
                "candidate": review_candidate, "fallback_reason": reason,
                "incident_summary": request["detection_event"]["summary"],
                "log_extracts": request["telemetry_summary"]["log_extracts"],
                "audit_record_id": audit["record_id"],
            },
        }

    def write_audit(self, record):
        self.audit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.audit_dir / (record["record_id"] + ".json")
        pending = path.with_suffix(".tmp")
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json_text(record, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, path)
            directory = os.open(self.audit_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            pending.unlink(missing_ok=True)
