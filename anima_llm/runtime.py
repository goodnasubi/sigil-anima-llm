"""Failures shared by generation backends and the audit layer."""

from .contract import obj


class RuntimeFailure(RuntimeError):
    def __init__(self, reason, raw=""):
        super().__init__(reason)
        self.raw = raw


def generation_schema(request, diagnosis_id):
    # Use a compact generation grammar. The full contract is checked separately.
    text = {"type": "string"}
    analysis = obj({"primary_cause": text})
    analysis["additionalProperties"] = False
    remediation = obj({
        "action_type": {"enum": ["execute_runbook", "escalate_to_human", "no_action_needed"]},
        "runbook_id": {"type": ["string", "null"]},
        "runbook_parameters": {
            "type": "object",
            "additionalProperties": any("parameters_schema" in item for item in request["runbook_candidates"]),
        },
    })
    remediation["additionalProperties"] = False
    schema = obj({
        "diagnosis_id": {"const": diagnosis_id},
        "incident_id": {"const": request["incident_id"]},
        "root_cause_analysis": analysis,
        "selected_remediation": remediation,
        "rationale": text,
        "confidence": {"type": "number"},
    })
    schema["additionalProperties"] = False
    return schema
