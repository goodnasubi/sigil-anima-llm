"""Validation for the frozen stage-0 wire format."""

import json
import math
from uuid import RFC_4122, UUID

from jsonschema import Draft202012Validator, FormatChecker, validators
from referencing import Registry
from referencing.exceptions import Unresolvable

FORMATS = FormatChecker()


@FORMATS.checks("uuid-v4", raises=ValueError)
def uuid_v4(value):
    if not isinstance(value, str):
        return True
    parsed = UUID(value)
    return parsed.variant == RFC_4122 and parsed.version == 4 and str(parsed) == value.lower()


@FORMATS.checks("utc")
def utc(value):
    return not isinstance(value, str) or (
        value.upper().endswith(("Z", "+00:00"))
        and FORMATS.conforms(value, "date-time")
    )


def string(maximum, minimum=1, **constraints):
    return {"type": "string", "minLength": minimum, "maxLength": maximum, **constraints}


def array(items, maximum, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


def obj(required, **optional):
    return {"type": "object", "properties": required | optional, "required": list(required)}


def choice(*values):
    return {"enum": list(values)}


ID = {"type": "string", "format": "uuid-v4"}
UTC = {"type": "string", "format": "utc"}
NUMBER = {"type": "number"}
OBJECT = {"type": "object"}
RUNBOOK = string(64, pattern=r"^[A-Za-z0-9_-]+$")
METRIC = obj({
    "name": string(128), "current_value": NUMBER, "threshold_value": NUMBER,
    "unit": string(32), "trend": choice("increasing", "decreasing", "fluctuating", "constant"),
})
LOG = obj({
    "timestamp": UTC, "level": choice("FATAL", "ERROR", "WARN", "INFO"),
    "message": string(1000), "component": string(64),
})
REQUEST = obj({
    "incident_id": ID,
    "timestamp": UTC,
    "detection_event": obj({
        "source": string(64, pattern=r"^[A-Za-z0-9.-]+$"),
        "severity": choice("critical", "high", "medium", "low"),
        "summary": string(500), "detected_at": UTC,
    }, attributes={"type": "object", "maxProperties": 50, "additionalProperties": {"type": "string"}}),
    "telemetry_summary": obj({"metrics": array(METRIC, 50), "log_extracts": array(LOG, 50)}),
    "runbook_candidates": array(obj({
        "runbook_id": RUNBOOK, "title": string(128), "description": string(1000),
        "risk_level": choice("safe", "moderate", "destructive"),
    }, parameters_schema=OBJECT), 20, 1),
}, remediation_history=array(obj({
    "incident_id": ID, "applied_runbook_id": RUNBOOK,
    "outcome": choice("success", "failure", "partial"),
    "executed_at": UTC, "notes": {"type": "string"},
}), 10), context_metadata={"type": "object", "maxProperties": 20})

RESPONSE = obj({
    "diagnosis_id": ID, "incident_id": ID,
    "root_cause_analysis": obj({"primary_cause": string(1000)}, alternative_causes=array(string(500, 0), 5)),
    "selected_remediation": obj({
        "action_type": choice("execute_runbook", "escalate_to_human", "no_action_needed"),
    }, runbook_id={"type": ["string", "null"]}, runbook_parameters=OBJECT),
    "rationale": string(2000, 10),
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
})


class ContractError(ValueError):
    pass


def unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ContractError("duplicate JSON key")
    return value


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ContractError("non-finite JSON number")
    return value


def parse_json(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_float=finite_float,
                      parse_constant=finite_float)


def json_text(value, **options):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, **options)


def check(validator, value):
    error = next(validator.iter_errors(value), None)
    if error is not None:
        path = ".".join(map(str, error.absolute_path)) or "$"
        raise ContractError(f"{path}: {error.validator} constraint failed")


def parameter_validator(schema):
    validator = validators.validator_for(schema)
    validator.check_schema(schema)
    return validator(schema, registry=Registry(), format_checker=validator.FORMAT_CHECKER)


def validate_request(request):
    check(Draft202012Validator(REQUEST, format_checker=FORMATS), request)
    telemetry = request["telemetry_summary"]
    if not (telemetry["metrics"] or telemetry["log_extracts"]):
        raise ContractError("telemetry_summary requires metrics or logs")
    candidates = {item["runbook_id"]: item for item in request["runbook_candidates"]}
    if len(candidates) != len(request["runbook_candidates"]):
        raise ContractError("duplicate runbook_id")
    for item in candidates.values():
        if "parameters_schema" in item:
            parameter_validator(item["parameters_schema"])
    return candidates


def validate_response(response, incident_id, candidates):
    check(Draft202012Validator(RESPONSE, format_checker=FORMATS), response)
    if response["incident_id"] != incident_id:
        raise ContractError("incident_id mismatch")
    remediation = response["selected_remediation"]
    runbook_id = remediation.get("runbook_id")
    parameters = remediation.get("runbook_parameters", {})
    if remediation["action_type"] != "execute_runbook":
        if runbook_id is not None or parameters:
            raise ContractError("non-execution action requires a null runbook and empty parameters")
        return None
    if runbook_id not in candidates:
        raise ContractError("unknown runbook_id")
    candidate = candidates[runbook_id]
    try:
        if "parameters_schema" in candidate:
            check(parameter_validator(candidate["parameters_schema"]), parameters)
        elif parameters:
            raise ContractError("runbook without parameter schema requires empty parameters")
    except (Unresolvable, RecursionError) as error:
        raise ContractError("runbook parameter schema could not be resolved locally") from error
    return candidate
